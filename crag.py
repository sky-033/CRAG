"""Corrective RAG (CRAG) pipeline implemented with LangGraph, Gemini, FAISS, and Tavily.

Architecture (CampusX - "Advanced RAG: How Corrective RAG (CRAG) Solves Traditional RAG Problems"):
    START -> retrieve -> eval_each_doc
        |-- CORRECT   -> refine -> generate -> END
        |-- INCORRECT -> rewrite_query -> web_search -> refine -> generate -> END
        |-- AMBIGUOUS -> rewrite_query -> web_search -> refine -> generate -> END
"""

from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path
from typing import List, Literal, TypedDict

import pymupdf
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from tavily import TavilyClient

load_dotenv()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
PDF_FILES = [BASE_DIR / "book1.pdf", BASE_DIR / "book2.pdf", BASE_DIR / "book3.pdf"]
INDEX_DIR = BASE_DIR / "faiss_index"

# "fastembed" (default): free local ONNX embeddings (BAAI/bge-small-en-v1.5, 384-dim, no API limits)
# "gemini": Google Gemini embeddings (set EMBED_BACKEND=gemini for paid tier)
EMBED_BACKEND = os.getenv("EMBED_BACKEND", "fastembed").lower()
FASTEMBED_MODEL = os.getenv("FASTEMBED_MODEL", "BAAI/bge-small-en-v1.5")
CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite")
EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "models/gemini-embedding-001")

UPPER_TH = 0.7
LOWER_TH = 0.3
RETRIEVE_K = 4
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
MAX_STRIPS_TO_FILTER = 40
EMBED_BATCH_SIZE = 100


# ---------------------------------------------------------------------------
# Vector Store (FAISS) - Build once & cache locally
# ---------------------------------------------------------------------------
def _load_and_split_pdfs(pdf_paths: List[Path]) -> List[Document]:
    docs: List[Document] = []
    for pdf_path in pdf_paths:
        if not pdf_path.exists():
            print(f"[warn] Missing PDF, skipping: {pdf_path}")
            continue
        with pymupdf.open(pdf_path) as pdf:
            for page_idx, page in enumerate(pdf):
                text = page.get_text().strip()
                if text:
                    docs.append(
                        Document(
                            page_content=text,
                            metadata={"source": pdf_path.name, "page": page_idx + 1},
                        )
                    )
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    return splitter.split_documents(docs)


def _embed_with_retry(
    embeddings: GoogleGenerativeAIEmbeddings,
    chunks: List[Document],
    batch_size: int = EMBED_BATCH_SIZE,
) -> FAISS:
    vector_store: FAISS | None = None
    total = len(chunks)
    for start in range(0, total, batch_size):
        batch = chunks[start : start + batch_size]
        end = min(start + batch_size, total)
        attempt = 0
        while True:
            try:
                if vector_store is None:
                    vector_store = FAISS.from_documents(batch, embeddings)
                else:
                    vector_store.add_documents(batch)
                break
            except Exception as exc:
                attempt += 1
                if attempt > 6:
                    raise
                wait = min(60, 2**attempt)
                print(f"[retry] Embedding batch {start}-{end} failed ({exc}); sleeping {wait}s...")
                time.sleep(wait)
        if start == 0 or end == total or end % (batch_size * 5) == 0:
            print(f"[index] Embedded {end}/{total} chunks")
    assert vector_store is not None, "No chunks were indexed."
    return vector_store


class FastEmbedWrapper(Embeddings):
    """LangChain Embeddings adapter for fastembed (free local ONNX models)."""

    def __init__(self, model_name: str = FASTEMBED_MODEL):
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [vec.tolist() for vec in self._model.embed(texts)]

    def embed_query(self, text: str) -> List[float]:
        return next(self._model.embed([text])).tolist()


def get_retriever(force_rebuild: bool = False):
    if EMBED_BACKEND == "gemini":
        gemini_key = os.getenv("GEMINI_API_KEY")
        if not gemini_key:
            raise RuntimeError("GEMINI_API_KEY is not set in environment or .env")
        embeddings: Embeddings = GoogleGenerativeAIEmbeddings(
            model=EMBED_MODEL,
            google_api_key=gemini_key,
        )
        index_dir = BASE_DIR / "faiss_index_gemini"
        batch_size = EMBED_BATCH_SIZE
    else:
        embeddings = FastEmbedWrapper(model_name=FASTEMBED_MODEL)
        index_dir = INDEX_DIR
        batch_size = 256

    if index_dir.exists() and not force_rebuild:
        vector_store = FAISS.load_local(
            str(index_dir),
            embeddings,
            allow_dangerous_deserialization=True,
        )
    else:
        print(f"[index] Loading and splitting PDFs: {[p.name for p in PDF_FILES]}")
        chunks = _load_and_split_pdfs(PDF_FILES)
        backend_label = EMBED_MODEL if EMBED_BACKEND == "gemini" else FASTEMBED_MODEL
        print(f"[index] Total chunks: {len(chunks)}. Building FAISS index with {backend_label}...")
        if EMBED_BACKEND == "gemini":
            vector_store = _embed_with_retry(embeddings, chunks, batch_size=batch_size)
        else:
            vector_store = FAISS.from_documents(chunks, embeddings)
        index_dir.mkdir(parents=True, exist_ok=True)
        vector_store.save_local(str(index_dir))
        print(f"[index] Saved FAISS index to {index_dir}")

    return vector_store.as_retriever(search_type="similarity", search_kwargs={"k": RETRIEVE_K})


# ---------------------------------------------------------------------------
# LLM & Structured Output Schemas
# ---------------------------------------------------------------------------
def _get_llm() -> ChatGoogleGenerativeAI:
    gemini_key = os.getenv("GEMINI_API_KEY")
    if not gemini_key:
        raise RuntimeError("GEMINI_API_KEY is not set in environment or .env")
    return ChatGoogleGenerativeAI(
        model=CHAT_MODEL,
        google_api_key=gemini_key,
    )


class DocEvalScore(BaseModel):
    score: float = Field(ge=0.0, le=1.0, description="Relevance score in [0.0, 1.0].")
    reason: str = Field(description="Brief one-sentence justification for the score.")


class KeepIndices(BaseModel):
    kept_indices: List[int] = Field(
        description="0-based indices of sentences that directly help answer the question."
    )


class WebQuery(BaseModel):
    query: str = Field(description="Concise keyword query optimized for web search.")


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
DOC_EVAL_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict retrieval evaluator for a RAG system.\n"
            "Given a user question and ONE retrieved document chunk, score how well the chunk "
            "helps answer the question on a scale from 0.0 (completely irrelevant) to 1.0 "
            "(directly and thoroughly answers the question).\n"
            "- If the chunk is unrelated to the question's specific topic, entity, or timeframe, give <= 0.2.\n"
            "- If the chunk only mentions related background terms without answering the question, give 0.3 to 0.6.\n"
            "- If the chunk directly contains the answer or key facts needed to answer, give >= 0.7.",
        ),
        ("human", "Question: {question}\n\nChunk:\n{chunk}"),
    ]
)

REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Rewrite the user question into a concise, effective web search query "
            "(6-14 words). Preserve key entities, names, and any time constraints.",
        ),
        ("human", "Question: {question}"),
    ]
)

FILTER_STRIP_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict sentence-level relevance filter for Corrective RAG.\n"
            "Given a user question and a numbered list of sentences, return ONLY the 0-based "
            "indices of sentences that directly help answer the question. Drop filler, "
            "table-of-contents fragments, unrelated background, and noise.",
        ),
        ("human", "Question: {question}\n\nSentences:\n{sentences}"),
    ]
)

GENERATE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful AI assistant. Answer the user's question using ONLY the "
            "provided context. If the context does not contain enough information, say so clearly. "
            "Keep the answer accurate, well-structured, and concise.",
        ),
        ("human", "Question: {question}\n\nContext:\n{context}"),
    ]
)


# ---------------------------------------------------------------------------
# Graph State
# ---------------------------------------------------------------------------
class State(TypedDict):
    question: str
    docs: List[Document]
    doc_scores: List[float]
    good_docs: List[Document]
    verdict: Literal["CORRECT", "INCORRECT", "AMBIGUOUS"]
    reason: str
    strips: List[str]
    kept_strips: List[str]
    refined_context: str
    web_query: str
    web_docs: List[Document]
    answer: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _decompose_to_strips(docs: List[Document]) -> List[str]:
    strips: List[str] = []
    seen: set[str] = set()
    for doc in docs:
        cleaned = re.sub(r"\s+", " ", doc.page_content).strip()
        for sent in re.split(r"(?<=[.!?])\s+", cleaned):
            s = sent.strip()
            if len(s) > 20 and s not in seen:
                seen.add(s)
                strips.append(s)
    return strips[:MAX_STRIPS_TO_FILTER]


# ---------------------------------------------------------------------------
# LangGraph Builder
# ---------------------------------------------------------------------------
def build_graph(retriever=None):
    if retriever is None:
        retriever = get_retriever()

    llm = _get_llm()
    doc_eval_chain = DOC_EVAL_PROMPT | llm.with_structured_output(DocEvalScore)
    rewrite_chain = REWRITE_PROMPT | llm.with_structured_output(WebQuery)
    strip_filter_chain = FILTER_STRIP_PROMPT | llm.with_structured_output(KeepIndices)
    generate_chain = GENERATE_PROMPT | llm

    tavily_key = os.getenv("TAVILY_API_KEY")
    if not tavily_key:
        raise RuntimeError("TAVILY_API_KEY is not set in environment or .env")
    tavily_client = TavilyClient(api_key=tavily_key)

    def retrieve(state: State) -> dict:
        docs = retriever.invoke(state["question"])
        return {"docs": docs}

    def eval_each_doc(state: State) -> dict:
        question = state["question"]
        docs = state["docs"]
        scores: List[float] = []
        good_docs: List[Document] = []
        reasons: List[str] = []

        for idx, doc in enumerate(docs, start=1):
            result: DocEvalScore = doc_eval_chain.invoke(
                {"question": question, "chunk": doc.page_content}
            )
            scores.append(result.score)
            reasons.append(f"doc{idx}={result.score:.2f} ({result.reason})")
            if result.score > LOWER_TH:
                good_docs.append(doc)

        if any(s > UPPER_TH for s in scores):
            verdict: Literal["CORRECT", "INCORRECT", "AMBIGUOUS"] = "CORRECT"
            summary = f"At least one document scored > {UPPER_TH}. " + "; ".join(reasons)
        elif all(s <= LOWER_TH for s in scores):
            verdict = "INCORRECT"
            good_docs = []
            summary = f"All documents scored <= {LOWER_TH}. " + "; ".join(reasons)
        else:
            verdict = "AMBIGUOUS"
            summary = f"Documents scored between {LOWER_TH} and {UPPER_TH}. " + "; ".join(reasons)

        return {
            "doc_scores": scores,
            "good_docs": good_docs,
            "verdict": verdict,
            "reason": summary,
        }

    def route_after_eval(state: State) -> str:
        if state["verdict"] == "CORRECT":
            return "refine"
        return "rewrite_query"

    def rewrite_query(state: State) -> dict:
        out: WebQuery = rewrite_chain.invoke({"question": state["question"]})
        return {"web_query": out.query}

    def web_search(state: State) -> dict:
        query = state.get("web_query") or state["question"]
        response = tavily_client.search(query=query, max_results=5)
        web_docs: List[Document] = []
        for r in response.get("results", []):
            title = r.get("title", "")
            url = r.get("url", "")
            content = r.get("content", "")
            text = f"TITLE: {title}\nURL: {url}\nCONTENT: {content}"
            web_docs.append(Document(page_content=text, metadata={"source": url, "title": title}))
        return {"web_docs": web_docs}

    def refine(state: State) -> dict:
        verdict = state["verdict"]
        if verdict == "CORRECT":
            docs_to_use = state.get("good_docs", [])
        elif verdict == "INCORRECT":
            docs_to_use = state.get("web_docs", [])
        else:  # AMBIGUOUS
            docs_to_use = state.get("good_docs", []) + state.get("web_docs", [])

        strips = _decompose_to_strips(docs_to_use)
        kept: List[str] = []
        if strips:
            numbered = "\n".join(f"[{i}] {s}" for i, s in enumerate(strips))
            decision: KeepIndices = strip_filter_chain.invoke(
                {"question": state["question"], "sentences": numbered}
            )
            kept = [strips[i] for i in decision.kept_indices if 0 <= i < len(strips)]

        refined_context = "\n".join(kept).strip()
        if not refined_context and docs_to_use:
            # Fallback if strict strip filter dropped everything
            refined_context = "\n\n".join(d.page_content for d in docs_to_use[:3])

        return {
            "strips": strips,
            "kept_strips": kept,
            "refined_context": refined_context,
        }

    def generate(state: State) -> dict:
        context = state.get("refined_context", "")
        if not context:
            return {"answer": "I could not find relevant information to answer this question."}
        msg = generate_chain.invoke({"question": state["question"], "context": context})
        content = msg.content
        if isinstance(content, list):
            text = "\n".join(
                block.get("text", "") if isinstance(block, dict) else str(block)
                for block in content
            ).strip()
        else:
            text = str(content).strip()
        return {"answer": text}

    graph = StateGraph(State)
    graph.add_node("retrieve", retrieve)
    graph.add_node("eval_each_doc", eval_each_doc)
    graph.add_node("rewrite_query", rewrite_query)
    graph.add_node("web_search", web_search)
    graph.add_node("refine", refine)
    graph.add_node("generate", generate)

    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "eval_each_doc")
    graph.add_conditional_edges(
        "eval_each_doc",
        route_after_eval,
        {"refine": "refine", "rewrite_query": "rewrite_query"},
    )
    graph.add_edge("rewrite_query", "web_search")
    graph.add_edge("web_search", "refine")
    graph.add_edge("refine", "generate")
    graph.add_edge("generate", END)

    return graph.compile()


def run_query(app, question: str) -> State:
    initial_state: State = {
        "question": question,
        "docs": [],
        "doc_scores": [],
        "good_docs": [],
        "verdict": "CORRECT",
        "reason": "",
        "strips": [],
        "kept_strips": [],
        "refined_context": "",
        "web_query": "",
        "web_docs": [],
        "answer": "",
    }
    return app.invoke(initial_state)


def _print_result(res: State) -> None:
    print("=" * 72)
    print(f"QUESTION : {res['question']}")
    print(f"VERDICT  : {res['verdict']}")
    print(f"SCORES   : {[round(s, 2) for s in res['doc_scores']]}")
    print(f"REASON   : {res['reason']}")
    if res.get("web_query"):
        print(f"WEB QUERY: {res['web_query']} ({len(res.get('web_docs', []))} results)")
    print(f"REFINED  : kept {len(res['kept_strips'])}/{len(res['strips'])} sentence strips")
    print("-" * 72)
    print(res["answer"])
    print("=" * 72)


if __name__ == "__main__":
    force_rebuild = "--rebuild" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--rebuild"]

    retriever = get_retriever(force_rebuild=force_rebuild)
    app = build_graph(retriever=retriever)

    if args:
        question = " ".join(args)
        _print_result(run_query(app, question))
    else:
        print("CRAG interactive mode. Type 'exit' to quit.")
        while True:
            try:
                q = input("\nAsk a question> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not q or q.lower() in {"exit", "quit"}:
                break
            _print_result(run_query(app, q))
