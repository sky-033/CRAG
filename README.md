# Corrective RAG (CRAG) with LangGraph

Implementation of the **Corrective RAG (CRAG)** pipeline using LangGraph, Gemini, FAISS, and Tavily.

## Architecture

```mermaid
flowchart TD
    START([START]) --> retrieve[retrieve]
    retrieve --> eval_each_doc[eval_each_doc<br/>DocEvalScore 0.0-1.0]
    eval_each_doc -->|CORRECT<br/>any score > 0.7| refine[refine<br/>Strip -> KeepIndices -> Recompose]
    eval_each_doc -->|INCORRECT or AMBIGUOUS<br/>no score > 0.7| rewrite_query[rewrite_query<br/>WebQuery]
    rewrite_query --> web_search[web_search<br/>Tavily]
    web_search --> refine
    refine --> generate[generate]
    generate --> END([END])
```

- **Local Knowledge Base**: `book1.pdf`, `book2.pdf`, and `book3.pdf` loaded with PyMuPDF, split into overlapping chunks (`900`/`150`), and indexed in **FAISS**.
  - **Default (`EMBED_BACKEND=fastembed`)**: Free local Hugging Face model **`BAAI/bge-small-en-v1.5`** (ONNX, ~133 MB, 384-dim) cached to `faiss_index/` — no PyTorch and no API rate limits.
  - **Optional (`EMBED_BACKEND=gemini`)**: Google Gemini embeddings (`models/gemini-embedding-001`) cached to `faiss_index_gemini/` (for paid Gemini tiers).
- **Document Evaluation (`eval_each_doc`)**: Scores each retrieved chunk individually in `[0.0, 1.0]` using `DocEvalScore`:
  - `CORRECT`: at least one chunk scores `> 0.7` (uses internal `good_docs` with score `> 0.3`).
  - `INCORRECT`: all chunks score `<= 0.3` (discards internal docs, falls back to Tavily web search).
  - `AMBIGUOUS`: scores lie between `0.3` and `0.7` (combines `good_docs` with Tavily web search).
- **Query Rewrite & Web Search (`rewrite_query` -> `web_search`)**: Rewrites the user question into a concise keyword query (`WebQuery`) and searches via Tavily.
- **Knowledge Refinement (`refine`)**: Splits the selected documents into sentence strips, filters them in a single batched LLM call (`KeepIndices`), and recomposes the surviving sentences into `refined_context`.
- **Generation (`generate`)**: Produces the final answer grounded strictly in `refined_context`.

## Setup

1. Install dependencies (already present if using the same Python environment):
   ```powershell
   pip install -r requirements.txt
   ```
2. Set your API keys in `.env`:
   ```env
   GEMINI_API_KEY=your_gemini_api_key
   TAVILY_API_KEY=your_tavily_api_key
   ```

## Usage

Ask a single question:
```powershell
python crag.py "What is the bias-variance tradeoff?"
```

Interactive mode:
```powershell
python crag.py
```

Force rebuilding the FAISS index:
```powershell
python crag.py --rebuild "What is gradient descent?"
```
