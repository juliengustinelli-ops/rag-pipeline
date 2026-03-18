# RAG Pipeline

A Retrieval-Augmented Generation (RAG) pipeline built from scratch using FastAPI and Mistral AI.

> StackAI Forward Deployed Engineer Challenge — Part 2
> Julien Gustinelli · March 2026

---

## What It Does

Upload PDF files and ask questions about them. The system finds the most relevant passages from your documents and uses a language model to generate a grounded, cited answer.

- **No hallucinations from weak evidence** — if the documents don't contain relevant information, the system says so
- **Hybrid search** — combines semantic meaning and keyword matching for better retrieval
- **Citations** — every answer references the source document and page number
- **Bonus features** — hallucination filter, query refusal (PII + legal/medical), answer shaping by intent

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        USER QUERY                               │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│  STEP 0 — Hard Refusal Check (filters.py)                       │
│  Regex patterns for PII · Legal/medical keyword classifier      │
│  → Refuses immediately, no LLM call                             │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│  STEP 1 — Intent Detection + Query Transform (intent.py)        │
│  Mistral-small classifies: factual · list · comparison ·        │
│  greeting · refusal                                             │
│  Query rewritten for better retrieval (HyDE-lite)               │
└──────────┬──────────────────────────────────┬───────────────────┘
           │ needs_search = false             │ needs_search = true
           ▼                                  ▼
    Return greeting /               ┌─────────────────────┐
    refusal response                │  STEP 2 — SEARCH     │
                                    │  (search.py)         │
                                    │                      │
                                    │  ┌───────────────┐   │
                                    │  │ Semantic      │   │
                                    │  │ Embed query   │   │
                                    │  │ Cosine sim    │   │
                                    │  │ (numpy)       │   │
                                    │  └──────┬────────┘   │
                                    │         │             │
                                    │  ┌──────▼────────┐   │
                                    │  │ BM25 Keyword  │   │
                                    │  │ Inverted idx  │   │
                                    │  │ TF saturation │   │
                                    │  └──────┬────────┘   │
                                    │         │             │
                                    │  ┌──────▼────────┐   │
                                    │  │ RRF Fusion    │   │
                                    │  │ Rank-based    │   │
                                    │  │ merge         │   │
                                    │  └──────┬────────┘   │
                                    └─────────┼─────────────┘
                                              │
                                              ▼
                                    ┌─────────────────────┐
                                    │  STEP 3 — THRESHOLD  │
                                    │  best_score < 0.35   │
                                    │  → "insufficient     │
                                    │     evidence"        │
                                    └─────────┬────────────┘
                                              │
                                              ▼
                                    ┌─────────────────────┐
                                    │  STEP 4 — GENERATE   │
                                    │  (generation.py)     │
                                    │  Mistral-large       │
                                    │  Intent-based prompt │
                                    │  template            │
                                    └─────────┬────────────┘
                                              │
                                              ▼
                                    ┌─────────────────────┐
                                    │  STEP 5 — FILTER     │
                                    │  (filters.py)        │
                                    │  Jaccard sentence    │
                                    │  overlap check       │
                                    │  Remove unsupported  │
                                    │  claims              │
                                    └─────────┬────────────┘
                                              │
                                              ▼
                                    ┌─────────────────────┐
                                    │  ANSWER + CITATIONS  │
                                    │  source · page · excerpt│
                                    └─────────────────────┘
```

---

## Ingestion Pipeline

```
PDF Upload → pdfplumber (text extraction per page)
          → Sentence-aware chunking (400 words, 50-word overlap)
          → Mistral Embed API (batch embedding)
          → In-memory vector store (list of dicts with numpy float32 embeddings)
```

---

## Project Structure

```
rag-pipeline/
├── app/
│   ├── main.py          # FastAPI app + router registration
│   ├── ingestion.py     # /upload endpoint — PDF extraction + chunking + embedding
│   ├── store.py         # In-memory vector store + chunking + embedding logic
│   ├── search.py        # BM25 + cosine similarity + RRF hybrid search
│   ├── intent.py        # Intent detection + query transformation (Mistral)
│   ├── generation.py    # LLM answer generation with intent-based prompt templates
│   ├── filters.py       # Hallucination filter + PII/legal query refusal
│   └── query.py         # /query endpoint — orchestrates full pipeline
├── static/
│   └── index.html       # Chat UI (vanilla HTML/CSS/JS)
├── requirements.txt
├── .env.example
└── README.md
```

---

## API Endpoints

### `POST /upload`
Upload one or more PDF files for ingestion.

**Request:** `multipart/form-data` with one or more `files` fields (PDF only)

**Response:**
```json
{
  "message": "2 file(s) uploaded and extracted successfully.",
  "files": [
    { "filename": "report.pdf", "pages_extracted": 52, "chunks_created": 148, "status": "success" }
  ]
}
```

---

### `POST /query`
Ask a question against the ingested knowledge base.

**Request:**
```json
{ "question": "What are the key interest rate decisions?", "top_k": 5 }
```

**Response:**
```json
{
  "answer": "Several emerging market economies began easing monetary policy...",
  "intent": "list",
  "needs_search": true,
  "insufficient_evidence": false,
  "sources": [
    { "source": "report.pdf", "page_num": 44, "excerpt": "The Swiss National Bank..." }
  ]
}
```

---

### `GET /documents`
List all documents currently loaded in memory.

### `GET /health`
Health check — returns `{"status": "ok"}`.

---

## Design Decisions

### Chunking — sentence-aware with overlap
We split text at sentence boundaries (`.!?`) rather than at fixed character counts. Cutting mid-sentence loses meaning and degrades embedding quality. A 50-word overlap between chunks ensures answers that span a boundary aren't missed.

### Why BM25 + semantic search (hybrid)?
Semantic search finds conceptually similar passages even when the exact words differ. BM25 excels at exact keyword matches (names, codes, specific terms). Neither alone is sufficient — hybrid retrieval with RRF consistently outperforms either in isolation.

### Why RRF instead of score averaging?
BM25 scores and cosine similarity scores operate on different scales. Averaging them would let one dominate. Reciprocal Rank Fusion uses only the rank position (1st, 2nd, 3rd...) from each list — both contribute equally regardless of raw score values.

### No external vector database
Embeddings are stored in a Python list with numpy float32 arrays. For the scale of this challenge (hundreds of chunks), an in-memory store is faster than network calls to an external DB and eliminates a dependency.

### No external RAG or search libraries
BM25, cosine similarity, RRF, and the chunking algorithm are all implemented from scratch using only Python and numpy. No LangChain, LlamaIndex, ChromaDB, or FAISS.

### Hallucination filter — Jaccard overlap
After generation, each sentence is checked against all retrieved chunks using Jaccard token overlap. If a sentence shares fewer than 15% of tokens with any chunk, it's flagged as potentially unsupported and removed. This is a post-hoc check — lightweight and fast.

### Similarity threshold — "insufficient evidence"
If the best semantic match scores below 0.35, the system refuses to generate an answer rather than hallucinating. This threshold is tunable.

---

## Libraries Used

| Library | Version | Purpose |
|---|---|---|
| [FastAPI](https://fastapi.tiangolo.com/) | 0.115.0 | Web framework + API |
| [Uvicorn](https://www.uvicorn.org/) | 0.30.6 | ASGI server |
| [pdfplumber](https://github.com/jsvine/pdfplumber) | 0.11.4 | PDF text extraction |
| [mistralai](https://docs.mistral.ai/) | 1.2.5 | Embeddings + LLM generation |
| [numpy](https://numpy.org/) | 1.26.4 | Vector math (cosine similarity) |
| [python-dotenv](https://github.com/theskumar/python-dotenv) | 1.0.1 | Environment variable management |
| [python-multipart](https://github.com/andrew-d/python-multipart) | 0.0.9 | File upload handling |

**Not used (by design):** LangChain, LlamaIndex, ChromaDB, FAISS, Pinecone, or any other RAG/search framework.

---

## How to Run

```bash
# 1. Clone the repo
git clone <repo-url>
cd rag-pipeline

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set your Mistral API key
cp .env.example .env
# Edit .env and add: MISTRAL_API_KEY=your_key_here

# 4. Start the server
uvicorn app.main:app --reload

# 5. Open the UI
# Go to http://localhost:8000
```

Then:
1. Upload one or more PDF files using the sidebar
2. Ask questions in the chat input
3. Click source chips to see the exact passage behind each answer

---

## Bonus Features Implemented

- **No third-party vector DB** — in-memory numpy store
- **Citations + similarity threshold** — returns "insufficient evidence" if best chunk score < 0.35
- **Answer shaping** — intent-based prompt templates (paragraph / bullets / comparison)
- **Hallucination filter** — Jaccard sentence-level evidence check post-generation
- **Query refusal** — regex PII detection + legal/medical keyword classifier
