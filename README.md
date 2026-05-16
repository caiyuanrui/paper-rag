# paper-rag

A local RAG system for academic papers. Index PDFs, then chat with them via CLI, Gradio UI, or a React web app. Supports multi-turn conversation, cross-language queries, and complex multi-aspect questions.

## Features

- **Hierarchical indexing** — parent chunks (1000 tokens) for generation context, child chunks (200 tokens) for precise vector matching
- **Document summaries** — LLM-generated per-paper summaries stored as embeddings; used as a coarse filter to narrow retrieval to relevant papers before chunk search
- **HyDE retrieval** — generates a hypothetical document excerpt to improve dense search recall
- **Query rewriting** — translates non-English input, resolves pronouns, fixes typos before retrieval
- **Query decomposition** — splits multi-aspect questions into sub-queries and runs parallel retrieval for each
- **Cross-encoder reranking** — scores candidate child chunks with `ms-marco-MiniLM-L-6-v2` before resolving to parents
- **Conversation memory** — per-session history with automatic LLM summarization when context grows long
- **Smart routing** — decides per turn whether to retrieve, reuse previous results, decompose, or answer directly
- **Streaming** — token-by-token streaming via SSE in the React UI

## Architecture

```
User query
  └─ Main Agent (LangGraph + MemorySaver)
       ├─ maybe_summarize   compress history when > 20 messages
       ├─ router            retrieve | decompose | reuse | direct
       │
       ├─[retrieve]──► RAG Sub-agent
       │                 ├─ rewrite_query   translate / resolve pronouns / fix typos
       │                 ├─ HyDE            generate hypothetical passage for dense search
       │                 └─ retrieve        summary filter → dense → rerank → resolve parents
       │
       ├─[decompose]──► RAG Sub-agent × N  (parallel threads, then merge & deduplicate)
       │
       ├─[reuse]──► previous retrieval results
       │
       └─ generate   answer with context + managed conversation history
```

**Indexing pipeline:**

```
PDF
 └─ parse (PyMuPDF4LLM for digital / Docling for scanned)
      └─ hierarchical chunking
           ├─ child chunks  (200 tokens) → ChromaDB children collection (embedded)
           ├─ parent chunks (1000 tokens) → ChromaDB parents collection (fetched by ID)
           └─ LLM summary   (3-5 sentences) → ChromaDB summaries collection (embedded)
```

**Retrieval pipeline:**

```
query (HyDE hypothesis)
  └─ 0. summary search → top-N relevant papers → where filter
       └─ 1. dense search  (child chunks, filtered)
            └─ 2. RRF fusion  (dense + BM25 if enabled)
                 └─ 3. cross-encoder rerank  (child chunks, 200 tokens)
                      └─ 4. resolve unique parent IDs → return parent chunks
```

## Setup

**Requirements:** Python 3.11+, [uv](https://github.com/astral-sh/uv), Node.js 18+ (React UI only)

```bash
git clone <repo>
cd paper-rag
uv sync
```

Create a `.env` file:

```env
OPENAI_API_KEY=sk-...
```

Optional configuration (all have defaults):

| Variable | Default | Description |
|----------|---------|-------------|
| `CHAT_MODEL` | `gpt-4o-mini` | LLM for routing, rewriting, generation |
| `EMBED_MODEL` | `text-embedding-3-small` | OpenAI embedding model |
| `CHROMA_PATH` | `./chroma` | ChromaDB storage directory |
| `COLLECTION_NAME` | `paper_chunks` | Base collection name |
| `TOP_K` | `5` | Number of parent chunks returned |
| `N_PAPERS_FILTER` | `3` | Papers selected by summary search before chunk retrieval |
| `RERANK_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder model |
| `RERANK_TOP_N` | `20` | Candidate pool size for reranking |
| `PARENT_CHUNK_SIZE` | `1000` | Parent chunk size in tokens |
| `CHILD_CHUNK_SIZE` | `200` | Child chunk size in tokens |

## Usage

### Index papers

```bash
# Single file
paper-rag index papers/attention.pdf

# Entire directory
paper-rag index papers/
```

Each paper is chunked hierarchically and a short LLM summary is generated and stored for coarse retrieval filtering.

### List indexed papers

```bash
paper-rag list
```

### Chat (CLI)

```bash
paper-rag chat
```

Supports multi-turn conversation with memory. Input can be in any language — queries are automatically translated to English for retrieval.

```
You: 这篇论文的主要贡献是什么？
Assistant: The paper's main contributions are ...

You: Can you elaborate on the second point?
Assistant: ...
```

### React web UI (recommended)

Start the backend API server:

```bash
paper-rag serve            # http://127.0.0.1:8000
paper-rag serve --reload   # dev mode with auto-reload
```

Start the frontend:

```bash
cd frontend
npm install
npm run dev    # http://localhost:3000
```

Features: PDF upload with drag-and-drop, streaming chat, indexed paper list.

### Gradio UI (alternative)

```bash
paper-rag ui
# open http://127.0.0.1:7860

paper-rag ui --host 0.0.0.0 --port 8080 --share
```

## Evaluation

Generate a synthetic test set from indexed papers:

```bash
paper-rag eval generate --output eval_dataset.jsonl --size 20
```

Run RAGAS evaluation:

```bash
paper-rag eval run --dataset eval_dataset.jsonl
```

Metrics reported: Faithfulness, Answer Relevancy, Context Precision.

Baseline results (GPT-4o-mini, 2 papers, no BM25):

| Metric | Score |
|--------|-------|
| Faithfulness | 0.789 |
| Answer Relevancy | 0.857 |
| Context Precision | 0.619 |

## Project structure

```
src/paper_rag/
├─ config.py               Pydantic settings, reads from .env
├─ schemas.py              PaperChunk, PaperMeta, ChunkType
├─ main.py                 CLI entry point
├─ api.py                  FastAPI server (upload, list, streaming chat)
├─ ui.py                   Gradio web UI
├─ indexing/
│   ├─ parser.py           PDF parsing and hierarchical chunking
│   └─ indexer.py          ChromaDB, BM25, and summary index management
├─ retriever/
│   └─ retriever.py        Summary filter, dense search, RRF, reranking
└─ agents/
    ├─ rag_agent.py        Stateless sub-agent: rewrite → HyDE → retrieve
    ├─ main_agent.py       Stateful main agent: context management + routing
    └─ graph.py            Public API: run(), run_with_details(), run_streaming()

frontend/
├─ app/                    Next.js App Router pages
├─ components/
│   ├─ Chat.tsx            Streaming chat interface
│   └─ Sidebar.tsx         Paper list and PDF upload
└─ lib/api.ts              API client (SSE streaming, upload, list)
```

## Development

```bash
uv run pytest tests/ -k "not real_pdf and not digital_pdf"
```
