# PrepOps

**A local-first campus placement tracker and hybrid RAG assistant exposed to Claude via MCP, backed by SQLite for structured state and Qdrant for unstructured prep knowledge.**

---

## The Problem

During 7th-semester campus placements, critical information lives in two completely incompatible shapes:
- **Structured state** (application statuses, OA/form deadlines, referral notes) that changes daily and needs exact filtering.
- **Unstructured knowledge** (PDF/Markdown job descriptions, DSA pattern cheat sheets, senior OA & interview experiences) scattered across WhatsApp forwards, Notion, and Google Drive.

Putting deadlines in a vector database breaks date math and status updates; putting 10-page JDs in SQLite breaks semantic retrieval. **PrepOps** keeps each in the right engine and unifies them behind a single **FastMCP** server and **FastAPI** service.

---

## Architecture

```mermaid
flowchart LR
    Client["Claude Desktop / Claude Code (stdio MCP)"] --> MCP["FastMCP Server\n(app/mcp/server.py + tools.py)"]
    HTTP["HTTP Clients / Curl"] --> API["FastAPI App\n(app/main.py: /health, /search)"]

    MCP -->|CRUD & Deadline Queries| SQLite[("SQLite\ndata/prep_ops.db")]
    MCP -->|Hybrid Dense + BM25 Search| Ret["Retriever\n(app/rag/retriever.py)"]
    API -->|Hybrid Search| Ret
    API -->|Health Check| SQLite

    Docs["data/docs/*.pdf, .md, .txt"] --> Ing["Ingester CLI\n(app/rag/ingester.py)"]
    Ing --> VS["VectorStore\n(app/rag/vector_store.py)"]
    Ret --> VS
    VS -->|Dense 384d + Sparse BM25| Qdrant[("Qdrant\nlocalhost:6333")]
```

### Why SQL for State, Vector DB for Knowledge
- **SQLite (`data/prep_ops.db`):** Enforces `CHECK` constraints on the 7 `ApplicationStatus` enum values, validates strict `YYYY-MM-DD` deadlines, executes exact range queries (`deadline <= today + N days`), and supports atomic status updates.
- **Qdrant (`prep_ops_docs`):** Stores chunked unstructured text with named **dense (`all-MiniLM-L6-v2`, 384d)** and **sparse (`Qdrant/bm25`)** vectors, enabling hybrid semantic + exact-keyword retrieval with source citations.

---

## Tech Stack

- **API & MCP:** Python 3.12, FastAPI, Uvicorn, FastMCP (`stdio` transport)
- **Structured Storage:** SQLite, Pydantic v2
- **Vector Storage & Embeddings:** Qdrant (Docker), `qdrant-client`, `sentence-transformers` (`all-MiniLM-L6-v2`), `fastembed` (`Qdrant/bm25`)
- **Document Parsing:** `pypdf` with `pdfplumber` fallback
- **Testing & Eval:** `pytest`, custom evaluation & grid-tuning suite (`app/rag/evaluator.py`)

---

## Setup (Under 5 Commands)

```bash
git clone <your-repo-url> && cd prep-ops
make setup      # Creates venv, installs deps, copies .env.example -> .env, starts Qdrant
make ingest     # Ingests sample docs into Qdrant & seeds demo SQLite applications
make serve      # Starts FastAPI at http://127.0.0.1:8000 (or `make serve-mcp` for stdio MCP)
```

Verify health & search:
- Health check: `http://127.0.0.1:8000/health`
- Search API: `http://127.0.0.1:8000/search?q=what+was+asked+in+Amazon+OA&top_k=3`
- Qdrant dashboard: `http://localhost:6333/dashboard`

See [docs/e2e_test_prompts.md](docs/e2e_test_prompts.md) for Claude Desktop (`claude_desktop_config.json`), Claude Code (`claude mcp add`), and 10 end-to-end test prompts.

---

## Usage: Example Prompts in Claude

- *"What deadlines do I have this week?"* -> Calls `list_upcoming_deadlines(days=7)` (flags overdue items).
- *"Add Atlassian SDE Intern, deadline 2026-12-20"* -> Calls `add_application(...)`.
- *"Mark Amazon as OA Done"* -> Calls `list_applications(company="Amazon")` then `update_application_status(...)`.
- *"What did seniors say about Amazon's OA?"* -> Calls `search_prep_notes(...)` and returns cited chunks.
- *"Give me a full brief on Google"* -> Calls `get_company_brief(company="Google")` combining SQLite status + Qdrant notes.

---

## Evaluation & Grid Tuning

`app/rag/evaluator.py` benchmarks retrieval on a 15-question dataset ([data/eval/test_set.json](data/eval/test_set.json)) across a 3 × 3 × 2 grid (`CHUNK_SIZE` ∈ `{256, 512, 768}` × `OVERLAP` ∈ `{0%, 10%, 20%}` × `search_mode` ∈ `{dense, hybrid}`), writing timestamped JSON reports to `eval_results/`.

Run locally after `make setup`:
```bash
make eval       # Evaluate current config
make eval-tune  # Run full 18-config grid and print before/after recall comparison
```

Measured on the 15-question benchmark (`eval_results/20261208T185416Z_tune.json`, Qdrant `prep-ops-qdrant` + `all-MiniLM-L6-v2` + `Qdrant/bm25`):

| Chunk Size | Overlap | Mode | Top-1 Recall | Top-3 Recall | Top-5 Recall | Keyword Hit | Avg Latency |
|---|---|---|---|---|---|---|---|
| 256 | 10% | dense | 80.0% | 86.7% | 100.0% | 97.8% | 19.3 ms |
| 512 | 0% | dense (baseline) | 73.3% | 100.0% | 100.0% | 100.0% | 23.1 ms |
| 256 | 10% | hybrid | 93.3% | 100.0% | 100.0% | 100.0% | 21.0 ms |
| **512** | **10%** | **hybrid (default)** | **93.3%** | **100.0%** | **100.0%** | **100.0%** | **22.0 ms** |
| 768 | 10% | hybrid | 93.3% | 100.0% | 100.0% | 100.0% | 17.7 ms |

**Key takeaway:** Switching from dense-only to **hybrid (dense + BM25 RRF)** boosted **Top-1 recall from 73.3% to 93.3%** at `512` tokens (and improved **Top-3 recall from 86.7% to 100.0%** at `256` tokens). We keep `512` + `10%` overlap + `hybrid` as the default because `768` collapses medium-length docs into single chunks on small corpora, whereas `512` preserves section granularity for longer PDFs with identical 93.3% Top-1 / 100.0% Top-3 recall at ~22 ms.

---

## Key Design Decisions

- **Heading & Paragraph-Aware Chunking (`CHUNK_SIZE=512`, `10%` overlap):** Packs paragraphs under Markdown headings (`app/rag/ingester.py`), keeping headings attached to their first paragraph and falling back to overlapping token windows only when a single block exceeds `CHUNK_SIZE`. Deterministic UUID point IDs (`sha256(source_file::chunk_index)`) + file `content_hash` checks prevent duplicate points on re-ingestion.
- **Hybrid Search with RRF (`app/rag/vector_store.py`):** Prefetches top candidates from both `all-MiniLM-L6-v2` (cosine) and `Qdrant/bm25` (`Modifier.IDF`) and fuses via Qdrant's `Fusion.RRF` so exact placement keywords (`LRU Cache`, `Kahn's algorithm`, `Codility`) and semantic paraphrases both rank well.
- **Ready-Made Citations (`app/rag/retriever.py`):** Formats `[source_file > page N > section_heading > chunk K]` on every returned chunk so the LLM cites exact provenance.
- **Confidence Gating (`LOW_CONFIDENCE_THRESHOLD=0.55`):** Under Qdrant's default `k=2` RRF, single-stream/nonsense queries cap at `0.50`, while dual-stream consensus scores `0.583–1.0`. Scores below `0.55` return `low_confidence: true` with `"I couldn't find a reliable answer in your notes."`.
- **Graceful Degradation:** Qdrant calls retry with exponential backoff (`max_retries=3`), corrupt/empty PDFs are skipped without aborting ingestion batches, and SQLite tools keep working even when Qdrant is offline.

---

## Limitations & Future Work

- **Whitespace tokenization:** Chunk sizes are measured in whitespace-delimited tokens rather than `all-MiniLM-L6-v2` WordPiece subwords.
- **No OCR for scanned PDFs:** Image-only PDFs yield zero extractable text via `pypdf`/`pdfplumber` and are skipped.
- **Single-user local storage:** SQLite and local Docker Qdrant target single-student local usage without authentication or multi-tenant isolation.
- **Future improvements:** Optional OCR (`pytesseract`) fallback, cross-encoder reranking over top-15 RRF candidates, and a lightweight web dashboard on top of FastAPI.

---

## Documentation

- [Architecture & Query Data Flows](docs/ARCHITECTURE.md)
- [2-Minute Demo Script](docs/DEMO_SCRIPT.md)
- [Client Config & 10 E2E Test Prompts](docs/e2e_test_prompts.md)
- [Interview Prep Q&A (12 Questions + 90s Pitch)](docs/INTERVIEW_PREP.md)
