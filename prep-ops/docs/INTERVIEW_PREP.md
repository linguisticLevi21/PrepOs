# PrepOps — Interview Prep Guide

## 90-Second Pitch

> "During campus placements, students juggle two very different kinds of data: fast-changing structured state like application statuses and deadlines, and messy unstructured knowledge like PDF job descriptions, DSA cheat sheets, and senior interview experiences.
>
> I built **PrepOps**, a local-first placement assistant exposed to Claude via **FastMCP** over `stdio`, alongside a **FastAPI** HTTP service. Structured state lives in **SQLite** with Pydantic validation, strict `YYYY-MM-DD` date checks, and enum constraints. Unstructured `.pdf`, `.md`, and `.txt` docs are parsed with `pypdf` and a `pdfplumber` fallback, chunked at heading and paragraph boundaries (~512 tokens, 10% overlap), and indexed into **Qdrant** with deterministic UUIDs so re-ingestion is idempotent.
>
> For retrieval, I used **hybrid search** combining local `all-MiniLM-L6-v2` dense embeddings and FastEmbed `Qdrant/bm25` sparse vectors via Qdrant's Query API with Reciprocal Rank Fusion. Every chunk returns a pre-formatted citation and passes through a confidence threshold (`0.55`) to prevent hallucination on missing topics. Finally, I added retry-with-backoff, graceful SQL-only fallback when Qdrant is offline, structured JSON logging, and a 15-question evaluation harness with grid tuning across chunk sizes, overlap, and dense vs. hybrid search."

---

## 12 Likely Interview Questions & Code-Grounded Answers

### 1. Why did you split storage between SQLite and Qdrant instead of using one database?
Because structured state and unstructured text have opposite access patterns. In `app/db/database.py`, `list_upcoming_deadlines` runs exact date comparisons (`date(deadline) <= date(?)`), `CHECK` constraints enforce the 7 `ApplicationStatus` enum states, and `update_application_status` mutates a row atomically. Vector DBs aren't built for relational updates or date math, while SQLite `LIKE` queries can't handle semantic paraphrases across multi-page JDs. Keeping them separate gives ACID integrity on state and hybrid retrieval on knowledge, unified only at read time in `get_company_brief`.

### 2. Why Qdrant specifically over FAISS, Chroma, or pgvector?
Qdrant supports **named dense and sparse vectors on the same point** plus server-side **Reciprocal Rank Fusion (`Fusion.RRF`)** in a single `query_points` call (`app/rag/vector_store.py`). FAISS lacks metadata filtering and native sparse BM25 fusion; Chroma doesn't natively fuse IDF-weighted sparse vectors with dense vectors in one query API; and Qdrant runs both as a local Docker container (`docker-compose.yml`) and in-memory (`QdrantClient(":memory:")`) for fast offline `pytest` suites (`tests/test_retriever.py`).

### 3. Why hybrid search (dense + BM25) instead of dense-only embeddings?
Placement notes are full of exact identifiers—company names (`Atlassian`, `Goldman Sachs`), platform names (`Codility`, `HackerRank`), and algorithm names (`Kahn's algorithm`, `3D BFS`, `atMost(K)`). Small dense models like `all-MiniLM-L6-v2` can blur rare proper nouns or specific problem names, whereas `Qdrant/bm25` with `Modifier.IDF` (`app/rag/vector_store.py`) rewards exact rare-term matches. Fusing both via RRF (`models.FusionQuery(fusion=models.Fusion.RRF)`) gives semantic recall plus exact lexical precision without needing manual score normalization.

### 4. Why chunk size 512 with 10% overlap and heading-aware splitting?
In `app/rag/ingester.py`, `chunk_text` splits on Markdown headings and paragraph boundaries first, keeping a heading attached to its first paragraph so headings aren't orphaned at chunk tails, and only falls back to sliding token windows when a single unit exceeds `chunk_size`. At 512 whitespace tokens with 10% (`~51`-token) overlap, an entire interview round or OA section typically fits in one chunk without splitting mid-bullet, while overlap preserves context across section transitions. We also built `app/rag/evaluator.py --tune` to sweep `{256, 512, 768} × {0%, 10%, 20%} × {dense, hybrid}` empirically.

### 5. How do you prevent duplicates and stale chunks during re-ingestion?
Two mechanisms in `ingester.py` and `vector_store.py`:
1. **Content-hash skipping:** Each file's SHA-256 hash (`compute_file_hash`) is stored in every chunk's payload. Before embedding, `is_file_unchanged` scrolls Qdrant for `source_file` and skips unchanged files.
2. **Deterministic IDs + pre-upsert cleanup:** Point IDs are deterministic UUIDs derived from `sha256(f"{source_file}::{chunk_index}")` (`make_point_id`), and modified files call `delete_file_chunks(source_file)` first so shrunk files leave no orphan tail chunks.

### 6. How do you prevent the LLM from hallucinating when the answer isn't in your notes?
Three layers:
1. **Confidence gating (`app/rag/retriever.py`):** If the top result's score is below `LOW_CONFIDENCE_THRESHOLD` (`0.55`), `search()` returns `low_confidence: true` and `"I couldn't find a reliable answer in your notes."`.
2. **Mandatory citations:** `format_citation()` generates `[source_file > page N > section_heading > chunk K]` on every chunk so claims are tied to exact files/sections.
3. **Strict tool boundaries:** Tool docstrings explicitly separate SQLite state from Qdrant knowledge so the LLM doesn't fabricate application statuses from old notes.

### 7. Why `LOW_CONFIDENCE_THRESHOLD = 0.55`? How does Qdrant's RRF scoring behave on nonsense queries?
Qdrant's default `Fusion.RRF` uses `k=2` with 0-based ranks: $\text{score} = \sum \frac{1}{2 + \text{rank}}$. A point matching in **both** dense and BM25 streams scores roughly `0.583–1.000` (`0.5 + 0.5` at rank 0+0, `0.333 + 0.333 = 0.667` at rank 1+1). On a nonsense query (`"xyzzy flibbertigibbet"`), BM25 finds 0 matches while dense search still returns arbitrary nearest neighbors—capping the maximum possible RRF score at `0.500` (`1 / (2 + 0)`). Setting `0.55` cleanly separates single-stream/nonsense hits from dual-stream consensus while still returning whatever chunks were found.

### 8. What happens if Qdrant goes down?
- `VectorStore._with_retry` (`app/rag/vector_store.py`) first retries transient errors up to 3 times with exponential backoff (`0.25s`, `0.5s`, `1.0s`).
- If Qdrant stays down, all 4 SQLite MCP tools (`add_application`, `update_application_status`, `list_upcoming_deadlines`, `list_applications`) continue working normally with zero Qdrant calls.
- `search_prep_notes` returns a structured error (`ok: false`, `low_confidence: true`, explaining SQL tools still work), `get_company_brief` returns the SQLite rows with `rag_error`, and FastAPI `/health` returns `503` with `sqlite: "ok", qdrant: "error: ..."` (`app/main.py`).

### 9. Why use MCP (`FastMCP`) instead of plain function calling in a custom chat loop?
Plain function calling couples tools to one vendor SDK and requires building/maintaining your own chat UI. Exposing the 6 tools via `FastMCP` (`app/mcp/tools.py`, `app/mcp/server.py`) turns PrepOps into a reusable capability server any MCP-compatible host (Claude Desktop, Claude Code, Cursor, or a custom agent) can discover dynamically from typed signatures and docstrings, while keeping the same Python domain layer (`database.py`, `retriever.py`) shared with FastAPI.

### 10. What subtle bugs did you encounter integrating `stdio` MCP with Claude Desktop?
Two big ones we fixed in Step 5:
1. **`stdout` corruption:** Over `stdio`, every byte on `stdout` must be valid JSON-RPC. FastMCP banners, `tqdm` bars, or HuggingFace load messages break framing. We disabled banners/progress bars (`FASTMCP_SHOW_SERVER_BANNER=false`, `HF_HUB_DISABLE_PROGRESS_BARS=1`, `show_progress_bar=False`), logged strictly to `logs/mcp.log` (`propagate = False`), and wrapped `rag_search` calls in `contextlib.redirect_stdout(sys.stderr)`.
2. **External CWD:** Claude Desktop spawns servers from `System32` or `/` instead of the repo root. We anchored `PROJECT_ROOT` in `app/config.py` so `.env`, `DB_PATH`, and `logs/mcp.log` always resolve inside the project directory.

### 11. How did you evaluate and tune your RAG pipeline?
I created a 15-question labeled dataset (`data/eval/test_set.json`) covering all 5 document types/sources with expected source files and keywords. `app/rag/evaluator.py` computes Top-1/Top-3/Top-5 recall, keyword hit rate, and average latency, and `--tune` sweeps 18 configurations (`{256, 512, 768} × {0%, 10%, 20%} × {dense, hybrid}`), re-ingesting each chunking configuration into an isolated Qdrant collection and saving timestamped JSON reports to `eval_results/`.

### 12. How would you scale PrepOps from 1 student to 10,000+ campus users?
1. **Storage:** Replace local SQLite with PostgreSQL (with `user_id` foreign keys and indexed `(user_id, deadline)` queries) and run Qdrant in clustered/distributed mode with a `user_id` payload filter + tenant payload index (`is_tenant=True` in Qdrant) for shared notes vs private notes.
2. **Transport & Auth:** Switch MCP from local `stdio` to Streamable HTTP with OAuth/JWT tenant scoping, and move document ingestion (`pypdf`/`pdfplumber` + embeddings) to an async worker queue (e.g., Celery/ARQ) instead of CLI-only synchronous ingestion.
3. **Retrieval quality:** Add a lightweight cross-encoder reranker on top of the top-15 RRF candidates before returning top-5.
