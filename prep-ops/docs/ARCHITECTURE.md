# PrepOps Architecture & Data Flows

## System Overview

PrepOps separates **structured application state** (SQLite) from **unstructured placement knowledge** (Qdrant) behind two interfaces:
1. **FastMCP (`stdio`) Server** (`app/mcp/server.py` -> `app/mcp/tools.py`) for Claude Desktop and Claude Code.
2. **FastAPI HTTP Service** (`app/main.py`) for `/health` checks and `/search` queries.

### Key Architectural Guarantees
- **CWD Independence:** `app/config.py` anchors `PROJECT_ROOT` via `Path(__file__).resolve().parents[1]`, loads `PROJECT_ROOT / ".env"`, and resolves relative `DB_PATH` against `PROJECT_ROOT` so clients spawning Python from arbitrary directories never lose the database.
- **Clean `stdio` Framing:** `app/mcp/server.py` disables FastMCP banners and HuggingFace/tqdm progress bars, `app/mcp/tools.py` logs strictly to `logs/mcp.log` (`propagate = False`), and RAG calls run under `contextlib.redirect_stdout(sys.stderr)`.
- **Fault Isolation:** Transient Qdrant failures retry with exponential backoff (`VectorStore._with_retry`); persistent Qdrant outages degrade RAG tools gracefully without affecting SQLite tools.

---

## Data Flow for 3 Sample Queries

### Flow 1: Structured Deadline Query — *"What deadlines do I have this week?"*

```mermaid
sequenceDiagram
    participant U as User / Claude
    participant M as FastMCP (tools.py)
    participant D as database.py
    participant S as SQLite (prep_ops.db)
    participant L as logs/mcp.log

    U->>M: list_upcoming_deadlines(days=7)
    M->>M: Validate int 0 <= days <= 3650
    M->>D: get_upcoming_deadlines(days=7)
    D->>S: SELECT * FROM applications WHERE deadline IS NOT NULL AND date(deadline) <= date(today+7) ORDER BY date(deadline) ASC
    S-->>D: Matching rows
    D->>D: Compute overdue = (deadline < today) and days_remaining
    D-->>M: Annotated deadline list
    M->>L: Write JSON line (tool, args, latency_ms, result_count)
    M-->>U: {ok: true, count, overdue_count, deadlines}
```

- **Touched modules:** `app/mcp/tools.py` -> `app/db/database.py`
- **Vector DB touched?** No — Qdrant is never called.

---

### Flow 2: Unstructured Hybrid RAG Query — *"What did seniors say about Amazon's OA?"*

```mermaid
sequenceDiagram
    participant U as User / Claude
    participant M as FastMCP (tools.py)
    participant R as retriever.py
    participant V as VectorStore (vector_store.py)
    participant Q as Qdrant (prep_ops_docs)

    U->>M: search_prep_notes(query="What was asked in Amazon OA?", company="Amazon")
    M->>M: _sanitize_text() + validate top_k & doc_type
    M->>R: search(...) inside redirect_stdout(sys.stderr)
    R->>R: _normalize_company("Amazon") -> "Amazon"
    R->>V: hybrid_search(query, top_k=5, company="Amazon", search_mode="hybrid")
    V->>V: Encode dense (all-MiniLM-L6-v2, 384d) + sparse (Qdrant/bm25)
    V->>Q: query_points(prefetch=[dense, bm25], query=Fusion.RRF) via _with_retry()
    Q-->>V: Top-K fused ScoredPoints with payloads
    V-->>R: ScoredPoints
    R->>R: format_citation() + check top_score < 0.55 (low_confidence)
    R-->>M: {query, results, low_confidence, message}
    M-->>U: Cited chunks + low_confidence flag
```

- **Touched modules:** `app/mcp/tools.py` -> `app/rag/retriever.py` -> `app/rag/vector_store.py`
- **SQLite touched?** No — only Qdrant is queried.
- **Fallback behavior:** If the query is off-topic (e.g., 0 BM25 hits -> RRF score `<= 0.50 < 0.55`), `low_confidence: true` and `"I couldn't find a reliable answer in your notes."` are returned alongside any retrieved chunks.

---

### Flow 3: Combined Company Brief — *"Give me a full brief on Google"*

```mermaid
sequenceDiagram
    participant U as User / Claude
    participant M as FastMCP (tools.py: get_company_brief)
    participant S as SQLite (database.py)
    participant Q as Qdrant (retriever.py -> vector_store.py)

    U->>M: get_company_brief(company="Google")
    M->>M: _sanitize_text("Google", max_length=120)
    M->>S: get_applications(company="Google")
    S-->>M: [{id, company: "Google", role: "SDE Intern", status: "Applied", deadline, notes}]
    M->>Q: rag_search("Google job description OA interview experience", top_k=5, company="Google")
    alt Qdrant healthy
        Q-->>M: Cited chunks from jd_google_sde_intern.md + low_confidence
    else Qdrant unreachable
        Q-->>M: Exception caught -> prep_notes=[], rag_error="Qdrant retrieval unavailable: ..."
    end
    M-->>U: Unified JSON brief (applications + prep_notes + low_confidence)
```

- **Why this matters:** One tool call gives the LLM both personal application status and company-specific JDs/interview notes, while isolating Qdrant outages so SQLite state is still delivered cleanly.
