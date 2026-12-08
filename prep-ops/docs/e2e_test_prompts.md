# PrepOps End-to-End Test Prompts & Client Troubleshooting

Before running these prompts:
1. Start Qdrant: `docker compose up -d`
2. Ingest sample docs: `python -m app.rag.ingester --path data/docs`
3. Seed demo SQLite applications: `python -m scripts.seed_demo_data`

---

## 10 End-to-End Test Prompts

### 1. Check This Week's Deadlines (SQLite)
- **Prompt:** `"What deadlines do I have this week?"`
- **Expected tool call(s):** `list_upcoming_deadlines(days=7)`
- **Expected behavior:** Returns applications due within 7 days plus overdue ones, sorted chronologically, clearly flagging `Flipkart` and `Goldman Sachs` as `overdue: true` and showing `Amazon`, `Google`, `Microsoft`, and `Atlassian` with `days_remaining`.

### 2. Add a New Application (SQLite Write)
- **Prompt:** `"Add Atlassian SDE Intern, deadline 2026-12-20, status Not Applied"`
- **Expected tool call(s):** `add_application(company="Atlassian", role="SDE Intern", deadline="2026-12-20", status="Not Applied")`
- **Expected behavior:** Inserts a new row into `data/prep_ops.db` and returns `ok: true` with the newly assigned `id` and timestamps.

### 3. Update Application Status (SQLite Lookup + Write)
- **Prompt:** `"Mark Amazon as OA Done and add a note that I solved 2 out of 2 questions."`
- **Expected tool call(s):**
  1. `list_applications(company="Amazon")` (to discover Amazon's `application_id`)
  2. `update_application_status(application_id=<id>, status="OA Done", notes="Solved 2 out of 2 questions")`
- **Expected behavior:** Updates Amazon's row in SQLite; subsequent calls to `list_applications(company="Amazon")` reflect `status: "OA Done"` and updated `updated_at`.

### 4. Filter Pipeline by Status (SQLite Read)
- **Prompt:** `"Show me all applications where my OA is still pending or I have an interview."`
- **Expected tool call(s):** `list_applications(status="OA Pending")` and `list_applications(status="Interview")`
- **Expected behavior:** Lists matching applications cleanly without touching Qdrant.

### 5. Search Senior Interview / OA Notes (Qdrant RAG)
- **Prompt:** `"What did seniors say about Amazon's OA?"`
- **Expected tool call(s):** `search_prep_notes(query="What was asked in Amazon OA?", company="Amazon", doc_type="interview_experience")` (or `company="Amazon"` without `doc_type`)
- **Expected behavior:** Returns chunks from `exp_amazon_oa_2026.md` mentioning the 2 coding problems (two pointers + 3D BFS) and Work Simulation / Leadership Principles, with `low_confidence: false` and citations like `[exp_amazon_oa_2026.md > Online Assessment (OA) > chunk ...]`.

### 6. Search General DSA Revision Notes (Qdrant RAG)
- **Prompt:** `"Summarize my OA notes on Binary Search on Answer and Monotonic Stack."`
- **Expected tool call(s):** `search_prep_notes(query="Binary Search on Answer Monotonic Stack", doc_type="oa_notes")`
- **Expected behavior:** Retrieves chunks from `oa_notes_dsa_patterns.md` with section headings and citations.

### 7. Full Company Brief (SQLite + Qdrant Combined)
- **Prompt:** `"Give me a full brief on Google."`
- **Expected tool call(s):** `get_company_brief(company="Google")`
- **Expected behavior:** Returns Google's current SQLite tracking record (`SDE Intern`, `Applied`, deadline, notes) alongside top Qdrant chunks from `jd_google_sde_intern.md` with citations in a single response.

### 8. Low-Confidence / Missing Knowledge Handling (Qdrant RAG)
- **Prompt:** `"What did seniors say about Stripe's blockchain systems round?"` (or `"Search my notes for xyzzy flibbertigibbet quantum banana"`)
- **Expected tool call(s):** `search_prep_notes(query=...)`
- **Expected behavior:** Returns `low_confidence: true` and `message: "I couldn't find a reliable answer in your notes."`. Claude states that no reliable answer was found in your notes instead of hallucinating.

### 9. Validation Error Handling (Bad Date / Invalid Status)
- **Prompt:** `"Add Notion Backend Intern with deadline 31-12-2026 and status Dreaming"`
- **Expected tool call(s):** `add_application(company="Notion", role="Backend Intern", deadline="31-12-2026", status="Dreaming")`
- **Expected behavior:** Server returns `ok: false` with a clear validation error (`YYYY-MM-DD` / allowed status enum values) rather than crashing the MCP session.

### 10. Verify SQLite Persistence Across Restarts
- **Prompt:** `"List all my Atlassian applications and check upcoming deadlines for the next 14 days."`
- **Expected tool call(s):** `list_applications(company="Atlassian")` and `list_upcoming_deadlines(days=14)`
- **Expected behavior:** Both the seeded `Atlassian SDE-1` and newly added `Atlassian SDE Intern` appear, and `Amazon` still shows `OA Done` after restarting Claude Desktop / the MCP server. Check `logs/mcp.log` to confirm every call logged `tool`, `args`, `latency_ms`, and `result_count`.

---

## Troubleshooting

### 1. MCP Server Not Showing Up in Claude Desktop / Claude Code
- **Invalid JSON:** Ensure `claude_desktop_config.json` has no trailing commas and all Windows backslashes are escaped (`\\`) or written as forward slashes (`/`).
- **App Restart Needed:** Claude Desktop only reads `claude_desktop_config.json` on launch. Fully quit from the system tray (Windows) or `Cmd+Q` (macOS) and reopen.
- **Check logs:**
  - Windows: `%APPDATA%\Claude\logs\mcp*.log`
  - macOS: `~/Library/Logs/Claude/mcp*.log`
  - PrepOps tool log: `<project_root>/logs/mcp.log`

### 2. Wrong Python Path (`ModuleNotFoundError: No module named 'fastmcp'`)
- Never point `"command"` to global `python` or `python3` unless dependencies are installed globally.
- Always point `"command"` to the virtual environment interpreter:
  - Windows: `b:\\PrepOS\\prep-ops\\venv\\Scripts\\python.exe`
  - macOS/Linux: `/path/to/prep-ops/venv/bin/python`
- Verify the exact path starts cleanly outside the project directory:
  ```powershell
  b:\PrepOS\prep-ops\venv\Scripts\python.exe -m app.mcp.server
  ```
  (It should hang quietly waiting on `stdin` with zero output; press `Ctrl+C` to exit.)

### 3. Qdrant Not Running
- Symptom: `search_prep_notes` returns a connection error or `get_company_brief` includes `"rag_error": "Qdrant retrieval unavailable: ..."` (while still returning SQLite applications).
- Fix:
  ```powershell
  cd b:\PrepOS\prep-ops
  docker compose up -d
  Invoke-RestMethod http://127.0.0.1:6333/collections
  ```
- If the collection is empty, re-run ingestion:
  ```powershell
  python -m app.rag.ingester --path data/docs
  ```

### 4. `stdout` Pollution Breaking `stdio` JSON-RPC Transport
- Symptom: Client shows `Unexpected token ... is not valid JSON`, `Connection closed`, or `Server disconnected` immediately on startup or on the first RAG call.
- Cause: Over `stdio` transport, **every byte written to `stdout` must be valid MCP JSON-RPC**. Any startup banner, `print(...)`, `tqdm` progress bar, or `StreamHandler` logging to `stdout` breaks framing.
- Safeguards built into PrepOps:
  - `app/mcp/server.py` sets `FASTMCP_SHOW_SERVER_BANNER=false`, `HF_HUB_DISABLE_PROGRESS_BARS=1`, `TQDM_DISABLE=1`, and passes `show_banner=False`.
  - `app/mcp/tools.py` logs strictly to `<project_root>/logs/mcp.log` (`propagate = False`) and wraps RAG calls in `contextlib.redirect_stdout(sys.stderr)`.
  - `app/rag/vector_store.py` passes `show_progress_bar=False` to `SentenceTransformer.encode()`.
- Quick sanity check: Run `python -m app.mcp.server` in a terminal — **nothing** should print to the terminal before you send an MCP `initialize` message.
