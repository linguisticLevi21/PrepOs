# PrepOps — 2-Minute Demo Script

**Setup before recording/presenting:**
- Terminal 1: Qdrant running (`docker compose up -d`) + docs ingested (`make ingest`).
- Terminal 2 (optional): `Get-Content logs\mcp.log -Wait` (or `tail -f logs/mcp.log`) visible in a corner to show live structured tool calls.
- Claude Desktop / Claude Code open with `prep-ops` MCP server connected.

---

## Scene 1 — The Hook & Problem (0:00 – 0:20)
- **On screen:** Show `data/docs/` (JDs, OA notes, interview experiences) alongside `claude_desktop_config.json` / `logs/mcp.log`.
- **Say:**
  > "During 7th-semester campus placements, deadlines live in spreadsheets, while JDs, OA patterns, and senior interview experiences are buried across PDFs and WhatsApp chats. I built **PrepOps**—an MCP server for Claude that stores structured application state in SQLite and unstructured prep notes in Qdrant, using hybrid search with citations."

---

## Scene 2 — Structured Deadline Triage (0:20 – 0:45)
- **Type in Claude:**
  > `What deadlines do I have this week?`
- **What happens:** Claude invokes `list_upcoming_deadlines(days=7)`. `logs/mcp.log` records the call in ~2 ms without touching Qdrant.
- **Say:**
  > "First, SQLite handles exact date logic—notice how `Flipkart` and `Goldman Sachs` are flagged as overdue, while `Amazon` and `Google` show exact `days_remaining`."

---

## Scene 3 — Live State Mutation + Persistence (0:45 – 1:10)
- **Type in Claude:**
  > `Add Atlassian SDE Intern, deadline 2026-12-20, status Not Applied. Also mark Amazon as OA Done.`
- **What happens:** Claude calls `add_application(...)`, looks up Amazon via `list_applications(company="Amazon")`, and calls `update_application_status(...)` with strict enum + ISO date validation.
- **Say:**
  > "Status updates and new applications write straight to SQLite with enum and ISO-date validation—never into the vector DB, so there's zero stale state."

---

## Scene 4 — Low-Confidence Guardrail (1:10 – 1:30)
- **Type in Claude:**
  > `What did seniors say about Stripe's blockchain systems round?`
- **What happens:** Claude calls `search_prep_notes(...)`. Because no Stripe notes exist, BM25 gets zero matches and the top RRF score (`<= 0.50`) falls below `LOW_CONFIDENCE_THRESHOLD=0.55`.
- **Say:**
  > "When the answer isn't in my notes, our RRF confidence threshold flags `low_confidence: true` so Claude tells me it couldn't find a reliable answer instead of hallucinating."

---

## Scene 5 — Full Company Brief Ending on a Cited Answer (1:30 – 2:00)
- **Type in Claude:**
  > `Give me a full brief on Amazon and tell me exactly what coding questions showed up in their OA.`
- **What happens:** Claude calls `get_company_brief(company="Amazon")` (and/or `search_prep_notes`), pulling Amazon's updated SQLite status (`OA Done`) together with hybrid dense + BM25 chunks from `exp_amazon_oa_2026.md`.
- **Point to the response & say:**
  > "In one call, PrepOps combines my live SQLite status (`OA Done`) with hybrid dense-plus-BM25 retrieval from Qdrant—returning the exact OA questions (two pointers on package weights and 3D BFS with obstacle removal) backed by a verifiable citation like `[exp_amazon_oa_2026.md > Online Assessment (OA) > chunk ...]`."
