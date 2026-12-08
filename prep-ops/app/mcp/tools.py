"""FastMCP tool definitions for PrepOps placement tracking and RAG retrieval."""

import contextlib
import json
import logging
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from fastmcp import FastMCP

from app.config import PROJECT_ROOT
from app.db import database as db
from app.rag.retriever import LOW_CONFIDENCE_MESSAGE, search as rag_search

mcp = FastMCP(
    name="PrepOps",
    instructions=(
        "Placement-prep assistant for tracking campus job applications in SQLite "
        "and searching unstructured JDs, OA notes, and interview experiences in Qdrant."
    ),
)

DB_PATH: Optional[str] = None
LOG_PATH: Path = PROJECT_ROOT / "logs" / "mcp.log"

_VALID_DOC_TYPES = {"jd", "oa_notes", "interview_experience", "general"}
_LOGGER_NAME = "prepops.mcp"
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _sanitize_text(
    value: Optional[str],
    field_name: str,
    max_length: int = 2000,
    allow_empty: bool = False,
) -> Optional[str]:
    """Strip unsafe control characters and enforce field type and length limits."""
    if value is None:
        if allow_empty:
            return None
        raise ValueError(f"{field_name} must not be empty.")
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string.")
    cleaned = _CONTROL_CHARS_RE.sub("", value).strip()
    if not cleaned and not allow_empty:
        raise ValueError(f"{field_name} must not be empty.")
    if len(cleaned) > max_length:
        raise ValueError(f"{field_name} exceeds maximum length of {max_length} characters.")
    return cleaned


def _get_logger() -> logging.Logger:
    """Return a file-only logger writing structured JSON lines to LOG_PATH."""
    logger = logging.getLogger(_LOGGER_NAME)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    resolved = LOG_PATH.resolve()
    has_target_handler = any(
        isinstance(handler, logging.FileHandler)
        and Path(handler.baseFilename).resolve() == resolved
        for handler in logger.handlers
    )
    if not has_target_handler:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            handler.close()
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(LOG_PATH, encoding="utf-8")
        file_handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(file_handler)

    return logger


def _log_tool_call(
    tool_name: str,
    args: dict[str, Any],
    latency_ms: float,
    result_count: int,
    error: Optional[str] = None,
) -> None:
    """Write a structured JSON log line for an MCP tool invocation."""
    entry: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "tool": tool_name,
        "args": args,
        "latency_ms": round(latency_ms, 3),
        "result_count": result_count,
        "ok": error is None,
    }
    if error is not None:
        entry["error"] = error
    _get_logger().info(json.dumps(entry, default=str))


def _execute_tool(
    tool_name: str,
    args: dict[str, Any],
    fn: Callable[[], tuple[dict[str, Any], int]],
) -> dict[str, Any]:
    """Run a tool handler with validation/error capture and structured logging."""
    start = time.perf_counter()
    try:
        payload, result_count = fn()
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        _log_tool_call(tool_name, args, elapsed_ms, result_count)
        return payload
    except ValueError as exc:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        message = str(exc)
        _log_tool_call(tool_name, args, elapsed_ms, 0, error=message)
        return {"ok": False, "error": message}
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        message = f"Unexpected error in {tool_name}: {exc}"
        _log_tool_call(tool_name, args, elapsed_ms, 0, error=message)
        return {"ok": False, "error": message}


@mcp.tool()
def add_application(
    company: str,
    role: str,
    deadline: Optional[str] = None,
    status: str = "Not Applied",
    notes: str = "",
) -> dict[str, Any]:
    """Create a new placement application record in SQLite.

    Use this tool when the user wants to track a new company/role application,
    deadline, or status. All structured application state is stored strictly in
    SQLite and never in the Qdrant vector database.

    Args:
        company: Company name (e.g., "Google", "Amazon").
        role: Job or internship role (e.g., "SDE Intern", "SDE-1").
        deadline: Optional application/OA deadline as an ISO date (YYYY-MM-DD).
        status: One of: "Not Applied", "Applied", "OA Pending", "OA Done",
            "Interview", "Offer", "Rejected". Defaults to "Not Applied".
        notes: Optional free-text notes about referrals, links, or prep reminders.
    """
    args = {
        "company": company,
        "role": role,
        "deadline": deadline,
        "status": status,
        "notes": notes,
    }

    def _run() -> tuple[dict[str, Any], int]:
        clean_company = _sanitize_text(company, "company", max_length=120) or ""
        clean_role = _sanitize_text(role, "role", max_length=120) or ""
        clean_deadline = _sanitize_text(deadline, "deadline", max_length=32, allow_empty=True)
        clean_status = _sanitize_text(status, "status", max_length=32) or "Not Applied"
        clean_notes = _sanitize_text(notes, "notes", max_length=2000, allow_empty=True) or ""

        record = db.create_application(
            company=clean_company,
            role=clean_role,
            deadline=clean_deadline,
            status=clean_status,
            notes=clean_notes,
            db_path=DB_PATH,
        )
        return {"ok": True, "application": record}, 1

    return _execute_tool("add_application", args, _run)


@mcp.tool()
def update_application_status(
    application_id: int,
    status: str,
    notes: Optional[str] = None,
) -> dict[str, Any]:
    """Update the status (and optionally notes) of an existing SQLite application.

    Use this tool when an application moves to a new stage (e.g., Applied -> OA
    Pending -> Interview -> Offer/Rejected). Operates strictly on SQLite state and
    never touches the Qdrant vector database.

    Args:
        application_id: Numeric ID of the existing application in SQLite.
        status: New status; must be one of "Not Applied", "Applied", "OA Pending",
            "OA Done", "Interview", "Offer", "Rejected".
        notes: Optional replacement notes string. Omit or pass None to keep existing notes.
    """
    args = {
        "application_id": application_id,
        "status": status,
        "notes": notes,
    }

    def _run() -> tuple[dict[str, Any], int]:
        clean_status = _sanitize_text(status, "status", max_length=32) or ""
        clean_notes = _sanitize_text(notes, "notes", max_length=2000, allow_empty=True)
        record = db.update_application_status(
            application_id=application_id,
            status=clean_status,
            notes=clean_notes,
            db_path=DB_PATH,
        )
        return {"ok": True, "application": record}, 1

    return _execute_tool("update_application_status", args, _run)


@mcp.tool()
def list_upcoming_deadlines(days: int = 7) -> dict[str, Any]:
    """List applications with deadlines due within N days (including overdue ones).

    Use this tool when checking urgent or upcoming placement deadlines. Results
    are sorted chronologically by deadline and include an `overdue` boolean flag
    and `days_remaining` count. Reads strictly from SQLite and never from Qdrant.

    Args:
        days: Non-negative lookahead window in days (default: 7).
    """
    args = {"days": days}

    def _run() -> tuple[dict[str, Any], int]:
        if isinstance(days, bool) or not isinstance(days, int) or not (0 <= days <= 3650):
            raise ValueError("days must be an integer between 0 and 3650.")
        rows = db.get_upcoming_deadlines(days=days, db_path=DB_PATH)
        overdue_count = sum(1 for row in rows if row.get("overdue"))
        return (
            {
                "ok": True,
                "days": days,
                "count": len(rows),
                "overdue_count": overdue_count,
                "deadlines": rows,
            },
            len(rows),
        )

    return _execute_tool("list_upcoming_deadlines", args, _run)


@mcp.tool()
def list_applications(
    status: Optional[str] = None,
    company: Optional[str] = None,
) -> dict[str, Any]:
    """List tracked placement applications from SQLite with optional filters.

    Use this tool to inspect the user's pipeline by status or company. Reads
    strictly from SQLite and never from the Qdrant vector database.

    Args:
        status: Optional status filter (must match one of the 7 valid statuses).
        company: Optional company name filter (case-insensitive substring match).
    """
    args = {"status": status, "company": company}

    def _run() -> tuple[dict[str, Any], int]:
        clean_status = _sanitize_text(status, "status", max_length=32, allow_empty=True)
        clean_company = _sanitize_text(company, "company", max_length=120, allow_empty=True)
        rows = db.get_applications(status=clean_status, company=clean_company, db_path=DB_PATH)
        return {"ok": True, "count": len(rows), "applications": rows}, len(rows)

    return _execute_tool("list_applications", args, _run)


@mcp.tool()
def search_prep_notes(
    query: str,
    top_k: int = 5,
    company: Optional[str] = None,
    doc_type: Optional[str] = None,
) -> dict[str, Any]:
    """Search unstructured placement prep docs (JDs, OA notes, interview experiences).

    Uses hybrid dense + BM25 search with RRF fusion in Qdrant and returns chunks
    with source citations and a `low_confidence` flag. Queries strictly Qdrant
    unstructured knowledge and never SQLite application state.

    Args:
        query: Natural-language question or topic to search for.
        top_k: Number of chunks to return (1-50, default: 5).
        company: Optional company filter (e.g., "Amazon", "Google").
        doc_type: Optional document type filter: "jd", "oa_notes",
            "interview_experience", or "general".
    """
    args = {
        "query": query,
        "top_k": top_k,
        "company": company,
        "doc_type": doc_type,
    }

    def _run() -> tuple[dict[str, Any], int]:
        clean_query = _sanitize_text(query, "query", max_length=1000) or ""
        if not isinstance(top_k, int) or isinstance(top_k, bool) or not (1 <= top_k <= 50):
            raise ValueError("top_k must be an integer between 1 and 50.")
        clean_company = _sanitize_text(company, "company", max_length=120, allow_empty=True)
        clean_doc_type = _sanitize_text(doc_type, "doc_type", max_length=64, allow_empty=True)
        if clean_doc_type:
            normalized_type = clean_doc_type.lower()
            if normalized_type not in _VALID_DOC_TYPES:
                allowed = ", ".join(sorted(_VALID_DOC_TYPES))
                raise ValueError(
                    f"Invalid doc_type '{doc_type}'. Allowed values: {allowed}."
                )
            clean_doc_type = normalized_type

        try:
            with contextlib.redirect_stdout(sys.stderr):
                response = rag_search(
                    query=clean_query,
                    top_k=top_k,
                    company=clean_company,
                    doc_type=clean_doc_type,
                )
        except Exception as exc:
            return (
                {
                    "ok": False,
                    "error": (
                        f"Qdrant retrieval unavailable: {exc}. "
                        "SQLite application tracking tools remain available."
                    ),
                    "query": clean_query,
                    "results": [],
                    "low_confidence": True,
                    "message": LOW_CONFIDENCE_MESSAGE,
                },
                0,
            )

        results = response.get("results", [])
        return {"ok": True, **response}, len(results)

    return _execute_tool("search_prep_notes", args, _run)


@mcp.tool()
def get_company_brief(company: str) -> dict[str, Any]:
    """Get a complete placement brief for a company by combining SQLite + Qdrant.

    Fetches the user's structured application tracking state (status, deadlines,
    notes) from SQLite AND retrieves the top relevant unstructured prep chunks
    (JDs, OA questions, interview experiences) from Qdrant in a single call.

    Args:
        company: Company name to assemble the brief for (e.g., "Amazon", "Google").
    """
    args = {"company": company}

    def _run() -> tuple[dict[str, Any], int]:
        clean_company = _sanitize_text(company, "company", max_length=120) or ""

        applications = db.get_applications(company=clean_company, db_path=DB_PATH)

        rag_error: Optional[str] = None
        rag_results: list[dict[str, Any]] = []
        low_confidence = True
        rag_message: Optional[str] = None

        try:
            with contextlib.redirect_stdout(sys.stderr):
                rag_resp = rag_search(
                    query=f"{clean_company} job description OA interview experience",
                    top_k=5,
                    company=clean_company,
                )
            rag_results = rag_resp.get("results", [])
            low_confidence = bool(rag_resp.get("low_confidence", True))
            rag_message = rag_resp.get("message")
        except Exception as exc:
            rag_error = f"Qdrant retrieval unavailable: {exc}"
            rag_message = rag_error

        total_count = len(applications) + len(rag_results)
        payload: dict[str, Any] = {
            "ok": True,
            "company": clean_company,
            "applications": applications,
            "application_count": len(applications),
            "prep_notes": rag_results,
            "prep_note_count": len(rag_results),
            "low_confidence": low_confidence,
            "rag_message": rag_message,
        }
        if rag_error is not None:
            payload["rag_error"] = rag_error

        return payload, total_count

    return _execute_tool("get_company_brief", args, _run)
