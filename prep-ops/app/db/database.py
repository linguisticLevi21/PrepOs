"""SQLite connection helper, schema initialization, and application CRUD."""

import re
import sqlite3
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Optional

from app.config import settings
from app.db.models import ApplicationStatus

_STATUS_VALUES = ", ".join(f"'{status.value}'" for status in ApplicationStatus)
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

_CREATE_APPLICATIONS_SQL = f"""
CREATE TABLE IF NOT EXISTS applications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    company TEXT NOT NULL,
    role TEXT NOT NULL,
    deadline TEXT,
    status TEXT NOT NULL DEFAULT '{ApplicationStatus.NOT_APPLIED.value}'
        CHECK (status IN ({_STATUS_VALUES})),
    notes TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


def get_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    """Return a SQLite connection with Row factory enabled."""
    target_path = Path(db_path or settings.db_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(target_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Optional[str] = None) -> None:
    """Create the applications table if it does not already exist."""
    conn = get_connection(db_path)
    try:
        conn.execute(_CREATE_APPLICATIONS_SQL)
        conn.commit()
    finally:
        conn.close()


def validate_iso_date(deadline: Optional[str]) -> Optional[str]:
    """Validate an ISO YYYY-MM-DD date string or return None if empty."""
    if deadline is None:
        return None
    cleaned = deadline.strip()
    if not cleaned:
        return None
    if not _ISO_DATE_RE.match(cleaned):
        raise ValueError(
            f"Invalid deadline '{deadline}'. Expected ISO date format YYYY-MM-DD."
        )
    try:
        parsed = date.fromisoformat(cleaned)
    except ValueError as exc:
        raise ValueError(
            f"Invalid deadline '{deadline}'. Expected a real calendar date in YYYY-MM-DD."
        ) from exc
    return parsed.isoformat()


def validate_status(status: str) -> str:
    """Validate and normalize an ApplicationStatus string."""
    if not isinstance(status, str) or not status.strip():
        allowed = ", ".join(s.value for s in ApplicationStatus)
        raise ValueError(f"Status must be non-empty. Allowed values: {allowed}.")
    cleaned = status.strip()
    for member in ApplicationStatus:
        if cleaned.lower() == member.value.lower():
            return member.value
    allowed = ", ".join(s.value for s in ApplicationStatus)
    raise ValueError(f"Invalid status '{status}'. Allowed values: {allowed}.")


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    return dict(row)


def create_application(
    company: str,
    role: str,
    deadline: Optional[str] = None,
    status: str = ApplicationStatus.NOT_APPLIED.value,
    notes: str = "",
    db_path: Optional[str] = None,
) -> dict[str, Any]:
    """Insert a new placement application into SQLite and return the created row."""
    clean_company = (company or "").strip()
    if not clean_company:
        raise ValueError("Company name must not be empty.")
    clean_role = (role or "").strip()
    if not clean_role:
        raise ValueError("Role must not be empty.")

    normalized_deadline = validate_iso_date(deadline)
    normalized_status = validate_status(status)
    clean_notes = notes or ""

    init_db(db_path)
    conn = get_connection(db_path)
    try:
        cursor = conn.execute(
            """
            INSERT INTO applications (company, role, deadline, status, notes)
            VALUES (?, ?, ?, ?, ?)
            """,
            (clean_company, clean_role, normalized_deadline, normalized_status, clean_notes),
        )
        conn.commit()
        row = conn.execute(
            "SELECT * FROM applications WHERE id = ?", (cursor.lastrowid,)
        ).fetchone()
        return _row_to_dict(row)
    finally:
        conn.close()


def update_application_status(
    application_id: int,
    status: str,
    notes: Optional[str] = None,
    db_path: Optional[str] = None,
) -> dict[str, Any]:
    """Update status (and optionally notes) for an existing application in SQLite."""
    if not isinstance(application_id, int) or isinstance(application_id, bool) or application_id <= 0:
        raise ValueError(f"Invalid application_id '{application_id}'. Expected a positive integer.")

    normalized_status = validate_status(status)

    init_db(db_path)
    conn = get_connection(db_path)
    try:
        existing = conn.execute(
            "SELECT * FROM applications WHERE id = ?", (application_id,)
        ).fetchone()
        if existing is None:
            raise ValueError(f"Application with id {application_id} not found.")

        if notes is not None:
            conn.execute(
                """
                UPDATE applications
                SET status = ?, notes = ?, updated_at = datetime('now')
                WHERE id = ?
                """,
                (normalized_status, notes, application_id),
            )
        else:
            conn.execute(
                """
                UPDATE applications
                SET status = ?, updated_at = datetime('now')
                WHERE id = ?
                """,
                (normalized_status, application_id),
            )
        conn.commit()
        updated = conn.execute(
            "SELECT * FROM applications WHERE id = ?", (application_id,)
        ).fetchone()
        return _row_to_dict(updated)
    finally:
        conn.close()


def get_applications(
    status: Optional[str] = None,
    company: Optional[str] = None,
    db_path: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Query applications from SQLite filtered by optional status and company."""
    clauses: list[str] = []
    params: list[Any] = []

    if status is not None and status.strip():
        normalized_status = validate_status(status)
        clauses.append("status = ?")
        params.append(normalized_status)

    if company is not None and company.strip():
        escaped = (
            company.strip()
            .replace("\\", "\\\\")
            .replace("%", "\\%")
            .replace("_", "\\_")
        )
        clauses.append("LOWER(company) LIKE '%' || LOWER(?) || '%' ESCAPE '\\'")
        params.append(escaped)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    query = f"""
        SELECT * FROM applications
        {where_sql}
        ORDER BY CASE WHEN deadline IS NULL THEN 1 ELSE 0 END, date(deadline) ASC, id DESC
    """

    init_db(db_path)
    conn = get_connection(db_path)
    try:
        rows = conn.execute(query, params).fetchall()
        return [_row_to_dict(row) for row in rows]
    finally:
        conn.close()


def get_upcoming_deadlines(
    days: int = 7,
    db_path: Optional[str] = None,
    today: Optional[date] = None,
) -> list[dict[str, Any]]:
    """Return applications with deadlines within N days (or overdue), sorted by date."""
    if not isinstance(days, int) or isinstance(days, bool) or days < 0:
        raise ValueError(f"Invalid days '{days}'. Expected a non-negative integer.")

    ref_today = today or date.today()
    cutoff = (ref_today + timedelta(days=days)).isoformat()

    init_db(db_path)
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT * FROM applications
            WHERE deadline IS NOT NULL AND date(deadline) <= date(?)
            ORDER BY date(deadline) ASC, id ASC
            """,
            (cutoff,),
        ).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            item = _row_to_dict(row)
            deadline_date = date.fromisoformat(item["deadline"])
            days_remaining = (deadline_date - ref_today).days
            item["overdue"] = days_remaining < 0
            item["days_remaining"] = days_remaining
            results.append(item)
        return results
    finally:
        conn.close()
