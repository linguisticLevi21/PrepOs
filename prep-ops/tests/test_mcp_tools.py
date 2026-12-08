"""Tests for FastMCP SQL tools, validation, structured logging, and brief assembly."""

import json
from datetime import date, timedelta
from pathlib import Path

import pytest

from app.mcp import tools


def _fn(tool_obj):
    """Unwrap FastMCP FunctionTool to its underlying Python callable."""
    return getattr(tool_obj, "fn", tool_obj)


@pytest.fixture(autouse=True)
def isolated_db_and_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Point MCP tools at a temporary SQLite DB and temporary log file."""
    db_file = tmp_path / "test_prep_ops.db"
    log_file = tmp_path / "logs" / "mcp.log"
    monkeypatch.setattr(tools, "DB_PATH", str(db_file))
    monkeypatch.setattr(tools, "LOG_PATH", log_file)
    yield db_file, log_file


def test_add_application_success_and_validation() -> None:
    """add_application should insert valid records and return clear validation errors."""
    add = _fn(tools.add_application)

    res = add(
        company="Google",
        role="SDE Intern",
        deadline="2026-12-20",
        status="Applied",
        notes="Referral submitted",
    )
    assert res["ok"] is True
    app = res["application"]
    assert app["id"] == 1
    assert app["company"] == "Google"
    assert app["role"] == "SDE Intern"
    assert app["deadline"] == "2026-12-20"
    assert app["status"] == "Applied"
    assert app["notes"] == "Referral submitted"

    bad_date = add(company="Amazon", role="SDE-1", deadline="20-12-2026")
    assert bad_date["ok"] is False
    assert "YYYY-MM-DD" in bad_date["error"]

    bad_status = add(company="Amazon", role="SDE-1", deadline="2026-12-20", status="Ghosted")
    assert bad_status["ok"] is False
    assert "Invalid status" in bad_status["error"]

    empty_company = add(company="  ", role="SDE-1")
    assert empty_company["ok"] is False
    assert "company" in empty_company["error"].lower()


def test_update_application_status() -> None:
    """update_application_status should update existing rows and reject missing IDs."""
    add = _fn(tools.add_application)
    update = _fn(tools.update_application_status)

    created = add(company="Amazon", role="SDE-1", deadline="2026-12-15", notes="Initial")
    app_id = created["application"]["id"]

    updated = update(application_id=app_id, status="oa pending")
    assert updated["ok"] is True
    assert updated["application"]["status"] == "OA Pending"
    assert updated["application"]["notes"] == "Initial"

    updated_with_notes = update(
        application_id=app_id, status="Interview", notes="Cleared OA 2/2"
    )
    assert updated_with_notes["ok"] is True
    assert updated_with_notes["application"]["status"] == "Interview"
    assert updated_with_notes["application"]["notes"] == "Cleared OA 2/2"

    missing = update(application_id=9999, status="Offer")
    assert missing["ok"] is False
    assert "9999" in missing["error"]

    bad_status = update(application_id=app_id, status="InvalidStage")
    assert bad_status["ok"] is False
    assert "Invalid status" in bad_status["error"]


def test_list_upcoming_deadlines_sorts_and_flags_overdue() -> None:
    """list_upcoming_deadlines should sort chronologically and flag overdue entries."""
    add = _fn(tools.add_application)
    upcoming = _fn(tools.list_upcoming_deadlines)

    today = date.today()
    past = (today - timedelta(days=2)).isoformat()
    soon = (today + timedelta(days=3)).isoformat()
    later = (today + timedelta(days=20)).isoformat()

    add(company="OverdueCo", role="SDE", deadline=past, status="Not Applied")
    add(company="SoonCo", role="SDE", deadline=soon, status="OA Pending")
    add(company="LaterCo", role="SDE", deadline=later, status="Applied")
    add(company="NoDeadlineCo", role="SDE", deadline=None, status="Applied")

    res = upcoming(days=7)
    assert res["ok"] is True
    assert res["count"] == 2
    assert res["overdue_count"] == 1

    deadlines = res["deadlines"]
    assert [d["company"] for d in deadlines] == ["OverdueCo", "SoonCo"]
    assert deadlines[0]["overdue"] is True
    assert deadlines[0]["days_remaining"] == -2
    assert deadlines[1]["overdue"] is False
    assert deadlines[1]["days_remaining"] == 3

    bad_days = upcoming(days=-1)
    assert bad_days["ok"] is False


def test_list_applications_filters() -> None:
    """list_applications should filter by status and company case-insensitively."""
    add = _fn(tools.add_application)
    list_apps = _fn(tools.list_applications)

    add(company="Google", role="SDE Intern", status="Applied")
    add(company="Google Cloud", role="SWE", status="Interview")
    add(company="Atlassian", role="SDE-1", status="Applied")

    all_res = list_apps()
    assert all_res["ok"] is True
    assert all_res["count"] == 3

    google_res = list_apps(company="google")
    assert google_res["ok"] is True
    assert google_res["count"] == 2

    applied_google = list_apps(status="Applied", company="google")
    assert applied_google["ok"] is True
    assert applied_google["count"] == 1
    assert applied_google["applications"][0]["role"] == "SDE Intern"

    bad_filter = list_apps(status="Nope")
    assert bad_filter["ok"] is False


def test_get_company_brief_and_structured_logging(
    isolated_db_and_log, monkeypatch: pytest.MonkeyPatch
) -> None:
    """get_company_brief should combine SQL + RAG, and all tool calls should log JSON."""
    _, log_file = isolated_db_and_log
    add = _fn(tools.add_application)
    brief = _fn(tools.get_company_brief)

    add(company="Amazon", role="SDE-1", deadline="2026-12-18", status="OA Pending")

    monkeypatch.setattr(
        tools,
        "rag_search",
        lambda query, top_k=5, company=None, doc_type=None: {
            "query": query,
            "results": [
                {
                    "text": "2 coding questions: two pointers and 3D BFS.",
                    "score": 0.91,
                    "source_file": "exp_amazon_oa_2026.md",
                    "page": None,
                    "section_heading": "Online Assessment (OA)",
                    "chunk_index": 1,
                    "doc_type": "interview_experience",
                    "company": "Amazon",
                    "citation": "[exp_amazon_oa_2026.md > Online Assessment (OA) > chunk 1]",
                }
            ],
            "low_confidence": False,
            "message": None,
        },
    )

    res = brief(company="Amazon")
    assert res["ok"] is True
    assert res["application_count"] == 1
    assert res["prep_note_count"] == 1
    assert res["low_confidence"] is False
    assert res["applications"][0]["status"] == "OA Pending"
    assert res["prep_notes"][0]["source_file"] == "exp_amazon_oa_2026.md"

    assert log_file.exists()
    lines = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines() if line]
    assert len(lines) == 2
    assert lines[0]["tool"] == "add_application"
    assert lines[1]["tool"] == "get_company_brief"
    for entry in lines:
        assert "latency_ms" in entry
        assert "result_count" in entry
        assert "args" in entry
        assert entry["ok"] is True
