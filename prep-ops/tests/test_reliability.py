"""Tests for reliability: Qdrant outages, retries, corrupt PDFs, low confidence, and sanitization."""

from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from app.mcp import tools
from app.rag.ingester import ingest_directory, load_document
from app.rag.retriever import LOW_CONFIDENCE_MESSAGE
from app.rag.vector_store import VectorStore


def _fn(tool_obj):
    return getattr(tool_obj, "fn", tool_obj)


@pytest.fixture()
def isolated_mcp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "rel_test.db"
    log_file = tmp_path / "logs" / "mcp.log"
    monkeypatch.setattr(tools, "DB_PATH", str(db_file))
    monkeypatch.setattr(tools, "LOG_PATH", log_file)
    return db_file, log_file


def test_qdrant_down_degrades_gracefully_while_sql_keeps_working(
    isolated_mcp, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When Qdrant is unreachable, SQL tools keep working and RAG tools return clear errors."""
    monkeypatch.setattr(
        tools,
        "rag_search",
        lambda *args, **kwargs: (_ for _ in ()).throw(ConnectionError("Connection refused")),
    )

    add = _fn(tools.add_application)
    list_apps = _fn(tools.list_applications)
    search_notes = _fn(tools.search_prep_notes)
    brief = _fn(tools.get_company_brief)

    created = add(company="Google", role="SDE Intern", deadline="2026-12-20", status="Applied")
    assert created["ok"] is True

    listed = list_apps(company="Google")
    assert listed["ok"] is True
    assert listed["count"] == 1

    rag_res = search_notes(query="Google interview process")
    assert rag_res["ok"] is False
    assert "Qdrant retrieval unavailable" in rag_res["error"]
    assert rag_res["results"] == []
    assert rag_res["low_confidence"] is True

    brief_res = brief(company="Google")
    assert brief_res["ok"] is True
    assert brief_res["application_count"] == 1
    assert brief_res["prep_note_count"] == 0
    assert "rag_error" in brief_res


def test_vector_store_retry_with_backoff() -> None:
    """VectorStore should retry transient Qdrant errors and not retry ValueError."""

    class _FlakyClient:
        def __init__(self, fail_times: int) -> None:
            self.fail_times = fail_times
            self.calls = 0

        def collection_exists(self, _name: str) -> bool:
            self.calls += 1
            if self.calls <= self.fail_times:
                raise ConnectionError("Temporary Qdrant timeout")
            return True

    flaky = _FlakyClient(fail_times=2)
    store = VectorStore(client=flaky, max_retries=3, retry_backoff=0.0)
    store.ensure_collection()
    assert flaky.calls == 3

    always_failing = _FlakyClient(fail_times=5)
    store_exhausted = VectorStore(client=always_failing, max_retries=2, retry_backoff=0.0)
    with pytest.raises(ConnectionError):
        store_exhausted.ensure_collection()
    assert always_failing.calls == 3

    class _ValueErrorClient:
        def __init__(self) -> None:
            self.calls = 0

        def collection_exists(self, _name: str) -> bool:
            self.calls += 1
            raise ValueError("Bad argument")

    bad_client = _ValueErrorClient()
    store_no_retry = VectorStore(client=bad_client, max_retries=3, retry_backoff=0.0)
    with pytest.raises(ValueError):
        store_no_retry.ensure_collection()
    assert bad_client.calls == 1


def test_low_confidence_fallback_in_mcp_tool_output(
    isolated_mcp, monkeypatch: pytest.MonkeyPatch
) -> None:
    """search_prep_notes should propagate low_confidence=True and fallback message."""
    monkeypatch.setattr(
        tools,
        "rag_search",
        lambda *args, **kwargs: {
            "query": "xyzzy",
            "results": [{"text": "unrelated", "score": 0.50}],
            "low_confidence": True,
            "message": LOW_CONFIDENCE_MESSAGE,
        },
    )
    search_notes = _fn(tools.search_prep_notes)
    res = search_notes(query="xyzzy")
    assert res["ok"] is True
    assert res["low_confidence"] is True
    assert res["message"] == LOW_CONFIDENCE_MESSAGE


def test_empty_and_corrupt_pdfs_do_not_crash_ingestion(tmp_path: Path) -> None:
    """Ingestion batch should skip empty/corrupt PDFs and still ingest valid docs."""
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()

    empty_pdf = docs_dir / "jd_empty.pdf"
    empty_pdf.write_bytes(b"")

    corrupt_pdf = docs_dir / "jd_corrupt.pdf"
    corrupt_pdf.write_bytes(b"%PDF-1.4\nnot-actually-a-valid-pdf-stream\x00\xff\xfe")

    valid_md = docs_dir / "jd_valid_corp.md"
    valid_md.write_text("# ValidCorp SDE\n\nBuild reliable Python APIs.", encoding="utf-8")

    assert load_document(empty_pdf) == []
    assert load_document(corrupt_pdf) == []

    class _NoopDense:
        def encode(self, texts, normalize_embeddings: bool = True, show_progress_bar: bool = False):
            import numpy as np

            return np.ones((len(texts), 384), dtype=np.float32)

    class _NoopSparse:
        def embed(self, texts):
            from types import SimpleNamespace
            import numpy as np

            for _ in texts:
                yield SimpleNamespace(
                    indices=np.array([1], dtype=np.int64),
                    values=np.array([1.0], dtype=np.float32),
                )

    store = VectorStore(
        collection_name="test_corrupt_pdf",
        client=QdrantClient(":memory:"),
        dense_model=_NoopDense(),
        sparse_model=_NoopSparse(),
    )
    stats = ingest_directory(docs_dir, vector_store=store)
    assert stats["files_found"] == 3
    assert stats["files_processed"] == 1
    assert stats["files_skipped"] == 2
    assert stats["files_failed"] == 0
    assert stats["chunks_processed"] == 1


def test_input_sanitization_on_tool_args(isolated_mcp) -> None:
    """MCP tools should sanitize control chars and reject oversized or invalid types."""
    add = _fn(tools.add_application)
    upcoming = _fn(tools.list_upcoming_deadlines)
    search_notes = _fn(tools.search_prep_notes)

    cleaned = add(company="\x00Google\x07 ", role=" SDE Intern\x1b", deadline="2026-12-20")
    assert cleaned["ok"] is True
    assert cleaned["application"]["company"] == "Google"
    assert cleaned["application"]["role"] == "SDE Intern"

    too_long_company = add(company="A" * 121, role="SDE")
    assert too_long_company["ok"] is False
    assert "maximum length" in too_long_company["error"]

    bool_days = upcoming(days=True)
    assert bool_days["ok"] is False

    huge_days = upcoming(days=99999)
    assert huge_days["ok"] is False

    too_long_query = search_notes(query="x" * 1001)
    assert too_long_query["ok"] is False
    assert "maximum length" in too_long_query["error"]

    invalid_doc_type = search_notes(query="Amazon OA", doc_type="resume")
    assert invalid_doc_type["ok"] is False
    assert "Invalid doc_type" in invalid_doc_type["error"]
