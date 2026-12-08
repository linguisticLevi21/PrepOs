"""FastAPI application entrypoint for PrepOps."""

from contextlib import asynccontextmanager
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from qdrant_client import QdrantClient

from app.config import settings
from app.db.database import get_connection, init_db
from app.rag.retriever import search


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize application resources on startup."""
    init_db()
    yield


app = FastAPI(title="PrepOps", version="0.1.0", lifespan=lifespan)


def _check_sqlite() -> str:
    """Verify SQLite connectivity."""
    try:
        conn = get_connection()
        try:
            conn.execute("SELECT 1")
        finally:
            conn.close()
        return "ok"
    except Exception as exc:
        return f"error: {exc}"


def _check_qdrant() -> str:
    """Verify Qdrant connectivity."""
    client = QdrantClient(url=settings.qdrant_url, timeout=3.0)
    try:
        client.get_collections()
        return "ok"
    except Exception as exc:
        return f"error: {exc}"
    finally:
        client.close()


@app.get("/health")
def health_check() -> JSONResponse:
    """Check SQLite and Qdrant connectivity."""
    sqlite_status = _check_sqlite()
    qdrant_status = _check_qdrant()
    all_ok = sqlite_status == "ok" and qdrant_status == "ok"
    return JSONResponse(
        status_code=200 if all_ok else 503,
        content={
            "status": "ok" if all_ok else "degraded",
            "sqlite": sqlite_status,
            "qdrant": qdrant_status,
        },
    )


@app.get("/search")
def search_docs(
    q: str = Query(..., min_length=1, description="Search query"),
    top_k: int = Query(default=settings.top_k, ge=1, le=50),
    company: Optional[str] = Query(default=None),
    doc_type: Optional[str] = Query(default=None),
) -> dict[str, Any]:
    """Search ingested placement docs using hybrid dense + BM25 retrieval."""
    try:
        return search(query=q, top_k=top_k, company=company, doc_type=doc_type)
    except Exception as exc:
        raise HTTPException(
            status_code=503, detail=f"Search service unavailable: {exc}"
        ) from exc
