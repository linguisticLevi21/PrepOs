"""Application configuration loaded from environment variables."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv()


def _resolve_db_path(raw_path: str) -> str:
    """Resolve relative DB paths against PROJECT_ROOT so external CWDs work."""
    path = Path(raw_path)
    if path.is_absolute():
        return str(path)
    return str(PROJECT_ROOT / path)


@dataclass(frozen=True)
class Settings:
    """Central configuration for PrepOps."""

    qdrant_url: str = os.getenv("QDRANT_URL", "http://localhost:6333")
    collection_name: str = os.getenv("COLLECTION_NAME", "prep_ops_docs")
    embed_model: str = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")
    sparse_embed_model: str = os.getenv("SPARSE_EMBED_MODEL", "Qdrant/bm25")
    db_path: str = _resolve_db_path(os.getenv("DB_PATH", "data/prep_ops.db"))
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "512"))
    chunk_overlap_pct: float = float(os.getenv("CHUNK_OVERLAP_PCT", "0.10"))
    top_k: int = int(os.getenv("TOP_K", "5"))
    low_confidence_threshold: float = float(
        os.getenv("LOW_CONFIDENCE_THRESHOLD", "0.55")
    )


settings = Settings()
