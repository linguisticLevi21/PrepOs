"""Tests for hybrid retrieval, citations, confidence threshold, and /search endpoint."""

import hashlib
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

import app.main as main_module
from app.rag.ingester import chunk_document, compute_file_hash
from app.rag.retriever import LOW_CONFIDENCE_MESSAGE, format_citation, search
from app.rag.vector_store import DENSE_VECTOR_DIM, VectorStore


class _DeterministicDenseModel:
    """Lightweight local 384-d bag-of-words embedder for offline tests."""

    def encode(self, texts, normalize_embeddings: bool = True, show_progress_bar: bool = False):
        vectors = []
        for text in texts:
            vec = np.zeros(DENSE_VECTOR_DIM, dtype=np.float32)
            for token in re.findall(r"[a-z0-9]+", text.lower()):
                idx = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % DENSE_VECTOR_DIM
                vec[idx] += 1.0
            if normalize_embeddings:
                norm = float(np.linalg.norm(vec))
                if norm > 0:
                    vec /= norm
            vectors.append(vec)
        return np.stack(vectors)


class _DeterministicSparseModel:
    """Lightweight sparse token-frequency embedder mimicking BM25 indices for tests."""

    def embed(self, texts):
        for text in texts:
            counts: dict[int, float] = {}
            for token in re.findall(r"[a-z0-9]+", text.lower()):
                if len(token) < 2:
                    continue
                idx = int(hashlib.md5(token.encode("utf-8")).hexdigest()[:8], 16)
                counts[idx] = counts.get(idx, 0.0) + 1.0
            sorted_items = sorted(counts.items())
            indices = np.array([k for k, _ in sorted_items], dtype=np.int64)
            values = np.array([v for _, v in sorted_items], dtype=np.float32)
            yield SimpleNamespace(indices=indices, values=values)


@pytest.fixture()
def populated_store() -> VectorStore:
    """Create an in-memory Qdrant store populated with the sample docs."""
    store = VectorStore(
        collection_name="test_prep_ops",
        client=QdrantClient(":memory:"),
        dense_model=_DeterministicDenseModel(),
        sparse_model=_DeterministicSparseModel(),
    )
    store.ensure_collection()

    docs_dir = Path(__file__).resolve().parents[1] / "data" / "docs"
    for md_file in sorted(docs_dir.glob("*.md")):
        content_hash = compute_file_hash(md_file)
        chunks = chunk_document(md_file, content_hash=content_hash)
        store.upsert_chunks([c.to_payload() for c in chunks])

    return store


def test_format_citation() -> None:
    """Citation formatter should match the expected breadcrumb format."""
    assert (
        format_citation("exp_amazon_oa_2026.md", "Round 2", 3)
        == "[exp_amazon_oa_2026.md > Round 2 > chunk 3]"
    )
    assert (
        format_citation("google_jd.pdf", "Qualifications", 1, page=2)
        == "[google_jd.pdf > page 2 > Qualifications > chunk 1]"
    )


def test_known_query_returns_expected_source_in_top_3(populated_store: VectorStore) -> None:
    """Known query should return exp_amazon_oa_2026.md in top 3 with high confidence."""
    response = search(
        query="what was asked in Amazon OA?",
        top_k=3,
        vector_store=populated_store,
    )

    assert response["low_confidence"] is False
    assert response["message"] is None
    results = response["results"]
    assert 1 <= len(results) <= 3

    source_files = [item["source_file"] for item in results]
    assert "exp_amazon_oa_2026.md" in source_files

    top = results[0]
    for key in (
        "text",
        "score",
        "source_file",
        "page",
        "section_heading",
        "chunk_index",
        "doc_type",
        "company",
        "citation",
    ):
        assert key in top
    assert top["citation"].startswith("[") and top["citation"].endswith("]")


def test_metadata_filters_company_and_doc_type(populated_store: VectorStore) -> None:
    """Optional company and doc_type filters should constrain results."""
    response = search(
        query="distributed systems engineering responsibilities",
        top_k=5,
        company="google",
        doc_type="jd",
        vector_store=populated_store,
    )

    assert len(response["results"]) >= 1
    for item in response["results"]:
        assert item["company"] == "Google"
        assert item["doc_type"] == "jd"


def test_nonsense_query_triggers_low_confidence(populated_store: VectorStore) -> None:
    """Nonsense query with no lexical overlap should flag low_confidence=True."""
    response = search(
        query="xyzzy flibbertigibbet quantum banana 9999",
        top_k=3,
        vector_store=populated_store,
    )

    assert response["low_confidence"] is True
    assert response["message"] == LOW_CONFIDENCE_MESSAGE
    assert isinstance(response["results"], list)


def test_search_endpoint(populated_store: VectorStore, monkeypatch: pytest.MonkeyPatch) -> None:
    """GET /search should delegate to the retriever and return structured results."""
    monkeypatch.setattr(
        main_module,
        "search",
        lambda query, top_k=5, company=None, doc_type=None: search(
            query=query,
            top_k=top_k,
            company=company,
            doc_type=doc_type,
            vector_store=populated_store,
        ),
    )

    with TestClient(main_module.app) as client:
        resp = client.get("/search", params={"q": "Amazon OA", "top_k": 3})
        assert resp.status_code == 200
        data = resp.json()
        assert data["query"] == "Amazon OA"
        assert data["low_confidence"] is False
        assert any(r["source_file"] == "exp_amazon_oa_2026.md" for r in data["results"])
