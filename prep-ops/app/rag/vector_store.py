"""Qdrant vector store wrapper supporting dense + sparse BM25 hybrid vectors."""

import hashlib
import time
import uuid
from typing import TYPE_CHECKING, Any, Callable, Optional, Sequence, TypeVar

from qdrant_client import QdrantClient, models

from app.config import settings

if TYPE_CHECKING:
    from fastembed import SparseTextEmbedding
    from sentence_transformers import SentenceTransformer

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "bm25"
DENSE_VECTOR_DIM = 384

_T = TypeVar("_T")


def make_point_id(source_file: str, chunk_index: int) -> str:
    """Return a deterministic UUID point ID derived from source_file and chunk_index."""
    digest = hashlib.sha256(f"{source_file}::{chunk_index}".encode("utf-8")).hexdigest()
    return str(uuid.UUID(digest[:32]))


class VectorStore:
    """Wrapper around QdrantClient for hybrid dense + sparse BM25 storage."""

    def __init__(
        self,
        url: Optional[str] = None,
        collection_name: Optional[str] = None,
        dense_model_name: Optional[str] = None,
        sparse_model_name: Optional[str] = None,
        client: Optional[QdrantClient] = None,
        dense_model: Optional["SentenceTransformer"] = None,
        sparse_model: Optional["SparseTextEmbedding"] = None,
        max_retries: int = 3,
        retry_backoff: float = 0.25,
    ) -> None:
        self.url = url or settings.qdrant_url
        self.collection_name = collection_name or settings.collection_name
        self.dense_model_name = dense_model_name or settings.embed_model
        self.sparse_model_name = sparse_model_name or settings.sparse_embed_model
        self.max_retries = max(0, max_retries)
        self.retry_backoff = max(0.0, retry_backoff)

        self._client = client
        self._dense_model = dense_model
        self._sparse_model = sparse_model

    @property
    def client(self) -> QdrantClient:
        """Lazily initialize the Qdrant client."""
        if self._client is None:
            self._client = QdrantClient(url=self.url)
        return self._client

    @property
    def dense_model(self) -> "SentenceTransformer":
        """Lazily load the local SentenceTransformer dense embedding model."""
        if self._dense_model is None:
            from sentence_transformers import SentenceTransformer

            self._dense_model = SentenceTransformer(self.dense_model_name)
        return self._dense_model

    @property
    def sparse_model(self) -> "SparseTextEmbedding":
        """Lazily load the FastEmbed sparse BM25 model."""
        if self._sparse_model is None:
            from fastembed import SparseTextEmbedding

            self._sparse_model = SparseTextEmbedding(self.sparse_model_name)
        return self._sparse_model

    def _with_retry(self, fn: Callable[[], _T]) -> _T:
        """Execute a Qdrant operation with exponential backoff on transient failures."""
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                return fn()
            except (ValueError, TypeError):
                raise
            except Exception as exc:
                last_exc = exc
                if attempt >= self.max_retries:
                    break
                delay = self.retry_backoff * (2**attempt)
                if delay > 0:
                    time.sleep(delay)
        assert last_exc is not None
        raise last_exc

    def ensure_collection(self) -> None:
        """Create the Qdrant collection with dense and sparse BM25 vectors if missing."""
        if self._with_retry(lambda: self.client.collection_exists(self.collection_name)):
            return

        self._with_retry(
            lambda: self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    DENSE_VECTOR_NAME: models.VectorParams(
                        size=DENSE_VECTOR_DIM,
                        distance=models.Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    SPARSE_VECTOR_NAME: models.SparseVectorParams(
                        modifier=models.Modifier.IDF,
                    )
                },
            )
        )

    def recreate_collection(self) -> None:
        """Delete the collection if it exists and create a fresh one."""
        if self._with_retry(lambda: self.client.collection_exists(self.collection_name)):
            self._with_retry(lambda: self.client.delete_collection(self.collection_name))
        self.ensure_collection()

    def is_file_unchanged(self, source_file: str, content_hash: str) -> bool:
        """Return True if Qdrant already stores points for source_file with content_hash."""
        if not self._with_retry(lambda: self.client.collection_exists(self.collection_name)):
            return False

        points, _ = self._with_retry(
            lambda: self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="source_file",
                            match=models.MatchValue(value=source_file),
                        )
                    ]
                ),
                limit=1,
                with_payload=True,
                with_vectors=False,
            )
        )
        if not points:
            return False

        payload = points[0].payload or {}
        return payload.get("content_hash") == content_hash

    def delete_file_chunks(self, source_file: str) -> None:
        """Delete all existing points belonging to source_file."""
        if not self._with_retry(lambda: self.client.collection_exists(self.collection_name)):
            return

        self._with_retry(
            lambda: self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="source_file",
                                match=models.MatchValue(value=source_file),
                            )
                        ]
                    )
                ),
                wait=True,
            )
        )

    def upsert_chunks(self, chunks: Sequence[dict[str, Any]], batch_size: int = 64) -> int:
        """Embed and upsert chunk payloads with deterministic IDs into Qdrant."""
        if not chunks:
            return 0

        self.ensure_collection()

        texts = [chunk["text"] for chunk in chunks]
        dense_vectors = self.dense_model.encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        )
        sparse_vectors = list(self.sparse_model.embed(texts))

        points: list[models.PointStruct] = []
        for idx, chunk in enumerate(chunks):
            sparse_vec = sparse_vectors[idx]
            point_id = make_point_id(chunk["source_file"], int(chunk["chunk_index"]))
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector={
                        DENSE_VECTOR_NAME: dense_vectors[idx].tolist(),
                        SPARSE_VECTOR_NAME: models.SparseVector(
                            indices=sparse_vec.indices.tolist(),
                            values=sparse_vec.values.tolist(),
                        ),
                    },
                    payload=dict(chunk),
                )
            )

        for start in range(0, len(points), batch_size):
            batch = points[start : start + batch_size]
            self._with_retry(
                lambda b=batch: self.client.upsert(
                    collection_name=self.collection_name,
                    points=b,
                    wait=True,
                )
            )

        return len(points)

    def hybrid_search(
        self,
        query: str,
        top_k: int = settings.top_k,
        company: Optional[str] = None,
        doc_type: Optional[str] = None,
        search_mode: str = "hybrid",
    ) -> list[Any]:
        """Run dense-only or dense + sparse BM25 hybrid search with RRF fusion."""
        mode = search_mode.strip().lower()
        if mode not in {"hybrid", "dense"}:
            raise ValueError("search_mode must be 'hybrid' or 'dense'")

        if not query.strip() or not self._with_retry(
            lambda: self.client.collection_exists(self.collection_name)
        ):
            return []

        must_conditions: list[models.Condition] = []
        if company:
            must_conditions.append(
                models.FieldCondition(
                    key="company",
                    match=models.MatchValue(value=company),
                )
            )
        if doc_type:
            must_conditions.append(
                models.FieldCondition(
                    key="doc_type",
                    match=models.MatchValue(value=doc_type),
                )
            )
        query_filter = models.Filter(must=must_conditions) if must_conditions else None

        dense_vec = self.dense_model.encode(
            [query], normalize_embeddings=True, show_progress_bar=False
        )[0].tolist()

        if mode == "dense":
            response = self._with_retry(
                lambda: self.client.query_points(
                    collection_name=self.collection_name,
                    query=dense_vec,
                    using=DENSE_VECTOR_NAME,
                    query_filter=query_filter,
                    limit=top_k,
                    with_payload=True,
                )
            )
            return list(response.points)

        sparse_raw = list(self.sparse_model.embed([query]))[0]
        sparse_vec = models.SparseVector(
            indices=sparse_raw.indices.tolist(),
            values=sparse_raw.values.tolist(),
        )

        prefetch_limit = max(top_k * 4, 20)
        response = self._with_retry(
            lambda: self.client.query_points(
                collection_name=self.collection_name,
                prefetch=[
                    models.Prefetch(
                        query=dense_vec,
                        using=DENSE_VECTOR_NAME,
                        filter=query_filter,
                        limit=prefetch_limit,
                    ),
                    models.Prefetch(
                        query=sparse_vec,
                        using=SPARSE_VECTOR_NAME,
                        filter=query_filter,
                        limit=prefetch_limit,
                    ),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=top_k,
                with_payload=True,
            )
        )
        return list(response.points)
