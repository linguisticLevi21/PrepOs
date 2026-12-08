"""Hybrid retriever with citation formatting, confidence gating, and CLI."""

import argparse
from typing import Any, Optional

from app.config import settings
from app.rag.vector_store import VectorStore

LOW_CONFIDENCE_MESSAGE = "I couldn't find a reliable answer in your notes."

_COMPANY_ALIASES = {
    "jp morgan": "JP Morgan",
    "de shaw": "DE Shaw",
}


def _normalize_company(company: Optional[str]) -> Optional[str]:
    """Normalize company filter casing to match ingestion metadata."""
    if not company or not company.strip():
        return None
    cleaned = " ".join(company.strip().split())
    lowered = cleaned.lower()
    if lowered in _COMPANY_ALIASES:
        return _COMPANY_ALIASES[lowered]
    return cleaned.title()


def _normalize_doc_type(doc_type: Optional[str]) -> Optional[str]:
    """Normalize doc_type filter."""
    if not doc_type or not doc_type.strip():
        return None
    return doc_type.strip().lower()


def format_citation(
    source_file: str,
    section_heading: Optional[str],
    chunk_index: int,
    page: Optional[int] = None,
) -> str:
    """Format a human-readable citation string."""
    parts = [source_file or "unknown"]
    if page is not None:
        parts.append(f"page {page}")
    if section_heading:
        parts.append(section_heading)
    parts.append(f"chunk {chunk_index}")
    return "[" + " > ".join(parts) + "]"


def search(
    query: str,
    top_k: Optional[int] = None,
    company: Optional[str] = None,
    doc_type: Optional[str] = None,
    vector_store: Optional[VectorStore] = None,
    low_confidence_threshold: Optional[float] = None,
    search_mode: str = "hybrid",
) -> dict[str, Any]:
    """Search placement notes via dense-only or hybrid dense + BM25 retrieval."""
    effective_top_k = top_k if top_k is not None else settings.top_k
    threshold = (
        low_confidence_threshold
        if low_confidence_threshold is not None
        else settings.low_confidence_threshold
    )
    store = vector_store or VectorStore()

    points = store.hybrid_search(
        query=query,
        top_k=effective_top_k,
        company=_normalize_company(company),
        doc_type=_normalize_doc_type(doc_type),
        search_mode=search_mode,
    )

    results: list[dict[str, Any]] = []
    for point in points:
        payload = point.payload or {}
        source_file = str(payload.get("source_file", ""))
        page = payload.get("page")
        section_heading = payload.get("section_heading")
        chunk_index = int(payload.get("chunk_index", 0))
        results.append(
            {
                "text": str(payload.get("text", "")),
                "score": round(float(point.score), 6),
                "source_file": source_file,
                "page": page,
                "section_heading": section_heading,
                "chunk_index": chunk_index,
                "doc_type": str(payload.get("doc_type", "")),
                "company": payload.get("company"),
                "citation": format_citation(
                    source_file=source_file,
                    section_heading=section_heading,
                    chunk_index=chunk_index,
                    page=page,
                ),
            }
        )

    top_score = results[0]["score"] if results else 0.0
    low_confidence = not results or top_score < threshold

    return {
        "query": query,
        "results": results,
        "low_confidence": low_confidence,
        "message": LOW_CONFIDENCE_MESSAGE if low_confidence else None,
    }


class Retriever:
    """Configurable retriever wrapper bound to a VectorStore instance."""

    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
        low_confidence_threshold: Optional[float] = None,
    ) -> None:
        self.vector_store = vector_store or VectorStore()
        self.low_confidence_threshold = (
            low_confidence_threshold
            if low_confidence_threshold is not None
            else settings.low_confidence_threshold
        )

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        company: Optional[str] = None,
        doc_type: Optional[str] = None,
        search_mode: str = "hybrid",
    ) -> dict[str, Any]:
        """Run retrieval using this retriever's store and confidence threshold."""
        return search(
            query=query,
            top_k=top_k,
            company=company,
            doc_type=doc_type,
            vector_store=self.vector_store,
            low_confidence_threshold=self.low_confidence_threshold,
            search_mode=search_mode,
        )


def _format_cli_output(response: dict[str, Any]) -> str:
    """Pretty-print search response for terminal display."""
    lines = [f'Query: "{response["query"]}"']
    if response["low_confidence"]:
        lines.append(f"[LOW CONFIDENCE] {response['message']}")

    results = response["results"]
    if not results:
        lines.append("No matching chunks found.")
        return "\n".join(lines)

    for idx, item in enumerate(results, start=1):
        lines.append("")
        meta_parts = [f"score={item['score']:.4f}", item["citation"]]
        if item.get("company"):
            meta_parts.append(f"company={item['company']}")
        if item.get("doc_type"):
            meta_parts.append(f"type={item['doc_type']}")
        lines.append(f"{idx}. " + " | ".join(meta_parts))
        snippet = item["text"].strip()
        if len(snippet) > 350:
            snippet = snippet[:347] + "..."
        lines.append(f"   {snippet}")

    return "\n".join(lines)


def main() -> None:
    """CLI entrypoint for querying placement notes."""
    parser = argparse.ArgumentParser(description="Search PrepOps placement notes.")
    parser.add_argument("query", type=str, help="Natural-language search query.")
    parser.add_argument(
        "--top-k",
        type=int,
        default=settings.top_k,
        help=f"Maximum results to return (default: {settings.top_k}).",
    )
    parser.add_argument(
        "--company",
        type=str,
        default=None,
        help="Optional company filter (e.g. Amazon, Google).",
    )
    parser.add_argument(
        "--doc-type",
        type=str,
        default=None,
        help="Optional doc_type filter (jd, oa_notes, interview_experience).",
    )
    args = parser.parse_args()

    response = search(
        query=args.query,
        top_k=args.top_k,
        company=args.company,
        doc_type=args.doc_type,
    )
    print(_format_cli_output(response))


if __name__ == "__main__":
    main()
