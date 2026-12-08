"""Document loader, heading/paragraph-aware chunker, and ingestion CLI."""

import argparse
import hashlib
import logging
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import pdfplumber
from pypdf import PdfReader

from app.config import settings

if TYPE_CHECKING:
    from app.rag.vector_store import VectorStore

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".md", ".txt"}

_DOC_TYPE_PREFIXES = (
    ("jd_", "jd"),
    ("oa_", "oa_notes"),
    ("exp_", "interview_experience"),
)

_NON_COMPANY_TOKENS = {
    "notes",
    "note",
    "dsa",
    "patterns",
    "pattern",
    "system",
    "design",
    "coding",
    "behavioral",
    "general",
    "prep",
    "guide",
    "sde",
    "swe",
    "intern",
    "internship",
    "oa",
    "interview",
    "experience",
    "exp",
    "jd",
    "round",
    "rounds",
}

_MULTI_WORD_COMPANIES = {
    ("goldman", "sachs"): "Goldman Sachs",
    ("morgan", "stanley"): "Morgan Stanley",
    ("jp", "morgan"): "JP Morgan",
    ("jane", "street"): "Jane Street",
    ("de", "shaw"): "DE Shaw",
    ("texas", "instruments"): "Texas Instruments",
    ("palo", "alto"): "Palo Alto",
    ("american", "express"): "American Express",
    ("capital", "one"): "Capital One",
}

_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$")


@dataclass
class LoadedPage:
    """Raw extracted text from a document or a single PDF page."""

    text: str
    page: Optional[int] = None


@dataclass
class DocumentChunk:
    """Chunk of text paired with RAG metadata."""

    text: str
    source_file: str
    page: Optional[int]
    section_heading: Optional[str]
    chunk_index: int
    doc_type: str
    company: Optional[str]
    content_hash: Optional[str] = None

    def to_payload(self) -> dict:
        """Convert chunk to a Qdrant payload dictionary."""
        return asdict(self)


def compute_file_hash(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file's contents."""
    return hashlib.sha256(file_path.read_bytes()).hexdigest()


def infer_doc_type(filename: str) -> str:
    """Infer document type from filename prefix (jd_, oa_, exp_)."""
    stem = Path(filename).stem.lower()
    for prefix, doc_type in _DOC_TYPE_PREFIXES:
        if stem.startswith(prefix):
            return doc_type
    return "general"


def infer_company(filename: str) -> Optional[str]:
    """Infer company name from filename when present."""
    stem = Path(filename).stem.lower()
    for prefix, _ in _DOC_TYPE_PREFIXES:
        if stem.startswith(prefix):
            stem = stem[len(prefix) :]
            break

    tokens = [tok for tok in re.split(r"[_\-\s]+", stem) if tok]
    if not tokens:
        return None

    first = tokens[0]
    if first in _NON_COMPANY_TOKENS or first.isdigit():
        return None

    if len(tokens) >= 2:
        pair = (tokens[0], tokens[1])
        if pair in _MULTI_WORD_COMPANIES:
            return _MULTI_WORD_COMPANIES[pair]

    return first.title()


def _extract_pdf_with_pypdf(file_path: Path) -> list[LoadedPage]:
    reader = PdfReader(str(file_path))
    pages: list[LoadedPage] = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append(LoadedPage(text=text, page=page_num))
    return pages


def _extract_pdf_with_pdfplumber(file_path: Path) -> list[LoadedPage]:
    pages: list[LoadedPage] = []
    with pdfplumber.open(str(file_path)) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append(LoadedPage(text=text, page=page_num))
    return pages


def load_document(file_path: Path) -> list[LoadedPage]:
    """Load text from .pdf (pypdf with pdfplumber fallback), .md, or .txt files."""
    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file extension: {file_path.suffix}")

    if not file_path.exists() or file_path.stat().st_size == 0:
        return []

    if suffix == ".pdf":
        try:
            pages = _extract_pdf_with_pypdf(file_path)
            if pages:
                return pages
        except Exception as exc:
            logger.warning("pypdf failed on %s (%s); falling back to pdfplumber", file_path.name, exc)

        try:
            return _extract_pdf_with_pdfplumber(file_path)
        except Exception as exc:
            logger.warning("pdfplumber failed on %s (%s); skipping file", file_path.name, exc)
            return []

    text = file_path.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        return []
    return [LoadedPage(text=text, page=None)]


def _tokenize(text: str) -> list[str]:
    """Split text into whitespace-delimited tokens."""
    return text.split()


def _split_into_sections_and_paragraphs(
    text: str,
    initial_heading: Optional[str] = None,
) -> tuple[list[tuple[Optional[str], str]], Optional[str]]:
    """Split text into (section_heading, paragraph_text) units."""
    units: list[tuple[Optional[str], str]] = []
    current_heading = initial_heading
    para_lines: list[str] = []

    def flush_paragraph() -> None:
        if para_lines:
            joined = "\n".join(para_lines).strip()
            if joined:
                units.append((current_heading, joined))
            para_lines.clear()

    for line in text.splitlines():
        heading_match = _HEADING_RE.match(line)
        if heading_match:
            flush_paragraph()
            current_heading = heading_match.group(1).strip()
            para_lines.append(line.strip())
        elif not line.strip():
            # Keep a standalone heading attached to the first paragraph under it.
            if len(para_lines) == 1 and _HEADING_RE.match(para_lines[0]):
                continue
            flush_paragraph()
        else:
            para_lines.append(line.rstrip())

    flush_paragraph()
    return units, current_heading


def _split_oversized_unit(
    heading: Optional[str],
    paragraph: str,
    chunk_size: int,
) -> list[tuple[Optional[str], str]]:
    """Break an oversized paragraph on line boundaries when possible."""
    if len(_tokenize(paragraph)) <= chunk_size:
        return [(heading, paragraph)]

    lines = [line.strip() for line in paragraph.splitlines() if line.strip()]
    if len(lines) <= 1:
        return [(heading, paragraph)]

    sub_units: list[tuple[Optional[str], str]] = []
    buf: list[str] = []
    buf_tokens = 0

    for line in lines:
        line_tokens = len(_tokenize(line))
        if buf and buf_tokens + line_tokens > chunk_size:
            sub_units.append((heading, "\n".join(buf)))
            buf = [line]
            buf_tokens = line_tokens
        else:
            buf.append(line)
            buf_tokens += line_tokens

    if buf:
        sub_units.append((heading, "\n".join(buf)))

    return sub_units


def chunk_text(
    text: str,
    source_file: str,
    page: Optional[int] = None,
    chunk_size: int = settings.chunk_size,
    chunk_overlap_pct: float = settings.chunk_overlap_pct,
    start_index: int = 0,
    initial_heading: Optional[str] = None,
    content_hash: Optional[str] = None,
) -> tuple[list[DocumentChunk], Optional[str]]:
    """Chunk text into ~chunk_size token windows with overlap, preferring headings/paragraphs."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not (0.0 <= chunk_overlap_pct < 1.0):
        raise ValueError("chunk_overlap_pct must be in [0.0, 1.0)")

    overlap_tokens = int(round(chunk_size * chunk_overlap_pct))
    if chunk_size > 1:
        overlap_tokens = min(overlap_tokens, chunk_size - 1)
    else:
        overlap_tokens = 0

    doc_type = infer_doc_type(source_file)
    company = infer_company(source_file)

    raw_units, final_heading = _split_into_sections_and_paragraphs(text, initial_heading)
    units: list[tuple[Optional[str], str]] = []
    for heading, para in raw_units:
        units.extend(_split_oversized_unit(heading, para, chunk_size))

    chunks: list[DocumentChunk] = []
    current_tokens: list[str] = []
    current_heading: Optional[str] = initial_heading
    has_new_tokens = False
    next_index = start_index

    def emit_chunk(tokens: list[str], heading: Optional[str]) -> None:
        nonlocal next_index
        if not tokens:
            return
        chunks.append(
            DocumentChunk(
                text=" ".join(tokens),
                source_file=source_file,
                page=page,
                section_heading=heading,
                chunk_index=next_index,
                doc_type=doc_type,
                company=company,
                content_hash=content_hash,
            )
        )
        next_index += 1

    for heading, unit_text in units:
        unit_tokens = _tokenize(unit_text)
        if not unit_tokens:
            continue

        # Fall back to token windows when a single unit exceeds chunk_size.
        if len(unit_tokens) > chunk_size:
            overlap_prefix: list[str] = []
            if current_tokens:
                if has_new_tokens:
                    emit_chunk(current_tokens, current_heading)
                if overlap_tokens > 0:
                    overlap_prefix = current_tokens[-overlap_tokens:]
                current_tokens = []
                has_new_tokens = False

            combined = overlap_prefix + unit_tokens
            step = max(1, chunk_size - overlap_tokens)
            pos = 0
            while pos < len(combined):
                window = combined[pos : pos + chunk_size]
                emit_chunk(window, heading)
                if pos + chunk_size >= len(combined):
                    current_tokens = window[-overlap_tokens:] if overlap_tokens > 0 else []
                    current_heading = heading
                    has_new_tokens = False
                    break
                pos += step
            continue

        if not current_tokens:
            current_tokens = list(unit_tokens)
            current_heading = heading
            has_new_tokens = True
            continue

        if len(current_tokens) + len(unit_tokens) <= chunk_size:
            current_tokens.extend(unit_tokens)
            if current_heading is None:
                current_heading = heading
            elif not has_new_tokens:
                current_heading = heading
            has_new_tokens = True
            continue

        # Finalize current chunk and seed next chunk with overlap from its tail.
        if has_new_tokens:
            emit_chunk(current_tokens, current_heading)
        if overlap_tokens > 0:
            max_prefix = min(overlap_tokens, max(0, chunk_size - len(unit_tokens)))
            overlap_prefix = current_tokens[-max_prefix:] if max_prefix > 0 else []
        else:
            overlap_prefix = []

        current_tokens = overlap_prefix + unit_tokens
        current_heading = heading
        has_new_tokens = True

    if current_tokens and has_new_tokens:
        emit_chunk(current_tokens, current_heading)

    return chunks, final_heading


def chunk_document(
    file_path: Path,
    chunk_size: int = settings.chunk_size,
    chunk_overlap_pct: float = settings.chunk_overlap_pct,
    content_hash: Optional[str] = None,
) -> list[DocumentChunk]:
    """Load and chunk a supported document file into DocumentChunk objects."""
    pages = load_document(file_path)
    all_chunks: list[DocumentChunk] = []
    next_index = 0
    heading: Optional[str] = None

    for loaded_page in pages:
        page_chunks, heading = chunk_text(
            text=loaded_page.text,
            source_file=file_path.name,
            page=loaded_page.page,
            chunk_size=chunk_size,
            chunk_overlap_pct=chunk_overlap_pct,
            start_index=next_index,
            initial_heading=heading,
            content_hash=content_hash,
        )
        all_chunks.extend(page_chunks)
        next_index += len(page_chunks)

    return all_chunks


def ingest_directory(
    docs_path: Path,
    vector_store: Optional["VectorStore"] = None,
    force: bool = False,
    chunk_size: int = settings.chunk_size,
    chunk_overlap_pct: float = settings.chunk_overlap_pct,
) -> dict[str, int]:
    """Ingest all supported documents in docs_path into Qdrant."""
    if not docs_path.exists():
        raise FileNotFoundError(f"Path does not exist: {docs_path}")

    if vector_store is None:
        from app.rag.vector_store import VectorStore

        store = VectorStore()
    else:
        store = vector_store
    store.ensure_collection()

    files = sorted(
        path
        for path in docs_path.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    files_processed = 0
    files_skipped = 0
    files_failed = 0
    chunks_processed = 0

    for file_path in files:
        source_file = file_path.name
        try:
            content_hash = compute_file_hash(file_path)

            if not force and store.is_file_unchanged(source_file, content_hash):
                files_skipped += 1
                print(f"[SKIP] {source_file} (unchanged)")
                continue

            chunks = chunk_document(
                file_path,
                chunk_size=chunk_size,
                chunk_overlap_pct=chunk_overlap_pct,
                content_hash=content_hash,
            )
            if not chunks:
                files_skipped += 1
                print(f"[SKIP] {source_file} (empty or corrupt document)")
                continue

            store.delete_file_chunks(source_file)
            upserted = store.upsert_chunks([chunk.to_payload() for chunk in chunks])

            files_processed += 1
            chunks_processed += upserted
            print(f"[OK]   {source_file} -> {upserted} chunk(s)")
        except Exception as exc:
            files_failed += 1
            logger.warning("Failed to ingest %s: %s", source_file, exc)
            print(f"[WARN] {source_file} failed ({exc}); continuing batch")

    return {
        "files_found": len(files),
        "files_processed": files_processed,
        "files_skipped": files_skipped,
        "files_failed": files_failed,
        "chunks_processed": chunks_processed,
    }


def main() -> None:
    """CLI entrypoint for document ingestion."""
    parser = argparse.ArgumentParser(description="Ingest placement docs into Qdrant.")
    parser.add_argument(
        "--path",
        type=Path,
        default=Path("data/docs"),
        help="Directory containing .pdf, .md, and .txt documents.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-ingest all files even if their content hash is unchanged.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=settings.chunk_size,
        help=f"Chunk size in tokens (default: {settings.chunk_size}).",
    )
    parser.add_argument(
        "--overlap-pct",
        type=float,
        default=settings.chunk_overlap_pct,
        help=f"Chunk overlap fraction (default: {settings.chunk_overlap_pct}).",
    )
    parser.add_argument(
        "--collection",
        type=str,
        default=None,
        help="Optional target Qdrant collection name override.",
    )
    args = parser.parse_args()

    store = None
    if args.collection:
        from app.rag.vector_store import VectorStore

        store = VectorStore(collection_name=args.collection)

    stats = ingest_directory(
        args.path,
        vector_store=store,
        force=args.force,
        chunk_size=args.chunk_size,
        chunk_overlap_pct=args.overlap_pct,
    )
    print(
        "\nIngestion complete: "
        f"{stats['files_processed']} file(s) processed, "
        f"{stats['files_skipped']} file(s) skipped, "
        f"{stats['files_failed']} file(s) failed, "
        f"{stats['chunks_processed']} chunk(s) upserted."
    )


if __name__ == "__main__":
    main()
