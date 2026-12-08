"""Tests for document chunking, overlap, and metadata extraction."""

from pathlib import Path

from app.rag.ingester import (
    DocumentChunk,
    chunk_document,
    chunk_text,
    infer_company,
    infer_doc_type,
)


def test_chunk_size_and_overlap_on_paragraphs() -> None:
    """Chunks should stay within chunk_size and retain ~10% overlap across boundaries."""
    paragraphs = [
        f"## Section {i}\n" + " ".join(f"word_{i}_{j}" for j in range(45))
        for i in range(6)
    ]
    text = "\n\n".join(paragraphs)

    chunk_size = 100
    overlap_pct = 0.10
    expected_overlap = int(round(chunk_size * overlap_pct))

    chunks, _ = chunk_text(
        text=text,
        source_file="oa_notes_dsa_patterns.md",
        chunk_size=chunk_size,
        chunk_overlap_pct=overlap_pct,
    )

    assert len(chunks) >= 3
    for idx, chunk in enumerate(chunks):
        tokens = chunk.text.split()
        assert 0 < len(tokens) <= chunk_size
        assert chunk.chunk_index == idx

    for prev_chunk, next_chunk in zip(chunks, chunks[1:]):
        prev_tokens = prev_chunk.text.split()
        next_tokens = next_chunk.text.split()
        overlap_slice = prev_tokens[-expected_overlap:]
        # At least a meaningful overlap from the tail of prev_chunk leads next_chunk
        assert any(
            next_tokens[:k] == prev_tokens[-k:]
            for k in range(1, expected_overlap + 1)
        ), f"Expected overlap from {overlap_slice} at start of {next_tokens[:expected_overlap]}"


def test_chunk_fallback_token_windows_for_long_paragraph() -> None:
    """A single oversized paragraph should fall back to overlapping token windows."""
    long_text = " ".join(f"tok{i}" for i in range(250))
    chunk_size = 100
    overlap_pct = 0.10
    expected_overlap = 10

    chunks, _ = chunk_text(
        text=long_text,
        source_file="exp_amazon_oa_2026.md",
        page=2,
        chunk_size=chunk_size,
        chunk_overlap_pct=overlap_pct,
    )

    assert len(chunks) == 3
    assert len(chunks[0].text.split()) == 100
    assert len(chunks[1].text.split()) == 100
    assert len(chunks[2].text.split()) == 70

    for prev_chunk, next_chunk in zip(chunks, chunks[1:]):
        assert prev_chunk.text.split()[-expected_overlap:] == next_chunk.text.split()[:expected_overlap]
        assert prev_chunk.page == 2
        assert next_chunk.page == 2


def test_chunk_metadata_fields_present() -> None:
    """Every chunk should carry required metadata fields and inferred values."""
    sample = (
        "# Google SDE Intern\n\n"
        "## Responsibilities\n"
        "Build scalable distributed backend services and write clean tests.\n\n"
        "## Qualifications\n"
        "Strong foundation in DSA, OOP, and systems programming."
    )
    chunks, final_heading = chunk_text(
        text=sample,
        source_file="jd_google_sde_intern.md",
        page=None,
        chunk_size=512,
        chunk_overlap_pct=0.10,
    )

    assert len(chunks) == 1
    chunk = chunks[0]
    assert isinstance(chunk, DocumentChunk)
    assert chunk.source_file == "jd_google_sde_intern.md"
    assert chunk.page is None
    assert chunk.section_heading == "Google SDE Intern"
    assert final_heading == "Qualifications"
    assert chunk.chunk_index == 0
    assert chunk.doc_type == "jd"
    assert chunk.company == "Google"

    payload = chunk.to_payload()
    for key in (
        "text",
        "source_file",
        "page",
        "section_heading",
        "chunk_index",
        "doc_type",
        "company",
    ):
        assert key in payload


def test_doc_type_and_company_inference() -> None:
    """Filename prefixes should map cleanly to doc_type and company."""
    assert infer_doc_type("jd_google_sde_intern.md") == "jd"
    assert infer_doc_type("oa_notes_dsa_patterns.md") == "oa_notes"
    assert infer_doc_type("exp_amazon_oa_2026.md") == "interview_experience"
    assert infer_doc_type("random_notes.txt") == "general"

    assert infer_company("jd_google_sde_intern.md") == "Google"
    assert infer_company("exp_amazon_oa_2026.md") == "Amazon"
    assert infer_company("exp_goldman_sachs_2026.pdf") == "Goldman Sachs"
    assert infer_company("oa_notes_dsa_patterns.md") is None


def test_sample_docs_chunking() -> None:
    """All sample docs in data/docs should load and chunk cleanly."""
    docs_dir = Path(__file__).resolve().parents[1] / "data" / "docs"
    md_files = sorted(docs_dir.glob("*.md"))
    assert len(md_files) >= 4

    for md_file in md_files:
        chunks = chunk_document(md_file)
        assert len(chunks) >= 1
        for idx, chunk in enumerate(chunks):
            assert chunk.source_file == md_file.name
            assert chunk.chunk_index == idx
            assert len(chunk.text.split()) <= 512
            assert chunk.doc_type in {"jd", "oa_notes", "interview_experience"}
