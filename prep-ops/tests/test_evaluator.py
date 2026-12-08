"""Tests for RAG evaluation dataset, metric computation, and tuning grid."""

import json
from pathlib import Path

from qdrant_client import QdrantClient

from app.rag.evaluator import (
    DEFAULT_DOCS_PATH,
    DEFAULT_EVAL_PATH,
    EvalConfig,
    evaluate_config,
    format_single_eval_table,
    format_tuning_table,
    load_eval_set,
    run_tuning_grid,
    save_eval_output,
)
from tests.test_retriever import _DeterministicDenseModel, _DeterministicSparseModel


def test_eval_set_has_15_valid_questions() -> None:
    """data/eval/test_set.json should contain 15 structured test cases."""
    items = load_eval_set(DEFAULT_EVAL_PATH)
    assert len(items) == 15
    for item in items:
        assert isinstance(item["question"], str) and item["question"].strip()
        assert (DEFAULT_DOCS_PATH / item["expected_source_file"]).exists()
        assert isinstance(item["expected_keywords"], list) and len(item["expected_keywords"]) >= 2


def test_evaluator_and_tuning_grid_in_memory(tmp_path: Path) -> None:
    """Evaluator and tuning grid should run end-to-end and write timestamped JSON."""
    items = load_eval_set(DEFAULT_EVAL_PATH)[:6]
    client = QdrantClient(":memory:")
    dense = _DeterministicDenseModel()
    sparse = _DeterministicSparseModel()

    grid = run_tuning_grid(
        eval_items=items,
        docs_path=DEFAULT_DOCS_PATH,
        chunk_sizes=(256, 512),
        overlaps=(0.0, 0.10),
        modes=("dense", "hybrid"),
        client=client,
        dense_model=dense,
        sparse_model=sparse,
        cleanup=True,
    )

    assert len(grid["runs"]) == 8
    best = grid["best"]
    assert best is not None
    assert 0.0 <= best["top1_recall"] <= 1.0
    assert 0.0 <= best["top3_recall"] <= 1.0
    assert 0.0 <= best["top5_recall"] <= 1.0
    assert 0.0 <= best["keyword_hit_rate"] <= 1.0
    assert best["avg_latency_ms"] >= 0.0

    table_str = format_tuning_table(grid)
    assert "Best Config:" in table_str
    assert "Top-3 recall changed from" in table_str

    single_table = format_single_eval_table(grid["runs"][0])
    assert "Top-1 Recall:" in single_table

    saved = save_eval_output(grid, output_dir=tmp_path, suffix="_tune")
    assert saved.exists()
    loaded = json.loads(saved.read_text(encoding="utf-8"))
    assert loaded["best"]["chunk_size"] == best["chunk_size"]
