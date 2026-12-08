"""RAG evaluation and grid-tuning runner for PrepOps."""

import argparse
import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from qdrant_client import QdrantClient

from app.config import PROJECT_ROOT, settings
from app.rag.ingester import ingest_directory
from app.rag.retriever import search
from app.rag.vector_store import VectorStore

DEFAULT_EVAL_PATH = PROJECT_ROOT / "data" / "eval" / "test_set.json"
DEFAULT_DOCS_PATH = PROJECT_ROOT / "data" / "docs"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "eval_results"

TUNE_CHUNK_SIZES = (256, 512, 768)
TUNE_OVERLAPS = (0.0, 0.10, 0.20)
TUNE_MODES = ("dense", "hybrid")


@dataclass(frozen=True)
class EvalConfig:
    """Configuration parameters for a single evaluation run."""

    chunk_size: int = settings.chunk_size
    chunk_overlap_pct: float = settings.chunk_overlap_pct
    search_mode: str = "hybrid"
    top_k: int = 5
    collection_name: Optional[str] = None

    def resolved_collection_name(self) -> str:
        if self.collection_name:
            return self.collection_name
        overlap_int = int(round(self.chunk_overlap_pct * 100))
        return f"prep_ops_eval_cs{self.chunk_size}_ov{overlap_int}"


def load_eval_set(eval_path: Path = DEFAULT_EVAL_PATH) -> list[dict[str, Any]]:
    """Load evaluation questions from a JSON file."""
    data = json.loads(eval_path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError(f"Evaluation file {eval_path} must contain a non-empty JSON list.")
    return data


def _compute_keyword_hit_rate(results: list[dict[str, Any]], expected_keywords: list[str]) -> float:
    """Fraction of expected_keywords found (case-insensitive) across retrieved chunks."""
    if not expected_keywords:
        return 1.0
    combined_text = "\n".join(item.get("text", "") for item in results).lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in combined_text)
    return hits / len(expected_keywords)


def evaluate_config(
    config: EvalConfig,
    eval_items: list[dict[str, Any]],
    docs_path: Path = DEFAULT_DOCS_PATH,
    vector_store: Optional[VectorStore] = None,
    reingest: bool = True,
) -> dict[str, Any]:
    """Evaluate a single retrieval configuration across all test questions."""
    collection = config.resolved_collection_name()
    store = vector_store or VectorStore(collection_name=collection)

    if reingest:
        store.recreate_collection()
        ingest_directory(
            docs_path=docs_path,
            vector_store=store,
            force=True,
            chunk_size=config.chunk_size,
            chunk_overlap_pct=config.chunk_overlap_pct,
        )

    per_question: list[dict[str, Any]] = []
    top1_hits = 0
    top3_hits = 0
    top5_hits = 0
    keyword_rates: list[float] = []
    latencies_ms: list[float] = []

    for item in eval_items:
        question = item["question"]
        expected_source = item["expected_source_file"]
        expected_keywords = item.get("expected_keywords", [])

        start = time.perf_counter()
        resp = search(
            query=question,
            top_k=config.top_k,
            vector_store=store,
            search_mode=config.search_mode,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        results = resp.get("results", [])
        sources = [r.get("source_file", "") for r in results]

        hit1 = expected_source in sources[:1]
        hit3 = expected_source in sources[:3]
        hit5 = expected_source in sources[:5]
        kw_rate = _compute_keyword_hit_rate(results, expected_keywords)

        top1_hits += int(hit1)
        top3_hits += int(hit3)
        top5_hits += int(hit5)
        keyword_rates.append(kw_rate)
        latencies_ms.append(elapsed_ms)

        per_question.append(
            {
                "question": question,
                "expected_source_file": expected_source,
                "retrieved_sources": sources,
                "top1_hit": hit1,
                "top3_hit": hit3,
                "top5_hit": hit5,
                "keyword_hit_rate": round(kw_rate, 4),
                "latency_ms": round(elapsed_ms, 2),
                "low_confidence": resp.get("low_confidence"),
            }
        )

    n = len(eval_items)
    summary = {
        "chunk_size": config.chunk_size,
        "chunk_overlap_pct": config.chunk_overlap_pct,
        "search_mode": config.search_mode,
        "collection_name": store.collection_name,
        "num_questions": n,
        "top1_recall": round(top1_hits / n, 4),
        "top3_recall": round(top3_hits / n, 4),
        "top5_recall": round(top5_hits / n, 4),
        "keyword_hit_rate": round(sum(keyword_rates) / n, 4),
        "avg_latency_ms": round(sum(latencies_ms) / n, 2),
    }
    return {"config": asdict(config), "summary": summary, "questions": per_question}


def run_tuning_grid(
    eval_items: list[dict[str, Any]],
    docs_path: Path = DEFAULT_DOCS_PATH,
    chunk_sizes: tuple[int, ...] = TUNE_CHUNK_SIZES,
    overlaps: tuple[float, ...] = TUNE_OVERLAPS,
    modes: tuple[str, ...] = TUNE_MODES,
    client: Optional[QdrantClient] = None,
    dense_model: Optional[Any] = None,
    sparse_model: Optional[Any] = None,
    cleanup: bool = False,
) -> dict[str, Any]:
    """Run grid search across chunk_size x overlap x search_mode using isolated collections."""
    shared_client = client or QdrantClient(url=settings.qdrant_url)
    base_store = VectorStore(
        client=shared_client,
        dense_model=dense_model,
        sparse_model=sparse_model,
    )
    # Preload models once if not injected so grid timing reflects query latency fairly.
    _ = base_store.dense_model
    _ = base_store.sparse_model

    runs: list[dict[str, Any]] = []
    for chunk_size in chunk_sizes:
        for overlap in overlaps:
            collection = f"prep_ops_eval_cs{chunk_size}_ov{int(round(overlap * 100))}"
            store = VectorStore(
                collection_name=collection,
                client=shared_client,
                dense_model=base_store.dense_model,
                sparse_model=base_store.sparse_model,
            )
            store.recreate_collection()
            ingest_directory(
                docs_path=docs_path,
                vector_store=store,
                force=True,
                chunk_size=chunk_size,
                chunk_overlap_pct=overlap,
            )

            for mode in modes:
                cfg = EvalConfig(
                    chunk_size=chunk_size,
                    chunk_overlap_pct=overlap,
                    search_mode=mode,
                    top_k=5,
                    collection_name=collection,
                )
                result = evaluate_config(
                    config=cfg,
                    eval_items=eval_items,
                    docs_path=docs_path,
                    vector_store=store,
                    reingest=False,
                )
                runs.append(result)

            if cleanup and shared_client.collection_exists(collection):
                shared_client.delete_collection(collection)

    ranked = sorted(
        runs,
        key=lambda r: (
            r["summary"]["top3_recall"],
            r["summary"]["top1_recall"],
            r["summary"]["keyword_hit_rate"],
            -r["summary"]["avg_latency_ms"],
        ),
        reverse=True,
    )
    return {"runs": ranked, "best": ranked[0]["summary"] if ranked else None}


def format_single_eval_table(eval_result: dict[str, Any]) -> str:
    """Format per-question results and summary metrics as an ASCII table."""
    lines = [
        f"Eval Config: chunk_size={eval_result['summary']['chunk_size']}, "
        f"overlap={eval_result['summary']['chunk_overlap_pct']*100:.0f}%, "
        f"mode={eval_result['summary']['search_mode']}",
        "",
        f"{'#':<3} {'Expected Source':<32} {'Top1':<5} {'Top3':<5} {'Top5':<5} {'KW%':<6} {'ms':<7}",
        "-" * 70,
    ]
    for idx, q in enumerate(eval_result["questions"], start=1):
        lines.append(
            f"{idx:<3} {q['expected_source_file']:<32} "
            f"{'Y' if q['top1_hit'] else 'N':<5} "
            f"{'Y' if q['top3_hit'] else 'N':<5} "
            f"{'Y' if q['top5_hit'] else 'N':<5} "
            f"{q['keyword_hit_rate']*100:>5.1f} "
            f"{q['latency_ms']:>6.1f}"
        )

    s = eval_result["summary"]
    lines.extend(
        [
            "-" * 70,
            f"Top-1 Recall: {s['top1_recall']*100:.1f}% | "
            f"Top-3 Recall: {s['top3_recall']*100:.1f}% | "
            f"Top-5 Recall: {s['top5_recall']*100:.1f}% | "
            f"Keyword Hit: {s['keyword_hit_rate']*100:.1f}% | "
            f"Avg Latency: {s['avg_latency_ms']:.1f} ms",
        ]
    )
    return "\n".join(lines)


def format_tuning_table(grid_result: dict[str, Any]) -> str:
    """Format grid search comparison table and recommendation."""
    lines = [
        (
            f"{'Chunk':<6} {'Ovlp':<6} {'Mode':<8} "
            f"{'Top-1':<7} {'Top-3':<7} {'Top-5':<7} {'KW Hit':<7} {'Latency':<9}"
        ),
        "-" * 66,
    ]
    for run in grid_result["runs"]:
        s = run["summary"]
        lines.append(
            f"{s['chunk_size']:<6} "
            f"{s['chunk_overlap_pct']*100:>4.0f}%  "
            f"{s['search_mode']:<8} "
            f"{s['top1_recall']*100:>5.1f}%  "
            f"{s['top3_recall']*100:>5.1f}%  "
            f"{s['top5_recall']*100:>5.1f}%  "
            f"{s['keyword_hit_rate']*100:>5.1f}%  "
            f"{s['avg_latency_ms']:>6.1f} ms"
        )

    best = grid_result.get("best")
    if best:
        dense_runs = [
            r["summary"] for r in grid_result["runs"] if r["summary"]["search_mode"] == "dense"
        ]
        baseline = next(
            (
                s
                for s in dense_runs
                if s["chunk_size"] == 512 and s["chunk_overlap_pct"] == 0.0
            ),
            min(dense_runs, key=lambda s: s["top3_recall"]) if dense_runs else None,
        )
        lines.extend(
            [
                "-" * 66,
                f"Best Config: chunk_size={best['chunk_size']}, "
                f"overlap={best['chunk_overlap_pct']*100:.0f}%, "
                f"mode={best['search_mode']} "
                f"(Top-3={best['top3_recall']*100:.1f}%, Top-1={best['top1_recall']*100:.1f}%, "
                f"KW={best['keyword_hit_rate']*100:.1f}%, Latency={best['avg_latency_ms']:.1f} ms)",
            ]
        )
        if baseline:
            lines.append(
                f"Baseline (chunk_size={baseline['chunk_size']}, "
                f"overlap={baseline['chunk_overlap_pct']*100:.0f}%, "
                f"mode={baseline['search_mode']}): "
                f"Top-3 recall changed from {baseline['top3_recall']*100:.1f}% "
                f"to {best['top3_recall']*100:.1f}%."
            )
    return "\n".join(lines)


def save_eval_output(
    payload: dict[str, Any],
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    suffix: str = "",
) -> Path:
    """Save evaluation JSON report to eval_results/<timestamp>.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    filename = f"{ts}{suffix}.json"
    out_path = output_dir / filename
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


def main() -> None:
    """CLI entrypoint for single evaluation or grid tuning."""
    parser = argparse.ArgumentParser(description="Evaluate PrepOps RAG retrieval quality.")
    parser.add_argument("--eval-file", type=Path, default=DEFAULT_EVAL_PATH)
    parser.add_argument("--docs-path", type=Path, default=DEFAULT_DOCS_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--chunk-size", type=int, default=settings.chunk_size)
    parser.add_argument("--overlap-pct", type=float, default=settings.chunk_overlap_pct)
    parser.add_argument("--mode", choices=["hybrid", "dense"], default="hybrid")
    parser.add_argument("--collection", type=str, default=None)
    parser.add_argument("--no-reingest", action="store_true")
    parser.add_argument("--tune", action="store_true", help="Run full grid tuning.")
    parser.add_argument("--cleanup", action="store_true", help="Delete temp eval collections after tuning.")
    args = parser.parse_args()

    eval_items = load_eval_set(args.eval_file)

    if args.tune:
        grid_result = run_tuning_grid(
            eval_items=eval_items,
            docs_path=args.docs_path,
            cleanup=args.cleanup,
        )
        print(format_tuning_table(grid_result))
        saved_path = save_eval_output(grid_result, output_dir=args.output_dir, suffix="_tune")
        print(f"\nSaved tuning results to {saved_path}")
        return

    cfg = EvalConfig(
        chunk_size=args.chunk_size,
        chunk_overlap_pct=args.overlap_pct,
        search_mode=args.mode,
        top_k=5,
        collection_name=args.collection,
    )
    result = evaluate_config(
        config=cfg,
        eval_items=eval_items,
        docs_path=args.docs_path,
        reingest=not args.no_reingest,
    )
    print(format_single_eval_table(result))
    saved_path = save_eval_output(result, output_dir=args.output_dir)
    print(f"\nSaved evaluation results to {saved_path}")


if __name__ == "__main__":
    main()
