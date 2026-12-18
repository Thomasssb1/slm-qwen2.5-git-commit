"""Evaluate saved predictions locally. Only --semantic loads an embedding model."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from statistics import fmean, median

import pyarrow.compute as pc
import pyarrow.parquet as pq
from cuda_runner.artifacts import validate_report, write_json
from review import QUEUE_FILENAME, blind_metrics, review_queue
from validation_data import PREDICTIONS_FILENAME, file_sha256, join_predictions

LATENCY_SCOPE = (
    "CUDA-synchronized model.generate time, including the first call. Excludes tokenization, "
    "model loading, provisioning, and transfer. Median/p95 use linear interpolation."
)
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
SIMILARITY_FILENAME = "semantic-similarity.json"


def metrics(rows: list[dict]) -> dict:
    times = [row["generation_seconds"] for row in rows]
    accepted = sum(row["valid"] for row in rows)
    latency = None
    if times:
        median, p95 = pc.quantile(times, q=[0.5, 0.95], interpolation="linear").to_pylist()
        latency = {
            "min": min(times),
            "median": median,
            "p95": p95,
            "max": max(times),
            "mean": fmean(times),
            "total": sum(times),
        }
    return {
        "rows": len(rows),
        "format_passes": accepted,
        "format_pass_rate": accepted / len(rows) if rows else None,
        "error_counts": dict(sorted(Counter(e for row in rows for e in row["errors"]).items())),
        "truncated_inputs": sum(row["diff_truncated"] for row in rows),
        "finish_reasons": dict(sorted(Counter(row["finish_reason"] for row in rows).items())),
        "generation_seconds": latency,
    }


def load_predictions(directory: Path) -> tuple[dict, list[dict], dict]:
    """Read predictions only after verifying the saved generation report and local join."""
    report = validate_report(directory / "validation.json", check="validation")
    predictions = directory / PREDICTIONS_FILENAME
    table = pq.read_table(predictions)
    rows = table.to_pylist()
    if rows != join_predictions(report, directory):
        raise ValueError("Saved predictions differ from the validated report and local references.")
    metadata = json.loads(table.schema.metadata[b"qwen_commit"])
    return report, rows, metadata


def approved_rows(rows: list[dict]) -> list[dict]:
    return sorted((r for r in rows if r["reference_reviewed"] is True), key=lambda r: r["id"])


def approved_predictions(directory: Path) -> tuple[list[dict], str]:
    _, rows, _ = load_predictions(directory)
    selected = approved_rows(rows)
    if not selected:
        raise ValueError("This run has no approved validation references to judge.")
    return selected, file_sha256(directory / PREDICTIONS_FILENAME)


def reference_metrics(approved: list[dict]) -> dict:
    from rapidfuzz.distance import Levenshtein

    ds = [Levenshtein.distance(r["raw_output"], r["reference_subject"]) for r in approved]
    exact = ds.count(0)
    rate = exact / len(ds) if ds else None
    return {
        "exact_matches": exact,
        "exact_match_rate": rate,
        "mean_edit_distance": fmean(ds) if ds else None,
    }


def embed_subjects(approved: list[dict]) -> list[float]:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as err:
        raise RuntimeError(
            "Run with uv run --with sentence-transformers==6.3.0 for --semantic."
        ) from err
    kw = {"revision": EMBEDDING_REVISION, "device": "cpu", "similarity_fn_name": "cosine"}
    m = SentenceTransformer(EMBEDDING_MODEL, **kw)
    c, r = (
        m.encode([x["raw_output"] for x in approved]),
        m.encode([x["reference_subject"] for x in approved]),
    )
    return m.similarity_pairwise(c, r).tolist()


def semantic_metrics(directory: Path, approved: list[dict], digest: str, *, compute: bool) -> dict:
    if not approved:
        raise ValueError("Semantic similarity requires approved validation references.")
    path = directory / SIMILARITY_FILENAME
    bind = {"model": EMBEDDING_MODEL, "revision": EMBEDDING_REVISION, "predictions_sha256": digest}
    ids = [r["id"] for r in approved]
    if compute:
        scores = dict(zip(ids, embed_subjects(approved), strict=True))
    else:
        saved = json.loads(path.read_text(encoding="utf-8"))
        scores = saved.pop("cosine_by_id", None)
        if saved != bind or not isinstance(scores, dict) or set(scores) != set(ids):
            raise ValueError("Saved similarities do not match this model and approved predictions.")
    if any(
        type(v) not in (int, float) or not math.isfinite(v) or abs(v) > 1.000001
        for v in scores.values()
    ):
        raise ValueError("Invalid cosine similarity.")
    if compute:
        write_json(path, bind | {"cosine_by_id": scores})
    vals = scores.values()
    head = {"model": EMBEDDING_MODEL, "revision": EMBEDDING_REVISION, "rows": len(scores)}
    return head | {"mean_cosine": fmean(vals), "median_cosine": median(vals)}


def evaluate(directory: Path, *, prepare_review: bool = False, semantic: bool = False) -> dict:
    report, rows, metadata = load_predictions(directory)
    digest = file_sha256(directory / PREDICTIONS_FILENAME)
    approved = approved_rows(rows)
    result = {
        "run_id": metadata["run_id"],
        "predictions_sha256": digest,
        "input_sha256": report["input_sha256"],
        "model_id": report["model_id"],
        "model_revision": report["model_revision"],
        "gpu": report["cuda_device_name"],
        "load_seconds": report["load_seconds"],
        "latency_scope": LATENCY_SCOPE,
        "first_generation_seconds": rows[0]["generation_seconds"],
        "cohorts": {
            "all_validation": metrics(rows),
            "approved_references": metrics(approved) | reference_metrics(approved),
        },
    }
    if prepare_review or (directory / QUEUE_FILENAME).exists():
        queue = review_queue(directory, approved, digest)
        result["blind_review"] = blind_metrics(approved, digest, queue)
    if semantic or (directory / SIMILARITY_FILENAME).exists():
        result["semantic_similarity"] = semantic_metrics(
            directory, approved, digest, compute=semantic
        )
    write_json(directory / "evaluation.json", result)
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--prepare-review", action="store_true")
    parser.add_argument("--semantic", action="store_true")
    args = parser.parse_args(argv)
    evaluate(args.run_directory, prepare_review=args.prepare_review, semantic=args.semantic)
    print(f"Evaluation saved to {args.run_directory / 'evaluation.json'}")


if __name__ == "__main__":
    main()
