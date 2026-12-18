"""Compare raw subjects from two saved validation runs in a blinded local review."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from cuda_runner.artifacts import write_json
from evaluate import approved_rows, load_predictions
from review import blind_id, save_parquet
from validation_data import PREDICTIONS_FILENAME, file_sha256

QUESTIONS = {
    "accuracy": "Which subject more accurately captures the main change?",
    "recognition": "Which would make this change easier to find in the Git log?",
    "preference": "Which subject would you use?",
}
CHOICES = ("a", "b", "tie", "neither")
SCHEMA = pa.schema([(key, pa.string()) for key in ("id", "diff", "a", "b", *QUESTIONS)])


def load_run(directory: Path) -> tuple[dict, list[dict], dict]:
    report, rows, metadata = load_predictions(directory)
    source = {
        "run_id": metadata["run_id"],
        "predictions_sha256": file_sha256(directory / PREDICTIONS_FILENAME),
    }
    return source, approved_rows(rows), report["predictions"][0]["generation_config"]


def paired_evidence(left: list[dict], right: list[dict], seed: str) -> tuple[list[dict], dict]:
    """Reproduce the same hidden assignment on resume without putting a key in the queue."""
    if not left or len(left) != len(right):
        raise ValueError("Both runs must have the same nonempty approved validation cohort.")
    rng = random.Random(seed)
    evidence, key = [], {}
    for base, candidate in zip(left, right, strict=True):
        if any(base[k] != candidate[k] for k in ("id", "diff", "reference_subject")):
            raise ValueError("Approved IDs, diffs and references must match across runs.")
        pair_id = blind_id(base, seed)
        a, b = base["raw_output"], candidate["raw_output"]
        swap = rng.getrandbits(1)
        if swap:
            a, b = b, a
        key[pair_id] = "a" if swap else "b"
        evidence.append({"id": pair_id, "diff": base["diff"], "a": a, "b": b})
    return sorted(evidence, key=lambda pair: pair["id"]), key


def load_queue(path: Path, evidence: list[dict]) -> list[dict]:
    if not path.exists():
        queue = [
            pair | dict.fromkeys(QUESTIONS, "tie" if pair["a"] == pair["b"] else None)
            for pair in evidence
        ]
        save_parquet(path, queue, SCHEMA)
        return queue
    table = pq.read_table(path)
    if not table.schema.equals(SCHEMA, check_metadata=True) or (
        table.select(["id", "diff", "a", "b"]).to_pylist() != evidence
    ):
        raise ValueError("Comparison queue no longer matches the paired predictions.")
    queue = table.to_pylist()
    for row in queue:
        votes = [row[name] for name in QUESTIONS]
        if row["a"] == row["b"]:
            valid = all(vote == "tie" for vote in votes)
        else:
            valid = all(v is None for v in votes) or all(v in CHOICES for v in votes)
        if not valid:
            raise ValueError("Invalid or incomplete comparison votes.")
    return queue


def review_pairs(path: Path, queue: list[dict]) -> None:
    for pair in queue:
        if pair["preference"] is not None:
            continue
        print(f"\nDiff:\n{pair['diff']}\nA: {pair['a']!r}\nB: {pair['b']!r}")
        votes = {}
        for name, question in QUESTIONS.items():
            while True:
                answer = input(f"{question} (a/b/tie/neither/q): ").lower().strip()
                if answer == "q":
                    return
                if answer in CHOICES:
                    votes[name] = answer
                    break
        pair.update(votes)
        save_parquet(path, queue, SCHEMA)


def compare(baseline: Path, candidate: Path, *, prepare_only: bool = False) -> dict:
    left, base_rows, base_config = load_run(baseline)
    right, candidate_rows, candidate_config = load_run(candidate)
    if left["predictions_sha256"] == right["predictions_sha256"]:
        raise ValueError("Choose two distinct prediction artifacts.")
    if base_config != candidate_config:
        raise ValueError("Generation settings must match across runs.")
    seed = left["predictions_sha256"] + right["predictions_sha256"]
    evidence, key = paired_evidence(base_rows, candidate_rows, seed)
    directory = candidate / ("comparison-" + left["predictions_sha256"][:16])
    directory.mkdir(exist_ok=True)
    path = directory / "pairs.parquet"
    queue = load_queue(path, evidence)
    if not prepare_only:
        review_pairs(path, queue)
    result = {
        "pairs": len(queue),
        "identical": sum(row["a"] == row["b"] for row in queue),
        "pending": sum(row["preference"] is None for row in queue),
    }
    if result["pending"]:
        return result
    result.update(baseline=left, candidate=right)
    for name in QUESTIONS:
        totals = Counter()
        for pair in queue:
            winner = pair[name]
            if winner in ("a", "b"):
                winner = "candidate" if winner == key[pair["id"]] else "baseline"
            totals[winner] += 1
        result[name] = {
            label: totals[label] for label in ("baseline", "candidate", "tie", "neither")
        }
    write_json(directory / "comparison.json", result)
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--prepare-only", action="store_true", help="Skip interactive voting.")
    print(json.dumps(compare(**vars(parser.parse_args(argv))), indent=2))


if __name__ == "__main__":
    main()
