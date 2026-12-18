"""Local review of approved validation predictions."""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

RUBRIC = {
    "accurate": "Captures the main change without a material unsupported claim.",
    "partial": "Describes a supported aspect but misses the main change or an important qualifier.",
    "incorrect": "Invents a change, reverses its direction, or materially misstates what changed.",
    "uncertain": "The saved diff does not provide enough evidence for a confident assessment.",
}
CRITERIA = {
    "faithfulness": "Is every material claim supported by the diff, without invented motivation?",
    "coverage": "Does the subject capture the main change, including its essential qualifier?",
    "specificity": "Does it name the affected feature or component and the concrete change?",
    "concision": "Does it avoid unnecessary wording? Ignore mechanical formatting and length.",
    "action_accuracy": (
        "Are the action, direction and scope right? Distinguish tests, configuration, docs, "
        "refactoring and production changes. A test alone does not implement or fix behavior."
    ),
}
QUEUE_FILENAME = "blind-review.parquet"
DECISIONS = ("accept", "edit", "reject")
QUEUE_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("diff", pa.string()),
        ("raw_output", pa.string()),
        ("rating", pa.string()),
        ("rationale", pa.string()),
        *[(name, pa.bool_()) for name in CRITERIA],
        ("decision", pa.string()),
    ]
)


def rating_from_checks(checks: dict) -> str:
    """A false claim overrides omissions. Brevity stays independent of correctness."""
    if checks["faithfulness"] is False or checks["action_accuracy"] is False:
        return "incorrect"
    if any(checks[name] is None for name in CRITERIA if name != "concision"):
        return "uncertain"
    if not checks["coverage"] or not checks["specificity"]:
        return "partial"
    return "accurate"


def correctness_metrics(rows: list[dict], results: list[dict]) -> dict:
    counts = Counter(result["rating"] for result in results)
    correct_ids = {result["id"] for result in results if result["rating"] == "accurate"}
    usable = sum(row["valid"] for row in rows if row["id"] in correct_ids)
    pending = len(rows) - len(results)
    resolved = bool(rows) and pending == 0 and counts["uncertain"] == 0
    return {
        "denominator": len(rows),
        "assessed": len(results),
        "pending": pending,
        "ratings": {rating: counts[rating] for rating in RUBRIC},
        "correct": len(correct_ids),
        "usable": usable,
        "correctness_rate": len(correct_ids) / len(rows) if resolved else None,
        "usable_rate": usable / len(rows) if resolved else None,
    }


def criterion_metrics(results: list[dict], total: int) -> dict:
    """Count each check independently so missing evidence never becomes a failed check."""
    metrics = {}
    for name in CRITERIA:
        counts = Counter((row.get("checks") or {}).get(name) for row in results)
        assessed = counts[True] + counts[False]
        metrics[name] = {
            "passed": counts[True],
            "failed": counts[False],
            "unknown": counts[None],
            "pending": total - len(results),
            "pass_rate": counts[True] / total if assessed == total and total else None,
        }
    return metrics


def resolved_pairs(judgments: list[dict], reviews: list[dict]) -> list[tuple[dict, dict]]:
    by_id = {item["id"]: item for item in judgments}
    return [
        (by_id[row["id"]], row)
        for row in reviews
        if row["id"] in by_id
        and row["rating"] not in (None, "uncertain")
        and by_id[row["id"]]["rating"] != "uncertain"
    ]


def calibration(judgments: list[dict], reviews: list[dict]) -> dict:
    """Compare only matched, resolved decisions from one review source at a time."""
    pairs = resolved_pairs(judgments, reviews)
    return agreement_metrics(pairs)


def agreement_metrics(pairs: list[tuple[dict, dict]]) -> dict:
    agreement = sum(j["rating"] == r["rating"] for j, r in pairs)
    accepted = sum(j["rating"] == "accurate" for j, _ in pairs)
    correct = sum(r["rating"] == "accurate" for _, r in pairs)
    confirmed = sum(j["rating"] == r["rating"] == "accurate" for j, r in pairs)
    return {
        "compared": len(pairs),
        "agreements": agreement,
        "agreement_rate": agreement / len(pairs) if pairs else None,
        "confirmed_accurate": confirmed,
        "false_accepts": accepted - confirmed,
        "missed_accurate": correct - confirmed,
        "precision": confirmed / accepted if accepted else None,
        "recall": confirmed / correct if correct else None,
    }


def blind_calibration(judgments: list[dict], digest: str, queue: list[dict]) -> dict:
    blinded = [row | {"id": blind_id(row, digest)} for row in judgments]
    result = calibration(blinded, queue)
    result["criteria"] = {}
    by_id = {item["id"]: item for item in queue}
    for name in CRITERIA:
        pairs = [
            (row["checks"][name], by_id[row["id"]][name])
            for row in blinded
            if (row.get("checks") or {}).get(name) is not None
            and by_id[row["id"]][name] is not None
        ]
        agreed = sum(left == right for left, right in pairs)
        result["criteria"][name] = {
            "compared": len(pairs),
            "agreements": agreed,
            "agreement_rate": agreed / len(pairs) if pairs else None,
        }
    return result


def blind_id(row: dict, digest: str) -> str:
    """Bind each opaque ID and the presentation order to the exact prediction file."""
    return hashlib.sha256(f"{digest}:{row['id']}".encode()).hexdigest()


def save_parquet(path: Path, queue: list[dict], schema: pa.Schema) -> None:
    """Keep the last complete set of votes if saving is interrupted."""
    temporary = path.with_suffix(".tmp")
    pq.write_table(pa.Table.from_pylist(queue, schema=schema), temporary, compression="zstd")
    temporary.replace(path)


def save_queue(directory: Path, queue: list[dict]) -> None:
    save_parquet(directory / QUEUE_FILENAME, queue, QUEUE_SCHEMA)


def rating_only(row: dict) -> bool:
    return all(row[name] is None for name in ("rationale", *CRITERIA, "decision"))


def _valid_decision(row: dict) -> bool:
    rating = row["rating"]
    if rating_only(row):
        return rating is None or rating in RUBRIC
    if rating not in RUBRIC or not (row["rationale"] or "").strip():
        return False
    if rating == "uncertain":
        return all(row[name] is None for name in (*CRITERIA, "decision"))
    return row["decision"] in DECISIONS and all(row[name] is not None for name in CRITERIA)


def review_queue(directory: Path, approved: list[dict], digest: str) -> list[dict]:
    """Keep only blinded evidence and decisions. Never replace an incompatible queue."""
    if not approved:
        raise ValueError("This run has no approved validation references to review.")
    evidence = sorted(
        (
            {"id": blind_id(row, digest), "diff": row["diff"], "raw_output": row["raw_output"]}
            for row in approved
        ),
        key=lambda row: row["id"],
    )
    path = directory / QUEUE_FILENAME
    if not path.exists():
        save_queue(directory, evidence)
    table = pq.read_table(path)
    if not table.schema.equals(QUEUE_SCHEMA, check_metadata=True) or (
        table.select(["id", "diff", "raw_output"]).to_pylist() != evidence
    ):
        raise ValueError("Blind review queue must match the exact predictions and approved cohort.")
    queue = table.to_pylist()
    if not all(_valid_decision(row) for row in queue):
        raise ValueError("Invalid blind review rating, rationale, quality flags or decision.")
    return queue


def blind_metrics(approved: list[dict], digest: str, queue: list[dict]) -> dict:
    rows = [{"id": blind_id(row, digest), "valid": row["valid"]} for row in approved]
    reviewed = [row for row in queue if row["rating"] is not None]
    resolved = [row for row in reviewed if row["rating"] != "uncertain"]
    detailed = [row for row in resolved if not rating_only(row)]
    decisions = Counter(row["decision"] for row in detailed)
    assessments = [{"checks": item} for item in reviewed]
    return correctness_metrics(rows, reviewed) | {
        "resolved": len(resolved),
        "criteria": criterion_metrics(assessments, len(approved)),
        "hallucinations": sum(not row["faithfulness"] for row in detailed) if detailed else None,
        "decisions": {name: decisions[name] for name in DECISIONS},
    }
