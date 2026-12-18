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
QUEUE_FILENAME, DECISIONS = "blind-review.parquet", ("accept", "edit", "reject")
QUEUE_SCHEMA = pa.schema(
    [(k, pa.string()) for k in ("id", "diff", "raw_output", "rating", "rationale")]
    + [(k, pa.bool_()) for k in CRITERIA]
    + [("decision", pa.string())]
)


def rating_from_checks(checks: dict) -> str:
    if checks["faithfulness"] is False or checks["action_accuracy"] is False:
        return "incorrect"
    if any(checks[k] is None for k in CRITERIA if k != "concision"):
        return "uncertain"
    return "partial" if not (checks["coverage"] and checks["specificity"]) else "accurate"


def correctness_metrics(rows: list[dict], results: list[dict]) -> dict:
    c = Counter(r["rating"] for r in results)
    ok = {r["id"] for r in results if r["rating"] == "accurate"}
    u, n, p = sum(r["valid"] for r in rows if r["id"] in ok), len(rows), len(rows) - len(results)
    done = bool(n) and p == 0 and c["uncertain"] == 0
    a = {"denominator": n, "assessed": len(results), "pending": p}
    b = {"ratings": {r: c[r] for r in RUBRIC}, "correct": len(ok), "usable": u}
    return (
        a
        | b
        | {
            "correctness_rate": len(ok) / n if done else None,
            "usable_rate": u / n if done else None,
        }
    )


def criterion_metrics(results: list[dict], total: int) -> dict:
    out = {}
    for k in CRITERIA:
        c = Counter((r.get("checks") or {}).get(k) for r in results)
        r = c[True] / total if total and c[True] + c[False] == total else None
        a = {"passed": c[True], "failed": c[False], "unknown": c[None]}
        out[k] = a | {"pending": total - len(results), "pass_rate": r}
    return out


def resolved_pairs(judgments: list[dict], reviews: list[dict]) -> list[tuple[dict, dict]]:
    by_id = {r["id"]: r for r in judgments}
    return [
        (j, r)
        for r in reviews
        if (j := by_id.get(r["id"]))
        and r["rating"] not in (None, "uncertain")
        and j["rating"] != "uncertain"
    ]


def agreement_metrics(pairs: list[tuple[dict, dict]]) -> dict:
    n = len(pairs)
    eq = sum(j["rating"] == r["rating"] for j, r in pairs)
    acc = sum(j["rating"] == "accurate" for j, _ in pairs)
    ok = sum(r["rating"] == "accurate" for _, r in pairs)
    both = sum(j["rating"] == r["rating"] == "accurate" for j, r in pairs)
    a = {"compared": n, "agreements": eq, "agreement_rate": eq / n if n else None}
    b = {"confirmed_accurate": both, "false_accepts": acc - both, "missed_accurate": ok - both}
    return a | b | {"precision": both / acc if acc else None, "recall": both / ok if ok else None}


def calibration(judgments: list[dict], reviews: list[dict]) -> dict:
    return agreement_metrics(resolved_pairs(judgments, reviews))


def blind_id(row: dict, digest: str) -> str:
    return hashlib.sha256(f"{digest}:{row['id']}".encode()).hexdigest()


def blind_calibration(judgments: list[dict], digest: str, queue: list[dict]) -> dict:
    blinded, by_id, crit = (
        [r | {"id": blind_id(r, digest)} for r in judgments],
        {r["id"]: r for r in queue},
        {},
    )
    for k in CRITERIA:
        ps = [
            (r["checks"][k], by_id[r["id"]][k])
            for r in blinded
            if (r.get("checks") or {}).get(k) is not None and by_id[r["id"]][k] is not None
        ]
        eq, n = sum(a == b for a, b in ps), len(ps)
        crit[k] = {"compared": n, "agreements": eq, "agreement_rate": eq / n if n else None}
    return calibration(blinded, queue) | {"criteria": crit}


def save_parquet(path: Path, queue: list[dict], schema: pa.Schema) -> None:
    tmp = path.with_suffix(".tmp")
    pq.write_table(pa.Table.from_pylist(queue, schema=schema), tmp, compression="zstd")
    tmp.replace(path)


def save_queue(directory: Path, queue: list[dict]) -> None:
    save_parquet(directory / QUEUE_FILENAME, queue, QUEUE_SCHEMA)


def rating_only(row: dict) -> bool:
    return all(row[k] is None for k in ("rationale", *CRITERIA, "decision"))


def _valid_decision(row: dict) -> bool:
    r = row["rating"]
    if rating_only(row):
        return r is None or r in RUBRIC
    if r not in RUBRIC or not (row["rationale"] or "").strip():
        return False
    if r == "uncertain":
        return all(row[k] is None for k in (*CRITERIA, "decision"))
    return row["decision"] in DECISIONS and all(row[k] is not None for k in CRITERIA)


def review_queue(directory: Path, approved: list[dict], digest: str) -> list[dict]:
    if not approved:
        raise ValueError("This run has no approved validation references to review.")
    ev = sorted(
        (
            {"id": blind_id(r, digest), "diff": r["diff"], "raw_output": r["raw_output"]}
            for r in approved
        ),
        key=lambda r: r["id"],
    )
    path = directory / QUEUE_FILENAME
    if not path.exists():
        save_queue(directory, ev)
    tbl = pq.read_table(path)
    same = tbl.schema.equals(QUEUE_SCHEMA, check_metadata=True)
    if not same or tbl.select(["id", "diff", "raw_output"]).to_pylist() != ev:
        raise ValueError("Blind review queue must match the exact predictions and approved cohort.")
    queue = tbl.to_pylist()
    if not all(_valid_decision(r) for r in queue):
        raise ValueError("Invalid blind review rating, rationale, quality flags or decision.")
    return queue


def blind_metrics(approved: list[dict], digest: str, queue: list[dict]) -> dict:
    rows = [{"id": blind_id(r, digest), "valid": r["valid"]} for r in approved]
    rev = [r for r in queue if r["rating"] is not None]
    res = [r for r in rev if r["rating"] != "uncertain"]
    det = [r for r in res if not rating_only(r)]
    dec = Counter(r["decision"] for r in det)
    crit = criterion_metrics([{"checks": r} for r in rev], len(approved))
    hal = sum(not r["faithfulness"] for r in det) if det else None
    ex = {"resolved": len(res), "criteria": crit, "hallucinations": hal}
    return correctness_metrics(rows, rev) | ex | {"decisions": {d: dec[d] for d in DECISIONS}}
