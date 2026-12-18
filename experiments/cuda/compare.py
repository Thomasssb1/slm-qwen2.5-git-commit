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
SCHEMA = pa.schema([(k, pa.string()) for k in ("id", "diff", "a", "b", *QUESTIONS)])


def load_run(directory: Path) -> tuple[dict, list[dict], dict]:
    rep, rows, meta = load_predictions(directory)
    sha = file_sha256(directory / PREDICTIONS_FILENAME)
    src = {"run_id": meta["run_id"], "predictions_sha256": sha}
    return src, approved_rows(rows), rep["predictions"][0]["generation_config"]


def paired_evidence(left: list[dict], right: list[dict], seed: str) -> tuple[list[dict], dict]:
    if not left or len(left) != len(right):
        raise ValueError("Both runs must have the same nonempty approved validation cohort.")
    rng, ev, key = random.Random(seed), [], {}
    for br, cr in zip(left, right, strict=True):
        if any(br[k] != cr[k] for k in ("id", "diff", "reference_subject")):
            raise ValueError("Approved IDs, diffs and references must match across runs.")
        pid, swap = blind_id(br, seed), rng.getrandbits(1)
        pair = (
            (cr["raw_output"], br["raw_output"]) if swap else (br["raw_output"], cr["raw_output"])
        )
        key[pid] = "a" if swap else "b"
        ev.append({"id": pid, "diff": br["diff"], "a": pair[0], "b": pair[1]})
    return sorted(ev, key=lambda p: p["id"]), key


def load_queue(path: Path, evidence: list[dict]) -> list[dict]:
    if not path.exists():
        q = [p | dict.fromkeys(QUESTIONS, "tie" if p["a"] == p["b"] else None) for p in evidence]
        save_parquet(path, q, SCHEMA)
        return q
    tbl = pq.read_table(path)
    same = tbl.schema.equals(SCHEMA, check_metadata=True)
    if not same or tbl.select(["id", "diff", "a", "b"]).to_pylist() != evidence:
        raise ValueError("Comparison queue no longer matches the paired predictions.")
    q = tbl.to_pylist()
    for r in q:
        vs, eq = [r[k] for k in QUESTIONS], r["a"] == r["b"]
        valid = all(v is None for v in vs) or all(v in CHOICES for v in vs)
        if not (all(v == "tie" for v in vs) if eq else valid):
            raise ValueError("Invalid or incomplete comparison votes.")
    return q


def compare(baseline: Path, candidate: Path, *, prepare_only: bool = False) -> dict:
    left, b_rows, b_cfg = load_run(baseline)
    right, c_rows, c_cfg = load_run(candidate)
    if left["predictions_sha256"] == right["predictions_sha256"]:
        raise ValueError("Choose two distinct prediction artifacts.")
    if b_cfg != c_cfg:
        raise ValueError("Generation settings must match across runs.")
    seed = left["predictions_sha256"] + right["predictions_sha256"]
    evidence, key = paired_evidence(b_rows, c_rows, seed)
    directory = candidate / ("comparison-" + left["predictions_sha256"][:16])
    directory.mkdir(exist_ok=True)
    path = directory / "pairs.parquet"
    q = load_queue(path, evidence)
    if not prepare_only:
        for pair in q:
            if pair["preference"] is not None:
                continue
            print(f"\nDiff:\n{pair['diff']}\nA: {pair['a']!r}\nB: {pair['b']!r}")
            votes = {}
            for name, prompt in QUESTIONS.items():
                while (
                    ans := input(f"{prompt} (a/b/tie/neither/q): ").lower().strip()
                ) not in CHOICES:
                    if ans == "q":
                        break
                else:
                    votes[name] = ans
                    continue
                break
            else:
                pair.update(votes)
                save_parquet(path, q, SCHEMA)
                continue
            break
    ident = sum(r["a"] == r["b"] for r in q)
    res = {"pairs": len(q), "identical": ident, "pending": sum(r["preference"] is None for r in q)}
    if res["pending"]:
        return res
    res.update(baseline=left, candidate=right)
    for k in QUESTIONS:
        c = Counter(
            ("candidate" if p[k] == key[p["id"]] else "baseline") if p[k] in ("a", "b") else p[k]
            for p in q
        )
        res[k] = {lbl: c[lbl] for lbl in ("baseline", "candidate", "tie", "neither")}
    write_json(directory / "comparison.json", res)
    return res


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--prepare-only", action="store_true")
    print(json.dumps(compare(**vars(p.parse_args(argv))), indent=2))


if __name__ == "__main__":
    main()
