"""Compare complete judge runs on matching, reviewed validation predictions offline."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import judging
import review
from cuda_runner.artifacts import write_json
from evaluate import approved_predictions
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score


def reliability(results: list[dict], reviews: list[dict]) -> dict:
    pairs = review.resolved_pairs(results, reviews)
    base = review.agreement_metrics(pairs)
    if not pairs:
        return base | {"macro_f1": None, "cohen_kappa": None, "judge_ratings_by_review": {}}
    pred, obs = [j["rating"] for j, _ in pairs], [r["rating"] for _, r in pairs]
    labels = [r for r in review.RUBRIC if r != "uncertain"]
    rows = confusion_matrix(obs, pred, labels=labels).tolist()
    kappa = float(cohen_kappa_score(obs, pred)) if len(set(obs) | set(pred)) > 1 else None
    mat = {lbl: dict(zip(labels, r, strict=True)) for lbl, r in zip(labels, rows, strict=True)}
    f1 = float(f1_score(obs, pred, average="macro"))
    return base | {"macro_f1": f1, "cohen_kappa": kappa, "judge_ratings_by_review": mat}


def benchmark(directory: Path, paths: list[Path]) -> dict:
    rows, digest = approved_predictions(directory)
    sources = judging.review_sources(directory, rows, digest)
    docs, seen, common = [], set(), {r["id"] for r in rows}
    for path in paths:
        doc = json.loads(path.read_text(encoding="utf-8"))
        judging.validate_judgments(doc, rows, digest, complete=True)
        if (fp := judging.digest_json(doc)) in seen:
            raise ValueError("Supply independent judgments, not copies of the same run.")
        seen.add(fp)
        docs.append(doc)
        common.intersection_update(r["id"] for r in doc["results"] if r["rating"] != "uncertain")
    runs = []
    for path, doc in zip(paths, docs, strict=True):
        res, c = doc["results"], doc["contract"]
        matched = [r for r in res if r["id"] in common]
        defers = Counter(r.get("error") or "uncertain" for r in res if r["rating"] == "uncertain")
        by_src = {
            k: {"resolved_by_judge_and_reviewer": len(review.resolved_pairs(res, v))}
            | reliability(matched, v)
            for k, v in sources.items()
        }
        r0 = {"file": path.as_posix(), "model_id": c["model_id"]}
        r1 = {
            "enable_thinking": c.get("enable_thinking", False),
            "contract_sha256": doc["contract_sha256"],
        }
        r2 = {
            "ratings": review.correctness_metrics(rows, res)["ratings"],
            "deferred": defers.total(),
        }
        runs.append(r0 | r1 | r2 | {"deferral_reasons": dict(defers), "by_source": by_src})
    repeats = []
    for i, j in combinations(range(len(docs)), 2):
        if runs[i]["contract_sha256"] != runs[j]["contract_sha256"]:
            continue
        lr, rr = docs[i]["results"], docs[j]["results"]
        ps = review.resolved_pairs(lr, rr)
        eq, n = sum(a["rating"] == b["rating"] for a, b in ps), len(ps)
        flips = sum(
            (a["rating"] == "uncertain") != (b["rating"] == "uncertain")
            for a, b in zip(lr, rr, strict=True)
        )
        r0 = {"files": [runs[i]["file"], runs[j]["file"]], "deferral_changes": flips}
        repeats.append(
            r0 | {"compared": n, "agreements": eq, "agreement_rate": eq / n if n else None}
        )
    rev_c = {k: sum(r["rating"] not in (None, "uncertain") for r in v) for k, v in sources.items()}
    top = {"predictions_sha256": digest, "approved": len(rows), "common_resolved": len(common)}
    return top | {"resolved_reviews": rev_c, "runs": runs, "repeatability": repeats}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("validation_run", type=Path)
    p.add_argument("judgments", nargs="+", type=Path)
    args = p.parse_args(argv)
    path = args.validation_run / "judge-benchmark.json"
    write_json(path, benchmark(args.validation_run, args.judgments))
    print(f"Judge benchmark saved to {path}")


if __name__ == "__main__":
    main()
