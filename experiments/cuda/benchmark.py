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


def review_sources(directory: Path, rows: list[dict], digest: str) -> dict[str, list[dict]]:
    human = judging.read_reviews(directory, rows, digest)["results"]
    sources = {"assisted_human": human, "blind_human": [], "assistant_only": []}
    if (directory / judging.ASSISTANT_FILENAME).exists():
        sources["assistant_only"] = judging.assistant_only(directory, rows, digest, human)
    if (directory / review.QUEUE_FILENAME).exists():
        queue = review.review_queue(directory, rows, digest)
        ids = {review.blind_id(row, digest): row["id"] for row in rows}
        sources["blind_human"] = [item | {"id": ids[item["id"]]} for item in queue]
    return sources


def reliability(results: list[dict], reviews: list[dict]) -> dict:
    pairs = review.resolved_pairs(results, reviews)
    agreement = review.agreement_metrics(pairs)
    if not pairs:
        return agreement | {"macro_f1": None, "cohen_kappa": None, "judge_ratings_by_review": {}}
    predicted = [j["rating"] for j, _ in pairs]
    observed = [r["rating"] for _, r in pairs]
    labels = [rating for rating in review.RUBRIC if rating != "uncertain"]
    counts = confusion_matrix(observed, predicted, labels=labels).tolist()
    # Kappa has a zero denominator when both sides always choose the same single class.
    varied = len(set(observed) | set(predicted)) > 1
    return agreement | {
        "macro_f1": float(f1_score(observed, predicted, average="macro")),
        "cohen_kappa": float(cohen_kappa_score(observed, predicted)) if varied else None,
        "judge_ratings_by_review": {
            rating: dict(zip(labels, row, strict=True))
            for rating, row in zip(labels, counts, strict=True)
        },
    }


def benchmark(directory: Path, paths: list[Path]) -> dict:
    rows, digest = approved_predictions(directory)
    sources = review_sources(directory, rows, digest)
    documents = []
    seen = set()
    common = {row["id"] for row in rows}
    for path in paths:
        document = json.loads(path.read_text(encoding="utf-8"))
        judging.validate_judgments(document, rows, digest, complete=True)
        fingerprint = judging.digest_json(document)
        if fingerprint in seen:
            raise ValueError("Supply independent judgments, not copies of the same run.")
        seen.add(fingerprint)
        documents.append(document)
        common.intersection_update(
            r["id"] for r in document["results"] if r["rating"] != "uncertain"
        )

    runs = []
    for path, document in zip(paths, documents, strict=True):
        results = document["results"]
        matched = [r for r in results if r["id"] in common]
        deferrals = Counter(
            r.get("error") or "uncertain" for r in results if r["rating"] == "uncertain"
        )
        runs.append(
            {
                "file": path.as_posix(),
                "model_id": document["contract"]["model_id"],
                "enable_thinking": document["contract"].get("enable_thinking", False),
                "contract_sha256": document["contract_sha256"],
                "ratings": review.correctness_metrics(rows, results)["ratings"],
                "deferred": deferrals.total(),
                "deferral_reasons": dict(deferrals),
                "by_source": {
                    name: {
                        "resolved_by_judge_and_reviewer": len(
                            review.resolved_pairs(results, reviews)
                        ),
                        **reliability(matched, reviews),
                    }
                    for name, reviews in sources.items()
                },
            }
        )

    repeats = []
    for left, right in combinations(range(len(documents)), 2):
        if runs[left]["contract_sha256"] != runs[right]["contract_sha256"]:
            continue
        left_results, right_results = documents[left]["results"], documents[right]["results"]
        pairs = review.resolved_pairs(left_results, right_results)
        matches = sum(a["rating"] == b["rating"] for a, b in pairs)
        repeats.append(
            {
                "files": [runs[left]["file"], runs[right]["file"]],
                "deferral_changes": sum(
                    (a["rating"] == "uncertain") != (b["rating"] == "uncertain")
                    for a, b in zip(left_results, right_results, strict=True)
                ),
                "compared": len(pairs),
                "agreements": matches,
                "agreement_rate": matches / len(pairs) if pairs else None,
            }
        )
    return {
        "predictions_sha256": digest,
        "approved": len(rows),
        "common_resolved": len(common),
        "resolved_reviews": {
            name: sum(r["rating"] not in (None, "uncertain") for r in reviews)
            for name, reviews in sources.items()
        },
        "runs": runs,
        "repeatability": repeats,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("validation_run", type=Path)
    parser.add_argument("judgments", nargs="+", type=Path)
    args = parser.parse_args(argv)
    report = benchmark(args.validation_run, args.judgments)
    path = args.validation_run / "judge-benchmark.json"
    write_json(path, report)
    print(f"Judge benchmark saved to {path}")


if __name__ == "__main__":
    main()
