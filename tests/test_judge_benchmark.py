"""Check judge reliability against separate review populations without loading a model."""

import json

import pytest

from test_evaluation import review
from test_evaluation import run_directory as run_directory
from test_judging import (
    NOTEBOOK_PATH,
    FakeJudge,
    criterion_response,
    execute_cell,
    judging,
    run_judging,
)
from test_judging import judge as judge

with pytest.MonkeyPatch.context() as imports:
    imports.syspath_prepend(str(NOTEBOOK_PATH.parents[1] / "experiments/cuda"))
    import benchmark


def test_multiclass_metrics_count_false_accepts_omissions_and_abstentions():
    def votes(*ratings):
        return [{"id": str(i), "rating": r} for i, r in enumerate(ratings)]

    result = benchmark.reliability(
        votes("accurate", "accurate", "incorrect", "partial", "uncertain"),
        votes("accurate", "partial", "incorrect", "accurate", "incorrect"),
    )
    assert result["compared"] == 4
    assert result["false_accepts"] == result["missed_accurate"] == 1
    assert result["precision"] == result["recall"] == result["agreement_rate"] == 0.5
    assert result["macro_f1"] == pytest.approx(0.5)
    assert result["cohen_kappa"] == pytest.approx(0.2)
    assert result["judge_ratings_by_review"]["partial"] == {
        "accurate": 1,
        "partial": 0,
        "incorrect": 0,
    }
    assert result["judge_ratings_by_review"]["incorrect"]["incorrect"] == 1
    assert benchmark.reliability([], [])["macro_f1"] is None
    assert benchmark.reliability([], [])["judge_ratings_by_review"] == {}
    assert benchmark.reliability(votes("partial"), votes("partial"))["cohen_kappa"] is None


class RepeatJudge(FakeJudge):
    def __call__(self, row):
        result = super().__call__(row)
        if row["id"] == "a":
            result["raw_response"] = json.dumps(criterion_response(coverage=False))
        else:
            result["finish_reason"] = "token_limit"
        return result


def test_same_inputs_repeated_with_a_deferral_use_matched_reviews(judge, run_directory):
    rows, digest = judge.approved_predictions(run_directory)
    reviews = judging.empty_reviews(rows, digest)
    reviews["results"] = [{"id": "a", "rating": "partial", "rationale": "Missing a change"}]
    (run_directory / judging.REVIEW_FILENAME).write_text(json.dumps(reviews))
    assistant = reviews | {
        "review_type": "assistant",
        "results": [
            {
                "id": row["id"],
                "candidate_subject": row["raw_output"],
                "rating": "accurate",
                "rationale": "Supported",
            }
            for row in rows
        ],
    }
    (run_directory / judging.ASSISTANT_FILENAME).write_text(json.dumps(assistant))
    queue = review.review_queue(run_directory, rows, digest)
    item = next(item for item in queue if item["id"] == review.blind_id(rows[0], digest))
    item.update(dict.fromkeys(review.CRITERIA, True))
    item.update(rating="accurate", rationale="Complete", decision="edit")
    review.save_queue(run_directory, queue)
    run_judging(judge, run_directory, FakeJudge())
    original = run_directory / judge.JUDGE_FILENAME
    before = original.read_bytes()
    judge.REPEAT = 2
    execute_cell(judge, "judge-config")
    repeat = run_directory / judge.JUDGE_FILENAME
    run_judging(judge, run_directory, RepeatJudge())
    assert original.read_bytes() == before and repeat != original

    benchmark.main([str(run_directory), str(original), str(repeat)])
    report = json.loads((run_directory / "judge-benchmark.json").read_text())
    assert report["approved"] == 2 and report["common_resolved"] == 1
    assert report["resolved_reviews"] == {
        "assisted_human": 1,
        "blind_human": 1,
        "assistant_only": 1,
    }
    first, second = report["runs"]
    assert first["deferred"] == 0 and second["deferred"] == 1
    assert second["deferral_reasons"] == {"token_limit": 1}
    assert second["ratings"]["partial"] == second["ratings"]["uncertain"] == 1
    assert first["by_source"]["assisted_human"]["false_accepts"] == 1
    assert second["by_source"]["assisted_human"]["agreements"] == 1
    assert second["by_source"]["blind_human"]["missed_accurate"] == 1
    assert first["by_source"]["assistant_only"]["resolved_by_judge_and_reviewer"] == 1
    assert first["by_source"]["assistant_only"]["compared"] == 0
    [comparison] = report["repeatability"]
    assert comparison["compared"] == 1 and comparison["agreement_rate"] == 0
    assert comparison["deferral_changes"] == 1

    changed = json.loads(repeat.read_text())
    changed["contract"]["model_revision"] = "new"
    changed["contract_sha256"] = judging.digest_json(changed["contract"])
    repeat.write_text(json.dumps(changed))
    assert benchmark.benchmark(run_directory, [original, repeat])["repeatability"] == []


@pytest.mark.parametrize("error", ["copy", "incomplete", "wrong_predictions"])
def test_invalid_comparison_preserves_existing_report(judge, run_directory, error):
    run_judging(judge, run_directory, FakeJudge())
    path = run_directory / judge.JUDGE_FILENAME
    document = json.loads(path.read_text())
    if error == "incomplete":
        document["results"].pop()
    elif error == "wrong_predictions":
        document["predictions_sha256"] = "different"
    other = run_directory / "copy.json"
    other.write_text(json.dumps(document))
    previous = run_directory / "judge-benchmark.json"
    previous.write_text("saved")
    with pytest.raises(ValueError, match=r"independent|prefix|must match"):
        benchmark.main([str(run_directory), str(path), str(other)])
    assert previous.read_text() == "saved"
