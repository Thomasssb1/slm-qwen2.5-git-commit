"""Blinded, resumable comparisons of saved runs on the same evidence."""

import json
import shutil
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from test_evaluation import run_directory as run_directory
from test_validation import data

with pytest.MonkeyPatch.context() as imports:
    imports.syspath_prepend(str(Path(__file__).parents[1] / "experiments/cuda"))
    import compare


def candidate_run(baseline, *, identical=False, different_config=False):
    directory = baseline / "candidate"
    directory.mkdir()
    for name in (data.INPUT_FILENAME, data.REFERENCES_FILENAME):
        shutil.copyfile(baseline / name, directory / name)
    report = json.loads((baseline / "validation.json").read_text())
    for prediction in report["predictions"]:
        if not identical:
            subject = f"New subject {prediction['id']}"
            prediction.update(raw_output=subject, subject=subject, errors=[], valid=True)
        if different_config:
            prediction["generation_config"]["eos_token_id"] = 99
    (directory / "validation.json").write_text(json.dumps(report))
    data.save_predictions(report, directory, run_id="challenger")
    return directory


def test_pair_votes_resume_blind_and_unmask_only_after_every_decision(
    run_directory, monkeypatch, capsys
):
    candidate = candidate_run(run_directory)
    compare.main([str(run_directory), str(candidate), "--prepare-only"])
    assert json.loads(capsys.readouterr().out) == {"pairs": 2, "pending": 2, "identical": 0}
    [path] = candidate.glob("comparison-*/pairs.parquet")
    table = pq.read_table(path)
    assert not table.schema.metadata
    assert set(table.column_names) == {
        "id",
        "diff",
        "a",
        "b",
        "accuracy",
        "recognition",
        "preference",
    }
    pairs = table.to_pylist()
    assert {p["diff"] for p in pairs} == {"+Change a", "+Change z"}
    assert any("`" in p["a"] + p["b"] for p in pairs)
    first, second = ["a" if pair["a"].startswith("New subject") else "b" for pair in pairs]
    answers = iter(["invalid", first, "tie", "neither", second, "q"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    assert compare.compare(run_directory, candidate) == {"pairs": 2, "pending": 1, "identical": 0}
    assert not (path.parent / "comparison.json").exists()
    assert pq.read_table(path)["accuracy"].to_pylist() == [first, None]
    output = capsys.readouterr().out
    assert all(label not in output for label in ("Reference", "challenger", "fixture"))
    answers = iter([second, "a" if second == "b" else "b", "tie"])
    result = compare.compare(run_directory, candidate)
    assert result["accuracy"]["candidate"] == 2
    assert result["recognition"]["baseline"] == result["recognition"]["tie"] == 1
    assert result["preference"]["neither"] == result["preference"]["tie"] == 1
    assert result["candidate"]["run_id"] == "challenger"
    assert json.loads((path.parent / "comparison.json").read_text()) == result


def test_identical_raw_outputs_are_ties_without_prompting(run_directory):
    candidate = candidate_run(run_directory, identical=True)
    result = compare.compare(run_directory, candidate)
    assert result["identical"] == result["accuracy"]["tie"] == result["preference"]["tie"] == 2


@pytest.mark.parametrize("change", ["diff", "votes"])
def test_comparison_rejects_changed_evidence_or_partial_votes(run_directory, change):
    candidate = candidate_run(run_directory)
    compare.compare(run_directory, candidate, prepare_only=True)
    [path] = candidate.glob("comparison-*/pairs.parquet")
    rows = pq.read_table(path).to_pylist()
    rows[0].update({"diff": "different"} if change == "diff" else {"accuracy": "a"})
    compare.save_parquet(path, rows, compare.SCHEMA)
    with pytest.raises(ValueError, match=r"paired predictions|incomplete comparison"):
        compare.compare(run_directory, candidate, prepare_only=True)
    assert not (path.parent / "comparison.json").exists()


def test_comparison_requires_distinct_predictions_with_matching_decoding_settings(run_directory):
    with pytest.raises(ValueError, match="distinct"):
        compare.compare(run_directory, run_directory)
    with pytest.raises(ValueError, match="Generation settings"):
        compare.compare(run_directory, candidate_run(run_directory, different_config=True))


@pytest.mark.parametrize("field", ["id", "diff", "reference_subject", None])
def test_different_or_missing_approved_evidence_cannot_be_paired(field):
    row = {"id": "example", "diff": "+change", "reference_subject": "Add change"}
    other = [row | {field: "other"}] if field else []
    with pytest.raises(ValueError, match=r"must match|same nonempty"):
        compare.paired_evidence([row], other, "seed")
