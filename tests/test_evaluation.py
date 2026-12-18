"""Offline evaluation of saved validation runs and blinded review queues."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from test_validation import data, report_for

with pytest.MonkeyPatch.context() as imports:
    imports.syspath_prepend(str(Path(__file__).parents[1] / "experiments/cuda"))
    import evaluate as evaluation
    import review


@pytest.fixture
def run_directory(tmp_path):
    rows = [
        {"id": name, "subject": f"Reference {name}", "diff": f"+Change {name}"}
        for name in ("z", "a", "m")
    ]
    source, approved = tmp_path / "source.parquet", tmp_path / "approved.parquet"
    pq.write_table(pa.Table.from_pylist(rows), source)
    pq.write_table(pa.Table.from_pylist(rows[:2]), approved)
    data.prepare_validation(source, tmp_path, approved)
    report = report_for(tmp_path, rows)
    for row, seconds in zip(report["predictions"], (1.0, 2.0, 9.0), strict=True):
        row["generation_seconds"] = seconds
    report["predictions"][1].update(
        raw_output="`" + "x" * 73 + "`", subject=None, valid=False, errors=["too_long", "markdown"]
    )
    report["predictions"][2].update(
        diff_tokens=5000, diff_tokens_used=4096, diff_truncated=True, prompt_tokens=4200
    )
    (tmp_path / "validation.json").write_text(json.dumps(report))
    data.save_predictions(report, tmp_path, run_id="fixture")
    return tmp_path


def test_cli_writes_json_only_with_all_rows_and_approved_subset(run_directory, capsys):
    # A reserved file that would fail if evaluation tried to read it as Parquet.
    (run_directory / "test.parquet").write_bytes(b"Do not open")
    original = (run_directory / data.PREDICTIONS_FILENAME).read_bytes()
    files_before = set(run_directory.iterdir())
    evaluation.main([str(run_directory)])
    result = json.loads((run_directory / "evaluation.json").read_text())
    group = result["cohorts"]["all_validation"]
    assert group["rows"] == 3 and group["format_passes"] == 2
    assert group["format_pass_rate"] == pytest.approx(2 / 3)
    assert group["error_counts"] == {"markdown": 1, "too_long": 1}
    assert group["truncated_inputs"] == 1 and group["finish_reasons"] == {"eos": 3}
    assert group["generation_seconds"] == pytest.approx(
        {"min": 1, "median": 2, "p95": 8.3, "max": 9, "mean": 4, "total": 12}
    )
    approved = result["cohorts"]["approved_references"]
    assert approved["rows"] == 2 and approved["format_pass_rate"] == 0.5
    assert approved["generation_seconds"]["median"] == 1.5
    assert result["first_generation_seconds"] == 1
    assert "semantic_review" not in result
    assert result["predictions_sha256"] == data.file_sha256(
        run_directory / data.PREDICTIONS_FILENAME
    )
    assert set(run_directory.iterdir()) - files_before == {run_directory / "evaluation.json"}
    assert capsys.readouterr().out == f"Evaluation saved to {run_directory / 'evaluation.json'}\n"
    assert (run_directory / data.PREDICTIONS_FILENAME).read_bytes() == original


def test_reference_diagnostics_count_raw_characters_only_for_approved_predictions(run_directory):
    report_path = run_directory / "validation.json"
    report = json.loads(report_path.read_text())
    exact, invalid, unapproved = report["predictions"]
    exact.update(raw_output="Reference z", subject="Reference z")
    invalid.update(raw_output="`reference a`", errors=["markdown"])
    unapproved.update(raw_output="Reference m", subject="Reference m")
    report_path.write_text(json.dumps(report))
    data.save_predictions(report, run_directory, run_id="fixture")
    cohorts = evaluation.evaluate(run_directory)["cohorts"]
    approved = cohorts["approved_references"]
    assert approved["exact_matches"] == 1
    assert approved["exact_match_rate"] == 0.5
    assert approved["mean_edit_distance"] == 1.5  # Two backticks and a case change across two rows.
    assert "exact_match_rate" not in cohorts["all_validation"]


def test_semantic_metrics_pair_only_approved_raw_outputs_and_reload_offline(
    run_directory, monkeypatch
):
    class Encoder:
        def __init__(self, model, *, device, revision, similarity_fn_name):
            assert model == evaluation.EMBEDDING_MODEL and revision == evaluation.EMBEDDING_REVISION
            assert device == "cpu" and similarity_fn_name == "cosine"

        def encode(self, texts):
            return texts

        def similarity_pairwise(self, candidates, references):
            assert candidates == ["`" + "x" * 73 + "`", "Trim whitespace from names"]
            assert references == ["Reference a", "Reference z"]
            return SimpleNamespace(tolist=lambda: [-0.25, 0.75])

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=Encoder)
    )
    evaluation.main([str(run_directory), "--semantic"])
    path = run_directory / evaluation.SIMILARITY_FILENAME
    saved = json.loads(path.read_text())
    assert saved["cosine_by_id"] == {"a": -0.25, "z": 0.75}
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    report = evaluation.evaluate(run_directory)
    metrics = report["semantic_similarity"]
    assert metrics["rows"] == 2 and metrics["mean_cosine"] == metrics["median_cosine"] == 0.25
    assert saved["predictions_sha256"] == report["predictions_sha256"]
    with pytest.raises(RuntimeError, match="sentence-transformers"):
        evaluation.evaluate(run_directory, semantic=True)


def test_semantic_mean_and_median_include_negative_similarity(tmp_path, monkeypatch):
    approved = [{"id": name} for name in "abc"]
    monkeypatch.setattr(evaluation, "embed_subjects", lambda rows: [-0.6, 0.3, 0.6])
    metrics = evaluation.semantic_metrics(tmp_path, approved, "digest", compute=True)
    assert metrics["mean_cosine"] == pytest.approx(0.1)
    assert metrics["median_cosine"] == 0.3


@pytest.mark.parametrize("change", ["digest", "model", "missing", "invalid"])
def test_stale_or_invalid_semantic_results_cannot_replace_report(
    run_directory, monkeypatch, change
):
    monkeypatch.setattr(evaluation, "embed_subjects", lambda rows: [0.2, 0.8])
    evaluation.evaluate(run_directory, semantic=True)
    scores = run_directory / evaluation.SIMILARITY_FILENAME
    saved = json.loads(scores.read_text())
    if change == "digest":
        saved["predictions_sha256"] = "wrong"
    elif change == "model":
        saved["revision"] = "wrong"
    elif change == "missing":
        saved["cosine_by_id"].pop("a")
    else:
        saved["cosine_by_id"]["z"] = 1.5
    scores.write_text(json.dumps(saved))
    report = run_directory / "evaluation.json"
    before = report.read_bytes()
    with pytest.raises(ValueError, match=r"Saved similarities|Invalid cosine"):
        evaluation.evaluate(run_directory)
    assert report.read_bytes() == before


def test_unknown_reference_approval_is_unavailable_and_single_row_latency_is_defined(run_directory):
    source = run_directory / "source.parquet"
    rows = pq.read_table(source).to_pylist()[:1]
    pq.write_table(pa.Table.from_pylist(rows), source)
    data.prepare_validation(source, run_directory)
    report = report_for(run_directory, rows)
    (run_directory / "validation.json").write_text(json.dumps(report))
    data.save_predictions(report, run_directory, run_id="single")
    result = evaluation.evaluate(run_directory)
    empty = result["cohorts"]["approved_references"]
    assert empty["rows"] == 0 and empty["format_pass_rate"] is None
    assert empty["generation_seconds"] is None and empty["error_counts"] == {}
    assert empty["exact_matches"] == 0
    assert empty["exact_match_rate"] is empty["mean_edit_distance"] is None
    timing = result["cohorts"]["all_validation"]["generation_seconds"]
    assert timing["min"] == timing["median"] == timing["p95"] == timing["max"]
    with pytest.raises(ValueError, match="no approved validation references"):
        evaluation.evaluate(run_directory, prepare_review=True)
    with pytest.raises(ValueError, match="requires approved validation"):
        evaluation.evaluate(run_directory, semantic=True)
    assert not (run_directory / review.QUEUE_FILENAME).exists()


def test_changed_prediction_artifact_cannot_be_evaluated(run_directory):
    path = run_directory / data.PREDICTIONS_FILENAME
    table = pq.read_table(path)
    table = table.set_column(
        table.schema.get_field_index("reference_subject"),
        "reference_subject",
        pa.array(["changed"] * 3),
    )
    pq.write_table(table, path)
    with pytest.raises(ValueError, match="differ from the validated report"):
        evaluation.evaluate(run_directory)
    assert not (run_directory / "evaluation.json").exists()


def test_prepare_review_exposes_only_approved_raw_evidence_and_empty_answers(run_directory):
    evaluation.main([str(run_directory), "--prepare-review"])
    path = run_directory / review.QUEUE_FILENAME
    table = pq.read_table(path)
    assert table.schema.metadata is None
    assert set(table.column_names) == {
        "id",
        "diff",
        "raw_output",
        "rating",
        "rationale",
        "faithfulness",
        "coverage",
        "specificity",
        "concision",
        "action_accuracy",
        "decision",
    }
    queue = table.to_pylist()
    assert len(queue) == 2
    assert len({row["id"] for row in queue}) == 2
    assert not {row["id"] for row in queue} & {"a", "z", "m"}
    assert {row["diff"]: row["raw_output"] for row in queue} == {
        "+Change z": "Trim whitespace from names",
        "+Change a": "`" + "x" * 73 + "`",
    }
    for name in set(table.column_names) - {"id", "diff", "raw_output"}:
        assert table[name].null_count == 2
    before = path.read_bytes()
    assert evaluation.evaluate(run_directory, prepare_review=True)["blind_review"]["pending"] == 2
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "change",
    ["digest", "missing", "diff", "extra_column", "rating", "flags", "rationale", "uncertain"],
)
def test_bad_queue_cannot_replace_review_progress_or_scores(run_directory, change):
    evaluation.evaluate(run_directory, prepare_review=True)
    path = run_directory / review.QUEUE_FILENAME
    table = pq.read_table(path)
    rows = table.to_pylist()
    if change == "digest":
        predictions = run_directory / data.PREDICTIONS_FILENAME
        original = pq.read_table(predictions)
        metadata = original.schema.metadata | {b"changed": b"yes"}
        pq.write_table(original.replace_schema_metadata(metadata), predictions)
    elif change == "extra_column":
        pq.write_table(table.append_column("model", ["A", "A"]), path)
    else:
        if change == "missing":
            rows.pop()
        elif change == "diff":
            rows[0]["diff"] = "+other"
        elif change == "rating":
            rows[0]["rating"] = "unknown"
        elif change == "rationale":
            rows[0].update(rating="uncertain", rationale=" ")
        elif change == "uncertain":
            rows[0].update(rating="uncertain", rationale="Need context", decision="accept")
        else:
            rows[0].update(rating="accurate", rationale="Evidence", decision="accept")
        review.save_queue(run_directory, rows)
    saved = path.read_bytes()
    scores = (run_directory / "evaluation.json").read_bytes()
    with pytest.raises(ValueError, match=r"Blind review queue|Invalid blind review"):
        evaluation.evaluate(run_directory, prepare_review=True)
    assert path.read_bytes() == saved
    assert (run_directory / "evaluation.json").read_bytes() == scores
