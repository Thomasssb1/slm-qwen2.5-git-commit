"""Offline evaluation of saved validation runs and blinded review queues."""

import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from test_validation import data, report_for

with pytest.MonkeyPatch.context() as imports:
    imports.syspath_prepend(str(Path(__file__).parents[1] / "experiments/cuda"))
    import compare
    import evaluate as evaluation
    import review
    from blind_review import SELECTION_FILENAME, Session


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


def test_reference_diagnostics_and_semantic_metrics(run_directory, monkeypatch):
    p = run_directory / "validation.json"
    rep = json.loads(p.read_text())
    rep["predictions"][0].update(raw_output="Reference z", subject="Reference z")
    rep["predictions"][1].update(raw_output="`reference a`", errors=["markdown"])
    rep["predictions"][2].update(raw_output="Reference m", subject="Reference m")
    p.write_text(json.dumps(rep))
    data.save_predictions(rep, run_directory, run_id="fixture")
    cohorts = evaluation.evaluate(run_directory)["cohorts"]
    app = cohorts["approved_references"]
    assert (app["exact_matches"], app["exact_match_rate"], app["mean_edit_distance"]) == (
        1,
        0.5,
        1.5,
    )
    assert "exact_match_rate" not in cohorts["all_validation"]

    class Encoder:
        def __init__(self, model, *, device, revision, similarity_fn_name):
            assert (model, revision, device, similarity_fn_name) == (
                evaluation.EMBEDDING_MODEL,
                evaluation.EMBEDDING_REVISION,
                "cpu",
                "cosine",
            )

        encode = staticmethod(lambda texts: texts)

        def similarity_pairwise(self, cands, refs):
            assert cands == ["`reference a`", "Reference z"] and refs == [
                "Reference a",
                "Reference z",
            ]
            return SimpleNamespace(tolist=lambda: [-0.25, 0.75])

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=Encoder)
    )
    evaluation.main([str(run_directory), "--semantic"])
    saved = json.loads((run_directory / evaluation.SIMILARITY_FILENAME).read_text())
    assert saved["cosine_by_id"] == {"a": -0.25, "z": 0.75}
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    ev = evaluation.evaluate(run_directory)
    m = ev["semantic_similarity"]
    assert m["rows"] == 2 and m["mean_cosine"] == m["median_cosine"] == 0.25
    with pytest.raises(RuntimeError, match="sentence-transformers"):
        evaluation.evaluate(run_directory, semantic=True)
    monkeypatch.setattr(evaluation, "embed_subjects", lambda _: [-0.6, 0.3, 0.6])
    neg = evaluation.semantic_metrics(run_directory, [{"id": k} for k in "abc"], "d", compute=True)
    assert neg["mean_cosine"] == pytest.approx(0.1) and neg["median_cosine"] == 0.3

    scores = run_directory / evaluation.SIMILARITY_FILENAME
    for change in ("digest", "model", "missing", "invalid"):
        s = json.loads(json.dumps(saved))
        if change == "digest":
            s["predictions_sha256"] = "wrong"
        elif change == "model":
            s["revision"] = "wrong"
        elif change == "missing":
            s["cosine_by_id"].pop("a")
        else:
            s["cosine_by_id"]["z"] = 1.5
        scores.write_text(json.dumps(s))
        with pytest.raises(ValueError, match=r"Saved similarities|Invalid cosine"):
            evaluation.evaluate(run_directory)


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
    idx = table.schema.get_field_index("reference_subject")
    pq.write_table(table.set_column(idx, "reference_subject", pa.array(["changed"] * 3)), path)
    with pytest.raises(ValueError, match="differ from the validated report"):
        evaluation.evaluate(run_directory)
    assert not (run_directory / "evaluation.json").exists()


def test_blind_queue_validation_session_and_comparison(run_directory, monkeypatch, capsys):
    evaluation.main([str(run_directory), "--prepare-review"])
    qpath = run_directory / review.QUEUE_FILENAME
    tbl = pq.read_table(qpath)
    cols = {"id", "diff", "raw_output", "rating", "rationale", *review.CRITERIA, "decision"}
    assert tbl.schema.metadata is None and set(tbl.column_names) == cols
    q = tbl.to_pylist()
    assert len(q) == len({r["id"] for r in q}) == 2 and not ({r["id"] for r in q} & {"a", "z", "m"})
    assert all(tbl[k].null_count == 2 for k in cols - {"id", "diff", "raw_output"})
    before = qpath.read_bytes()
    assert evaluation.evaluate(run_directory, prepare_review=True)["blind_review"]["pending"] == 2
    assert qpath.read_bytes() == before

    for change in ("missing", "diff", "extra_column", "rating", "flags", "rationale", "uncertain"):
        rows = tbl.to_pylist()
        if change == "extra_column":
            pq.write_table(tbl.append_column("model", ["A", "A"]), qpath)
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
        with pytest.raises(ValueError, match=r"Blind review queue|Invalid blind review"):
            evaluation.evaluate(run_directory, prepare_review=True)
    qpath.write_bytes(before)

    orig = Session(run_directory)
    orig.rate("partial", 0.3)
    orig.pause(0.45)
    first, second = (r["id"] for r in orig.items)
    sel = run_directory / SELECTION_FILENAME
    sel.write_text(json.dumps([second]))
    s = Session(run_directory)
    assert s.items == [orig.items[1]] and s.scroll == 0
    s.pause(0.23)
    assert (
        Session(run_directory).scroll == 0.23
        and Session(run_directory, review_all=True).scroll == 0.45
    )
    s.rate("incorrect")
    assert (
        Session(run_directory).index is None
        and Session(run_directory, review_all=True).items[1]["rating"] == "incorrect"
    )
    s.undo()
    assert Session(run_directory, review_all=True).items == orig.items
    sel.write_text(json.dumps([first]))
    single, full = Session(run_directory), Session(run_directory, review_all=True)
    full.index = 1
    full.rate("incorrect")
    single.index = 0
    with pytest.raises(ValueError, match="changed in another window"):
        single.rate("accurate")
    for bad in ([], ["unknown"], [None], {}, [first, first]):
        sel.write_text(json.dumps(bad))
        with pytest.raises(ValueError, match="review selection"):
            Session(run_directory)
    sel.unlink()

    s = Session(run_directory)
    s.index = 0
    s.rate("uncertain", 0.8)
    assert s.undo() == 0.8 and not s.can_undo
    s.bookmark.write_text("corrupt")
    with pytest.raises(ValueError, match="listed rating"):
        s.rate("accept")
    items = Session(run_directory).items
    items[0].update(
        dict.fromkeys(review.CRITERIA, True), rating="accurate", rationale="Ok", decision="accept"
    )
    items[1]["rating"] = "uncertain"
    review.save_queue(run_directory, items)
    s3 = Session(run_directory)
    s3.index = 0
    with pytest.raises(ValueError, match="notebook"):
        s3.rate("partial")
    m = evaluation.evaluate(run_directory)["blind_review"]
    assert m["decisions"]["accept"] == 1 and m["hallucinations"] == 0 and m["resolved"] == 1
    approved, digest = evaluation.approved_predictions(run_directory)
    cal = review.blind_calibration([x | {"rating": "accurate"} for x in approved], digest, items)
    assert cal["compared"] == cal["agreements"] == 1

    def make_cand(*, identical=False, diff_cfg=False):
        d = run_directory / f"cand-{identical}-{diff_cfg}"
        d.mkdir()
        for n in (data.INPUT_FILENAME, data.REFERENCES_FILENAME):
            shutil.copyfile(run_directory / n, d / n)
        rep = json.loads((run_directory / "validation.json").read_text())
        for p in rep["predictions"]:
            if not identical:
                txt = f"New subject {p['id']}"
                p.update(raw_output=txt, subject=txt, errors=[], valid=True)
            if diff_cfg:
                p["generation_config"]["eos_token_id"] = 99
        (d / "validation.json").write_text(json.dumps(rep))
        data.save_predictions(rep, d, run_id="challenger")
        return d

    cand = make_cand()
    capsys.readouterr()
    compare.main([str(run_directory), str(cand), "--prepare-only"])
    assert json.loads(capsys.readouterr().out) == {"pairs": 2, "pending": 2, "identical": 0}
    [cpath] = cand.glob("comparison-*/pairs.parquet")
    pairs = pq.read_table(cpath).to_pylist()
    a1, a2 = ["a" if p["a"].startswith("New subject") else "b" for p in pairs]
    ans = iter(["bad", a1, "tie", "neither", a2, "q"])
    monkeypatch.setattr("builtins.input", lambda _: next(ans))
    assert compare.compare(run_directory, cand) == {"pairs": 2, "pending": 1, "identical": 0}
    assert all(t not in capsys.readouterr().out for t in ("Reference", "challenger", "fixture"))
    ans = iter([a2, "a" if a2 == "b" else "b", "tie"])
    res = compare.compare(run_directory, cand)
    assert res["accuracy"]["candidate"] == 2 and res["recognition"]["baseline"] == 1
    assert json.loads((cpath.parent / "comparison.json").read_text()) == res
    assert compare.compare(run_directory, make_cand(identical=True))["accuracy"]["tie"] == 2
    with pytest.raises(ValueError, match="distinct"):
        compare.compare(run_directory, run_directory)
    with pytest.raises(ValueError, match="Generation settings"):
        compare.compare(run_directory, make_cand(diff_cfg=True))
    for bad in ({"diff": "other"}, {"accuracy": "a"}):
        rows = pq.read_table(cpath).to_pylist()
        rows[0].update(bad)
        compare.save_parquet(cpath, rows, compare.SCHEMA)
        with pytest.raises(ValueError, match=r"paired predictions|incomplete comparison"):
            compare.compare(run_directory, cand, prepare_only=True)
    row = {"id": "x", "diff": "+c", "reference_subject": "Add c"}
    for field in ("id", "diff", "reference_subject", None):
        with pytest.raises(ValueError, match=r"must match|same nonempty"):
            compare.paired_evidence([row], [row | {field: "y"}] if field else [], "seed")
