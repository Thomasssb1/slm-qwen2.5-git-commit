"""Exercise the desktop review workflow against real saved predictions."""

import json
from pathlib import Path

import pytest

from test_evaluation import evaluation, review
from test_evaluation import run_directory as run_directory

with pytest.MonkeyPatch.context() as imports:
    imports.syspath_prepend(str(Path(__file__).parents[1] / "experiments/cuda"))
    from blind_review import SELECTION_FILENAME, Session


def test_selected_review_saves_and_undoes_only_the_visible_case(run_directory):
    original = Session(run_directory)
    original.rate("partial")
    original.pause(0.45)
    selected_id = original.items[1]["id"]
    (run_directory / SELECTION_FILENAME).write_text(json.dumps([selected_id]))
    session = Session(run_directory)
    assert session.items == [original.items[1]] and session.scroll == 0
    session.pause(0.23)
    assert Session(run_directory).scroll == 0.23
    assert Session(run_directory, review_all=True).scroll == 0.45
    session.rate("incorrect")
    assert Session(run_directory).index is None
    full = Session(run_directory, review_all=True)
    assert full.items == [original.items[0], original.items[1] | {"rating": "incorrect"}]
    session.undo()
    assert Session(run_directory, review_all=True).items == original.items


def test_selection_order_survives_reopening_and_detects_edits_outside_it(run_directory):
    full = Session(run_directory)
    first, second = (row["id"] for row in full.items)
    selection = run_directory / SELECTION_FILENAME
    selection.write_text(json.dumps([second, first]))
    session = Session(run_directory)
    session.rate("accurate")
    resumed = Session(run_directory)
    assert [row["id"] for row in resumed.items] == [second, first]
    assert resumed.index == 1
    selection.write_text(json.dumps([first]))
    single = Session(run_directory)
    full = Session(run_directory, review_all=True)
    full.index = 1
    full.rate("incorrect")
    with pytest.raises(ValueError, match="changed in another window"):
        single.rate("partial")
    assert Session(run_directory, review_all=True).items == full.items


@pytest.mark.parametrize("invalid", [[], ["unknown"], [None], {}, "duplicate"])
def test_invalid_selection_cannot_replace_the_full_queue(run_directory, invalid):
    original = Session(run_directory)
    if invalid == "duplicate":
        invalid = [original.items[0]["id"]] * 2
    (run_directory / SELECTION_FILENAME).write_text(json.dumps(invalid))
    with pytest.raises(ValueError, match="review selection"):
        Session(run_directory)
    assert Session(run_directory, review_all=True).items == original.items


def test_later_and_close_restore_the_unrated_item_and_scroll(run_directory):
    session = Session(run_directory)
    session.later()
    session.pause(0.42)
    resumed = Session(run_directory)
    assert (resumed.index, resumed.scroll) == (1, 0.42)
    assert all(row["rating"] is None for row in resumed.items)

    resumed.rate("partial")
    assert resumed.index == 0
    # A saved vote survives even if the program exits without updating the bookmark.
    reopened = Session(run_directory)
    assert (reopened.index, reopened.scroll) == (0, 0.0)
    assert reopened.items[1]["rating"] == "partial"
    reopened.bookmark.write_text("interrupted")
    assert Session(run_directory).items == reopened.items


def test_overall_ratings_feed_calibration_without_inventing_detailed_answers(run_directory):
    session = Session(run_directory)
    session.rate("accurate")
    session.rate("uncertain")
    assert Session(run_directory).index is None
    metrics = evaluation.evaluate(run_directory)["blind_review"]
    assert metrics["pending"] == 0 and metrics["resolved"] == 1
    assert metrics["correct"] == 1 and metrics["correctness_rate"] is None
    assert metrics["hallucinations"] is None
    assert sum(metrics["decisions"].values()) == 0
    for check in metrics["criteria"].values():
        assert check["unknown"] == 2 and check["pass_rate"] is None

    approved, digest = evaluation.approved_predictions(run_directory)
    judgments = [row | {"rating": "accurate"} for row in approved]
    result = review.blind_calibration(judgments, digest, session.items)
    assert result["compared"] == result["agreements"] == 1
    assert all(check["compared"] == 0 for check in result["criteria"].values())


def test_revise_and_undo_restore_previous_ratings_on_disk(run_directory):
    session = Session(run_directory)
    session.rate("partial", 0.3)
    session.index = 0
    session.rate("incorrect", 0.8)
    assert Session(run_directory).items[0]["rating"] == "incorrect"
    assert session.undo() == 0.8 and session.index == 0
    assert Session(run_directory).items[0]["rating"] == "partial"
    assert session.undo() == 0.3 and not session.can_undo
    assert Session(run_directory).items[0]["rating"] is None


def test_stale_windows_cannot_overwrite_ratings_or_advance(run_directory):
    session = Session(run_directory)
    other = Session(run_directory)
    other.rate("incorrect")
    with pytest.raises(ValueError, match="changed in another window"):
        session.rate("accurate")
    assert session.index == 0 and not session.can_undo
    assert Session(run_directory).items == other.items


def test_invalid_or_failed_vote_keeps_the_last_saved_queue(run_directory):
    session = Session(run_directory)
    session.rate("accurate")
    with pytest.raises(ValueError, match="listed rating"):
        session.rate("accept")
    (run_directory / review.QUEUE_FILENAME).with_suffix(".tmp").mkdir()
    with pytest.raises(OSError):
        session.rate("partial")
    assert session.index == 1 and session.items[1]["rating"] is None
    assert Session(run_directory).items == session.items


def test_desktop_preserves_detailed_notebook_reviews(run_directory):
    items = Session(run_directory).items
    items[0].update(rating="accurate", rationale="Matches the change", decision="accept")
    items[0].update(dict.fromkeys(review.CRITERIA, True))
    review.save_queue(run_directory, items)
    session = Session(run_directory)
    assert session.index == 1
    session.rate("incorrect")
    session.index = 0
    with pytest.raises(ValueError, match="notebook"):
        session.rate("partial")
    assert Session(run_directory).items[0] == items[0]
    metrics = evaluation.evaluate(run_directory)["blind_review"]
    assert metrics["decisions"]["accept"] == 1
    assert metrics["hallucinations"] == 0
    assert metrics["criteria"]["faithfulness"]["unknown"] == 1
