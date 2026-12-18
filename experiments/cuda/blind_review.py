"""Review one saved commit subject at a time, without a notebook or a server."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import review
from cuda_runner.artifacts import RUNS_DIRECTORY, write_json
from evaluate import approved_predictions

SELECTION_FILENAME = "blind-review-selection.json"


class Session:
    def __init__(self, directory: Path, *, review_all: bool = False):
        self.directory = directory
        self._approved, self._digest = approved_predictions(directory)
        self._queue = self._read()
        self.items = self._queue.copy()
        self.bookmark = directory / "blind-review-position.json"
        selection = directory / SELECTION_FILENAME
        if not review_all and selection.exists():
            ids = json.loads(selection.read_text(encoding="utf-8"))
            by_id = {row["id"]: row for row in self._queue}
            if (
                not isinstance(ids, list)
                or not ids
                or not all(isinstance(key, str) and key in by_id for key in ids)
                or len(set(ids)) != len(ids)
            ):
                raise ValueError("The review selection must contain unique IDs from this queue.")
            self.items = [by_id[key] for key in ids]
            self.bookmark = directory / "blind-review-selection-position.json"
        self._history: list[tuple[int, str | None, float]] = []
        self.index = self._pending(0)
        self.scroll = 0.0
        if self.bookmark.exists():
            try:
                saved = json.loads(self.bookmark.read_text(encoding="utf-8"))
                for i, item in enumerate(self.items):
                    if item["id"] == saved["id"] and item["rating"] is None:
                        self.scroll = min(1.0, max(0.0, float(saved["scroll"])))
                        self.index = i
                        break
            except (ValueError, TypeError, KeyError):
                # A bookmark is disposable. Ratings live only in the validated queue.
                pass

    def _read(self):
        return review.review_queue(self.directory, self._approved, self._digest)

    def _pending(self, start):
        for offset in range(len(self.items)):
            i = (start + offset) % len(self.items)
            if self.items[i]["rating"] is None:
                return i
        return None

    @property
    def can_undo(self):
        return bool(self._history)

    def pause(self, scroll):
        if self.index is not None:
            write_json(self.bookmark, {"id": self.items[self.index]["id"], "scroll": scroll})

    def later(self):
        self.index = self._pending(self.index + 1)

    def _save(self, index, rating):
        if not review.rating_only(self.items[index]):
            raise ValueError("This item has a detailed notebook review. Edit it in the notebook.")
        if not (self.directory / review.QUEUE_FILENAME).exists() or self._read() != self._queue:
            raise ValueError(
                "The queue changed in another window. Reopen to load the latest ratings."
            )
        # Display order can differ from the full prediction-bound order on disk.
        item = self.items[index] | {"rating": rating}
        changed = [item if row["id"] == item["id"] else row for row in self._queue]
        review.save_queue(self.directory, changed)
        self._queue = changed
        self.items[index] = item

    def rate(self, rating: str, scroll: float = 0.0):
        if rating not in review.RUBRIC:
            raise ValueError("Choose a listed rating.")
        i = self.index
        if i is None:
            return
        previous = self.items[i]["rating"]
        if rating != previous:
            self._save(i, rating)
            self._history.append((i, previous, scroll))
        self.later()

    def undo(self):
        index, previous, scroll = self._history[-1]
        self._save(index, previous)
        self._history.pop()
        self.index = index
        return scroll


def main():
    import tkinter as tk
    from tkinter import filedialog, messagebox

    from review_window import ReviewWindow

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path, nargs="?")
    parser.add_argument(
        "--all", action="store_true", help="Review the full queue even if a selection exists."
    )
    args = parser.parse_args()
    directory = args.run_directory
    root = tk.Tk()
    root.withdraw()
    if directory is None:
        candidates = list(RUNS_DIRECTORY.glob(f"*/*/{review.QUEUE_FILENAME}"))
        if len(candidates) == 1:
            directory = candidates[0].parent
        else:
            folder = filedialog.askdirectory(
                title="Choose a validation run", initialdir=RUNS_DIRECTORY, parent=root
            )
            if not folder:
                return
            directory = Path(folder)
    try:
        ReviewWindow(root, Session(directory, review_all=args.all))
    except (ValueError, OSError, KeyError) as error:
        messagebox.showerror("Cannot open blind review", str(error), parent=root)
        return
    root.deiconify()
    root.mainloop()


if __name__ == "__main__":
    main()
