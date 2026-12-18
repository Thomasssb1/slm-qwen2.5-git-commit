"""Interactive desktop blind review of saved commit subjects, one at a time."""

from __future__ import annotations

import argparse
import json
from itertools import groupby
from pathlib import Path
from time import monotonic

import review
from cuda_runner.artifacts import RUNS_DIRECTORY, write_json
from evaluate import approved_predictions

SELECTION_FILENAME = "blind-review-selection.json"
PALETTE = {
    "accurate": ("#def3ec", "#0b604e"),
    "partial": ("#fff0d5", "#805017"),
    "incorrect": ("#fbe5e9", "#9b3248"),
    "uncertain": ("#eaeef7", "#3e5072"),
}
TAGS = (
    ("file", "#dfe6f2", "#192b41"),
    ("meta", "#eef2fa", "#50638c"),
    ("added", "#e0f5eb", "#105d41"),
    ("removed", "#fde7eb", "#90354a"),
    ("match", "#ffdc70", "#192b41"),
)


class Session:
    def __init__(self, directory: Path, *, review_all: bool = False):
        self.directory = directory
        self._approved, self._digest = approved_predictions(directory)
        self._queue = review.review_queue(directory, self._approved, self._digest)
        self.items, self.bookmark = self._queue.copy(), directory / "blind-review-position.json"
        if not review_all and (sel := directory / SELECTION_FILENAME).exists():
            ids = json.loads(sel.read_text(encoding="utf-8"))
            by_id = {r["id"]: r for r in self._queue}
            ok = isinstance(ids, list) and ids and len(set(ids)) == len(ids)
            if not ok or not all(isinstance(k, str) and k in by_id for k in ids):
                raise ValueError("The review selection must contain unique IDs from this queue.")
            self.items = [by_id[k] for k in ids]
            self.bookmark = directory / "blind-review-selection-position.json"
        self._history: list[tuple[int, str | None, float]] = []
        self.index, self.scroll = self._pending(0), 0.0
        if self.bookmark.exists():
            try:
                sv = json.loads(self.bookmark.read_text(encoding="utf-8"))
                for i, it in enumerate(self.items):
                    if it["id"] == sv["id"] and it["rating"] is None:
                        self.index, self.scroll = i, min(1.0, max(0.0, float(sv["scroll"])))
                        break
            except (ValueError, TypeError, KeyError):
                pass

    def _pending(self, start: int) -> int | None:
        n = len(self.items)
        seq = ((start + k) % n for k in range(n))
        return next((i for i in seq if self.items[i]["rating"] is None), None)

    @property
    def can_undo(self) -> bool:
        return bool(self._history)

    def pause(self, scroll: float) -> None:
        if self.index is not None:
            write_json(self.bookmark, {"id": self.items[self.index]["id"], "scroll": scroll})

    def later(self) -> None:
        self.index = self._pending(self.index + 1)

    def _save(self, index: int, rating: str | None) -> None:
        if not review.rating_only(self.items[index]):
            raise ValueError("This item has a detailed notebook review. Edit it in the notebook.")
        qp = self.directory / review.QUEUE_FILENAME
        fresh = qp.exists() and review.review_queue(self.directory, self._approved, self._digest)
        if fresh != self._queue:
            raise ValueError("The queue changed in another window. Reopen to load the latest.")
        item = self.items[index] | {"rating": rating}
        changed = [item if r["id"] == item["id"] else r for r in self._queue]
        review.save_queue(self.directory, changed)
        self._queue, self.items[index] = changed, item

    def rate(self, rating: str, scroll: float = 0.0) -> None:
        if rating not in review.RUBRIC:
            raise ValueError("Choose a listed rating.")
        if (i := self.index) is None:
            return
        if rating != (prev := self.items[i]["rating"]):
            self._save(i, rating)
            self._history.append((i, prev, scroll))
        self.later()

    def undo(self) -> float:
        idx, prev, scroll = self._history[-1]
        self._save(idx, prev)
        self._history.pop()
        self.index = idx
        return scroll


def _tag(ln: str) -> str:
    if ln.startswith("diff --git "):
        return "file"
    if ln.startswith(("@@", "index ", "--- ", "+++ ")):
        return "meta"
    return "added" if ln.startswith("+") else "removed" if ln.startswith("-") else "context"


class ReviewWindow:
    def __init__(self, root, session: Session):
        import tkinter as tk
        from tkinter import font, messagebox, ttk

        self.mb, self.root, self.session, self.last = messagebox, root, session, 0.0
        w, h = min(root.winfo_screenwidth() - 40, 1350), min(root.winfo_screenheight() - 90, 845)
        root.title(f"Blind review · {len(session.items)} commit subjects")
        root.configure(bg="#f3f5f9")
        root.geometry(f"{w}x{h}")
        root.minsize(880, 630)
        root.protocol("WM_DELETE_WINDOW", self.close)
        opt = {"*Label.anchor": "w", "*Label.justify": "left", "*Button.relief": "flat"}
        opt |= {"*Button.bd": 0, "*Button.cursor": "hand2", "*Button.padX": 10, "*Button.padY": 6}
        for k, v in opt.items():
            root.option_add(k, v)
        ttk.Style(root).theme_use("clam")

        def put(widget, side=None, fill=None, expand=False, **pk):
            widget.pack(side=side, fill=fill, expand=expand, **pk)
            return widget

        bg0, fg0, acc, ui = "#f3f5f9", "#526478", "#4944ae", ("Segoe UI", 10, "bold")
        bar = put(tk.Frame(root, bg="#fff", padx=14, pady=8), fill="x")
        put(tk.Label(bar, text="Blind review", font=("Segoe UI", 13, "bold"), bg="#fff"), "left")
        put(tk.Button(bar, text="Pause & close", command=self.close, bg=bg0), "right")
        self.jump = put(ttk.Combobox(bar, state="readonly", width=18), "right", padx=8)
        self.jump.bind("<<ComboboxSelected>>", self._on_jump)
        self.progress = put(ttk.Progressbar(bar, length=130, maximum=len(session.items)), "right")
        self.count = put(tk.Label(bar, font=ui, bg="#fff"), "right", padx=8)

        lbl = put(tk.Label(root, font=("Segoe UI", 14, "bold"), bg=bg0), fill="x", padx=16, pady=8)
        lbl.bind("<Configure>", lambda e: lbl.configure(wraplength=max(1, e.width - 4)))
        self.subject = lbl
        foot = put(tk.Frame(root, bg=bg0), "bottom", "x", padx=16, pady=6)
        self.status = put(tk.Label(foot, bg=bg0, fg=fg0), "left")
        ub = tk.Button(foot, text="Undo Ctrl+Z", command=self.undo_vote, bg=bg0, fg=acc)
        self.undo = put(ub, "right")

        body = put(tk.Frame(root, bg=bg0), fill="both", expand=True, padx=16)
        rail = put(tk.Frame(body, bg="#fff", padx=12, pady=12), "right", "y", padx=(10, 0))
        self.hint = put(tk.Label(rail, bg="#fff", fg=fg0, wraplength=200), fill="x")
        self.choices = {}
        for n, r in enumerate(review.RUBRIC, 1):
            bg, fg = PALETTE[r]
            b = tk.Button(rail, text=f"{n}  {r.capitalize()}", bg=bg, fg=fg, anchor="w", font=ui)
            b.configure(command=lambda r=r: self.rate(r))
            self.choices[r] = put(b, fill="x", pady=3)
            root.bind(f"<KeyRelease-{n}>", lambda e, r=r: self.rate(r, e))
        sb = tk.Button(rail, text="S  Later", command=self.later, bg=bg0, fg=acc, anchor="w")
        self.skip = put(sb, fill="x", pady=4)
        self.verdict = put(tk.Label(rail, bg="#fff", fg=acc, font=ui), fill="x")
        defs = "\n\n".join(f"{k.capitalize()}\n{v}" for k, v in review.RUBRIC.items())
        gmsg = f"Judge the subject as written.\n\n{defs}"
        gb = tk.Button(rail, text="Rating guide", bg=bg0, fg=acc)
        gb.configure(command=lambda: messagebox.showinfo("Rating guide", gmsg, parent=root))
        put(gb, "bottom", "x")

        pane = put(tk.Frame(body, bg="#fff"), fill="both", expand=True)
        tools = put(tk.Frame(pane, bg="#fff", padx=8, pady=6), fill="x")
        self.files = put(ttk.Combobox(tools, state="readonly", width=16), "left", "x", True)
        self.files.bind("<<ComboboxSelected>>", self._go_file)
        self.delta = put(tk.Label(tools, bg="#fff", fg=fg0), "left", padx=8)
        self.wrap = tk.BooleanVar(value=True)
        wkw = {"text": "Wrap", "variable": self.wrap, "bg": "#fff"}
        wkw["command"] = lambda: self.diff.configure(wrap="char" if self.wrap.get() else "none")
        put(tk.Checkbutton(tools, **wkw), "left")
        self.query = put(ttk.Entry(tools, width=18, font=("Consolas", 10)), "left", padx=(8, 4))
        self.query.bind("<Return>", self.find_next)
        put(tk.Button(tools, text="Find", command=self.find_next, bg=bg0), "left")

        vb = put(ttk.Scrollbar(pane), "right", "y")
        hb = put(ttk.Scrollbar(pane, orient="horizontal"), "bottom", "x")
        tab = font.Font(family="Consolas", size=11).measure("    ")
        tkw = {"wrap": "char", "font": ("Consolas", 11), "relief": "flat", "bg": "#fbfcfe"}
        tkw |= {"padx": 10, "pady": 8, "tabs": tab}
        tkw |= {"yscrollcommand": vb.set, "xscrollcommand": hb.set}
        self.diff = put(tk.Text(pane, **tkw), fill="both", expand=True)
        vb.configure(command=self.diff.yview)
        hb.configure(command=self.diff.xview)
        for tag, bg, fg in TAGS:
            self.diff.tag_configure(tag, background=bg, foreground=fg)
        self.diff.tag_raise("sel")
        self.diff.bind("<space>", lambda _: self.diff.yview_scroll(1, "pages"))
        root.bind("<KeyRelease-s>", self.later)
        root.bind("<Control-z>", self.undo_vote)
        root.bind("<Control-w>", lambda _: self.close())
        root.bind("<Control-f>", self._on_find)
        root.bind("<Escape>", self._on_esc)
        self.show(scroll=session.scroll)

    def _on_jump(self, _e=None):
        self.session.index = self.jump.current()
        self.show()

    def _on_find(self, _e=None):
        self.query.focus_set()
        self.query.select_range(0, "end")
        return "break"

    def _on_esc(self, _e=None):
        self.diff.tag_remove("match", "1.0", "end")
        self.diff.focus_set()

    def _go_file(self, _e=None):
        pos = f"{self.locs[self.files.current()] + 1}.0"
        self.diff.yview(pos)
        self.diff.mark_set("insert", pos)
        self.diff.focus_set()

    def find_next(self, _e=None):
        term = self.query.get()
        self.diff.tag_remove("match", "1.0", "end")
        if term and (pos := self.diff.search(term, "insert", nocase=True)):
            end = f"{pos}+{len(term)}c"
            self.diff.tag_add("match", pos, end)
            self.diff.see(pos)
            self.diff.mark_set("insert", end)
        elif term:
            self.status.configure(text=f"No match for {term!r}")

    def show(self, message="Each rating saves locally. Close anytime.", scroll=0.0):
        self.diff.tag_remove("match", "1.0", "end")
        s = self.session
        count = sum(r["rating"] is not None for r in s.items)
        self.count.configure(text=f"{count}/{len(s.items)} rated")
        self.progress.configure(value=count)
        self.status.configure(text=message)
        self.undo.configure(state="normal" if s.can_undo else "disabled")
        vals = [f"#{n:02} {(r['rating'] or 'unrated').title()}" for n, r in enumerate(s.items, 1)]
        self.jump.configure(values=vals)
        item = None if s.index is None else s.items[s.index]
        ok = item is not None and review.rating_only(item)
        if item is None:
            unc = sum(r["rating"] == "uncertain" for r in s.items)
            self.jump.set("Revisit an item")
            subj = f"All {count} subjects rated. {unc} uncertain."
            hint, verd = "Revisit above or close.", ""
            diff = "Your ratings are saved. Revisit any item above or close this window."
        else:
            self.jump.current(s.index)
            subj, diff = item["raw_output"] or "(Empty subject)", item["diff"]
            hint = "Press 1-4 to save & advance." if ok else "Edit in notebook."
            verd = f"Rating: {item['rating']}" if item["rating"] else ""
            self.skip.configure(text="S  Resume" if item["rating"] else "S  Later")
        self.subject.configure(text=subj)
        self.hint.configure(text=hint)
        self.verdict.configure(text=verd)
        for b in self.choices.values():
            b.configure(state="normal" if ok else "disabled")
        self.diff.configure(state="normal")
        self.diff.delete("1.0", "end")
        lines = diff.splitlines(keepends=True)
        self.locs = [i for i, ln in enumerate(lines) if ln.startswith("diff --git ")]
        files = [lines[i].rstrip().split(" b/", 1)[-1] for i in self.locs]
        self.files.configure(values=files)
        flbl = f"{len(files)} files" if len(files) > 1 else (files[0] if files else "Full diff")
        self.files.set(flbl)
        add = rem = 0
        for st, grp in groupby(lines, _tag):
            chunk = list(grp)
            add += len(chunk) if st == "added" else 0
            rem += len(chunk) if st == "removed" else 0
            self.diff.insert("end", "".join(chunk), st)
        self.delta.configure(text=f"+{add}  -{rem}")
        self.diff.mark_set("insert", "1.0")
        self.diff.xview_moveto(0)
        self.diff.configure(state="disabled")
        if item is not None:
            self.root.after_idle(lambda: self.diff.yview_moveto(scroll))
            self.diff.focus_set()
            self.last = monotonic()

    def _ready(self, e) -> bool:
        ok = self.session.index is not None and (e is None or e.widget is not self.query)
        return ok and monotonic() - self.last > 0.35

    def _run(self, fn, title: str, msg: str):
        try:
            scroll = fn()
        except (ValueError, OSError) as err:
            self.mb.showerror(title, str(err), parent=self.root)
            return
        self.show(msg, scroll if isinstance(scroll, float) else 0.0)

    def rate(self, rating: str, event=None):
        if self._ready(event):
            sc = self.diff.yview()[0]
            msg = f"Saved · {rating.capitalize()}"
            self._run(lambda: self.session.rate(rating, sc), "Rating not saved", msg)

    def later(self, event=None):
        if self._ready(event):
            old = self.session.index
            self.session.later()
            if old == self.session.index:
                self.status.configure(text="Last unrated item. Pause to return later.")
            else:
                msg = "Previous rating kept." if self.session.items[old]["rating"] else "Skipped."
                self.show(msg)

    def undo_vote(self, event=None):
        if self.session.can_undo and (event is None or event.widget is not self.query):
            self._run(self.session.undo, "Cannot undo", "Last rating undone.")

    def close(self):
        try:
            self.session.pause(self.diff.yview()[0])
        except OSError as err:
            ask = self.mb.askyesno
            if not ask("Bookmark not saved", f"{err}\n\nClose anyway?", parent=self.root):
                return
        self.root.destroy()


def main():
    import tkinter as tk
    from tkinter import filedialog, messagebox

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_directory", type=Path, nargs="?")
    p.add_argument("--all", action="store_true")
    args = p.parse_args()
    root = tk.Tk()
    root.withdraw()
    directory = args.run_directory
    if directory is None:
        cands = list(RUNS_DIRECTORY.glob(f"*/*/{review.QUEUE_FILENAME}"))
        if len(cands) == 1:
            directory = cands[0].parent
        else:
            kw = {"title": "Choose a validation run", "initialdir": RUNS_DIRECTORY, "parent": root}
            if not (pick := filedialog.askdirectory(**kw)):
                return
            directory = Path(pick)
    try:
        ReviewWindow(root, Session(directory, review_all=args.all))
    except (ValueError, OSError, KeyError) as err:
        messagebox.showerror("Cannot open blind review", str(err), parent=root)
        return
    root.deiconify()
    root.mainloop()


if __name__ == "__main__":
    main()
