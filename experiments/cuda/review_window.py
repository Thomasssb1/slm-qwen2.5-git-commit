"""Desktop controls for the blind review queue. Only render blinded evidence."""

from __future__ import annotations

import tkinter as tk
from itertools import groupby
from time import monotonic
from tkinter import font, messagebox, ttk

from review import RUBRIC, rating_only

INK = "#192b41"
MUTED = "#526478"
ACCENT = "#4944ae"
PAPER = "#f3f5f9"
LINE = "#d8dfea"
WHITE = "#ffffff"
UI = "Segoe UI"
CODE = "Consolas"


def line_style(line):
    if line.startswith("diff --git "):
        return "file"
    if line.startswith(("@@", "index ", "--- ", "+++ ")):
        return "meta"
    if line.startswith("+"):
        return "added"
    if line.startswith("-"):
        return "removed"
    return "context"


def label(parent, text="", size=10, *, bold=False, color=INK, **options):
    return tk.Label(
        parent,
        text=text,
        font=(UI, size, "bold" if bold else "normal"),
        bg=parent["bg"],
        fg=color,
        anchor="w",
        justify="left",
        **options,
    )


def button(parent, text, command, *, bg=WHITE, fg=INK, **options):
    return tk.Button(
        parent,
        text=text,
        command=command,
        font=(UI, 10, "bold"),
        relief="flat",
        bd=0,
        padx=12,
        pady=7,
        bg=bg,
        fg=fg,
        activebackground="#e1e5f9",
        activeforeground=INK,
        cursor="hand2",
        highlightcolor=ACCENT,
        **options,
    )


class ReviewWindow:
    def __init__(self, root, session):
        self.root, self.session = root, session
        self.last_action = 0.0
        root.title(f"Blind review · {len(session.items)} commit subjects")
        root.configure(bg=PAPER)
        root.geometry(
            f"{min(root.winfo_screenwidth() - 40, 1350)}x{min(root.winfo_screenheight() - 90, 845)}"
        )
        root.minsize(880, 630)
        root.protocol("WM_DELETE_WINDOW", self.close)
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("TCombobox", padding=5, bordercolor=LINE, arrowsize=13)
        style.map(
            "TCombobox", fieldbackground=[("readonly", WHITE)], foreground=[("readonly", INK)]
        )
        style.configure(
            "Horizontal.TProgressbar",
            background=ACCENT,
            troughcolor="#e3e7f1",
            borderwidth=0,
            lightcolor=ACCENT,
            darkcolor=ACCENT,
            thickness=8,
        )

        bar = tk.Frame(root, bg=WHITE, padx=22, pady=12)
        bar.pack(fill="x")
        icon = tk.Canvas(bar, width=33, height=33, bg=ACCENT, highlightthickness=0)
        icon.pack(side="left", padx=(0, 11))
        icon.create_line(11, 8, 11, 25, fill=WHITE, width=2)
        icon.create_line(23, 9, 23, 16, 11, 22, smooth=True, fill=WHITE, width=2)
        for x, y in ((11, 8), (11, 25), (23, 9)):
            icon.create_oval(x - 3, y - 3, x + 3, y + 3, outline=WHITE, width=2, fill=ACCENT)
        label(bar, "Blind review", 15, bold=True).pack(side="left")
        button(bar, "Pause & close", self.close, bg=PAPER).pack(side="right")
        self.progress = ttk.Progressbar(bar, length=160, maximum=len(session.items))
        self.progress.pack(side="right", padx=(12, 24))
        self.count = label(bar, bold=True)
        self.count.pack(side="right")

        title = tk.Frame(root, bg=PAPER)
        title.pack(fill="x", padx=22, pady=(16, 14))
        self.jump = ttk.Combobox(title, state="readonly", width=20, font=(UI, 10))
        self.jump.pack(side="right", padx=(14, 0))
        self.jump.bind("<<ComboboxSelected>>", self.select_item)
        self.caption = label(title, "Proposed commit subject", color=MUTED)
        self.caption.pack(fill="x")
        self.subject = label(title, size=15, bold=True)
        self.subject.pack(fill="x")
        self.subject.bind(
            "<Configure>", lambda event: self.subject.configure(wraplength=max(1, event.width - 4))
        )

        footer = tk.Frame(root, bg=PAPER)
        footer.pack(side="bottom", fill="x", padx=22, pady=10)
        self.status = label(footer, color=MUTED)
        self.status.pack(side="left")
        self.undo = button(footer, "Undo    Ctrl+Z", self.undo_vote, bg=PAPER, fg=ACCENT)
        self.undo.pack(side="right")

        self.body = tk.Frame(root, bg=PAPER)
        self.done = tk.Frame(root, bg=WHITE)
        self._choices()
        self._diff()
        for n, rating in enumerate(RUBRIC, 1):
            root.bind(f"<KeyRelease-{n}>", lambda event, r=rating: self.rate(r, event))
        root.bind("<KeyRelease-s>", self.later)
        root.bind("<Control-z>", self.undo_vote)
        root.bind("<Control-w>", lambda _: self.close())
        root.bind("<Control-f>", self.find)
        root.bind("<Escape>", lambda _: self.clear_search())
        self.show(scroll=session.scroll)

    def _choices(self):
        rail = tk.Frame(self.body, bg=WHITE, padx=17, pady=16)
        rail.pack(side="right", fill="y", padx=(16, 0))
        label(rail, "How well does it match?", 12, bold=True).pack(fill="x")
        self.hint = label(rail, color=MUTED, wraplength=260)
        self.hint.pack(fill="x", pady=(3, 11))
        self.choices = {}
        self.definitions = {}
        colors = {
            "accurate": ("#def3ec", "#0b604e"),
            "partial": ("#fff0d5", "#805017"),
            "incorrect": ("#fbe5e9", "#9b3248"),
            "uncertain": ("#eaeef7", "#3e5072"),
        }
        for n, rating in enumerate(RUBRIC, 1):
            bg, fg = colors[rating]
            control = button(
                rail,
                f"{n}      {rating.capitalize()}",
                lambda r=rating: self.rate(r),
                anchor="w",
                bg=bg,
                fg=fg,
            )
            control.pack(fill="x", pady=(0, 5))
            self.choices[rating] = control
            self.definitions[rating] = label(rail, RUBRIC[rating], 9, color=MUTED, wraplength=246)
        self.skip = button(rail, "S      Later", self.later, anchor="w", fg=ACCENT, bg=PAPER)
        self.skip.pack(fill="x", pady=(4, 7))
        self.skip_note = label(rail, size=9, color=MUTED)
        self.skip_note.pack(fill="x")
        self.guide_button = button(rail, "Rating guide", self.guide, fg=ACCENT)
        self.verdict = label(rail, color=ACCENT, bold=True)
        self.verdict.pack(fill="x", pady=10)
        rail.bind("<Configure>", self.fit_guide)

    def fit_guide(self, event):
        if event.height >= 580:
            self.guide_button.pack_forget()
            for name, definition in self.definitions.items():
                definition.pack(after=self.choices[name], fill="x", pady=(0, 12))
        else:
            for definition in self.definitions.values():
                definition.pack_forget()
            self.guide_button.pack(side="bottom", fill="x")

    def _diff(self):
        pane = tk.Frame(self.body, bg=WHITE, highlightthickness=1, highlightbackground=LINE)
        pane.pack(fill="both", expand=True)
        tools = tk.Frame(pane, bg=WHITE, padx=10, pady=8)
        tools.pack(fill="x")
        self.files = ttk.Combobox(tools, state="readonly", width=14, font=(UI, 10))
        self.files.pack(side="left", fill="x", expand=True)
        self.files.bind("<<ComboboxSelected>>", self.go_file)
        self.delta = label(tools, color=MUTED, size=9)
        self.delta.pack(side="left", padx=10)
        self.wrap = tk.BooleanVar(value=True)
        tk.Checkbutton(
            tools,
            text="Wrap",
            font=(UI, 10),
            variable=self.wrap,
            bg=WHITE,
            fg=INK,
            command=lambda: self.diff.configure(wrap="char" if self.wrap.get() else "none"),
        ).pack(side="left")
        button(tools, "Find    Ctrl+F", self.find, bg=PAPER).pack(side="left", padx=(6, 0))
        self.searchbar = tk.Frame(pane, bg=PAPER, padx=10, pady=5)
        self.query = ttk.Entry(self.searchbar, font=(CODE, 11))
        self.query.pack(side="left", fill="x", expand=True)
        self.query.bind("<Return>", self.find_next)
        self.message = label(self.searchbar, color=MUTED)
        self.message.pack(side="left", padx=6)
        button(self.searchbar, "Find next", self.find_next).pack(side="left")
        button(self.searchbar, "Close", self.clear_search).pack(side="left")
        self.viewer = tk.Frame(pane, bg=WHITE)
        self.viewer.pack(fill="both", expand=True)
        vertical = ttk.Scrollbar(self.viewer)
        horizontal = ttk.Scrollbar(self.viewer, orient="horizontal")
        vertical.pack(side="right", fill="y")
        horizontal.pack(side="bottom", fill="x")
        self.diff = tk.Text(
            self.viewer,
            wrap="char",
            font=(CODE, 11),
            width=20,
            height=6,
            relief="flat",
            bg="#fbfcfe",
            fg=INK,
            padx=12,
            pady=10,
            spacing1=1,
            spacing3=1,
            tabs=font.Font(family=CODE, size=11).measure("    "),
            tabstyle="wordprocessor",
            yscrollcommand=vertical.set,
            xscrollcommand=horizontal.set,
        )
        vertical.configure(command=self.diff.yview)
        horizontal.configure(command=self.diff.xview)
        self.diff.pack(fill="both", expand=True)
        for tag, bg, fg in (
            ("file", "#dfe6f2", INK),
            ("meta", "#eef2fa", "#50638c"),
            ("added", "#e0f5eb", "#105d41"),
            ("removed", "#fde7eb", "#90354a"),
            ("match", "#ffdc70", INK),
        ):
            self.diff.tag_configure(tag, background=bg, foreground=fg)
        self.diff.tag_raise("sel")
        self.diff.bind("<space>", lambda _: self.diff.yview_scroll(1, "pages"))

    def show(self, message="Each rating saves locally. Close anytime.", scroll=0.0):
        self.clear_search()
        session = self.session
        count = sum(item["rating"] is not None for item in session.items)
        self.count.configure(text=f"{count} of {len(session.items)} rated")
        self.progress.configure(value=count)
        self.status.configure(text=message)
        self.undo.configure(state="normal" if session.can_undo else "disabled")
        self.jump.configure(
            values=[
                f"Item {n:02}    {(row['rating'] or 'unrated').capitalize()}"
                for n, row in enumerate(session.items, 1)
            ]
        )
        if session.index is None:
            self.body.pack_forget()
            self.caption.configure(text="Review complete")
            uncertain = sum(row["rating"] == "uncertain" for row in session.items)
            self.subject.configure(text=f"All {count} subjects rated. {uncertain} uncertain.")
            self.jump.set("Revisit an item")
            if not self.done.winfo_children():
                label(self.done, "Your ratings are saved.", 16, bold=True).pack(pady=(55, 8))
                label(
                    self.done,
                    "Use the item list to revisit a rating, or close this window.",
                    color=MUTED,
                ).pack()
                button(self.done, "Close review", self.close, bg=ACCENT, fg=WHITE).pack(pady=20)
            self.done.pack(fill="both", expand=True, padx=22)
            return
        self.done.pack_forget()
        self.body.pack(fill="both", expand=True, padx=22)
        self.jump.current(session.index)
        item = session.items[session.index]
        self.caption.configure(text="Proposed commit subject")
        self.subject.configure(text=item["raw_output"] or "(Empty subject)")
        self.hint.configure(text="Click a rating or press its number to save and advance.")
        self.verdict.configure(text=f"Your rating: {item['rating']}" if item["rating"] else "")
        self.skip.configure(text="S      Resume" if item["rating"] else "S      Later")
        self.skip_note.configure(
            text="Keep this rating and continue."
            if item["rating"]
            else "Later leaves this item unrated."
        )
        for control in self.choices.values():
            control.configure(state="normal" if rating_only(item) else "disabled")
        if not rating_only(item):
            self.hint.configure(text="Detailed review. Edit in the notebook.")
        self._load_diff(item["diff"])
        self.root.after_idle(lambda: self.diff.yview_moveto(scroll))
        self.diff.focus_set()
        self.last_action = monotonic()

    def _load_diff(self, text):
        self.diff.configure(state="normal")
        self.diff.delete("1.0", "end")
        lines = text.splitlines(keepends=True)
        self.locations = [i for i, line in enumerate(lines) if line.startswith("diff --git ")]
        files = [lines[i].rstrip().split(" b/", 1)[-1] for i in self.locations]
        self.files.configure(values=files)
        self.files.set(
            f"{len(files)} files · Jump to file"
            if len(files) > 1
            else files[0]
            if files
            else "Full diff"
        )
        added = removed = 0
        for style, group in groupby(lines, line_style):
            chunk = list(group)
            added += len(chunk) if style == "added" else 0
            removed += len(chunk) if style == "removed" else 0
            self.diff.insert("end", "".join(chunk), style)
        self.delta.configure(text=f"+{added}  -{removed}")
        self.diff.mark_set("insert", "1.0")
        self.diff.xview_moveto(0)
        self.diff.configure(state="disabled")

    def go_file(self, event):
        start = f"{self.locations[self.files.current()] + 1}.0"
        self.diff.yview(start)
        self.diff.mark_set("insert", start)
        self.diff.focus_set()

    def select_item(self, event):
        self.session.index = self.jump.current()
        self.show()

    def find(self, event=None):
        self.searchbar.pack(before=self.viewer, fill="x")
        self.query.focus_set()
        self.query.select_range(0, "end")
        return "break"

    def find_next(self, event=None):
        term = self.query.get()
        self.diff.tag_remove("match", "1.0", "end")
        if not term:
            return
        start = self.diff.search(term, "insert", nocase=True)
        self.message.configure(text="" if start else "No match")
        if start:
            end = f"{start}+{len(term)}c"
            self.diff.tag_add("match", start, end)
            self.diff.see(start)
            self.diff.mark_set("insert", end)

    def clear_search(self):
        self.searchbar.pack_forget()
        self.diff.tag_remove("match", "1.0", "end")
        self.message.configure(text="")
        self.diff.focus_set()

    def ready(self, event):
        return (
            self.session.index is not None
            and (event is None or event.widget is not self.query)
            and monotonic() - self.last_action > 0.35
        )

    def rate(self, rating, event=None):
        if self.ready(event):
            try:
                self.session.rate(rating, self.diff.yview()[0])
            except (ValueError, OSError) as error:
                messagebox.showerror("Rating not saved", str(error), parent=self.root)
                return
            self.show(f"Saved locally · {rating.capitalize()}")

    def later(self, event=None):
        if self.ready(event):
            old = self.session.index
            self.session.later()
            if old == self.session.index:
                self.status.configure(text="This is the last unrated item. Pause to return later.")
            elif self.session.items[old]["rating"]:
                self.show("Previous rating kept.")
            else:
                self.show("No rating saved. You can return to this item later.")

    def undo_vote(self, event=None):
        if self.session.can_undo and (event is None or event.widget is not self.query):
            try:
                scroll = self.session.undo()
            except (ValueError, OSError) as error:
                messagebox.showerror("Cannot undo", str(error), parent=self.root)
                return
            self.show("Last rating undone.", scroll)

    def guide(self):
        definitions = "\n\n".join(f"{name.capitalize()}\n{rule}" for name, rule in RUBRIC.items())
        messagebox.showinfo(
            "Rating guide",
            "Judge the subject as written against the full diff.\n\n" + definitions,
            parent=self.root,
        )

    def close(self):
        try:
            self.session.pause(self.diff.yview()[0])
        except OSError as error:
            if not messagebox.askyesno(
                "Bookmark not saved",
                f"{error}\n\nSaved ratings are safe. Close anyway?",
                parent=self.root,
            ):
                return
        self.root.destroy()
