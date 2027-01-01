"""The desktop app: python -m guardian.desktop

Type in the speech bubble and watch it. It needs Tk, which comes with Python on Windows and macOS.
On Ubuntu and Debian: sudo apt install python3-tk
"""

from __future__ import annotations

import math
import queue
import threading
from itertools import pairwise
from pathlib import Path

from guardian.__main__ import read_file
from guardian.model import Guardian, Reading

INK, PAPER, GREY = "#17153d", "#ffffff", (221, 218, 236)
AIR = [(0.0, (189, 223, 255)), (0.3, (255, 215, 106)), (0.62, (255, 120, 84)), (1.0, (255, 96, 66))]
ABOUT = {"religion": "religion", "ethnicity": "where people come from", "gender": "gender", "school": "school or age"}
HELP = ("If this is about you, please talk to someone today. In Bangladesh, Kaan Pete Roi listens at 09612 119911 from 3 pm to 3 am, "
        "and children can call 1098 at any hour. In other countries, findahelpline.com knows who to call. In danger now: 999, or your emergency number.")


def heat_of(reading: Reading | None) -> float:
    """How spiky the bubble gets, from 0 to 1."""
    if reading is None or reading.distress or reading.verdict == "unsure":
        return 0.0
    return max(0.0, min(1.0, (reading.hurtful - 0.22) / 0.62))


def air(heat: float, puzzled: bool = False) -> str:
    """The colour of the room: sky blue, then yellow, then hot."""
    if puzzled:
        return "#{:02x}{:02x}{:02x}".format(*GREY)
    for (low, cold), (high, hot) in pairwise(AIR):
        if heat <= high:
            share = (heat - low) / (high - low)
            return "#{:02x}{:02x}{:02x}".format(*(round(a + (b - a) * share) for a, b in zip(cold, hot, strict=True)))
    return "#{:02x}{:02x}{:02x}".format(*AIR[-1][1])


def outline(x: float, y: float, w: float, h: float, heat: float) -> list[float]:
    """The bubble as one polygon. web/js/bubble.js draws the same one."""
    r, chance = min(w, h) * 0.46, lambda i, salt: math.sin(i * 127.1 + salt * 311.7) * 43758.5453 % 1
    a, b, q = w - 2 * r, h - 2 * r, math.pi * r / 2
    total = 2 * a + 2 * b + 4 * q

    def edge(s: float) -> tuple[float, float, float, float]:
        corners = ((w - r, r, -90), (w - r, h - r, 0), (r, h - r, 90), (r, r, 180))
        sides = ((a, lambda d: (r + d, 0, 0, -1)), (b, lambda d: (w, r + d, 1, 0)), (a, lambda d: (w - r - d, h, 0, 1)), (b, lambda d: (0, h - r - d, -1, 0)))
        for (length, at), (cx, cy, start) in zip(sides, corners, strict=True):
            if s <= length:
                return at(s)
            s -= length
            if s <= q:
                angle = math.radians(start) + s / r
                return cx + r * math.cos(angle), cy + r * math.sin(angle), math.cos(angle), math.sin(angle)
            s -= q
        return r, 0, 0, -1

    points, spikes, steps = [], max(8, round(total / 60)), 12
    tail = a + b + 2 * q + w * 0.72 - r  # where the tail leaves the lower edge
    tx, ty, _, _ = edge(tail)
    for i in range(spikes * steps):
        spike, along, s = i // steps, i % steps / steps, i / (spikes * steps) * total
        lean = 0.5 + (chance(spike, 2) - 0.5) * 0.3
        up = along / lean if along < lean else (1 - along) / (1 - lean)
        px, py, nx, ny = edge(s)
        out = 40 * heat * (0.5 + 0.75 * chance(spike, 1)) * up ** (1.3 + heat * 0.5)
        px, py = px + nx * out, py + ny * out
        away = abs(s - tail) / 34
        if away < 1:
            pull = (1 - away) ** 1.25
            px, py = px + (w * 0.21 - tx) * pull, py + (h + 52 + 12 * heat - ty) * pull
        points += [x + px, y + py]
    return points


def verdict(reading: Reading | None) -> tuple[str, str]:
    if reading is None:
        return "Someone is going to read this", "Write as if you could see their face. Nothing you type leaves this computer."
    if reading.distress:
        return "Are you all right?", HELP
    if reading.verdict == "unsure":
        return "It can’t tell", "It reads English, and most of these words are new to it."
    heavy = [w["text"] for w in sorted(sorted(reading.words, key=lambda w: -w["push"])[:3], key=lambda w: w["start"]) if w["push"] > 0.15]
    weigh = f" Most of that is in: {', '.join(dict.fromkeys(heavy))}." if heavy else ""
    about = f" It is about {ABOUT[reading.about]}, which alone never counts against a message." if reading.about and len(reading.words) > 2 else ""
    if reading.verdict == "hurtful":
        return "This would hurt", f"It is {min(99, round(reading.hurtful * 100))}% sure.{weigh}{about}"
    if reading.verdict == "careful":
        return "Careful with this one", f"It could be taken the wrong way.{weigh}{about}"
    return "Nothing in it looks hurtful", f"But it misses some hurtful messages, so trust yourself first.{about}"


class Desktop:
    def __init__(self, root) -> None:
        import tkinter as tk
        from tkinter import filedialog, font, messagebox, simpledialog

        self.tk, self.files, self.boxes, self.ask = tk, filedialog, messagebox, simpledialog
        self.root, self.guardian, self.reading, self.heat = root, Guardian(), None, 0.0
        self.earlier: list[str] = []
        self.news: queue.Queue = queue.Queue()
        family = next((f for f in ("Baloo Da 2", "Segoe UI", "Helvetica Neue", "Ubuntu", "DejaVu Sans") if f in font.families(root)), "Helvetica")

        root.title("Cyberbullying Guardian")
        root.geometry("920x680")
        root.minsize(680, 560)
        self.canvas = tk.Canvas(root, highlightthickness=0, bg=air(0))
        self.canvas.pack(fill="both", expand=True)
        self.shape = self.canvas.create_polygon(0, 0, 1, 1, 2, 0, fill=PAPER, outline=INK, width=3, joinstyle="round")
        self.title = self.canvas.create_text(0, 0, anchor="nw", fill=INK, font=(family, 30, "bold"), text="Read it before you send it")
        self.says = self.canvas.create_text(0, 0, anchor="nw", fill=INK, font=(family, 22, "bold"))
        self.more = self.canvas.create_text(0, 0, anchor="nw", fill=INK, font=(family, 13))

        self.text = tk.Text(root, wrap="word", bd=0, highlightthickness=0, bg=PAPER, fg=INK, insertbackground=INK, font=(family, 20), undo=True)
        self.text.tag_configure("heavy", background="#ffb3a1")
        self.frame = self.canvas.create_window(0, 0, anchor="nw", window=self.text)
        self.bar = tk.Frame(root, bg=air(0))
        for label, does in (("Keep and clear", self.keep), ("Read a CSV file…", self.open_file)):
            tk.Button(self.bar, text=label, command=does, font=(family, 12), bg=INK, fg=PAPER, activebackground="#3c3b8c", activeforeground=PAPER,
                      relief="flat", bd=0, padx=14, pady=8, highlightthickness=2, highlightbackground=INK).pack(side="left", padx=(0, 10))
        self.history = tk.Menubutton(self.bar, text="Earlier messages", font=(family, 12), bg=PAPER, fg=INK, relief="flat", padx=14, pady=8, state="disabled")
        self.history["menu"] = self.list = tk.Menu(self.history, tearoff=False, font=(family, 12))
        self.history.pack(side="left")
        self.buttons = self.canvas.create_window(0, 0, anchor="sw", window=self.bar)

        self.text.bind("<<Modified>>", self.changed)
        root.bind("<Configure>", lambda _: self.place())
        self.text.focus_set()
        self.read()

    def changed(self, _event: object = None) -> None:
        if self.text.edit_modified():
            self.text.edit_modified(False)
            self.read()

    def read(self) -> None:
        message = self.text.get("1.0", "end-1c")
        self.reading = self.guardian.read(message) if message.strip() else None
        self.text.tag_remove("heavy", "1.0", "end")
        if heat_of(self.reading) > 0.1:
            for word in self.reading.words:
                if word["push"] > 0.15:
                    self.text.tag_add("heavy", f"1.0+{word['start']}c", f"1.0+{word['end']}c")
        for item, words in zip((self.says, self.more), verdict(self.reading), strict=True):
            self.canvas.itemconfigure(item, text=words)
        self.animate()

    def animate(self) -> None:
        gap = heat_of(self.reading) - self.heat
        self.heat = heat_of(self.reading) if abs(gap) < 0.02 else self.heat + gap * 0.3
        self.place()
        if abs(gap) >= 0.02:
            self.root.after(16, self.animate)

    def place(self) -> None:
        w, h, side = self.canvas.winfo_width(), self.canvas.winfo_height(), 56
        room = air(self.heat, self.reading is not None and not self.reading.distress and self.reading.verdict == "unsure")
        self.canvas.configure(bg=room)
        self.bar.configure(bg=room)
        wide, high = w - 2 * side, max(120, h - 470)
        self.canvas.coords(self.title, side, 30)
        self.canvas.coords(self.shape, *outline(side, 138, wide, high, self.heat))
        self.canvas.coords(self.frame, side + 48, 138 + 26)
        self.canvas.itemconfigure(self.frame, width=wide - 96, height=high - 52)
        self.canvas.coords(self.says, side, 138 + high + 78)
        self.canvas.coords(self.more, side, 138 + high + 122)
        self.canvas.itemconfigure(self.more, width=wide)
        self.canvas.coords(self.buttons, side, h - 28)

    def keep(self) -> None:
        message = self.text.get("1.0", "end-1c").strip()
        if message and message not in self.earlier:
            self.earlier.append(message)
            label = f"{verdict(self.reading)[0]}: {message[:60]}{'…' if len(message) > 60 else ''}"
            self.list.add_command(label=label, command=lambda: self.put(message))
            self.history.configure(state="normal")
        self.put("")

    def put(self, message: str) -> None:
        self.text.delete("1.0", "end")
        self.text.insert("1.0", message)
        self.text.focus_set()

    def open_file(self) -> None:
        source = self.files.askopenfilename(title="A CSV file with messages", filetypes=[("CSV files", "*.csv")])
        if source:
            self.read_csv(Path(source))

    def read_csv(self, source: Path, column: str | None = None) -> None:
        """Reads in a second thread, so the window stays awake. Only the first thread touches the window."""
        target = source.with_name(f"{source.stem}-read.csv")

        def work() -> None:
            try:
                flagged, total = read_file(self.guardian, source, column, target, lambda done, all_: done % 200 or self.news.put(("step", done, all_)))
                self.news.put(("done", flagged, total))
            except (OSError, ValueError, UnicodeDecodeError) as problem:
                self.news.put(("problem", str(problem), None))

        threading.Thread(target=work, daemon=True).start()
        self.follow(source, target)

    def follow(self, source: Path, target: Path) -> None:
        kind, one, two = None, None, None
        while not self.news.empty():
            kind, one, two = self.news.get()
        if kind == "step":
            self.canvas.itemconfigure(self.more, text=f"Reading {source.name}: {one} of {two}")
        elif kind == "done":
            self.canvas.itemconfigure(self.more, text=f"{one} of {two} messages in {source.name} would hurt. All of them are in {target.name}, next to it.")
            return
        elif kind == "problem":
            if "Which column" in one:
                column = self.ask.askstring("Which column?", one, parent=self.root)
                if column:
                    self.read_csv(source, column)
            else:
                self.boxes.showerror("This file can’t be read", one)
            return
        self.root.after(80, lambda: self.follow(source, target))


def main() -> int:
    try:
        import tkinter as tk
    except ModuleNotFoundError:
        print("The desktop app needs Tk. On Ubuntu and Debian: sudo apt install python3-tk")
        return 1
    root = tk.Tk()
    Desktop(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
