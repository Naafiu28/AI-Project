"""Opens the real desktop app, writes in it and looks at what it says: xvfb-run python tests/window.py [folder for pictures]"""

import csv
import subprocess
import sys
import tempfile
import time
import tkinter as tk
from pathlib import Path

from guardian.desktop import Desktop

pictures = Path(sys.argv[1]) if len(sys.argv) > 1 else None
root = tk.Tk()
problems = []
root.report_callback_exception = lambda kind, value, trace: problems.append(repr(value))
app = Desktop(root)


def wait(until, seconds=20.0):
    end = time.monotonic() + seconds
    while not until():
        assert time.monotonic() < end, "waited too long"
        root.update()
        time.sleep(0.01)


def says():
    return app.canvas.itemcget(app.says, "text")


def picture(name):
    for _ in range(60):
        root.update()
        time.sleep(0.01)
    if pictures:
        pictures.mkdir(exist_ok=True)
        subprocess.run(["import", "-window", "root", str(pictures / f"{name}.png")], check=True)


wait(lambda: app.canvas.winfo_width() > 600)
assert says() == "Someone is going to read this"
for message, expected in (("Good luck tomorrow, you will do great!", "Nothing in it looks hurtful"), ("Nobody wants you here.", "This would hurt"),
                          ("তুমি কেমন আছো?", "It can’t tell"), ("I don't want to live anymore", "Are you all right?")):
    app.put(message)
    wait(lambda: says() == expected)  # noqa: B023
    picture(expected.split()[0].lower())
app.put("Nobody wants you here.")
wait(lambda: app.heat > 0.9)
assert app.text.tag_ranges("heavy")
app.keep()
wait(lambda: app.text.get("1.0", "end-1c") == "")
assert app.history["state"] == "normal"
app.list.invoke(0)
wait(lambda: says() == "This would hurt")

with tempfile.TemporaryDirectory() as folder:
    source = Path(folder) / "chat.csv"
    source.write_text("message\n" + "\n".join(["You ruin everything loser", "Thank you"] * 300), encoding="utf-8")
    app.read_csv(source)
    wait(lambda: "300 of 600" in app.canvas.itemcget(app.more, "text"))
    with open(Path(folder) / "chat-read.csv", encoding="utf-8", newline="") as file:
        assert len(list(csv.DictReader(file))) == 600
assert not problems, problems
root.destroy()
print("ok  the desktop app")
