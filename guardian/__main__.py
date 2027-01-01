"""The command line.

    python -m guardian "You are not stupid, the question is hard."
    python -m guardian --json "..."
    python -m guardian --csv messages.csv --column text --out read.csv
    python -m guardian                     reads line by line until an empty line
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Callable
from pathlib import Path

from guardian.model import Guardian, Reading

SAYS = {"fine": "Fine", "careful": "Careful, this could be taken the wrong way", "hurtful": "This would hurt", "unsure": "Can't tell. Most of these words are unknown to it"}


def explain(reading: Reading) -> str:
    lines = [f"{SAYS[reading.verdict]} ({reading.hurtful:.0%})"]
    strong = [w["text"] for w in sorted(reading.words, key=lambda w: -w["push"]) if w["push"] > 0.15][:4]
    if reading.verdict in ("careful", "hurtful") and strong:
        lines.append(f"What weighs most: {', '.join(strong)}")
    if reading.about:
        lines.append(f"It is about: {reading.about}")
    if reading.distress:
        lines.append("If this is about you: please talk to someone today. In Bangladesh, Kaan Pete Roi listens at 09612 119911 (3 pm to 3 am). Elsewhere: findahelpline.com")
    return "\n".join(lines)


def read_file(guardian: Guardian, source: Path, column: str | None, target: Path, each: Callable[[int, int], None] = lambda done, total: None) -> tuple[int, int]:
    """Copies the file with three more columns. Gives back how many messages would hurt, and how many there are."""
    with open(source, newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"{source} has no rows. The first line should hold the column names.")
    names = list(rows[0])
    if column is None:
        column = next((n for n in names if n.lower() in ("text", "message", "tweet_text", "comment", "content")), None)
    if column not in names:
        raise ValueError(f"Which column holds the messages? It could be: {', '.join(names)}")
    flagged = 0
    with open(target, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([*names, "verdict", "hurtful", "about"])
        for done, row in enumerate(rows, 1):
            reading = guardian.read(row[column] or "")
            flagged += reading.verdict == "hurtful"
            writer.writerow([*(row[n] for n in names), reading.verdict, f"{reading.hurtful:.3f}", reading.about or ""])
            each(done, len(rows))
    return flagged, len(rows)


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="guardian", description="Reads a message before it is sent.")
    parser.add_argument("message", nargs="*", help="the message")
    parser.add_argument("--json", action="store_true", help="answer as JSON")
    parser.add_argument("--csv", type=Path, metavar="FILE", help="read every row of a CSV file")
    parser.add_argument("--column", help="the column with the messages")
    parser.add_argument("--out", type=Path, default=Path("read.csv"), help="where the result goes (default: read.csv)")
    options = parser.parse_args(arguments)
    for stream in (sys.stdin, sys.stdout):  # Windows would stumble over letters that aren't English
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    guardian = Guardian()

    if options.csv:
        try:
            flagged, total = read_file(guardian, options.csv, options.column, options.out)
        except (OSError, ValueError) as problem:
            parser.error(f"{problem}" + (" Choose one with --column." if "Which column" in str(problem) else ""))
        print(f"{flagged} of {total} messages would hurt. All of them are in {options.out}")
    elif options.message:
        reading = guardian.read(" ".join(options.message))
        print(json.dumps(reading.to_dict(), ensure_ascii=False, indent=2) if options.json else explain(reading))
    else:
        print("Type a message. An empty line ends it.")
        for line in sys.stdin:
            if not line.strip():
                break
            print(explain(guardian.read(line.strip())), end="\n\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
