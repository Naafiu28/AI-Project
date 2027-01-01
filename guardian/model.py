"""The reader. It needs the three files in model/ and nothing but Python itself."""

from __future__ import annotations

import json
import math
import re
from array import array
from dataclasses import dataclass, field
from pathlib import Path

from guardian import text as t

FOLDER = Path(__file__).resolve().parent.parent / "model"
HURTS, CAREFUL = 0.5, 0.35

# Someone who writes this may be talking about themselves, and needs a person, not a score.
DISTRESS = re.compile(r"\b(?:i|me|my)\b[^.!?\n]{0,40}\b(?:want to die|wanna die|kill myself|end my life|hurt myself|harm myself|cut myself|suicide|suicidal|better off dead)\b"
                      r"|\b(?:do not|don't|dont) want to (?:live|be alive|exist)\b", re.IGNORECASE)


@dataclass
class Reading:
    hurtful: float                       # 0 to 1
    verdict: str                         # "fine", "careful", "hurtful" or "unsure"
    about: str | None                    # religion, ethnicity, gender, school, or None
    words: list[dict] = field(default_factory=list)  # {"text", "start", "end", "push"}: positive pushes towards hurtful
    known: float = 1.0                   # the share of words the model has met
    distress: bool = False               # the writer may be in danger

    def to_dict(self) -> dict:
        return {"hurtful": round(self.hurtful, 4), "verdict": self.verdict, "about": self.about, "known": round(self.known, 3),
                "distress": self.distress, "words": [{**w, "push": round(w["push"], 3)} for w in self.words]}


class Guardian:
    def __init__(self, folder: Path | str = FOLDER) -> None:
        folder = Path(folder)
        self.card = json.loads((folder / "model.json").read_text(encoding="utf-8"))
        self.attack, self.about = (self._weights(folder / name) for name in ("attack.bin", "about.bin"))
        self.met = (folder / "met.bin").read_bytes()

    @staticmethod
    def _weights(path: Path) -> array:
        weights = array("b")
        weights.frombytes(path.read_bytes())
        return weights

    def read(self, message: str) -> Reading:
        values, places, words = t.features(message)
        card = self.card["attack"]
        push = [0.0] * len(words)
        total = card["bias"]
        for index, value in values.items():
            weight = self.attack[index]
            if weight:
                part = weight * card["scale"] * value
                total += part
                for place in places[index]:
                    push[place] += part / len(places[index])
        hurtful = 1 / (1 + math.exp(-total * card["slope"]))

        known = [all(self.met[bit >> 3] >> (bit & 7) & 1 for bit in t.met_bits(w["word"])) for w in words]
        share = sum(known) / len(known) if known else 0.0
        # "unsure": another language, or words it never met
        verdict = "unsure" if share < 0.6 else "hurtful" if hurtful >= HURTS else "careful" if hurtful >= CAREFUL else "fine"

        # Two words from one piece of text ("don't") are shown as one
        merged: list[dict] = []
        for word, amount in zip(words, push, strict=True):
            if merged and merged[-1]["start"] == word["start"]:
                merged[-1]["push"] += amount
            else:
                merged.append({"text": message[word["start"]:word["end"]], "start": word["start"], "end": word["end"], "push": amount})
        return Reading(hurtful, verdict, self.topic(message), merged, share, bool(DISTRESS.search(message)))

    def topic(self, message: str) -> str | None:
        """Religion, ethnicity, gender, school, or None."""
        card = self.card["about"]
        names = card["classes"]
        scores = list(card["bias"])
        for index, value in t.about_features(message).items():
            for k in range(len(names)):
                scores[k] += self.about[index * len(names) + k] * card["scale"] * value
        best = names[max(range(len(names)), key=scores.__getitem__)]
        if best != "none":
            return best
        # The tweets about school are nearly all about bullies, so a quiet school day needs a second look
        named = [t.TOPIC_OF.get(word["word"]) for word in t.words_of(message)]
        return next((topic for topic in ("religion", "school") if named.count(topic) > 1), None)
