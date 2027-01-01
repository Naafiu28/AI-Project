"""Trains both models, writes model/, and writes every number in the README to model/report.json.

    pip install -r requirements-train.txt
    python -m guardian.train
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict

import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from guardian import lessons, text
from guardian.model import FOLDER, Guardian

ROOT = FOLDER.parent
ABOUT_OF = {"religion": "religion", "ethnicity": "ethnicity", "gender": "gender", "age": "school", "not_cyberbullying": "none", "other_cyberbullying": "none"}
C, LESSON_WEIGHT = 1.0, 8.0  # chosen on the practice sentences and the validation tweets


def plain(tweet: str) -> str:
    """Retweets and copies of a tweet differ in links, names and spaces. This removes those."""
    tweet = re.sub(r"https?://\S+|www\.\S+", " ", tweet.lower())
    return re.sub(r"[^a-z0-9]+", " ", re.sub(r"\brt\b|@\w+", " ", tweet)).strip()


def read_tweets() -> tuple[list[tuple[str, str, str]], dict]:
    """One row for each different tweet: (text, label, part). Tweets with two labels are left out."""
    with open(ROOT / "data" / "cyberbullying_tweets.csv", newline="", encoding="utf-8") as file:
        rows = [(row["tweet_text"], row["cyberbullying_type"]) for row in csv.DictReader(file)]
    labels = defaultdict(set)
    for tweet, label in rows:
        labels[plain(tweet)].add(label)
    seen, kept = set(), []
    for tweet, label in rows:
        key = plain(tweet)
        if not key or key in seen or len(labels[key]) > 1:
            continue
        seen.add(key)
        # The part follows from the tweet itself, so it never changes and copies stay together
        number = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 10
        kept.append((tweet, label, "test" if number < 2 else "validation" if number == 2 else "train"))
    counts = {"rows": len(rows), "different": len([k for k in labels if k]),
              "two_labels": sum(len(s) > 1 for k, s in labels.items() if k), "used": len(kept)}
    return kept, counts


def table(rows: list[dict[int, float]], size: int) -> sp.csr_matrix:
    ends = np.cumsum([0] + [len(row) for row in rows])
    return sp.csr_matrix((np.fromiter((v for r in rows for v in r.values()), np.float64, ends[-1]),
                          np.fromiter((k for r in rows for k in r), np.int32, ends[-1]), ends), shape=(len(rows), size))


def attack_table(texts: list[str]) -> sp.csr_matrix:
    return table([text.features(one)[0] for one in texts], text.SIZE)


def fit(x: sp.csr_matrix, y: np.ndarray, weight: np.ndarray, strength: float = C) -> LogisticRegression:
    return LogisticRegression(C=strength, solver="liblinear", max_iter=500, random_state=0).fit(x, y, sample_weight=weight)


def balanced(y: np.ndarray) -> np.ndarray:
    return np.where(y == 1, len(y) / 2 / (y == 1).sum(), len(y) / 2 / (y == 0).sum())


def squeeze(weights: np.ndarray) -> tuple[np.ndarray, float]:
    """One byte for each weight. The largest one in a thousand are cut, so the rest keep their detail."""
    top = np.quantile(np.abs(weights[weights != 0]), 0.9995)
    return np.clip(np.round(weights / top * 127), -127, 127).astype(np.int8), float(top / 127)


def rates(scores: np.ndarray, truth: np.ndarray) -> dict:
    return {"harmless_flagged": round(float((scores[truth == 0] >= 0.5).mean()), 4),
            "hurtful_missed": round(float((scores[truth == 1] < 0.5).mean()), 4),
            "auc": round(float(roc_auc_score(truth, scores)), 4)}


def usual_way(train: list, texts: list[str]) -> np.ndarray:
    """How most projects with this dataset work: bullying or not, and every word counts. Only for comparison."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    words = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=30_000, preprocessor=plain)
    x = words.fit_transform([tweet for tweet, _, _ in train])
    y = np.array([label != "not_cyberbullying" for _, label, _ in train], int)
    return fit(x, y, balanced(y), 3.0).predict_proba(words.transform(texts))[:, 1]


def main() -> None:
    tweets, counts = read_tweets()
    parts = {part: [row for row in tweets if row[2] == part] for part in ("train", "validation", "test")}
    with open(ROOT / "data" / "checks.csv", newline="", encoding="utf-8") as file:
        checks = list(csv.DictReader(file))
    check_texts, check_truth = [c["text"] for c in checks], np.array([int(c["hurtful"]) for c in checks])
    final = np.array([c["set"] == "final" for c in checks])
    taught = lessons.make(avoid=check_texts)
    print(f"{counts['used']:,} tweets, {len(taught):,} lessons, {len(checks)} checks")

    # 1. Is it an attack? The "age" tweets are left out: 98% of them are people talking about school bullies.
    def attacks(rows: list) -> tuple[list[str], np.ndarray]:
        kept = [(tweet, label != "not_cyberbullying") for tweet, label, _ in rows if label != "age"]
        return [tweet for tweet, _ in kept], np.array([hurt for _, hurt in kept], int)

    texts, y = attacks(parts["train"])
    y_taught = np.array([label for _, label in taught])
    x = sp.vstack([attack_table(texts), attack_table([sentence for sentence, _ in taught])])
    model = fit(x, np.r_[y, y_taught], np.r_[balanced(y), np.full(len(taught), LESSON_WEIGHT)])
    small, scale = squeeze(model.coef_[0])
    bias = float(model.intercept_[0])

    # A slope that makes "70%" mean about 70% on tweets it hasn't seen
    def raw(rows: list[str]) -> np.ndarray:
        return attack_table(rows) @ (small * scale) + bias

    v_texts, v_truth = attacks(parts["validation"])
    v_raw, v_weight = raw(v_texts), balanced(v_truth)
    slopes = np.arange(0.5, 5.01, 0.05)
    loss = [float(np.average(np.logaddexp(0, -np.where(v_truth == 1, 1, -1) * v_raw * s), weights=v_weight)) for s in slopes]
    slope = float(slopes[int(np.argmin(loss))])

    def score(rows: list[str]) -> np.ndarray:
        return 1 / (1 + np.exp(-raw(rows) * slope))

    # 2. What is it about?
    names = ["religion", "ethnicity", "gender", "school", "none"]
    a_x = table([text.about_features(tweet) for tweet, _, _ in parts["train"]], text.ABOUT_SIZE)
    a_y = np.array([names.index(ABOUT_OF[label]) for _, label, _ in parts["train"]])
    columns, biases = [], []
    for k in range(len(names)):
        one = fit(a_x, (a_y == k).astype(int), balanced((a_y == k).astype(int)), 2.0)
        columns.append(one.coef_[0])
        biases.append(float(one.intercept_[0]))
    a_small, a_scale = squeeze(np.stack(columns, 1))

    # 3. Which words has it met often enough to say anything about them?
    often = Counter(w["word"] for tweet, _, _ in parts["train"] for w in text.words_of(tweet))
    met = bytearray(text.MET_BITS // 8)
    for word in {word for word, n in often.items() if n > 4} | {w["word"] for sentence, _ in taught for w in text.words_of(sentence)}:
        for bit in text.met_bits(word):
            met[bit >> 3] |= 1 << (bit & 7)

    FOLDER.mkdir(exist_ok=True)
    (FOLDER / "met.bin").write_bytes(bytes(met))
    (FOLDER / "attack.bin").write_bytes(small.tobytes())
    (FOLDER / "about.bin").write_bytes(a_small.tobytes())
    (FOLDER / "model.json").write_text(json.dumps({
        "version": 4, "attack": {"size": text.SIZE, "scale": scale, "bias": bias, "slope": slope},
        "about": {"size": text.ABOUT_SIZE, "scale": a_scale, "bias": biases, "classes": names}}, indent=1) + "\n", encoding="utf-8")

    # The report -------------------------------------------------------------------
    t_texts, t_truth = attacks(parts["test"])
    # Version 3 of this project can't run here any more, so its scores were saved
    old = json.loads((ROOT / "data" / "version3.json").read_text(encoding="utf-8"))["scores"]
    if [sentence for sentence, _ in old] != check_texts:
        raise SystemExit("data/version3.json doesn't belong to data/checks.csv")
    # The checks are read with the files that were just written, like everyone else will
    reader = Guardian(FOLDER)
    before, after = np.array([one for _, one in old]), np.array([reader.read(sentence).hurtful for sentence in check_texts])
    guess = np.array([names.index(reader.topic(tweet) or "none") for tweet, _, _ in parts["test"]])
    about_truth = np.array([names.index(ABOUT_OF[label]) for _, label, _ in parts["test"]])

    marks = {"age": r"bull(y|ies|ied)", "religion": r"muslim|islam", "ethnicity": r"nigg", "gender": r"rape|gay|joke"}
    words_shown = {"age": "bully, bullies or bullied", "religion": "Muslim or Islam", "ethnicity": "one slur", "gender": "one of three words, such as joke"}
    by_label = defaultdict(list)
    for tweet, label, _ in tweets:
        by_label[label].append(plain(tweet))

    report = {
        "tweets": {**counts, "labels": dict(Counter(label for _, label, _ in tweets)), **{part: len(rows) for part, rows in parts.items()}},
        "lessons": {"harmless": int((y_taught == 0).sum()), "hurtful": int((y_taught == 1).sum())},
        "search_words": {label: {"words": words_shown[label], "share": round(float(np.mean([bool(re.search(mark, tweet)) for tweet in by_label[label]])), 4),
                                 "share_elsewhere": round(float(np.mean([bool(re.search(mark, tweet)) for other, rows in by_label.items() if other != label for tweet in rows])), 4)}
                         for label, mark in marks.items()},
        "on_tweets": {"usual_way": rates(usual_way(parts["train"], t_texts), t_truth), "now": rates(score(t_texts), t_truth), "how_many": len(t_truth)},
        "on_final_checks": {"version3": rates(before[final], check_truth[final]), "now": rates(after[final], check_truth[final]),
                            "harmless": int((check_truth[final] == 0).sum()), "hurtful": int((check_truth[final] == 1).sum())},
        "on_practice_checks": {"version3": rates(before[~final], check_truth[~final]), "now": rates(after[~final], check_truth[~final])},
        "kinds": {}, "sentences": [], "about": {"accuracy": round(float((guess == about_truth).mean()), 4),
                                               "recall": {name: round(float((guess[about_truth == k] == k).mean()), 4) for k, name in enumerate(names)}},
        "slope": slope,
    }
    for kind in dict.fromkeys(c["kind"] for c in checks):
        chosen = np.array([c["kind"] == kind and c["set"] == "final" for c in checks])
        wrong = (lambda s: s >= 0.5) if check_truth[chosen][0] == 0 else (lambda s: s < 0.5)
        report["kinds"][kind] = {"hurtful": bool(check_truth[chosen][0]), "sentences": int(chosen.sum()),
                                 "version3_wrong": int(wrong(before[chosen]).sum()), "now_wrong": int(wrong(after[chosen]).sum())}
    report["sentences"] = [{"text": c["text"], "hurtful": int(c["hurtful"]), "set": c["set"], "kind": c["kind"], "version3": round(float(b), 3), "now": round(float(a), 3)}
                           for c, b, a in zip(checks, before, after, strict=True)]
    (FOLDER / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("tweets", "search_words", "on_tweets", "on_practice_checks", "on_final_checks", "kinds", "about", "slope")}, indent=1))


if __name__ == "__main__":
    main()
