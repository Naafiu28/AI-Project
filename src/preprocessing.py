"""Text preprocessing and behavioral feature extraction utilities.

Provides leak-free, pickleable scikit-learn transformers that safely handle
missing NLTK resources, contractions, hashtags, negation preservation,
VADER sentiment scoring, and word-boundary offensive term matching.
"""

from __future__ import annotations

import re
import string
from typing import Any, Iterable

import nltk
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

# Minimal offline fallback stopwords if NLTK corpus cannot be downloaded
_FALLBACK_STOPWORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "if", "while", "with", "at", "by",
        "for", "from", "in", "into", "of", "on", "to", "up", "out", "off", "over",
        "under", "again", "further", "then", "once", "here", "there", "when",
        "where", "why", "how", "all", "any", "both", "each", "few", "more",
        "most", "other", "some", "such", "only", "own", "same", "so", "than",
        "too", "very", "s", "t", "can", "will", "just", "should", "now", "is",
        "am", "are", "was", "were", "be", "been", "being", "have", "has", "had",
        "do", "does", "did", "doing", "i", "me", "my", "myself", "we", "our",
        "ours", "ourselves", "you", "your", "yours", "yourself", "yourselves",
        "he", "him", "his", "himself", "she", "her", "hers", "herself", "it",
        "its", "itself", "they", "them", "their", "theirs", "themselves", "what",
        "which", "who", "whom", "this", "that", "these", "those", "as", "until",
        "about", "against", "between", "through", "during", "before", "after",
        "above", "below", "down", "because",
    }
)

NEGATION_WORDS = frozenset(
    {"not", "no", "never", "nothing", "nobody", "nowhere", "neither", "nor"}
)

OFFENSIVE_TERMS = (
    "hate",
    "stupid",
    "idiot",
    "moron",
    "dumb",
    "kill",
    "die",
    "ugly",
    "fat",
    "loser",
    "trash",
    "worthless",
    "pathetic",
    "disgusting",
    "freak",
    "bitch",
    "asshole",
    "fuck",
    "shit",
    "retard",
    "slut",
    "whore",
    "bully",
    "shut up",
)

# Precompiled regex patterns for speed and accuracy
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_MENTION_RE = re.compile(r"@\w+")
_HASHTAG_SYMBOL_RE = re.compile(r"#(\w+)")
_MULTI_EXCL_RE = re.compile(r"!{2,}")
_MULTI_QUEST_RE = re.compile(r"\?{2,}")
_MULTI_DOT_RE = re.compile(r"\.{3,}")
_REPEATED_CHAR_RE = re.compile(r"(.)\1{2,}")
_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_TABLE = str.maketrans(string.punctuation, " " * len(string.punctuation))
_OFFENSIVE_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(term) for term in OFFENSIVE_TERMS) + r")\b",
    re.IGNORECASE,
)

_CONTRACTIONS = (
    (re.compile(r"\bwon['’]t\b"), "will not"),
    (re.compile(r"\bcan['’]t\b"), "cannot"),
    (re.compile(r"\bshan['’]t\b"), "shall not"),
    (re.compile(r"n['’]t\b"), " not"),
    (re.compile(r"['’]re\b"), " are"),
    (re.compile(r"['’]ve\b"), " have"),
    (re.compile(r"['’]ll\b"), " will"),
    (re.compile(r"['’]d\b"), " would"),
    (re.compile(r"['’]m\b"), " am"),
    (re.compile(r"['’]s\b"), " "),
)

FEATURE_COLUMNS = (
    "length",
    "word_count",
    "avg_word_length",
    "exclamation_count",
    "question_count",
    "caps_ratio",
    "mention_count",
    "hashtag_count",
    "has_url",
    "repeated_char_count",
    "sentiment_pos",
    "sentiment_neg",
    "sentiment_neu",
    "sentiment_compound",
    "offensive_word_count",
)

# Lazily initialized NLTK resources
_STOP_WORDS: frozenset[str] | None = None
_SIA: Any = None
_NLTK_CHECKED = False


def ensure_nltk_resources(download: bool = True) -> None:
    """Ensure required NLTK corpora are available, downloading only if missing."""
    global _STOP_WORDS, _SIA, _NLTK_CHECKED
    if _NLTK_CHECKED:
        return
    _NLTK_CHECKED = True

    resources = (
        ("corpora/stopwords", "stopwords"),
        ("sentiment/vader_lexicon.zip", "vader_lexicon"),
    )
    for resource_path, package_name in resources:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            if download:
                try:
                    nltk.download(package_name, quiet=True)
                except Exception:
                    pass

    try:
        from nltk.corpus import stopwords

        _STOP_WORDS = frozenset(stopwords.words("english")) - NEGATION_WORDS
    except Exception:
        _STOP_WORDS = _FALLBACK_STOPWORDS - NEGATION_WORDS

    try:
        from nltk.sentiment import SentimentIntensityAnalyzer

        _SIA = SentimentIntensityAnalyzer()
    except Exception:
        _SIA = None


def get_stop_words() -> frozenset[str]:
    """Return the active English stopword set with negations preserved."""
    if _STOP_WORDS is None:
        ensure_nltk_resources()
    return _STOP_WORDS if _STOP_WORDS is not None else (_FALLBACK_STOPWORDS - NEGATION_WORDS)


def get_sentiment_analyzer() -> Any:
    """Return the VADER SentimentIntensityAnalyzer instance, or None if unavailable."""
    if not _NLTK_CHECKED:
        ensure_nltk_resources()
    return _SIA


def preprocess_text(text: Any) -> str:
    """Clean and normalize a single message while preserving negation and signal tokens."""
    if text is None:
        return ""
    cleaned = str(text).lower()

    # Remove URLs and @mentions, keep hashtag words (#ugly -> ugly)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _MENTION_RE.sub(" ", cleaned)
    cleaned = _HASHTAG_SYMBOL_RE.sub(r" \1 ", cleaned)

    # Expand common English contractions
    for pattern, replacement in _CONTRACTIONS:
        cleaned = pattern.sub(replacement, cleaned)

    # Preserve emphatic punctuation as explicit word tokens
    cleaned = _MULTI_EXCL_RE.sub(" exclamationtoken ", cleaned)
    cleaned = _MULTI_QUEST_RE.sub(" questiontoken ", cleaned)
    cleaned = _MULTI_DOT_RE.sub(" dotstoken ", cleaned)

    # Replace remaining punctuation with spaces (prevents joining adjacent words)
    cleaned = cleaned.translate(_PUNCT_TABLE)

    # Normalize elongated words (e.g. "haaaate" -> "haate")
    cleaned = _REPEATED_CHAR_RE.sub(r"\1\1", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()

    stop_words = get_stop_words()
    words = [w for w in cleaned.split() if len(w) > 1 and w not in stop_words]
    return " ".join(words)


def extract_features(text: Any) -> dict[str, float]:
    """Extract numeric structural, punctuation, sentiment, and lexical features from raw text."""
    raw = "" if text is None else str(text)
    words = raw.split()
    alpha_chars = [c for c in raw if c.isalpha()]

    length = len(raw)
    word_count = len(words)
    avg_word_length = float(np.mean([len(w) for w in words])) if words else 0.0
    caps_ratio = (
        sum(1 for c in alpha_chars if c.isupper()) / len(alpha_chars)
        if alpha_chars
        else 0.0
    )

    mention_count = len(_MENTION_RE.findall(raw))
    hashtag_count = len(_HASHTAG_SYMBOL_RE.findall(raw))
    has_url = 1.0 if _URL_RE.search(raw) else 0.0
    repeated_char_count = len(_REPEATED_CHAR_RE.findall(raw.lower()))
    offensive_word_count = len(_OFFENSIVE_RE.findall(raw))

    sia = get_sentiment_analyzer()
    if sia is not None:
        try:
            scores = sia.polarity_scores(raw)
            pos = float(scores["pos"])
            neg = float(scores["neg"])
            neu = float(scores["neu"])
            compound = float(scores["compound"])
        except Exception:
            pos = neg = compound = 0.0
            neu = 1.0
    else:
        pos = neg = compound = 0.0
        neu = 1.0

    return {
        "length": float(length),
        "word_count": float(word_count),
        "avg_word_length": avg_word_length,
        "exclamation_count": float(raw.count("!")),
        "question_count": float(raw.count("?")),
        "caps_ratio": float(caps_ratio),
        "mention_count": float(mention_count),
        "hashtag_count": float(hashtag_count),
        "has_url": has_url,
        "repeated_char_count": float(repeated_char_count),
        "sentiment_pos": pos,
        "sentiment_neg": neg,
        "sentiment_neu": neu,
        "sentiment_compound": compound,
        "offensive_word_count": float(offensive_word_count),
    }


def preprocess_corpus(texts: Iterable[Any]) -> list[str]:
    """Preprocess an iterable of text documents."""
    return [preprocess_text(t) for t in texts]


def extract_feature_matrix(texts: Iterable[Any]) -> np.ndarray:
    """Extract a 2D float64 matrix matching FEATURE_COLUMNS from an iterable of raw texts."""
    rows = []
    for text in texts:
        feats = extract_features(text)
        rows.append([feats[col] for col in FEATURE_COLUMNS])
    if not rows:
        return np.empty((0, len(FEATURE_COLUMNS)), dtype=np.float64)
    return np.asarray(rows, dtype=np.float64)


class TextCleanerTransformer(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer applying preprocess_text to raw string sequences."""

    def fit(self, X: Iterable[Any], y: Any = None) -> "TextCleanerTransformer":
        return self

    def transform(self, X: Iterable[Any]) -> list[str]:
        return preprocess_corpus(X)


class BehavioralFeatureTransformer(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer extracting numerical behavioral & sentiment features."""

    def fit(self, X: Iterable[Any], y: Any = None) -> "BehavioralFeatureTransformer":
        return self

    def transform(self, X: Iterable[Any]) -> np.ndarray:
        return extract_feature_matrix(X)
