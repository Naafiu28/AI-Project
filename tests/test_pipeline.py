"""Automated unit and integration tests for AI Cyberbullying Guardian."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model import (
    BINARY_MODEL_PATH,
    MULTICLASS_MODEL_PATH,
    CyberbullyingPredictor,
    build_balanced_binary_dataset,
    load_and_clean_dataset,
)
from src.preprocessing import (
    FEATURE_COLUMNS,
    extract_feature_matrix,
    extract_features,
    preprocess_text,
)


class TestPreprocessing:
    def test_preserves_negations(self) -> None:
        cleaned = preprocess_text("I do not hate you and I won't never say that")
        assert "not" in cleaned.split()
        assert "never" in cleaned.split()

    def test_strips_urls_and_mentions_keeps_hashtags(self) -> None:
        cleaned = preprocess_text("Hey @user check https://example.com #StopBullying #ugly")
        assert "http" not in cleaned
        assert "user" not in cleaned
        assert "stopbullying" in cleaned
        assert "ugly" in cleaned

    def test_handles_empty_and_none(self) -> None:
        assert preprocess_text("") == ""
        assert preprocess_text(None) == ""
        assert preprocess_text("@onlymention https://example.com !!!") == "exclamationtoken"

    def test_contractions_expanded(self) -> None:
        cleaned = preprocess_text("You can't and don't bully people")
        assert "cannot" in cleaned
        assert "not" in cleaned

    def test_repeated_chars_normalized(self) -> None:
        cleaned = preprocess_text("stuuuuupid haaaate")
        assert "stuuupid" not in cleaned
        assert "haaaate" not in cleaned


class TestFeatureExtraction:
    def test_word_boundary_offensive_matching(self) -> None:
        # Must NOT match substrings inside benign words ("studied", "father", "skill", "snugly")
        benign = extract_features("I studied with my father about a useful skill snugly")
        assert benign["offensive_word_count"] == 0.0

        harmful = extract_features("You are a stupid idiot loser!")
        assert harmful["offensive_word_count"] == 3.0

    def test_feature_keys_match_schema(self) -> None:
        feats = extract_features("Hello WORLD!! @alice #test https://a.com")
        assert tuple(feats.keys()) == FEATURE_COLUMNS
        assert feats["mention_count"] == 1.0
        assert feats["hashtag_count"] == 1.0
        assert feats["has_url"] == 1.0
        assert feats["exclamation_count"] == 2.0
        assert 0.0 < feats["caps_ratio"] < 1.0

    def test_feature_matrix_shape(self) -> None:
        mat = extract_feature_matrix(["hello world", "stop hurting people!"])
        assert mat.shape == (2, len(FEATURE_COLUMNS))
        assert np.all(np.isfinite(mat))

        empty_mat = extract_feature_matrix([])
        assert empty_mat.shape == (0, len(FEATURE_COLUMNS))


class TestDatasetHelpers:
    def test_load_and_clean_deduplicates(self) -> None:
        df = load_and_clean_dataset()
        assert len(df) > 40000
        assert df["text"].isna().sum() == 0
        assert df["text"].duplicated().sum() == 0
        assert set(df["binary_label"].unique()) == {0, 1}

    def test_balanced_dataset_strictly_equal_without_dupes(self) -> None:
        df = load_and_clean_dataset()
        balanced = build_balanced_binary_dataset(df, random_state=42)
        counts = balanced["binary_label"].value_counts().to_dict()
        assert counts[0] == counts[1]
        assert balanced["text"].duplicated().sum() == 0


@pytest.mark.skipif(
    not (BINARY_MODEL_PATH.is_file() and MULTICLASS_MODEL_PATH.is_file()),
    reason="Trained model artifacts not yet generated",
)
class TestTrainedPredictor:
    @pytest.fixture(scope="class")
    @classmethod
    def predictor(cls) -> CyberbullyingPredictor:
        return CyberbullyingPredictor()

    def test_safe_message_prediction(self, predictor: CyberbullyingPredictor) -> None:
        res = predictor.analyze("Great job on your presentation today! I really appreciated your help.")
        assert res.is_cyberbullying is False
        assert 0.0 <= res.binary_confidence <= 1.0
        assert abs(sum(res.category_probabilities.values()) - 1.0) < 1e-4
        assert len(res.model_votes) == 4

    def test_harmful_message_prediction(self, predictor: CyberbullyingPredictor) -> None:
        res = predictor.analyze("You are such a stupid ugly loser, nobody likes you, go die!")
        assert res.is_cyberbullying is True
        assert 0.5 <= res.binary_confidence <= 1.0
        assert res.severity in {"Low", "Medium", "High"}

    def test_rejects_empty_and_meaningless_input(self, predictor: CyberbullyingPredictor) -> None:
        with pytest.raises(ValueError):
            predictor.analyze("   ")
        with pytest.raises(ValueError):
            predictor.analyze("@someone https://example.com")

    def test_batch_analysis_handles_mixed_inputs(self, predictor: CyberbullyingPredictor) -> None:
        results = predictor.analyze_batch(["Have a wonderful day!", "", "I hate dumb losers like you"])
        assert len(results) == 3
        assert results[0]["error"] is None
        assert results[1]["error"] is not None
        assert results[2]["error"] is None
        assert results[2]["is_cyberbullying"] is True

    def test_metrics_are_present_and_sane(self, predictor: CyberbullyingPredictor) -> None:
        metrics = predictor.metrics
        assert 0.75 <= metrics["binary"]["accuracy"] <= 1.0
        assert 0.75 <= metrics["binary"]["cv_mean"] <= 1.0
        assert 0.70 <= metrics["multiclass"]["accuracy"] <= 1.0
