"""Model building, training, evaluation, persistence, and inference utilities.

Builds leak-free scikit-learn Pipelines combining TF-IDF n-grams with scaled
behavioral/sentiment features and a calibrated soft-voting ensemble of:
  - Calibrated LinearSVC (SVM)
  - Logistic Regression
  - Random Forest
  - Multinomial Naive Bayes

Supports both:
  1. Binary classification (Safe vs. Cyberbullying)
  2. Multi-class classification (6 cyberbullying categories)
"""

from __future__ import annotations

import inspect
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import LinearSVC

from src.preprocessing import (
    BehavioralFeatureTransformer,
    FEATURE_COLUMNS,
    TextCleanerTransformer,
    extract_feature_matrix,
    extract_features,
    preprocess_corpus,
    preprocess_text,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = PROJECT_ROOT / "cyberbullying_tweets.csv"
MODELS_DIR = PROJECT_ROOT / "models"
BINARY_MODEL_PATH = MODELS_DIR / "binary_model.joblib"
MULTICLASS_MODEL_PATH = MODELS_DIR / "multiclass_model.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"
EVALUATION_PLOT_PATH = MODELS_DIR / "model_evaluation.png"

BINARY_LABELS = ["Not Cyberbullying", "Cyberbullying"]

CATEGORY_DISPLAY_NAMES = {
    "not_cyberbullying": "Not Cyberbullying",
    "age": "Age-based Bullying",
    "ethnicity": "Ethnicity / Race-based Bullying",
    "gender": "Gender-based Bullying",
    "religion": "Religion-based Bullying",
    "other_cyberbullying": "Other Cyberbullying",
}

ESTIMATOR_DISPLAY_NAMES = {
    "svm": "Linear SVM (Calibrated)",
    "lr": "Logistic Regression",
    "rf": "Random Forest",
    "nb": "Multinomial Naive Bayes",
}


def load_and_clean_dataset(csv_path: Path | str = DEFAULT_DATASET_PATH) -> pd.DataFrame:
    """Load the dataset, normalize columns, drop invalid/duplicate rows, and add binary target."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. Expected cyberbullying_tweets.csv in the project root."
        )

    df = pd.read_csv(path)
    if df.shape[1] < 2:
        raise ValueError(f"Expected at least 2 columns in dataset, found {df.shape[1]}.")

    df = df.iloc[:, :2].copy()
    df.columns = ["text", "label"]
    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip()

    # Drop empty rows and exact duplicate tweets (prevents train/test contamination)
    df = df[df["text"] != ""].drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)
    df["binary_label"] = (df["label"] != "not_cyberbullying").astype(int)
    return df


def build_balanced_binary_dataset(df: pd.DataFrame, random_state: int = 42) -> pd.DataFrame:
    """Build a strictly balanced binary dataset WITHOUT replacement, stratified by subtype."""
    not_cyber_df = df[df["binary_label"] == 0]
    cyber_df = df[df["binary_label"] == 1]

    target_per_class = min(len(not_cyber_df), len(cyber_df))
    subtypes = sorted(cyber_df["label"].unique())
    per_subtype = target_per_class // len(subtypes)
    remainder = target_per_class % len(subtypes)

    sampled_parts = []
    for idx, subtype in enumerate(subtypes):
        group = cyber_df[cyber_df["label"] == subtype]
        n = min(len(group), per_subtype + (1 if idx < remainder else 0))
        sampled_parts.append(group.sample(n=n, random_state=random_state))

    cyber_balanced = pd.concat(sampled_parts, ignore_index=False)

    # Top up if any subtype had fewer rows than per_subtype
    shortfall = target_per_class - len(cyber_balanced)
    if shortfall > 0:
        remaining = cyber_df.drop(index=cyber_balanced.index, errors="ignore")
        if len(remaining) >= shortfall:
            cyber_balanced = pd.concat(
                [cyber_balanced, remaining.sample(n=shortfall, random_state=random_state)],
                ignore_index=False,
            )

    cyber_balanced = cyber_balanced.reset_index(drop=True)

    not_cyber_balanced = not_cyber_df.sample(n=len(cyber_balanced), random_state=random_state)
    combined = pd.concat([not_cyber_balanced, cyber_balanced], ignore_index=True)
    return combined.sample(frac=1.0, random_state=random_state).reset_index(drop=True)


def build_feature_union(max_features: int = 12000) -> FeatureUnion:
    """Create a leak-free FeatureUnion combining TF-IDF n-grams and scaled behavioral features."""
    text_pipeline = Pipeline(
        [
            ("clean", TextCleanerTransformer()),
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=max_features,
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.95,
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
            ),
        ]
    )
    behavioral_pipeline = Pipeline(
        [
            ("extract", BehavioralFeatureTransformer()),
            ("scale", MinMaxScaler()),
        ]
    )
    return FeatureUnion(
        [
            ("text", text_pipeline),
            ("behavioral", behavioral_pipeline),
        ]
    )


def build_ensemble_classifier(random_state: int = 42, rf_estimators: int = 150) -> VotingClassifier:
    """Build a soft-voting ensemble of four complementary classifiers with real probabilities."""
    svm = CalibratedClassifierCV(
        LinearSVC(C=0.8, random_state=random_state, max_iter=3000),
        cv=3,
        method="sigmoid",
    )
    # scikit-learn >= 1.10 deprecates C in favor of alpha (= 1/C)
    lr_params = inspect.signature(LogisticRegression.__init__).parameters
    if "alpha" in lr_params:
        lr = LogisticRegression(alpha=1.0 / 1.5, random_state=random_state, max_iter=1000)
    else:
        lr = LogisticRegression(C=1.5, random_state=random_state, max_iter=1000)
    rf = RandomForestClassifier(
        n_estimators=rf_estimators,
        max_depth=35,
        min_samples_leaf=2,
        random_state=random_state,
        n_jobs=-1,
    )
    nb = MultinomialNB(alpha=0.2)

    return VotingClassifier(
        estimators=[
            ("svm", svm),
            ("lr", lr),
            ("rf", rf),
            ("nb", nb),
        ],
        voting="soft",
        weights=[2, 2, 1.5, 1],
    )


def build_model_pipeline(
    max_features: int = 12000,
    rf_estimators: int = 150,
    random_state: int = 42,
) -> Pipeline:
    """Construct the full end-to-end Pipeline (raw text -> probabilities)."""
    return Pipeline(
        [
            ("features", build_feature_union(max_features=max_features)),
            (
                "classifier",
                build_ensemble_classifier(
                    random_state=random_state,
                    rf_estimators=rf_estimators,
                ),
            ),
        ]
    )


def train_and_evaluate(
    csv_path: Path | str = DEFAULT_DATASET_PATH,
    save_dir: Path | str = MODELS_DIR,
    cv_folds: int = 5,
    random_state: int = 42,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train binary & multiclass ensembles without data leakage, evaluate, and save artifacts."""
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if verbose:
        print(f"Loading dataset from: {csv_path}")
    df = load_and_clean_dataset(csv_path)
    class_counts = df["label"].value_counts().to_dict()
    if verbose:
        print(f"Cleaned dataset: {len(df):,} unique tweets across {len(class_counts)} classes")

    # ---------------- 1. Binary Model (Balanced, Leak-Free) ----------------
    df_binary = build_balanced_binary_dataset(df, random_state=random_state)
    X_bin_train, X_bin_test, y_bin_train, y_bin_test = train_test_split(
        df_binary["text"].tolist(),
        df_binary["binary_label"].to_numpy(),
        test_size=0.2,
        random_state=random_state,
        stratify=df_binary["binary_label"],
    )

    if verbose:
        print(
            f"\n[Binary] Training soft-voting ensemble on {len(X_bin_train):,} tweets "
            f"(test: {len(X_bin_test):,})..."
        )

    binary_pipeline = build_model_pipeline(
        max_features=12000,
        rf_estimators=150,
        random_state=random_state,
    )
    binary_pipeline.fit(X_bin_train, y_bin_train)

    y_bin_pred = binary_pipeline.predict(X_bin_test)
    bin_accuracy = float(accuracy_score(y_bin_test, y_bin_pred))
    bin_f1 = float(f1_score(y_bin_test, y_bin_pred, average="weighted"))
    bin_cm = confusion_matrix(y_bin_test, y_bin_pred).tolist()
    bin_report = classification_report(
        y_bin_test,
        y_bin_pred,
        target_names=BINARY_LABELS,
        output_dict=True,
    )

    # Reuse already-fitted base estimators on transformed test matrix (no duplicate fitting!)
    X_bin_test_transformed = binary_pipeline.named_steps["features"].transform(X_bin_test)
    binary_ensemble: VotingClassifier = binary_pipeline.named_steps["classifier"]
    binary_individual_accuracies: dict[str, float] = {}
    for key, est in binary_ensemble.named_estimators_.items():
        est_pred = binary_ensemble.le_.inverse_transform(est.predict(X_bin_test_transformed))
        acc = float(accuracy_score(y_bin_test, est_pred))
        binary_individual_accuracies[ESTIMATOR_DISPLAY_NAMES[key]] = acc

    # Strict leak-free cross-validation on training split only:
    # Precompute stateless per-row cleaning & behavioral features once for speed,
    # then fit TfidfVectorizer, MinMaxScaler, and the ensemble INSIDE each CV fold.
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    cv_cleaned = preprocess_corpus(X_bin_train)
    cv_feats = extract_feature_matrix(X_bin_train)
    cv_frame = pd.DataFrame(cv_feats, columns=list(FEATURE_COLUMNS))
    cv_frame["cleaned_text"] = cv_cleaned

    cv_pipeline = Pipeline(
        [
            (
                "features",
                ColumnTransformer(
                    [
                        (
                            "text",
                            TfidfVectorizer(
                                max_features=12000,
                                ngram_range=(1, 2),
                                min_df=2,
                                max_df=0.95,
                                sublinear_tf=True,
                                strip_accents="unicode",
                            ),
                            "cleaned_text",
                        ),
                        ("behavioral", MinMaxScaler(), list(FEATURE_COLUMNS)),
                    ]
                ),
            ),
            (
                "classifier",
                build_ensemble_classifier(random_state=random_state, rf_estimators=60),
            ),
        ]
    )
    cv_scores = cross_val_score(
        cv_pipeline,
        cv_frame,
        y_bin_train,
        cv=skf,
        scoring="accuracy",
        n_jobs=-1,
    )
    cv_mean = float(cv_scores.mean())
    cv_std = float(cv_scores.std())

    if verbose:
        print(f"  Ensemble Test Accuracy : {bin_accuracy * 100:.2f}% (F1: {bin_f1 * 100:.2f}%)")
        for name, acc in binary_individual_accuracies.items():
            print(f"  - {name:<25}: {acc * 100:.2f}%")
        print(f"  {cv_folds}-Fold CV Accuracy     : {cv_mean * 100:.2f}% (+/- {cv_std * 2 * 100:.2f}%)")

    # ---------------- 2. Multi-Class Model (6 Categories) ----------------
    X_mc_train, X_mc_test, y_mc_train, y_mc_test = train_test_split(
        df["text"].tolist(),
        df["label"].to_numpy(),
        test_size=0.2,
        random_state=random_state,
        stratify=df["label"],
    )

    if verbose:
        print(
            f"\n[Multi-Class] Training 6-class ensemble on {len(X_mc_train):,} tweets "
            f"(test: {len(X_mc_test):,})..."
        )

    multiclass_pipeline = build_model_pipeline(
        max_features=15000,
        rf_estimators=120,
        random_state=random_state,
    )
    multiclass_pipeline.fit(X_mc_train, y_mc_train)

    y_mc_pred = multiclass_pipeline.predict(X_mc_test)
    mc_classes = list(multiclass_pipeline.classes_)
    mc_accuracy = float(accuracy_score(y_mc_test, y_mc_pred))
    mc_f1 = float(f1_score(y_mc_test, y_mc_pred, average="weighted"))
    mc_cm = confusion_matrix(y_mc_test, y_mc_pred, labels=mc_classes).tolist()
    mc_report = classification_report(
        y_mc_test,
        y_mc_pred,
        labels=mc_classes,
        output_dict=True,
    )

    X_mc_test_transformed = multiclass_pipeline.named_steps["features"].transform(X_mc_test)
    mc_ensemble: VotingClassifier = multiclass_pipeline.named_steps["classifier"]
    mc_individual_accuracies: dict[str, float] = {}
    for key, est in mc_ensemble.named_estimators_.items():
        # VotingClassifier internally encodes string labels to integers via le_
        est_pred = mc_ensemble.le_.inverse_transform(est.predict(X_mc_test_transformed))
        mc_individual_accuracies[ESTIMATOR_DISPLAY_NAMES[key]] = float(
            accuracy_score(y_mc_test, est_pred)
        )

    if verbose:
        print(f"  Ensemble Test Accuracy : {mc_accuracy * 100:.2f}% (F1: {mc_f1 * 100:.2f}%)")
        for name, acc in mc_individual_accuracies.items():
            print(f"  - {name:<25}: {acc * 100:.2f}%")

    # Save artifacts with compression
    binary_path = out_dir / BINARY_MODEL_PATH.name
    mc_path = out_dir / MULTICLASS_MODEL_PATH.name
    metrics_path = out_dir / METRICS_PATH.name

    joblib.dump(binary_pipeline, binary_path, compress=3)
    joblib.dump(multiclass_pipeline, mc_path, compress=3)

    metrics = {
        "version": "3.0.0",
        "dataset": {
            "total_unique_tweets": int(len(df)),
            "binary_balanced_size": int(len(df_binary)),
            "binary_train_size": int(len(X_bin_train)),
            "binary_test_size": int(len(X_bin_test)),
            "multiclass_train_size": int(len(X_mc_train)),
            "multiclass_test_size": int(len(X_mc_test)),
            "class_counts": {k: int(v) for k, v in class_counts.items()},
        },
        "feature_engineering": {
            "binary_tfidf_max_features": 12000,
            "multiclass_tfidf_max_features": 15000,
            "ngram_range": [1, 2],
            "behavioral_features": list(FEATURE_COLUMNS),
        },
        "binary": {
            "accuracy": bin_accuracy,
            "weighted_f1": bin_f1,
            "individual_accuracies": binary_individual_accuracies,
            "cv_folds": cv_folds,
            "cv_scores": [float(s) for s in cv_scores],
            "cv_mean": cv_mean,
            "cv_std": cv_std,
            "labels": BINARY_LABELS,
            "confusion_matrix": bin_cm,
            "classification_report": bin_report,
        },
        "multiclass": {
            "accuracy": mc_accuracy,
            "weighted_f1": mc_f1,
            "individual_accuracies": mc_individual_accuracies,
            "labels": mc_classes,
            "confusion_matrix": mc_cm,
            "classification_report": mc_report,
        },
    }

    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    if verbose:
        bin_mb = binary_path.stat().st_size / (1024 * 1024)
        mc_mb = mc_path.stat().st_size / (1024 * 1024)
        print(f"\nSaved artifacts to '{out_dir}':")
        print(f"  - {binary_path.name} ({bin_mb:.2f} MB)")
        print(f"  - {mc_path.name} ({mc_mb:.2f} MB)")
        print(f"  - {metrics_path.name}")

    return metrics


@dataclass
class PredictionResult:
    """Structured result returned by CyberbullyingPredictor.analyze()."""

    text: str
    cleaned_text: str
    is_cyberbullying: bool
    binary_label: str
    binary_confidence: float
    predicted_category: str
    category_display: str
    category_confidence: float
    category_probabilities: dict[str, float]
    model_votes: dict[str, dict[str, Any]]
    features: dict[str, float]
    severity: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize prediction result to a JSON-friendly dictionary."""
        return {
            "text": self.text,
            "cleaned_text": self.cleaned_text,
            "is_cyberbullying": self.is_cyberbullying,
            "binary_label": self.binary_label,
            "binary_confidence": round(self.binary_confidence, 4),
            "predicted_category": self.predicted_category,
            "category_display": self.category_display,
            "category_confidence": round(self.category_confidence, 4),
            "category_probabilities": {
                k: round(v, 4) for k, v in self.category_probabilities.items()
            },
            "model_votes": self.model_votes,
            "features": {k: round(v, 4) for k, v in self.features.items()},
            "severity": self.severity,
        }


class CyberbullyingPredictor:
    """Loads saved binary and multi-class pipelines for fast, calibrated predictions."""

    def __init__(
        self,
        binary_model_path: Path | str = BINARY_MODEL_PATH,
        multiclass_model_path: Path | str = MULTICLASS_MODEL_PATH,
        metrics_path: Path | str = METRICS_PATH,
    ) -> None:
        self.binary_model_path = Path(binary_model_path)
        self.multiclass_model_path = Path(multiclass_model_path)
        self.metrics_path = Path(metrics_path)

        if not self.binary_model_path.is_file() or not self.multiclass_model_path.is_file():
            raise FileNotFoundError(
                "Trained model artifacts not found. Run 'python train.py' first to train and save models."
            )

        self.binary_pipeline: Pipeline = joblib.load(self.binary_model_path)
        self.multiclass_pipeline: Pipeline = joblib.load(self.multiclass_model_path)
        self.metrics: dict[str, Any] = (
            json.loads(self.metrics_path.read_text(encoding="utf-8"))
            if self.metrics_path.is_file()
            else {}
        )

    @staticmethod
    def _compute_severity(is_cyberbullying: bool, confidence: float, offensive_count: float) -> str:
        if not is_cyberbullying:
            return "None"
        if confidence >= 0.85 or offensive_count >= 2:
            return "High"
        if confidence >= 0.65 or offensive_count >= 1:
            return "Medium"
        return "Low"

    def analyze(self, text: str) -> PredictionResult:
        """Analyze a single message and return calibrated binary, category, and per-model results."""
        raw = str(text).strip()
        if not raw:
            raise ValueError("Input text cannot be empty.")

        cleaned = preprocess_text(raw)
        if not cleaned:
            raise ValueError(
                "Input contains no meaningful content after preprocessing. "
                "Please enter words rather than only links, mentions, or symbols."
            )

        features = extract_features(raw)

        # Binary prediction + calibrated probabilities
        bin_transformed = self.binary_pipeline.named_steps["features"].transform([raw])
        bin_clf: VotingClassifier = self.binary_pipeline.named_steps["classifier"]
        bin_probs = bin_clf.predict_proba(bin_transformed)[0]
        bin_pred_idx = int(np.argmax(bin_probs))
        is_cyber = bool(bin_pred_idx == 1)
        bin_confidence = float(bin_probs[bin_pred_idx])

        # Individual base model votes & confidence
        model_votes: dict[str, dict[str, Any]] = {}
        for key, est in bin_clf.named_estimators_.items():
            est_probs = est.predict_proba(bin_transformed)[0]
            est_idx = int(np.argmax(est_probs))
            model_votes[ESTIMATOR_DISPLAY_NAMES[key]] = {
                "label": BINARY_LABELS[est_idx],
                "is_cyberbullying": bool(est_idx == 1),
                "confidence": float(est_probs[est_idx]),
            }

        # Multi-class prediction + calibrated probabilities
        mc_transformed = self.multiclass_pipeline.named_steps["features"].transform([raw])
        mc_clf: VotingClassifier = self.multiclass_pipeline.named_steps["classifier"]
        mc_probs = mc_clf.predict_proba(mc_transformed)[0]
        mc_classes = list(self.multiclass_pipeline.classes_)
        mc_pred_idx = int(np.argmax(mc_probs))
        pred_category = str(mc_classes[mc_pred_idx])
        mc_confidence = float(mc_probs[mc_pred_idx])

        category_probs = {
            str(cls): float(prob)
            for cls, prob in sorted(zip(mc_classes, mc_probs), key=lambda x: x[1], reverse=True)
        }

        severity = self._compute_severity(
            is_cyber, bin_confidence, features["offensive_word_count"]
        )

        return PredictionResult(
            text=raw,
            cleaned_text=cleaned,
            is_cyberbullying=is_cyber,
            binary_label=BINARY_LABELS[bin_pred_idx],
            binary_confidence=bin_confidence,
            predicted_category=pred_category,
            category_display=CATEGORY_DISPLAY_NAMES.get(pred_category, pred_category),
            category_confidence=mc_confidence,
            category_probabilities=category_probs,
            model_votes=model_votes,
            features=features,
            severity=severity,
        )

    def analyze_batch(self, texts: list[str]) -> list[dict[str, Any]]:
        """Analyze a list of texts safely, recording per-row errors without aborting."""
        results = []
        for idx, text in enumerate(texts):
            try:
                res = self.analyze(text).to_dict()
                res["index"] = idx
                res["error"] = None
            except ValueError as exc:
                res = {
                    "index": idx,
                    "text": str(text),
                    "is_cyberbullying": None,
                    "binary_label": "Invalid Input",
                    "binary_confidence": 0.0,
                    "predicted_category": None,
                    "category_display": "Invalid Input",
                    "category_confidence": 0.0,
                    "severity": "None",
                    "error": str(exc),
                }
            results.append(res)
        return results
