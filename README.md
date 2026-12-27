<div align="center">

# AI Cyberbullying Guardian

**Binary & 6-Class Cyberbullying Detection System (v3.0.0)**

[![CI](https://github.com/Naafiu28/AI-Project/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Naafiu28/AI-Project/actions/workflows/ci.yml)
[![GitHub Pages](https://github.com/Naafiu28/AI-Project/actions/workflows/pages.yml/badge.svg?branch=main)](https://naafiu28.github.io/AI-Project/)
[![Release](assets/badges/release.svg)](https://github.com/Naafiu28/AI-Project/releases/latest)
[![License: MIT](assets/badges/license.svg)](LICENSE)
[![Python](assets/badges/python.svg)](https://www.python.org/)
[![Binary Accuracy](assets/badges/binary-accuracy.svg)](models/metrics.json)
[![6-Class Accuracy](assets/badges/multiclass-accuracy.svg)](models/metrics.json)

**[Live Project Hub](https://naafiu28.github.io/AI-Project/)** • **[Release v3.0.0](https://github.com/Naafiu28/AI-Project/releases/tag/v3.0.0)** • **[Contributing](CONTRIBUTING.md)** • **[Security Policy](SECURITY.md)** • **[Code of Conduct](CODE_OF_CONDUCT.md)** • **[Cite](CITATION.cff)**

</div>

An NLP and machine learning system that detects cyberbullying in text, classifies it across 6 cyberbullying categories, provides calibrated ensemble confidence scores, and ships with a modern desktop GUI, command-line interface, batch CSV analyzer, evaluation dashboard, and automated tests.

![Model Evaluation Dashboard](models/model_evaluation.png)

## Team Members

- **Md. Abu Sufian Tonmoy** (`011221191`)
- **Shariful Islam Likhon** (`0112230271`)
- **Nafees Shahriar** (`0112230432`)

---

## Features

- **Binary Detection (Safe vs. Cyberbullying):** Balanced, leak-free soft-voting ensemble of Calibrated Linear SVM, Logistic Regression, Random Forest, and Multinomial Naive Bayes.
- **6-Class Category Classification:** Predicts probabilities across `not_cyberbullying`, `age`, `ethnicity`, `gender`, `religion`, and `other_cyberbullying`.
- **Calibrated Confidence & Severity:** Real probability scores from soft voting (replacing hardcoded values) plus severity rating (`None`, `Low`, `Medium`, `High`).
- **Desktop GUI (`cyberbullying_detection.py`):** Instant loading of cached models, thread-safe UI animations, per-model vote breakdown, category probability bars, session history viewer, batch CSV processing, and model evaluation viewer.
- **CLI Tool (`cli.py`):** Single-message analysis, JSON output, interactive mode, and batch CSV analysis.
- **Reproducible Training (`train.py`):** Builds end-to-end leak-free scikit-learn pipelines, runs 5-fold stratified cross-validation, saves compressed models (`models/*.joblib`), metrics (`models/metrics.json`), and evaluation charts (`models/model_evaluation.png`).

---

## Evaluation Results (Leak-Free Held-Out Test Set)

Dataset: `cyberbullying_tweets.csv` (**46,017** unique tweets after deduplication across 6 classes).

### Binary Classification (Balanced: 12,699 train / 3,175 test)

| Model | Test Accuracy |
| --- | ---: |
| Linear SVM (Calibrated) | 84.60% |
| Logistic Regression | 84.76% |
| Random Forest | 83.75% |
| Multinomial Naive Bayes | 81.10% |
| **Soft-Voting Ensemble** | **84.98%** (F1: 84.92%) |
| **5-Fold Stratified CV** | **84.39% (±0.82%)** |

### Multi-Class Classification (6 Classes: 36,813 train / 9,204 test)

| Model | Test Accuracy |
| --- | ---: |
| Linear SVM (Calibrated) | 84.62% |
| Logistic Regression | 84.64% |
| Random Forest | 81.05% |
| Multinomial Naive Bayes | 79.73% |
| **Soft-Voting Ensemble** | **84.84%** (F1: 84.96%) |

---

## Project Structure

```text
AI-Project/
├── cyberbullying_detection.py   # Desktop GUI application (v3.0)
├── cli.py                       # Command-line interface & batch CSV tool
├── train.py                     # Model training, CV evaluation, and chart generator
├── src/
│   ├── __init__.py
│   ├── preprocessing.py         # Text cleaning, safe NLTK setup, feature transformers
│   └── model.py                 # Leak-free Pipelines, ensemble training & predictor
├── models/
│   ├── binary_model.joblib      # Trained binary soft-voting pipeline (2.44 MB)
│   ├── multiclass_model.joblib  # Trained 6-class soft-voting pipeline (7.50 MB)
│   ├── metrics.json             # Evaluation metrics and confusion matrices
│   └── model_evaluation.png     # 2x2 evaluation dashboard
├── tests/
│   └── test_pipeline.py         # Unit and integration test suite
├── cyberbullying_tweets.csv     # Source dataset (47,692 raw rows)
├── Cyberbullying_system.pptx    # Project presentation
├── requirements.txt             # Python dependencies
└── .gitignore
```

---

## Setup & Usage

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Desktop GUI

```bash
python cyberbullying_detection.py
```

Models load immediately from `models/`. If the `models/` artifacts are deleted, the GUI automatically trains them on first launch.

### 3. Run the CLI

```bash
# Single message
python cli.py "Have a great day!"

# JSON output
python cli.py --json "You are dumb and worthless"

# Interactive mode
python cli.py --interactive

# Batch CSV analysis
python cli.py --csv cyberbullying_tweets.csv --column tweet_text --output results.csv
```

### 4. Retrain Models & Regenerate Charts

```bash
python train.py --cv-folds 5 --seed 42
```

### 5. Run Tests

```bash
python -m pytest -v
```

---

## Bugs Fixed in v3.0

1. **Hardcoded broken CSV path:** Replaced the author-specific `D:\...\cyberbullying_tweets.csv` path with portable relative path resolution (`pathlib.Path`).
2. **Data leakage & sampling with replacement:** Split data before fitting `TfidfVectorizer` and `MinMaxScaler`, deduplicated tweets before splitting, and balanced binary classes strictly without replacement stratified by subtype.
3. **Hardcoded 80% confidence score:** Switched from hard-voting `VotingClassifier` (which lacked `predict_proba`) to calibrated soft voting (`CalibratedClassifierCV` on `LinearSVC` + LR + RF + NB) for real probability scores.
4. **Thread-safety crashes in Tkinter:** Removed worker-thread calls to `widget.config()` and `root.update()`; all UI updates now dispatch safely via `root.after()`.
5. **Broken placeholder & character counter:** Replaced fragile string matching with an explicit state flag so placeholder text is never analyzed or counted as user input.
6. **Redundant retraining on every launch:** Saved compressed pipelines to `models/*.joblib` so the app launches in under a second instead of retraining from scratch on every run.
7. **Feature & preprocessing bugs:** Preserved hashtag text (`#ugly` → `ugly`), removed duplicate `char_count` feature, added mention/hashtag/URL/elongation features, and switched offensive-word matching to word-boundary regex (`\b...\b`) to prevent false positives like `father` matching `fat` or `studied` matching `die`.
8. **GUI layout & responsiveness:** Added a scrollable main view, proper input borders, `Ctrl+Enter` shortcut, session history dialog, batch CSV export, and model evaluation viewer.
9. **Removed unused dependencies & imports:** Cleaned unused `TextBlob`, `GridSearchCV`, `Pipeline`, `LabelEncoder`, and unused NLTK `punkt` download.
10. **scikit-learn 1.10 compatibility:** Handled `LogisticRegression` `C` → `alpha` deprecation cleanly with zero warnings.
