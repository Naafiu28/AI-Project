"""Training, evaluation, and visualization script for AI Cyberbullying Guardian.

Usage:
    python train.py
    python train.py --dataset path/to/cyberbullying_tweets.csv --output-dir models --cv-folds 5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model import (
    DEFAULT_DATASET_PATH,
    EVALUATION_PLOT_PATH,
    MODELS_DIR,
    train_and_evaluate,
)


def generate_evaluation_dashboard(metrics: dict[str, Any], output_path: Path) -> None:
    """Create a 2x2 evaluation figure covering class balance, accuracies, and confusion matrices."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=130)
    fig.patch.set_facecolor("#f8fafc")
    fig.suptitle(
        "AI Cyberbullying Guardian v3.0 — Model Evaluation Dashboard",
        fontsize=15,
        fontweight="bold",
        color="#1e293b",
        y=0.98,
    )

    # 1. Dataset Class Distribution
    ax1 = axes[0, 0]
    counts = metrics["dataset"]["class_counts"]
    labels = list(counts.keys())
    values = list(counts.values())
    colors = ["#48bb78" if lbl == "not_cyberbullying" else "#667eea" for lbl in labels]
    bars = ax1.barh(labels, values, color=colors, edgecolor="none", height=0.62)
    ax1.set_title("Dataset Class Distribution (Unique Tweets)", fontweight="bold", color="#1e293b")
    ax1.set_xlabel("Number of Tweets")
    ax1.invert_yaxis()
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    for bar, val in zip(bars, values):
        ax1.text(val + 80, bar.get_y() + bar.get_height() / 2, f"{val:,}", va="center", fontsize=9)
    ax1.set_xlim(0, max(values) * 1.18)

    # 2. Binary & Multi-Class Model Accuracy Comparison
    ax2 = axes[0, 1]
    bin_ind = metrics["binary"]["individual_accuracies"]
    model_names = list(bin_ind.keys()) + ["Ensemble (Soft)"]
    bin_vals = [v * 100 for v in bin_ind.values()] + [metrics["binary"]["accuracy"] * 100]
    mc_ind = metrics["multiclass"]["individual_accuracies"]
    mc_vals = [mc_ind[k] * 100 for k in bin_ind.keys()] + [metrics["multiclass"]["accuracy"] * 100]

    x = np.arange(len(model_names))
    width = 0.36
    b1 = ax2.bar(x - width / 2, bin_vals, width, label="Binary (2-Class)", color="#667eea")
    b2 = ax2.bar(x + width / 2, mc_vals, width, label="Multi-Class (6-Class)", color="#9f7aea")
    ax2.set_title("Model Accuracy Comparison (Held-Out Test Set)", fontweight="bold", color="#1e293b")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(
        ["SVM", "LogReg", "Random\nForest", "Naive\nBayes", "Ensemble\n(Soft)"],
        fontsize=9,
    )
    ax2.set_ylim(60, 100)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", frameon=True)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.1f}%", ha="center", fontsize=7.5)

    # 3. Binary Confusion Matrix
    ax3 = axes[1, 0]
    bin_cm = np.array(metrics["binary"]["confusion_matrix"])
    bin_labels = ["Safe", "Bullying"]
    im3 = ax3.imshow(bin_cm, interpolation="nearest", cmap="Blues")
    ax3.set_title(
        f"Binary Confusion Matrix (Acc: {metrics['binary']['accuracy']*100:.2f}% | "
        f"CV: {metrics['binary']['cv_mean']*100:.2f}%)",
        fontweight="bold",
        color="#1e293b",
    )
    ax3.set_xticks([0, 1])
    ax3.set_yticks([0, 1])
    ax3.set_xticklabels(bin_labels)
    ax3.set_yticklabels(bin_labels)
    ax3.set_xlabel("Predicted Label")
    ax3.set_ylabel("True Label")
    thresh3 = bin_cm.max() / 2.0
    for i in range(bin_cm.shape[0]):
        for j in range(bin_cm.shape[1]):
            ax3.text(
                j,
                i,
                f"{bin_cm[i, j]:,}",
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold",
                color="white" if bin_cm[i, j] > thresh3 else "#1e293b",
            )
    fig.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04)

    # 4. Multi-Class Confusion Matrix
    ax4 = axes[1, 1]
    mc_cm = np.array(metrics["multiclass"]["confusion_matrix"])
    short_names = [
        lbl.replace("not_cyberbullying", "safe").replace("other_cyberbullying", "other")
        for lbl in metrics["multiclass"]["labels"]
    ]
    im4 = ax4.imshow(mc_cm, interpolation="nearest", cmap="Purples")
    ax4.set_title(
        f"Multi-Class Confusion Matrix (Acc: {metrics['multiclass']['accuracy']*100:.2f}%)",
        fontweight="bold",
        color="#1e293b",
    )
    tick_pos = np.arange(len(short_names))
    ax4.set_xticks(tick_pos)
    ax4.set_yticks(tick_pos)
    ax4.set_xticklabels(short_names, rotation=30, ha="right", fontsize=8.5)
    ax4.set_yticklabels(short_names, fontsize=8.5)
    ax4.set_xlabel("Predicted Label")
    ax4.set_ylabel("True Label")
    thresh4 = mc_cm.max() / 2.0
    for i in range(mc_cm.shape[0]):
        for j in range(mc_cm.shape[1]):
            ax4.text(
                j,
                i,
                f"{mc_cm[i, j]:,}",
                ha="center",
                va="center",
                fontsize=8.5,
                color="white" if mc_cm[i, j] > thresh4 else "#1e293b",
            )
    fig.colorbar(im4, ax=ax4, fraction=0.046, pad=0.04)

    fig.tight_layout(rect=[0, 0.01, 1, 0.95])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate AI Cyberbullying Guardian binary and multi-class models."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to cyberbullying_tweets.csv (default: project root).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=MODELS_DIR,
        help="Directory to save trained models and metrics (default: models/).",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=5,
        help="Number of stratified CV folds for binary evaluation (default: 5).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    metrics = train_and_evaluate(
        csv_path=args.dataset,
        save_dir=args.output_dir,
        cv_folds=args.cv_folds,
        random_state=args.seed,
        verbose=True,
    )
    plot_path = args.output_dir / EVALUATION_PLOT_PATH.name
    generate_evaluation_dashboard(metrics, plot_path)
    print(f"  - {plot_path.name}")
    print("\nTraining and evaluation complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
