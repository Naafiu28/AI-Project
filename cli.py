"""Command-line interface for AI Cyberbullying Guardian.

Supports:
  - Single message analysis:  python cli.py "Some text to analyze"
  - JSON output:              python cli.py --json "Some text"
  - Batch CSV analysis:       python cli.py --csv input.csv --column text --output results.csv
  - Interactive mode:         python cli.py --interactive
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model import CyberbullyingPredictor, PredictionResult


def format_result(result: PredictionResult) -> str:
    """Format a prediction result for readable terminal output."""
    status = "POTENTIAL CYBERBULLYING" if result.is_cyberbullying else "SAFE"
    lines = [
        "=" * 60,
        f"Status            : {status}",
        f"Binary Confidence : {result.binary_confidence * 100:.1f}%",
        f"Severity          : {result.severity}",
        f"Category          : {result.category_display} ({result.category_confidence * 100:.1f}%)",
        "-" * 60,
        "Model Votes:",
    ]
    for model_name, vote in result.model_votes.items():
        lines.append(f"  - {model_name:<25}: {vote['label']} ({vote['confidence'] * 100:.1f}%)")
    lines.extend(
        [
            "-" * 60,
            f"Sentiment (VADER) : {result.features['sentiment_compound']:+.2f} "
            f"(pos={result.features['sentiment_pos']:.2f}, "
            f"neg={result.features['sentiment_neg']:.2f}, "
            f"neu={result.features['sentiment_neu']:.2f})",
            f"Words / Caps      : {int(result.features['word_count'])} words | "
            f"{result.features['caps_ratio'] * 100:.1f}% uppercase | "
            f"Offensive hits: {int(result.features['offensive_word_count'])}",
            "=" * 60,
        ]
    )
    return "\n".join(lines)


def run_batch_csv(
    predictor: CyberbullyingPredictor,
    csv_path: Path,
    column: str | None,
    output_path: Path | None,
) -> int:
    if not csv_path.is_file():
        print(f"Error: Input CSV not found: {csv_path}", file=sys.stderr)
        return 1

    df = pd.read_csv(csv_path)
    target_col = column or df.columns[0]
    if target_col not in df.columns:
        print(
            f"Error: Column '{target_col}' not found. Available columns: {list(df.columns)}",
            file=sys.stderr,
        )
        return 1

    results = predictor.analyze_batch(df[target_col].fillna("").astype(str).tolist())
    out_df = pd.DataFrame(
        {
            "text": df[target_col],
            "binary_label": [r["binary_label"] for r in results],
            "binary_confidence": [round(r["binary_confidence"], 4) for r in results],
            "predicted_category": [r["predicted_category"] for r in results],
            "category_confidence": [round(r["category_confidence"], 4) for r in results],
            "severity": [r["severity"] for r in results],
            "error": [r["error"] for r in results],
        }
    )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(output_path, index=False, encoding="utf-8")
        print(f"Saved batch analysis ({len(out_df):,} rows) to {output_path}")
    else:
        print(out_df.to_string(index=False))

    harmful = int((out_df["binary_label"] == "Cyberbullying").sum())
    safe = int((out_df["binary_label"] == "Not Cyberbullying").sum())
    print(f"\nSummary: {harmful:,} flagged as cyberbullying, {safe:,} safe, {len(out_df):,} total.")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze messages for cyberbullying from the command line."
    )
    parser.add_argument("text", nargs="?", help="Message text to analyze.")
    parser.add_argument("--csv", type=Path, help="Path to a CSV file for batch analysis.")
    parser.add_argument("--column", help="Text column name in the input CSV (defaults to first).")
    parser.add_argument("--output", type=Path, help="Optional output CSV path for batch results.")
    parser.add_argument("--json", action="store_true", help="Print output as JSON.")
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Start an interactive prompt loop.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        predictor = CyberbullyingPredictor()
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.csv is not None:
        return run_batch_csv(predictor, args.csv, args.column, args.output)

    if args.interactive:
        print("AI Cyberbullying Guardian CLI (type 'quit' or 'exit' to stop)")
        while True:
            try:
                user_text = input("\nMessage> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if user_text.lower() in {"quit", "exit"}:
                break
            try:
                res = predictor.analyze(user_text)
                print(json.dumps(res.to_dict(), indent=2) if args.json else format_result(res))
            except ValueError as exc:
                print(f"Invalid input: {exc}")
        return 0

    if not args.text:
        print("Error: Provide a message, --csv <file>, or --interactive.", file=sys.stderr)
        return 2

    try:
        result = predictor.analyze(args.text)
    except ValueError as exc:
        print(f"Invalid input: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(format_result(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
