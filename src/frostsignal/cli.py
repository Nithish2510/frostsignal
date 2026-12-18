"""Command-line interface for FrostSignal model training and inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import load_observations
from .features import build_batch_features
from .modeling import train_model
from .predict import load_bundle, predict_batches
from .report import render_html, render_markdown, write_predictions


def _add_columns(parser: argparse.ArgumentParser, include_label: bool) -> None:
    parser.add_argument("--batch-col", default="batch_id")
    parser.add_argument("--timestamp-col", default="timestamp")
    parser.add_argument("--product-col", default="product_class")
    parser.add_argument("--temperature-col", default="temperature_c")
    parser.add_argument("--humidity-col", default="relative_humidity_pct")
    if include_label:
        parser.add_argument("--label-col", default="outcome_label")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="frostsignal",
        description="Train and use an explainable cold-chain telemetry classifier.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="train and evaluate from labeled telemetry")
    train.add_argument("input", type=Path)
    train.add_argument("--artifact-dir", type=Path, default=Path("artifacts/frostsignal"))
    train.add_argument("--test-size", type=float, default=0.25)
    _add_columns(train, include_label=True)

    predict = commands.add_parser("predict", help="score unlabeled telemetry batches")
    predict.add_argument("input", type=Path)
    predict.add_argument("--model", type=Path, required=True)
    predict.add_argument("--output-dir", type=Path, default=Path("reports/frostsignal"))
    _add_columns(predict, include_label=False)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"input file does not exist: {args.input}")
    try:
        observations, audit = load_observations(
            args.input,
            batch_col=args.batch_col,
            timestamp_col=args.timestamp_col,
            product_col=args.product_col,
            temperature_col=args.temperature_col,
            humidity_col=args.humidity_col or None,
            label_col=args.label_col if args.command == "train" else None,
        )
        batches = build_batch_features(observations)
        if args.command == "train":
            metrics = train_model(
                batches,
                args.artifact_dir,
                test_size=args.test_size,
            )
            (args.artifact_dir / "input-audit.json").write_text(
                json.dumps(audit, indent=2), encoding="utf-8"
            )
            print(f"Trained on {metrics['training_batches']:,} batches.")
            print(f"Held-out macro-F1: {metrics['macro_f1']:.3f}")
            print(f"Model artifact: {args.artifact_dir / 'frostsignal.joblib'}")
            print(f"Metrics: {args.artifact_dir / 'training-metrics.json'}")
            return

        if not args.model.is_file():
            parser.error(f"model artifact does not exist: {args.model}")
        bundle = load_bundle(args.model)
        predictions = predict_batches(batches, bundle)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        write_predictions(predictions, args.output_dir / "predictions.csv")
        (args.output_dir / "frostsignal-report.html").write_text(
            render_html(predictions, audit), encoding="utf-8"
        )
        (args.output_dir / "frostsignal-summary.md").write_text(
            render_markdown(predictions, audit), encoding="utf-8"
        )
        print(f"Scored {len(predictions):,} batches.")
        print(f"Reports: {args.output_dir}")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
