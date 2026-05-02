#!/usr/bin/env python3
"""Train a lightweight scoring model from labeled event pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from event_matcher import (
    DEFAULT_FEATURE_WEIGHTS,
    FEATURE_PENALTIES,
    EmbeddingScorer,
    extract_pair_features,
)
from evaluate import load_all_events, load_labeled_pairs


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train a logistic regression matcher and export JSON weights."
    )
    parser.add_argument("labels", help="CSV/JSONL file of labeled pairs.")
    parser.add_argument(
        "inputs",
        nargs="+",
        help="Event input files in JSON, JSONL/NDJSON, or CSV format.",
    )
    parser.add_argument("-o", "--output", default="matcher_model.json")
    parser.add_argument("--threshold", type=float, default=0.70)
    parser.add_argument("--review-threshold", type=float, default=0.45)
    parser.add_argument(
        "--features",
        help="Optional comma-separated feature list. Defaults to all built-in features.",
    )
    parser.add_argument("--embeddings", action="store_true")
    parser.add_argument(
        "--embedding-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
    )
    args = parser.parse_args()

    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import classification_report
    except ImportError as exc:  # pragma: no cover - optional dependency.
        raise RuntimeError("Install scikit-learn to run train_matcher.py") from exc

    events = load_all_events(args.inputs)
    labeled_pairs = load_labeled_pairs(Path(args.labels))
    feature_names = resolve_feature_names(args.features)
    embedding_scorer = (
        EmbeddingScorer(args.embedding_model) if args.embeddings else None
    )
    x = []
    y = []
    for pair in labeled_pairs:
        left = events[pair.left_key]
        right = events[pair.right_key]
        features = extract_pair_features(left, right, embedding_scorer)
        x.append([features.get(name, 0.0) for name in feature_names])
        y.append(int(pair.is_match))

    if len(set(y)) < 2:
        raise ValueError("Training labels must include at least one match and one non-match.")

    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    model.fit(x, y)
    predictions = model.predict(x)
    report = classification_report(y, predictions, digits=3)

    payload = {
        "model_type": "logistic_regression",
        "features": feature_names,
        "weights": {
            name: float(weight)
            for name, weight in zip(feature_names, model.coef_[0])
        },
        "intercept": float(model.intercept_[0]),
        "threshold": args.threshold,
        "review_threshold": args.review_threshold,
        "training_pairs": len(y),
        "positive_labels": int(sum(y)),
        "negative_labels": int(len(y) - sum(y)),
        "uses_embeddings": bool(args.embeddings),
    }

    with Path(args.output).open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")

    print(f"wrote model: {args.output}")
    print(report)
    return 0


def resolve_feature_names(value: str | None) -> list[str]:
    if value:
        return [item.strip() for item in value.split(",") if item.strip()]
    names = list(DEFAULT_FEATURE_WEIGHTS)
    names.extend(name for name in FEATURE_PENALTIES if name not in names)
    return names


if __name__ == "__main__":
    raise SystemExit(main())
