#!/usr/bin/env python3
"""Evaluate event matching quality against labeled pairs."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from event_matcher import (
    EmbeddingScorer,
    Event,
    ScoringModel,
    event_key,
    extract_pair_features,
    load_events,
    load_scoring_model,
    score_pair,
)


@dataclass(frozen=True)
class LabeledPair:
    left_key: str
    right_key: str
    is_match: bool


@dataclass(frozen=True)
class EvaluationRow:
    pair: LabeledPair
    score: float
    label: str
    features: dict[str, float]
    explanation: str


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate matcher precision/recall against labeled pairs."
    )
    parser.add_argument("labels", help="CSV/JSONL file of labeled pairs.")
    parser.add_argument(
        "inputs",
        nargs="+",
        help="Event input files in JSON, JSONL/NDJSON, or CSV format.",
    )
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--review-threshold", type=float, default=None)
    parser.add_argument("--model", help="Optional JSON scoring model.")
    parser.add_argument("--embeddings", action="store_true")
    parser.add_argument(
        "--embedding-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
    )
    parser.add_argument(
        "--errors",
        help="Optional CSV output containing false positives and false negatives.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print metrics as JSON instead of a readable text report.",
    )
    args = parser.parse_args()

    events = load_all_events(args.inputs)
    labeled_pairs = load_labeled_pairs(Path(args.labels))
    scoring_model = load_scoring_model(Path(args.model)) if args.model else None
    embedding_scorer = (
        EmbeddingScorer(args.embedding_model) if args.embeddings else None
    )
    threshold = resolve_threshold(args.threshold, scoring_model, "threshold", 0.78)
    review_threshold = resolve_threshold(
        args.review_threshold, scoring_model, "review_threshold", 0.62
    )

    rows = evaluate_pairs(
        events,
        labeled_pairs,
        threshold=threshold,
        review_threshold=review_threshold,
        scoring_model=scoring_model,
        embedding_scorer=embedding_scorer,
    )
    metrics = compute_metrics(rows, threshold, review_threshold)

    if args.errors:
        write_errors(Path(args.errors), rows)

    if args.json:
        print(json.dumps(metrics, indent=2, sort_keys=True))
    else:
        print(format_metrics(metrics))
    return 0


def load_all_events(paths: list[str]) -> dict[str, Event]:
    events: dict[str, Event] = {}
    for input_path in paths:
        path = Path(input_path)
        for event in load_events(path, default_source=path.stem):
            key = event_key(event)
            if key in events:
                raise ValueError(f"Duplicate event key: {key}")
            events[key] = event
    return events


def load_labeled_pairs(path: Path) -> list[LabeledPair]:
    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        with path.open(encoding="utf-8") as handle:
            return [parse_label_record(json.loads(line)) for line in handle if line.strip()]

    with path.open(newline="", encoding="utf-8") as handle:
        return [parse_label_record(row) for row in csv.DictReader(handle)]


def parse_label_record(row: dict[str, Any]) -> LabeledPair:
    source_a = first_value(row, "source_a", "left_source", "source_left")
    id_a = first_value(row, "id_a", "event_id_a", "left_id", "id_left")
    source_b = first_value(row, "source_b", "right_source", "source_right")
    id_b = first_value(row, "id_b", "event_id_b", "right_id", "id_right")
    raw_label = first_value(row, "is_match", "match", "label", "same_event")
    if not all([source_a, id_a, source_b, id_b]):
        raise ValueError(f"Label row is missing source/id fields: {row}")
    return LabeledPair(
        left_key=f"{source_a}:{id_a}",
        right_key=f"{source_b}:{id_b}",
        is_match=parse_bool(raw_label),
    )


def first_value(row: dict[str, Any], *keys: str) -> str:
    lowered = {str(key).lower(): value for key, value in row.items()}
    for key in keys:
        value = lowered.get(key)
        if value not in (None, ""):
            return str(value)
    return ""


def parse_bool(value: Any) -> bool:
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "y", "match", "same"}:
        return True
    if normalized in {"0", "false", "no", "n", "nonmatch", "no_match", "different"}:
        return False
    raise ValueError(f"Cannot parse boolean label: {value!r}")


def resolve_threshold(
    explicit: float | None,
    scoring_model: ScoringModel | None,
    field: str,
    fallback: float,
) -> float:
    if explicit is not None:
        return explicit
    if scoring_model:
        value = getattr(scoring_model, field)
        if value is not None:
            return float(value)
    return fallback


def evaluate_pairs(
    events: dict[str, Event],
    labeled_pairs: list[LabeledPair],
    threshold: float,
    review_threshold: float,
    scoring_model: ScoringModel | None = None,
    embedding_scorer: EmbeddingScorer | None = None,
) -> list[EvaluationRow]:
    rows = []
    for pair in labeled_pairs:
        try:
            left = events[pair.left_key]
            right = events[pair.right_key]
        except KeyError as exc:
            raise ValueError(f"Label references unknown event key: {exc.args[0]}") from exc
        result = score_pair(
            left,
            right,
            threshold=threshold,
            review_threshold=review_threshold,
            scoring_model=scoring_model,
            embedding_scorer=embedding_scorer,
        )
        rows.append(
            EvaluationRow(
                pair=pair,
                score=result.score,
                label=result.label,
                features=extract_pair_features(left, right, embedding_scorer),
                explanation=result.explanation,
            )
        )
    return rows


def compute_metrics(
    rows: list[EvaluationRow],
    threshold: float,
    review_threshold: float,
) -> dict[str, Any]:
    y_true = [row.pair.is_match for row in rows]
    y_pred_match = [row.score >= threshold for row in rows]
    y_pred_review = [row.score >= review_threshold for row in rows]

    match_counts = confusion_counts(y_true, y_pred_match)
    review_counts = confusion_counts(y_true, y_pred_review)
    metrics = {
        "pairs": len(rows),
        "positive_labels": sum(y_true),
        "negative_labels": len(rows) - sum(y_true),
        "threshold": threshold,
        "review_threshold": review_threshold,
        "auto_match": metrics_from_counts(match_counts),
        "match_or_review": metrics_from_counts(review_counts),
    }
    metrics["auto_match"].update(match_counts)
    metrics["match_or_review"].update(review_counts)
    return metrics


def confusion_counts(y_true: list[bool], y_pred: list[bool]) -> dict[str, int]:
    tp = sum(1 for truth, pred in zip(y_true, y_pred) if truth and pred)
    fp = sum(1 for truth, pred in zip(y_true, y_pred) if not truth and pred)
    tn = sum(1 for truth, pred in zip(y_true, y_pred) if not truth and not pred)
    fn = sum(1 for truth, pred in zip(y_true, y_pred) if truth and not pred)
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def metrics_from_counts(counts: dict[str, int]) -> dict[str, float]:
    precision = safe_divide(counts["tp"], counts["tp"] + counts["fp"])
    recall = safe_divide(counts["tp"], counts["tp"] + counts["fn"])
    f1 = safe_divide(2 * precision * recall, precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1}


def safe_divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def write_errors(path: Path, rows: list[EvaluationRow]) -> None:
    fieldnames = [
        "error_type",
        "score",
        "predicted_label",
        "is_match",
        "left_key",
        "right_key",
        "explanation",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            predicted_match = row.label == "match"
            if predicted_match == row.pair.is_match:
                continue
            writer.writerow(
                {
                    "error_type": "false_negative" if row.pair.is_match else "false_positive",
                    "score": f"{row.score:.4f}",
                    "predicted_label": row.label,
                    "is_match": int(row.pair.is_match),
                    "left_key": row.pair.left_key,
                    "right_key": row.pair.right_key,
                    "explanation": row.explanation,
                }
            )


def format_metrics(metrics: dict[str, Any]) -> str:
    auto = metrics["auto_match"]
    review = metrics["match_or_review"]
    lines = [
        f"pairs: {metrics['pairs']}",
        f"positive_labels: {metrics['positive_labels']}",
        f"negative_labels: {metrics['negative_labels']}",
        f"auto_match threshold: {metrics['threshold']:.2f}",
        (
            "auto_match "
            f"precision={auto['precision']:.3f} "
            f"recall={auto['recall']:.3f} "
            f"f1={auto['f1']:.3f} "
            f"tp={auto['tp']} fp={auto['fp']} tn={auto['tn']} fn={auto['fn']}"
        ),
        f"review threshold: {metrics['review_threshold']:.2f}",
        (
            "match_or_review "
            f"precision={review['precision']:.3f} "
            f"recall={review['recall']:.3f} "
            f"f1={review['f1']:.3f} "
            f"tp={review['tp']} fp={review['fp']} tn={review['tn']} fn={review['fn']}"
        ),
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
