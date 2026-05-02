#!/usr/bin/env python3
"""Match real-world events across prediction-market platforms.

The tool is intentionally dependency-light so it can run against raw exports
from platforms such as Kalshi and Polymarket before a larger data pipeline
exists. It emits explainable pair scores rather than opaque IDs.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, Iterator


SOURCE_KEYS = ("source", "platform", "venue", "exchange")
ID_KEYS = ("event_id", "id", "ticker", "slug", "market_id", "condition_id")
TITLE_KEYS = ("title", "name", "question", "headline", "event_title")
DESCRIPTION_KEYS = (
    "description",
    "subtitle",
    "details",
    "rules",
    "resolution_criteria",
    "resolution_source",
)
TAG_KEYS = ("tags", "tag", "categories", "category", "topics", "topic")
DATE_KEYS = (
    "date",
    "event_date",
    "end_date",
    "close_time",
    "expiration_time",
    "resolution_date",
    "resolve_date",
    "settle_time",
)
EXTRA_TEXT_KEYS = (
    "outcomes",
    "markets",
    "contracts",
    "series",
    "sub_title",
    "description",
)

STOPWORDS = {
    "a",
    "about",
    "according",
    "after",
    "again",
    "against",
    "all",
    "also",
    "an",
    "and",
    "any",
    "are",
    "around",
    "as",
    "at",
    "be",
    "before",
    "between",
    "by",
    "can",
    "could",
    "contract",
    "contracts",
    "did",
    "do",
    "does",
    "during",
    "each",
    "event",
    "for",
    "from",
    "have",
    "if",
    "in",
    "into",
    "is",
    "it",
    "its",
    "kalshi",
    "market",
    "markets",
    "may",
    "more",
    "no",
    "not",
    "of",
    "on",
    "or",
    "outcome",
    "polymarket",
    "question",
    "resolve",
    "resolved",
    "resolves",
    "settle",
    "settles",
    "shall",
    "than",
    "that",
    "the",
    "their",
    "there",
    "this",
    "through",
    "to",
    "upon",
    "will",
    "with",
    "within",
    "would",
    "yes",
}

TOKEN_ALIASES = {
    "economic": "economy",
    "economics": "economy",
    "elections": "election",
    "mar": "march",
    "sept": "september",
    "usa": "us",
    "wins": "win",
    "won": "win",
}

TOKEN_EXPANSIONS = {
    "cpi": ("inflation",),
    "fed": ("federal", "reserve"),
    "fomc": ("fed", "federal", "reserve"),
    "gdp": ("economy",),
}

MONTHS = {
    "jan": "01",
    "january": "01",
    "feb": "02",
    "february": "02",
    "mar": "03",
    "march": "03",
    "apr": "04",
    "april": "04",
    "may": "05",
    "jun": "06",
    "june": "06",
    "jul": "07",
    "july": "07",
    "aug": "08",
    "august": "08",
    "sep": "09",
    "sept": "09",
    "september": "09",
    "oct": "10",
    "october": "10",
    "nov": "11",
    "november": "11",
    "dec": "12",
    "december": "12",
}


@dataclass(frozen=True)
class Event:
    source: str
    event_id: str
    title: str
    description: str = ""
    tags: tuple[str, ...] = ()
    category: str = ""
    date_fields: tuple[str, ...] = ()
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def all_text(self) -> str:
        parts = [self.title, self.description, self.category, " ".join(self.tags)]
        return " ".join(part for part in parts if part)


@dataclass(frozen=True)
class FeatureScore:
    name: str
    score: float
    weight: float


@dataclass(frozen=True)
class MatchResult:
    left: Event
    right: Event
    score: float
    label: str
    features: tuple[FeatureScore, ...]
    explanation: str
    cluster_id: str = ""


class UnionFind:
    def __init__(self, items: Iterable[str]) -> None:
        self.parent = {item: item for item in items}

    def find(self, item: str) -> str:
        parent = self.parent[item]
        if parent != item:
            self.parent[item] = self.find(parent)
        return self.parent[item]

    def union(self, left: str, right: str) -> None:
        root_left = self.find(left)
        root_right = self.find(right)
        if root_left != root_right:
            self.parent[root_right] = root_left


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Find prediction-market records that describe the same real-world event."
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="Input files in JSON, JSONL/NDJSON, or CSV format.",
    )
    parser.add_argument(
        "-o",
        "--output",
        help="Output path. Defaults to stdout. Extension controls JSON vs CSV.",
    )
    parser.add_argument(
        "--format",
        choices=("csv", "json"),
        help="Output format. Defaults to output extension, or JSON on stdout.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.78,
        help="Score at or above this value is labeled match. Default: 0.78",
    )
    parser.add_argument(
        "--review-threshold",
        type=float,
        default=0.62,
        help="Score at or above this value is labeled review. Default: 0.62",
    )
    parser.add_argument(
        "--all-pairs",
        action="store_true",
        help="Emit non-matches too. By default only match/review rows are written.",
    )
    parser.add_argument(
        "--include-same-source",
        action="store_true",
        help="Compare events from the same source as well as cross-source pairs.",
    )
    parser.add_argument(
        "--full-scan",
        action="store_true",
        help="Compare every eligible pair instead of blocking by shared signals.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=0,
        help="Keep only the best K candidates per left-side event. 0 keeps all.",
    )

    args = parser.parse_args(argv)

    events: list[Event] = []
    for input_path in args.inputs:
        path = Path(input_path)
        events.extend(load_events(path, default_source=path.stem))

    if len(events) < 2:
        parser.error("Need at least two events to compare.")

    results = find_matches(
        events,
        threshold=args.threshold,
        review_threshold=args.review_threshold,
        include_same_source=args.include_same_source,
        full_scan=args.full_scan,
        emit_all=args.all_pairs,
        top_k=args.top_k,
    )

    output_format = args.format or infer_output_format(args.output)
    write_results(results, output_format, args.output)
    return 0


def load_events(path: Path, default_source: str = "") -> list[Event]:
    if not path.exists():
        raise FileNotFoundError(path)

    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open(newline="", encoding="utf-8") as handle:
            return [
                normalize_record(dict(row), default_source=default_source)
                for row in csv.DictReader(handle)
            ]

    if suffix in {".jsonl", ".ndjson"}:
        records = []
        with path.open(encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_no}: invalid JSONL row") from exc
        return [normalize_record(record, default_source=default_source) for record in records]

    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)

    if isinstance(payload, dict):
        if isinstance(payload.get("events"), list):
            records = payload["events"]
        elif isinstance(payload.get("data"), list):
            records = payload["data"]
        elif isinstance(payload.get("results"), list):
            records = payload["results"]
        else:
            records = [payload]
    elif isinstance(payload, list):
        records = payload
    else:
        raise ValueError(f"{path}: expected a JSON object, array, or JSONL rows")

    return [normalize_record(record, default_source=default_source) for record in records]


def normalize_record(record: dict[str, Any], default_source: str = "") -> Event:
    lowered = {str(key).lower(): value for key, value in record.items()}
    source = str(first_present(lowered, SOURCE_KEYS, default_source) or default_source)
    event_id = str(first_present(lowered, ID_KEYS, "") or "")
    title = str(first_present(lowered, TITLE_KEYS, "") or "")
    description = " ".join(
        flatten_value(first_present(lowered, DESCRIPTION_KEYS, "") or "")
    ).strip()
    tags = tuple(
        dedupe_preserve_order(
            item.strip()
            for key in TAG_KEYS
            for item in parse_listish(lowered.get(key))
            if item and item.strip()
        )
    )
    category = str(first_present(lowered, ("category", "topic", "series", "group"), "") or "")
    date_fields = tuple(
        str(value)
        for key in DATE_KEYS
        for value in parse_listish(lowered.get(key))
        if value not in (None, "")
    )

    extra_text = []
    for key in EXTRA_TEXT_KEYS:
        if key in lowered:
            extra_text.extend(flatten_value(lowered[key]))
    if extra_text:
        extra_blob = " ".join(extra_text)
        description = f"{description} {extra_blob}".strip()

    if not title:
        title = description[:160] or event_id
    if not event_id:
        event_id = stable_record_id(source, title, description)

    return Event(
        source=source or default_source or "unknown",
        event_id=event_id,
        title=title,
        description=description,
        tags=tags,
        category=category,
        date_fields=date_fields,
        raw=record,
    )


def find_matches(
    events: list[Event],
    threshold: float = 0.78,
    review_threshold: float = 0.62,
    include_same_source: bool = False,
    full_scan: bool = False,
    emit_all: bool = False,
    top_k: int = 0,
) -> list[MatchResult]:
    pairs = candidate_pairs(
        events,
        include_same_source=include_same_source,
        full_scan=full_scan,
    )
    scored = [
        score_pair(events[left], events[right], threshold, review_threshold)
        for left, right in pairs
    ]

    if top_k > 0:
        scored = keep_top_k(scored, top_k)

    if not emit_all:
        scored = [result for result in scored if result.label in {"match", "review"}]

    scored.sort(
        key=lambda result: (
            result.label != "match",
            -result.score,
            result.left.source,
            result.left.event_id,
            result.right.source,
            result.right.event_id,
        )
    )
    return attach_cluster_ids(scored)


def candidate_pairs(
    events: list[Event],
    include_same_source: bool = False,
    full_scan: bool = False,
) -> list[tuple[int, int]]:
    if full_scan or len(events) <= 250:
        return [
            (left, right)
            for left, right in combinations(range(len(events)), 2)
            if include_same_source or events[left].source != events[right].source
        ]

    blocks: dict[str, set[int]] = defaultdict(set)
    for idx, event in enumerate(events):
        for key in blocking_keys(event):
            blocks[key].add(idx)

    pairs: set[tuple[int, int]] = set()
    for indexes in blocks.values():
        if len(indexes) > 500:
            continue
        for left, right in combinations(sorted(indexes), 2):
            if include_same_source or events[left].source != events[right].source:
                pairs.add((left, right))
    return sorted(pairs)


def blocking_keys(event: Event) -> set[str]:
    profile = profile_event(event)
    keys = set()
    for token in profile["title_tokens"]:
        if len(token) >= 4:
            keys.add(f"t:{token}")
    for token in profile["tag_tokens"]:
        if len(token) >= 4:
            keys.add(f"g:{token}")
    for date_token in profile["dates"]:
        keys.add(f"d:{date_token}")
        if re.fullmatch(r"20\d{2}-\d{2}-\d{2}", date_token):
            keys.add(f"y:{date_token[:4]}")
    for number in profile["numbers"]:
        keys.add(f"n:{number}")
    return keys or {f"fallback:{event.source}"}


def score_pair(
    left: Event,
    right: Event,
    threshold: float,
    review_threshold: float,
) -> MatchResult:
    left_profile = profile_event(left)
    right_profile = profile_event(right)

    title_token_score = jaccard(
        left_profile["title_tokens"], right_profile["title_tokens"]
    )
    title_containment_score = containment_score(
        left_profile["title_tokens"], right_profile["title_tokens"]
    )
    full_text_token_score = jaccard(
        left_profile["all_tokens"], right_profile["all_tokens"]
    )
    char_score = cosine_similarity(
        left_profile["char_ngrams"], right_profile["char_ngrams"]
    )
    sequence_score = SequenceMatcher(
        None, left_profile["title_text"], right_profile["title_text"]
    ).ratio()
    tag_score = jaccard(left_profile["tag_tokens"], right_profile["tag_tokens"])
    date_score = None
    number_score = None

    features = [
        FeatureScore("title_tokens", title_token_score, 0.24),
        FeatureScore("title_containment", title_containment_score, 0.18),
        FeatureScore("all_text_tokens", full_text_token_score, 0.16),
        FeatureScore("char_ngrams", char_score, 0.19),
        FeatureScore("sequence", sequence_score, 0.11),
    ]

    if left_profile["tag_tokens"] or right_profile["tag_tokens"]:
        features.append(FeatureScore("tags", tag_score, 0.06))

    if left_profile["dates"] or right_profile["dates"]:
        date_score = soft_set_score(left_profile["dates"], right_profile["dates"])
        features.append(FeatureScore("dates", date_score, 0.06))

    if left_profile["numbers"] or right_profile["numbers"]:
        number_score = number_set_score(left_profile["numbers"], right_profile["numbers"])
        features.append(FeatureScore("numbers", number_score, 0.04))

    score = weighted_average(features)
    bonus = agreement_bonus(
        title_token_score,
        title_containment_score,
        full_text_token_score,
        tag_score,
        date_score,
        number_score,
    )
    score += bonus
    score -= contradiction_penalty(left_profile, right_profile)
    score = clamp(score, 0.0, 1.0)

    if score >= threshold:
        label = "match"
    elif score >= review_threshold:
        label = "review"
    else:
        label = "no_match"

    return MatchResult(
        left=left,
        right=right,
        score=score,
        label=label,
        features=tuple(features),
        explanation=build_explanation(left_profile, right_profile, features, bonus),
    )


def profile_event(event: Event) -> dict[str, Any]:
    title_text = normalize_text(event.title)
    all_text = normalize_text(event.all_text)
    tag_text = normalize_text(" ".join([*event.tags, event.category]))
    date_text = " ".join([event.all_text, *event.date_fields])
    title_tokens = set(tokens(title_text))
    all_tokens = set(tokens(all_text))
    tag_tokens = set(tokens(tag_text))
    dates = extract_dates(date_text)
    numbers = extract_numbers(date_text)

    return {
        "title_text": title_text,
        "all_text": all_text,
        "title_tokens": title_tokens,
        "all_tokens": all_tokens,
        "tag_tokens": tag_tokens,
        "dates": dates,
        "numbers": numbers,
        "char_ngrams": char_ngrams(title_text),
    }


def normalize_text(value: str) -> str:
    value = unicodedata.normalize("NFKD", value)
    value = value.encode("ascii", "ignore").decode("ascii")
    value = value.lower()
    value = re.sub(r"\bu\.s\.?\b", " us ", value)
    value = value.replace(">=", " greater equal ")
    value = value.replace("<=", " less equal ")
    value = value.replace(">", " greater ")
    value = value.replace("<", " less ")
    value = re.sub(r"\babove\b|\bover\b", " greater ", value)
    value = re.sub(r"\bbelow\b|\bunder\b", " less ", value)
    value = value.replace("&", " and ")
    value = re.sub(r"['`]", "", value)
    value = re.sub(r"[^a-z0-9.%$+-]+", " ", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value


def tokens(text: str) -> Iterator[str]:
    for token in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text):
        token = canonical_token(token)
        if token and token not in STOPWORDS and (len(token) > 1 or token.isdigit()):
            yield token
            for expanded in TOKEN_EXPANSIONS.get(token, ()):
                yield expanded


def canonical_token(token: str) -> str:
    if re.fullmatch(r"\d+(?:\.\d+)?", token):
        return canonical_number(token)
    token = simple_stem(token)
    return TOKEN_ALIASES.get(token, token)


def simple_stem(token: str) -> str:
    if token.isdigit():
        return token
    for suffix in ("ingly", "edly", "ing", "edly", "ed", "es", "s"):
        if len(token) > len(suffix) + 3 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token


def char_ngrams(text: str, n: int = 3) -> Counter[str]:
    compact = re.sub(r"\s+", " ", text).strip()
    if not compact:
        return Counter()
    padded = f" {compact} "
    if len(padded) < n:
        return Counter({padded: 1})
    return Counter(padded[i : i + n] for i in range(len(padded) - n + 1))


def extract_dates(text: str) -> set[str]:
    normalized = normalize_text(text)
    found: set[str] = set()

    for match in re.finditer(r"\b(20\d{2})[-/](\d{1,2})[-/](\d{1,2})\b", normalized):
        year, month, day = match.groups()
        found.add(f"{year}-{int(month):02d}-{int(day):02d}")

    for match in re.finditer(r"\b(20\d{2})[-/](\d{1,2})\b", normalized):
        year, month = match.groups()
        found.add(f"{year}-{int(month):02d}")

    for match in re.finditer(r"\b(\d{1,2})[-/](\d{1,2})[-/](20\d{2})\b", normalized):
        month, day, year = match.groups()
        found.add(f"{year}-{int(month):02d}-{int(day):02d}")

    month_pattern = "|".join(sorted(MONTHS, key=len, reverse=True))
    for match in re.finditer(
        rf"\b({month_pattern})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+(20\d{{2}}))?\b",
        normalized,
    ):
        month_name, day, year = match.groups()
        month = MONTHS[month_name]
        if year:
            found.add(f"{year}-{month}-{int(day):02d}")
        else:
            found.add(f"{month}-{int(day):02d}")

    for match in re.finditer(
        rf"\b({month_pattern})\.?\s+(20\d{{2}})\b",
        normalized,
    ):
        month_name, year = match.groups()
        found.add(f"{year}-{MONTHS[month_name]}")

    for year in re.findall(r"\b20\d{2}\b", normalized):
        found.add(year)

    for raw in re.findall(r"\b20\d{2}-\d{2}-\d{2}t[0-9:.+-]+z?\b", normalized):
        parsed = parse_dateish(raw)
        if parsed:
            found.add(parsed)

    return found


def parse_dateish(value: str) -> str:
    try:
        parsed = datetime.fromisoformat(value.replace("z", "+00:00"))
    except ValueError:
        return ""
    return parsed.date().isoformat()


def extract_numbers(text: str) -> set[str]:
    normalized = normalize_text(text)
    normalized = re.sub(r"\b20\d{2}[-/]\d{1,2}(?:[-/]\d{1,2})?\b", " ", normalized)
    numbers = set()
    for match in re.finditer(r"(?<![a-z0-9.])[$+]?\d+(?:,\d{3})*(?:\.\d+)?%?", normalized):
        value = match.group(0).replace(",", "")
        if value.startswith("$"):
            value = value[1:]
        if len(value) >= 4 and re.fullmatch(r"20\d{2}", value):
            continue
        numbers.add(canonical_number(value))
    return numbers


def jaccard(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 0.0
    union = left | right
    if not union:
        return 0.0
    return len(left & right) / len(union)


def containment_score(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / min(len(left), len(right))


def soft_set_score(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 0.0
    if left & right:
        return 1.0
    if left and right:
        left_years = {value[:4] for value in left if re.match(r"20\d{2}", value)}
        right_years = {value[:4] for value in right if re.match(r"20\d{2}", value)}
        if left_years & right_years:
            return 0.45
        return 0.0
    return 0.2


def number_set_score(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 0.0
    if left & right:
        return 1.0

    left_bare = {value.rstrip("%") for value in left}
    right_bare = {value.rstrip("%") for value in right}
    if left_bare & right_bare:
        return 0.8

    if left and right:
        return 0.0
    return 0.2


def agreement_bonus(
    title_token_score: float,
    title_containment_score: float,
    full_text_token_score: float,
    tag_score: float,
    date_score: float | None,
    number_score: float | None,
) -> float:
    if title_containment_score < 0.65 or title_token_score < 0.45:
        return 0.0

    bonus = 0.03
    if title_containment_score >= 0.80:
        bonus += 0.02
    if full_text_token_score >= 0.60:
        bonus += 0.02
    if tag_score >= 0.50:
        bonus += 0.01
    if date_score is not None and date_score >= 1.0:
        bonus += 0.03
    if number_score is not None and number_score >= 0.80:
        bonus += 0.03
    return min(bonus, 0.10)


def canonical_number(value: str) -> str:
    suffix = "%" if value.endswith("%") else ""
    numeric = value.rstrip("%")
    try:
        parsed = float(numeric)
    except ValueError:
        return value
    if parsed.is_integer():
        return f"{int(parsed)}{suffix}"
    return f"{parsed:g}{suffix}"


def cosine_similarity(left: Counter[str], right: Counter[str]) -> float:
    if not left or not right:
        return 0.0
    dot = sum(count * right.get(key, 0) for key, count in left.items())
    left_norm = math.sqrt(sum(count * count for count in left.values()))
    right_norm = math.sqrt(sum(count * count for count in right.values()))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


def weighted_average(features: Iterable[FeatureScore]) -> float:
    total_weight = 0.0
    weighted_sum = 0.0
    for feature in features:
        weighted_sum += feature.score * feature.weight
        total_weight += feature.weight
    if total_weight == 0:
        return 0.0
    return weighted_sum / total_weight


def contradiction_penalty(left: dict[str, Any], right: dict[str, Any]) -> float:
    penalty = 0.0
    if left["dates"] and right["dates"] and not date_sets_compatible(
        left["dates"], right["dates"]
    ):
        penalty += 0.10
    if left["numbers"] and right["numbers"] and not left["numbers"] & right["numbers"]:
        if len(left["numbers"]) <= 3 and len(right["numbers"]) <= 3:
            penalty += 0.04
    return penalty


def date_sets_compatible(left: set[str], right: set[str]) -> bool:
    if left & right:
        return True
    left_years = {value[:4] for value in left if re.match(r"20\d{2}", value)}
    right_years = {value[:4] for value in right if re.match(r"20\d{2}", value)}
    return bool(left_years & right_years)


def build_explanation(
    left: dict[str, Any],
    right: dict[str, Any],
    features: Iterable[FeatureScore],
    bonus: float = 0.0,
) -> str:
    shared_tokens = sorted((left["title_tokens"] | left["tag_tokens"]) & (right["title_tokens"] | right["tag_tokens"]))
    shared_dates = sorted(left["dates"] & right["dates"])
    shared_numbers = sorted(left["numbers"] & right["numbers"])
    top_features = sorted(features, key=lambda item: item.score * item.weight, reverse=True)[:3]

    parts = [
        "features="
        + ",".join(f"{feature.name}:{feature.score:.2f}" for feature in top_features)
    ]
    if shared_tokens:
        parts.append("shared_tokens=" + ",".join(shared_tokens[:8]))
    if shared_dates:
        parts.append("shared_dates=" + ",".join(shared_dates[:5]))
    if shared_numbers:
        parts.append("shared_numbers=" + ",".join(shared_numbers[:5]))
    if bonus:
        parts.append(f"agreement_bonus={bonus:.2f}")
    return "; ".join(parts)


def keep_top_k(results: list[MatchResult], top_k: int) -> list[MatchResult]:
    grouped: dict[str, list[MatchResult]] = defaultdict(list)
    for result in results:
        grouped[event_key(result.left)].append(result)

    kept = []
    for group in grouped.values():
        kept.extend(sorted(group, key=lambda item: item.score, reverse=True)[:top_k])
    return kept


def attach_cluster_ids(results: list[MatchResult]) -> list[MatchResult]:
    match_results = [result for result in results if result.label == "match"]
    keys = {event_key(result.left) for result in match_results}
    keys.update(event_key(result.right) for result in match_results)
    union_find = UnionFind(keys)
    for result in match_results:
        union_find.union(event_key(result.left), event_key(result.right))

    cluster_names: dict[str, str] = {}
    next_cluster = 1
    updated = []
    for result in results:
        cluster_id = ""
        if result.label == "match":
            root = union_find.find(event_key(result.left))
            if root not in cluster_names:
                cluster_names[root] = f"C{next_cluster:04d}"
                next_cluster += 1
            cluster_id = cluster_names[root]
        updated.append(
            MatchResult(
                left=result.left,
                right=result.right,
                score=result.score,
                label=result.label,
                features=result.features,
                explanation=result.explanation,
                cluster_id=cluster_id,
            )
        )
    return updated


def write_results(results: list[MatchResult], output_format: str, output: str | None) -> None:
    if output_format == "csv":
        fieldnames = [
            "label",
            "score",
            "cluster_id",
            "source_a",
            "id_a",
            "title_a",
            "source_b",
            "id_b",
            "title_b",
            "explanation",
        ]
        if output:
            with Path(output).open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(result_to_row(result) for result in results)
        else:
            writer = csv.DictWriter(sys.stdout, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(result_to_row(result) for result in results)
        return

    payload = [result_to_json(result) for result in results]
    if output:
        with Path(output).open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
    else:
        json.dump(payload, sys.stdout, indent=2, sort_keys=True)
        sys.stdout.write("\n")


def infer_output_format(output: str | None) -> str:
    if output and Path(output).suffix.lower() == ".csv":
        return "csv"
    return "json"


def result_to_row(result: MatchResult) -> dict[str, Any]:
    return {
        "label": result.label,
        "score": f"{result.score:.4f}",
        "cluster_id": result.cluster_id,
        "source_a": result.left.source,
        "id_a": result.left.event_id,
        "title_a": result.left.title,
        "source_b": result.right.source,
        "id_b": result.right.event_id,
        "title_b": result.right.title,
        "explanation": result.explanation,
    }


def result_to_json(result: MatchResult) -> dict[str, Any]:
    return {
        **result_to_row(result),
        "score": round(result.score, 4),
        "features": {
            feature.name: round(feature.score, 4) for feature in result.features
        },
    }


def first_present(
    record: dict[str, Any],
    keys: Iterable[str],
    default: Any = None,
) -> Any:
    for key in keys:
        if key in record and record[key] not in (None, ""):
            return record[key]
    return default


def parse_listish(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list | tuple | set):
        return [str(item) for item in value if item not in (None, "")]
    if isinstance(value, dict):
        return [str(item) for item in flatten_value(value)]
    text = str(value).strip()
    if not text:
        return []
    if text.startswith("["):
        try:
            decoded = json.loads(text)
        except json.JSONDecodeError:
            decoded = None
        if isinstance(decoded, list):
            return [str(item) for item in decoded if item not in (None, "")]
    return [item.strip() for item in re.split(r"[,|;]", text) if item.strip()]


def flatten_value(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, int | float | bool):
        return [str(value)]
    if isinstance(value, list | tuple | set):
        flattened = []
        for item in value:
            flattened.extend(flatten_value(item))
        return flattened
    if isinstance(value, dict):
        flattened = []
        for key, nested in value.items():
            if str(key).lower() in {"id", "event_id", "condition_id", "image", "icon"}:
                continue
            flattened.extend(flatten_value(nested))
        return flattened
    return [str(value)]


def dedupe_preserve_order(values: Iterable[str]) -> list[str]:
    seen = set()
    unique = []
    for value in values:
        if value not in seen:
            seen.add(value)
            unique.append(value)
    return unique


def stable_record_id(source: str, title: str, description: str) -> str:
    basis = normalize_text(f"{source} {title} {description}")[:120]
    return re.sub(r"[^a-z0-9]+", "-", basis).strip("-") or "unknown"


def event_key(event: Event) -> str:
    return f"{event.source}:{event.event_id}"


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(value, upper))


if __name__ == "__main__":
    raise SystemExit(main())
