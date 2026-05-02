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

try:
    from rapidfuzz import fuzz
except ImportError:  # pragma: no cover - exercised when optional deps are absent.
    fuzz = None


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

DOMAIN_KEYWORDS = {
    "crypto": {"bitcoin", "btc", "ethereum", "eth", "crypto", "solana", "xrp"},
    "economy": {
        "cpi",
        "economy",
        "fed",
        "federal",
        "fomc",
        "gdp",
        "inflation",
        "interest",
        "jobs",
        "payroll",
        "recession",
        "reserve",
        "unemployment",
    },
    "elections": {
        "ballot",
        "congress",
        "democrat",
        "election",
        "electoral",
        "nominee",
        "president",
        "presidential",
        "republican",
        "senate",
        "trump",
    },
    "sports": {
        "championship",
        "chiefs",
        "eagles",
        "nfl",
        "nba",
        "nhl",
        "mlb",
        "soccer",
        "super",
        "bowl",
        "world",
        "cup",
    },
    "weather": {"hurricane", "rain", "snow", "storm", "temperature", "weather"},
}

METRIC_KEYWORDS = {
    "cpi_inflation": {"cpi", "inflation", "yoy"},
    "election_win": {
        "election",
        "electoral",
        "nominee",
        "president",
        "presidential",
        "senate",
        "win",
    },
    "fed_rate": {"fed", "federal", "fomc", "rate", "reserve"},
    "gdp": {"gdp"},
    "sports_title": {"championship", "super", "bowl", "world", "cup", "win"},
    "price": {"price", "marketcap", "cap", "dollar", "usd", "bitcoin", "btc", "eth"},
    "weather": {"hurricane", "rain", "snow", "storm", "temperature"},
}

GEOGRAPHY_ALIASES = {
    "america": "us",
    "american": "us",
    "california": "california",
    "ca": "california",
    "canada": "canada",
    "china": "china",
    "europe": "europe",
    "eu": "europe",
    "florida": "florida",
    "new york": "new york",
    "ny": "new york",
    "uk": "uk",
    "united kingdom": "uk",
    "united states": "us",
    "u s": "us",
    "us": "us",
    "usa": "us",
}

COMPARATOR_ALIASES = {
    "above": "greater",
    "below": "less",
    "exceed": "greater",
    "greater": "greater",
    "less": "less",
    "over": "greater",
    "under": "less",
}

GENERIC_ENTITY_TOKENS = {
    "cpi",
    "election",
    "fed",
    "fomc",
    "gdp",
    "march",
    "market",
    "nfl",
    "presidential",
    "super",
    "bowl",
    "us",
    "u",
    "s",
    "will",
    "yoy",
}

DEFAULT_FEATURE_WEIGHTS = {
    "title_token_jaccard": 0.12,
    "title_token_containment": 0.11,
    "all_text_token_jaccard": 0.08,
    "char_ngram_cosine": 0.08,
    "sequence_ratio": 0.05,
    "fuzzy_ratio": 0.05,
    "fuzzy_partial_ratio": 0.05,
    "fuzzy_token_sort_ratio": 0.06,
    "fuzzy_token_set_ratio": 0.10,
    "tag_jaccard": 0.04,
    "date_score": 0.08,
    "number_score": 0.05,
    "entity_jaccard": 0.08,
    "entity_containment": 0.06,
    "domain_score": 0.04,
    "metric_score": 0.07,
    "geography_score": 0.03,
    "comparator_score": 0.02,
    "embedding_similarity": 0.13,
}

FEATURE_PENALTIES = {
    "date_conflict": 0.18,
    "number_conflict": 0.12,
    "domain_conflict": 0.07,
    "metric_conflict": 0.08,
    "entity_conflict": 0.08,
    "comparator_conflict": 0.05,
    "geography_conflict": 0.05,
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


@dataclass(frozen=True)
class EventSignature:
    entities: frozenset[str]
    domains: frozenset[str]
    metrics: frozenset[str]
    geographies: frozenset[str]
    comparators: frozenset[str]


@dataclass(frozen=True)
class ScoringModel:
    feature_names: tuple[str, ...]
    weights: dict[str, float]
    intercept: float = 0.0
    threshold: float | None = None
    review_threshold: float | None = None


class EmbeddingScorer:
    """Lazy sentence-transformer wrapper with an in-process text cache."""

    def __init__(self, model_name: str) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - optional dependency.
            raise RuntimeError(
                "Install sentence-transformers or omit --embeddings."
            ) from exc

        self.model = SentenceTransformer(model_name)
        self.cache: dict[str, list[float]] = {}

    def similarity(self, left: str, right: str) -> float:
        left_vec = self._encode(left)
        right_vec = self._encode(right)
        return vector_cosine(left_vec, right_vec)

    def _encode(self, text: str) -> list[float]:
        text = normalize_text(text)
        if text not in self.cache:
            vector = self.model.encode(text, normalize_embeddings=True)
            self.cache[text] = [float(value) for value in vector]
        return self.cache[text]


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
        default=None,
        help="Score at or above this value is labeled match. Default: model value or 0.78",
    )
    parser.add_argument(
        "--review-threshold",
        type=float,
        default=None,
        help="Score at or above this value is labeled review. Default: model value or 0.62",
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
    parser.add_argument(
        "--candidate-neighbors",
        type=int,
        default=25,
        help="For large inputs, add top-N TF-IDF nearest-neighbor candidates. 0 disables.",
    )
    parser.add_argument(
        "--model",
        help="Optional JSON scoring model created by train_matcher.py.",
    )
    parser.add_argument(
        "--embeddings",
        action="store_true",
        help="Add a sentence-transformer semantic similarity feature.",
    )
    parser.add_argument(
        "--embedding-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Sentence-transformer model name used with --embeddings.",
    )

    args = parser.parse_args(argv)

    events: list[Event] = []
    for input_path in args.inputs:
        path = Path(input_path)
        events.extend(load_events(path, default_source=path.stem))

    if len(events) < 2:
        parser.error("Need at least two events to compare.")

    scoring_model = load_scoring_model(Path(args.model)) if args.model else None
    embedding_scorer = (
        EmbeddingScorer(args.embedding_model) if args.embeddings else None
    )
    threshold = args.threshold
    if threshold is None:
        threshold = scoring_model.threshold if scoring_model else None
    if threshold is None:
        threshold = 0.78

    review_threshold = args.review_threshold
    if review_threshold is None:
        review_threshold = scoring_model.review_threshold if scoring_model else None
    if review_threshold is None:
        review_threshold = 0.62

    results = find_matches(
        events,
        threshold=threshold,
        review_threshold=review_threshold,
        include_same_source=args.include_same_source,
        full_scan=args.full_scan,
        emit_all=args.all_pairs,
        top_k=args.top_k,
        candidate_neighbors=args.candidate_neighbors,
        scoring_model=scoring_model,
        embedding_scorer=embedding_scorer,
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
    candidate_neighbors: int = 25,
    scoring_model: ScoringModel | None = None,
    embedding_scorer: EmbeddingScorer | None = None,
) -> list[MatchResult]:
    pairs = candidate_pairs(
        events,
        include_same_source=include_same_source,
        full_scan=full_scan,
        candidate_neighbors=candidate_neighbors,
    )
    scored = [
        score_pair(
            events[left],
            events[right],
            threshold,
            review_threshold,
            scoring_model=scoring_model,
            embedding_scorer=embedding_scorer,
        )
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
    candidate_neighbors: int = 25,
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
    max_block_size = max(50, min(500, len(events) // 20))
    for indexes in blocks.values():
        if len(indexes) > max_block_size:
            continue
        for left, right in combinations(sorted(indexes), 2):
            if include_same_source or events[left].source != events[right].source:
                pairs.add((left, right))
    if candidate_neighbors > 0:
        pairs.update(
            tfidf_candidate_pairs(
                events,
                candidate_neighbors=candidate_neighbors,
                include_same_source=include_same_source,
            )
        )
    return sorted(pairs)


def tfidf_candidate_pairs(
    events: list[Event],
    candidate_neighbors: int,
    include_same_source: bool = False,
) -> set[tuple[int, int]]:
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.neighbors import NearestNeighbors
    except ImportError:
        return set()

    if len(events) < 2:
        return set()

    texts = [normalize_text(event.all_text) for event in events]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    matrix = vectorizer.fit_transform(texts)
    neighbor_count = min(len(events), max(candidate_neighbors + 1, 2))
    nearest = NearestNeighbors(metric="cosine", algorithm="brute")
    nearest.fit(matrix)
    _, indexes = nearest.kneighbors(matrix, n_neighbors=neighbor_count)

    pairs = set()
    for left, neighbors in enumerate(indexes):
        for right in neighbors:
            right = int(right)
            if left == right:
                continue
            if not include_same_source and events[left].source == events[right].source:
                continue
            pairs.add(tuple(sorted((left, right))))
    return pairs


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
    signature = profile["signature"]
    for entity in signature.entities:
        if len(entity) >= 4:
            keys.add(f"e:{entity}")
    for metric in signature.metrics:
        keys.add(f"m:{metric}")
    for geo in signature.geographies:
        keys.add(f"geo:{geo}")
    return keys or {f"fallback:{event.source}"}


def score_pair(
    left: Event,
    right: Event,
    threshold: float,
    review_threshold: float,
    scoring_model: ScoringModel | None = None,
    embedding_scorer: EmbeddingScorer | None = None,
) -> MatchResult:
    left_profile = profile_event(left)
    right_profile = profile_event(right)

    feature_values = extract_pair_features_from_profiles(
        left_profile,
        right_profile,
        left,
        right,
        embedding_scorer=embedding_scorer,
    )
    if scoring_model:
        score = score_with_model(feature_values, scoring_model)
    else:
        score = heuristic_score(feature_values)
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
        features=feature_scores_from_values(feature_values),
        explanation=build_explanation(left_profile, right_profile, feature_values),
    )


def extract_pair_features(
    left: Event,
    right: Event,
    embedding_scorer: EmbeddingScorer | None = None,
) -> dict[str, float]:
    return extract_pair_features_from_profiles(
        profile_event(left),
        profile_event(right),
        left,
        right,
        embedding_scorer=embedding_scorer,
    )


def extract_pair_features_from_profiles(
    left_profile: dict[str, Any],
    right_profile: dict[str, Any],
    left: Event,
    right: Event,
    embedding_scorer: EmbeddingScorer | None = None,
) -> dict[str, float]:
    title_a = left_profile["title_text"]
    title_b = right_profile["title_text"]
    fuzzy_scores = fuzzy_text_scores(title_a, title_b)
    date_score, date_conflict = date_compatibility_score(
        left_profile["dates"], right_profile["dates"]
    )
    number_score, number_conflict = number_compatibility_score(
        left_profile["numbers"], right_profile["numbers"]
    )
    signature_features = signature_similarity(
        left_profile["signature"], right_profile["signature"]
    )

    features = {
        "title_token_jaccard": jaccard(
            left_profile["title_tokens"], right_profile["title_tokens"]
        ),
        "title_token_containment": containment_score(
            left_profile["title_tokens"], right_profile["title_tokens"]
        ),
        "all_text_token_jaccard": jaccard(
            left_profile["all_tokens"], right_profile["all_tokens"]
        ),
        "char_ngram_cosine": cosine_similarity(
            left_profile["char_ngrams"], right_profile["char_ngrams"]
        ),
        "sequence_ratio": SequenceMatcher(None, title_a, title_b).ratio(),
        "tag_jaccard": jaccard(left_profile["tag_tokens"], right_profile["tag_tokens"]),
        "date_score": date_score,
        "date_conflict": date_conflict,
        "number_score": number_score,
        "number_conflict": number_conflict,
        **fuzzy_scores,
        **signature_features,
    }

    if embedding_scorer:
        features["embedding_similarity"] = embedding_scorer.similarity(
            left.all_text, right.all_text
        )

    return features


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
    signature = extract_signature(event, all_tokens, tag_tokens)

    return {
        "title_text": title_text,
        "all_text": all_text,
        "title_tokens": title_tokens,
        "all_tokens": all_tokens,
        "tag_tokens": tag_tokens,
        "dates": dates,
        "numbers": numbers,
        "char_ngrams": char_ngrams(title_text),
        "signature": signature,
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


def extract_signature(
    event: Event,
    all_tokens: set[str],
    tag_tokens: set[str],
) -> EventSignature:
    text = normalize_text(event.all_text)
    domains = {
        domain
        for domain, keywords in DOMAIN_KEYWORDS.items()
        if all_tokens & keywords or tag_tokens & keywords
    }
    metrics = extract_metrics(all_tokens, domains)
    geographies = extract_geographies(text)
    comparators = {
        COMPARATOR_ALIASES[token]
        for token in all_tokens
        if token in COMPARATOR_ALIASES
    }
    entities = extract_entity_terms(event)

    return EventSignature(
        entities=frozenset(entities),
        domains=frozenset(domains),
        metrics=frozenset(metrics),
        geographies=frozenset(geographies),
        comparators=frozenset(comparators),
    )


def extract_geographies(text: str) -> set[str]:
    geographies = set()
    padded = f" {text} "
    for alias, canonical in GEOGRAPHY_ALIASES.items():
        normalized_alias = normalize_text(alias)
        if f" {normalized_alias} " in padded:
            geographies.add(canonical)
    return geographies


def extract_metrics(all_tokens: set[str], domains: set[str]) -> set[str]:
    metrics = set()
    if {"cpi", "inflation", "yoy"} & all_tokens:
        metrics.add("cpi_inflation")
    if "elections" in domains and {"election", "nominee", "presidential", "senate", "win"} & all_tokens:
        metrics.add("election_win")
    if {"fed", "federal", "fomc", "reserve"} & all_tokens and "rate" in all_tokens:
        metrics.add("fed_rate")
    if "gdp" in all_tokens:
        metrics.add("gdp")
    if "sports" in domains and {"championship", "super", "bowl", "cup", "win"} & all_tokens:
        metrics.add("sports_title")
    if {"price", "marketcap", "bitcoin", "btc", "ethereum", "eth"} & all_tokens:
        metrics.add("price")
    if "weather" in domains:
        metrics.add("weather")
    return metrics


def extract_entity_terms(event: Event) -> set[str]:
    terms = set()
    raw_text = " ".join([event.title, event.description])
    for phrase in re.findall(
        r"\b(?:[A-Z][a-z]+|[A-Z]{2,})(?:\s+(?:[A-Z][a-z]+|[A-Z]{2,}))*\b",
        raw_text,
    ):
        normalized_phrase = normalize_text(phrase)
        phrase_tokens = [
            token
            for token in tokens(normalized_phrase)
            if token not in GENERIC_ENTITY_TOKENS and len(token) >= 3
        ]
        if not phrase_tokens:
            continue
        if len(phrase_tokens) > 1:
            terms.add(" ".join(phrase_tokens))
        terms.update(phrase_tokens)

    # Add useful lower-case entities often written without full proper casing.
    normalized = normalize_text(raw_text)
    for candidate in ("bitcoin", "btc", "ethereum", "eth", "chiefs", "eagles", "trump"):
        if re.search(rf"\b{re.escape(candidate)}\b", normalized):
            terms.add(TOKEN_ALIASES.get(candidate, candidate))
    return terms


def fuzzy_text_scores(left: str, right: str) -> dict[str, float]:
    if fuzz:
        return {
            "fuzzy_ratio": fuzz.ratio(left, right) / 100,
            "fuzzy_partial_ratio": fuzz.partial_ratio(left, right) / 100,
            "fuzzy_token_sort_ratio": fuzz.token_sort_ratio(left, right) / 100,
            "fuzzy_token_set_ratio": fuzz.token_set_ratio(left, right) / 100,
        }

    ratio = SequenceMatcher(None, left, right).ratio()
    left_tokens = " ".join(sorted(left.split()))
    right_tokens = " ".join(sorted(right.split()))
    token_sort = SequenceMatcher(None, left_tokens, right_tokens).ratio()
    return {
        "fuzzy_ratio": ratio,
        "fuzzy_partial_ratio": ratio,
        "fuzzy_token_sort_ratio": token_sort,
        "fuzzy_token_set_ratio": containment_ratio_from_text(left, right),
    }


def containment_ratio_from_text(left: str, right: str) -> float:
    left_tokens = set(tokens(left))
    right_tokens = set(tokens(right))
    return containment_score(left_tokens, right_tokens)


def signature_similarity(left: EventSignature, right: EventSignature) -> dict[str, float]:
    entity_jaccard = jaccard(set(left.entities), set(right.entities))
    entity_containment = containment_score(set(left.entities), set(right.entities))
    domain_score = soft_set_score(set(left.domains), set(right.domains))
    metric_score = soft_set_score(set(left.metrics), set(right.metrics))
    geography_score = soft_set_score(set(left.geographies), set(right.geographies))
    comparator_score = comparator_compatibility_score(left.comparators, right.comparators)

    return {
        "entity_jaccard": entity_jaccard,
        "entity_containment": entity_containment,
        "entity_conflict": conflict_flag(left.entities, right.entities),
        "domain_score": domain_score,
        "domain_conflict": conflict_flag(left.domains, right.domains),
        "metric_score": metric_score,
        "metric_conflict": conflict_flag(left.metrics, right.metrics),
        "geography_score": geography_score,
        "geography_conflict": conflict_flag(left.geographies, right.geographies),
        "comparator_score": comparator_score,
        "comparator_conflict": comparator_conflict_flag(left.comparators, right.comparators),
    }


def conflict_flag(left: Iterable[str], right: Iterable[str]) -> float:
    left_set = set(left)
    right_set = set(right)
    if left_set and right_set and not left_set & right_set:
        return 1.0
    return 0.0


def comparator_compatibility_score(left: Iterable[str], right: Iterable[str]) -> float:
    left_set = set(left)
    right_set = set(right)
    if not left_set and not right_set:
        return 0.0
    if left_set & right_set:
        return 1.0
    if left_set and right_set:
        return 0.0
    return 0.2


def comparator_conflict_flag(left: Iterable[str], right: Iterable[str]) -> float:
    left_set = set(left)
    right_set = set(right)
    if left_set and right_set and not left_set & right_set:
        return 1.0
    return 0.0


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


def date_compatibility_score(left: set[str], right: set[str]) -> tuple[float, float]:
    if not left and not right:
        return 0.0, 0.0
    if not left or not right:
        return 0.2, 0.0
    conflict = specific_date_conflict(left, right)
    if conflict:
        left_years = {value[:4] for value in left if re.match(r"20\d{2}", value)}
        right_years = {value[:4] for value in right if re.match(r"20\d{2}", value)}
        if left_years & right_years:
            return 0.45, 1.0
        return 0.0, 1.0
    if any_dates_compatible(left, right):
        if left & right:
            return 1.0, 0.0
        return 0.75, 0.0

    left_years = {value[:4] for value in left if re.match(r"20\d{2}", value)}
    right_years = {value[:4] for value in right if re.match(r"20\d{2}", value)}
    if left_years & right_years:
        return 0.45, specific_date_conflict(left, right)
    return 0.0, 1.0


def any_dates_compatible(left: set[str], right: set[str]) -> bool:
    return any(date_values_compatible(left_value, right_value) for left_value in left for right_value in right)


def date_values_compatible(left: str, right: str) -> bool:
    if left == right:
        return True
    return left.startswith(f"{right}-") or right.startswith(f"{left}-")


def specific_date_conflict(left: set[str], right: set[str]) -> float:
    left_specific = {value for value in left if len(value) >= 7}
    right_specific = {value for value in right if len(value) >= 7}
    if left_specific and right_specific and not any_dates_compatible(left_specific, right_specific):
        return 1.0
    return 0.0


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


def number_compatibility_score(left: set[str], right: set[str]) -> tuple[float, float]:
    score = number_set_score(left, right)
    conflict = 0.0
    if left and right:
        left_bare = {value.rstrip("%") for value in left}
        right_bare = {value.rstrip("%") for value in right}
        if not (left & right or left_bare & right_bare):
            conflict = 1.0
    return score, conflict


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


def vector_cosine(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = sum(left_value * right_value for left_value, right_value in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return clamp(dot / (left_norm * right_norm), 0.0, 1.0)


def weighted_average(features: Iterable[FeatureScore]) -> float:
    total_weight = 0.0
    weighted_sum = 0.0
    for feature in features:
        weighted_sum += feature.score * feature.weight
        total_weight += feature.weight
    if total_weight == 0:
        return 0.0
    return weighted_sum / total_weight


def heuristic_score(features: dict[str, float]) -> float:
    weighted_sum = 0.0
    total_weight = 0.0
    for name, weight in DEFAULT_FEATURE_WEIGHTS.items():
        if name in features:
            weighted_sum += features[name] * weight
            total_weight += weight

    score = weighted_sum / total_weight if total_weight else 0.0
    score += feature_agreement_bonus(features)
    for name, penalty in FEATURE_PENALTIES.items():
        score -= features.get(name, 0.0) * penalty
    return clamp(score, 0.0, 1.0)


def feature_agreement_bonus(features: dict[str, float]) -> float:
    if features.get("title_token_containment", 0.0) < 0.65:
        return 0.0
    if features.get("title_token_jaccard", 0.0) < 0.40:
        return 0.0

    bonus = 0.03
    if features.get("fuzzy_token_set_ratio", 0.0) >= 0.85:
        bonus += 0.02
    if features.get("all_text_token_jaccard", 0.0) >= 0.60:
        bonus += 0.02
    if features.get("date_score", 0.0) >= 0.75:
        bonus += 0.03
    if features.get("number_score", 0.0) >= 0.80:
        bonus += 0.03
    if features.get("entity_containment", 0.0) >= 0.50:
        bonus += 0.02
    if features.get("embedding_similarity", 0.0) >= 0.80:
        bonus += 0.02
    return min(bonus, 0.12)


def score_with_model(features: dict[str, float], model: ScoringModel) -> float:
    logit = model.intercept
    for name in model.feature_names:
        logit += features.get(name, 0.0) * model.weights.get(name, 0.0)
    return sigmoid(logit)


def feature_scores_from_values(features: dict[str, float]) -> tuple[FeatureScore, ...]:
    scored = []
    for name, score in sorted(features.items()):
        weight = DEFAULT_FEATURE_WEIGHTS.get(name, -FEATURE_PENALTIES.get(name, 0.0))
        scored.append(FeatureScore(name, score, weight))
    return tuple(scored)


def sigmoid(value: float) -> float:
    if value >= 0:
        return 1 / (1 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1 + exp_value)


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
    features: dict[str, float],
) -> str:
    shared_tokens = sorted((left["title_tokens"] | left["tag_tokens"]) & (right["title_tokens"] | right["tag_tokens"]))
    shared_dates = sorted(left["dates"] & right["dates"])
    shared_numbers = sorted(left["numbers"] & right["numbers"])
    shared_entities = sorted(left["signature"].entities & right["signature"].entities)
    shared_metrics = sorted(left["signature"].metrics & right["signature"].metrics)
    top_features = top_feature_items(features, limit=4)

    parts = [
        "features="
        + ",".join(f"{name}:{score:.2f}" for name, score in top_features)
    ]
    if shared_tokens:
        parts.append("shared_tokens=" + ",".join(shared_tokens[:8]))
    if shared_dates:
        parts.append("shared_dates=" + ",".join(shared_dates[:5]))
    if shared_numbers:
        parts.append("shared_numbers=" + ",".join(shared_numbers[:5]))
    if shared_entities:
        parts.append("shared_entities=" + ",".join(shared_entities[:5]))
    if shared_metrics:
        parts.append("shared_metrics=" + ",".join(shared_metrics[:5]))
    conflicts = [
        name
        for name in sorted(FEATURE_PENALTIES)
        if features.get(name, 0.0) >= 1.0
    ]
    if conflicts:
        parts.append("conflicts=" + ",".join(conflicts))
    return "; ".join(parts)


def top_feature_items(features: dict[str, float], limit: int) -> list[tuple[str, float]]:
    positive = [
        (name, score, DEFAULT_FEATURE_WEIGHTS.get(name, 0.0) * score)
        for name, score in features.items()
        if name in DEFAULT_FEATURE_WEIGHTS
    ]
    positive.sort(key=lambda item: item[2], reverse=True)
    return [(name, score) for name, score, _ in positive[:limit]]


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


def load_scoring_model(path: Path) -> ScoringModel:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)

    weights_payload = payload.get("weights", {})
    if not isinstance(weights_payload, dict):
        raise ValueError(f"{path}: model weights must be an object")

    feature_names = tuple(payload.get("features") or sorted(weights_payload))
    return ScoringModel(
        feature_names=feature_names,
        weights={str(key): float(value) for key, value in weights_payload.items()},
        intercept=float(payload.get("intercept", 0.0)),
        threshold=maybe_float(payload.get("threshold")),
        review_threshold=maybe_float(payload.get("review_threshold")),
    )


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


def maybe_float(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)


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
