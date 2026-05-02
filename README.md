# Cross-Platform Event Matching

This repository contains a small methodology and CLI tool for matching records that refer to the same real-world event across platforms such as Kalshi and Polymarket, even when names, tags, and IDs differ.

## Methodology

1. **Canonicalize records**
   Normalize every platform export into a common shape: `source`, `event_id`, `title`, `description`, `tags`, `category`, and date-like fields. Preserve the raw record for audit/debugging.

2. **Normalize comparable text**
   Lowercase, strip punctuation/accents, remove platform boilerplate words, and tokenize the title, tags, and description. Extract structured signals such as dates, years, percentages, prices, and other numeric thresholds.

3. **Generate candidates with blocking**
   Avoid all-pairs comparison at scale. Put records into blocks based on shared title tokens, tags, dates, years, and numeric thresholds, then score only records that share at least one useful signal. For small files, the tool scans all pairs.

4. **Score multiple signals**
   Pair scores combine:
   - title token overlap
   - full text token overlap
   - character n-gram similarity
   - sequence similarity
   - tag/category overlap
   - date compatibility
   - number/threshold compatibility

   Date and numeric contradictions apply small penalties. The score remains explainable, which is useful for human review and threshold tuning.

5. **Label and cluster**
   Pairs above `--threshold` are labeled `match`; pairs above `--review-threshold` are labeled `review`. Matched pairs are connected into cluster IDs so the same event can span more than two sources.

6. **Evaluate and tune**
   Build a labeled set of known matches and non-matches. Track precision for `match` rows and recall across `match + review` rows. Tune thresholds and feature weights with that labeled set before automating downstream merges.

## Usage

```bash
python3 event_matcher.py examples/events.jsonl --output matches.csv
```

Multiple files are supported. If a record lacks a `source`, the filename stem is used.

```bash
python3 event_matcher.py kalshi_events.json polymarket_events.csv --output matches.json
```

Use a review queue:

```bash
python3 event_matcher.py events.jsonl \
  --threshold 0.80 \
  --review-threshold 0.60 \
  --output matches.csv
```

Emit every scored pair, including non-matches:

```bash
python3 event_matcher.py events.jsonl --all-pairs --output scored_pairs.csv
```

## Input Schema

The loader accepts JSON, JSONL/NDJSON, and CSV. Field names are flexible:

- source: `source`, `platform`, `venue`, `exchange`
- ID: `event_id`, `id`, `ticker`, `slug`, `market_id`, `condition_id`
- title: `title`, `name`, `question`, `headline`, `event_title`
- text: `description`, `subtitle`, `details`, `rules`, `resolution_criteria`
- tags: `tags`, `tag`, `categories`, `category`, `topics`, `topic`
- dates: `date`, `event_date`, `end_date`, `close_time`, `expiration_time`, `resolution_date`

Example JSONL:

```jsonl
{"source":"kalshi","event_id":"KXPRESTRUMP-24","title":"Will Donald Trump win the 2024 US presidential election?","tags":["Politics","Elections"],"end_date":"2024-11-05"}
{"source":"polymarket","event_id":"0xabc","question":"Donald Trump wins 2024 U.S. Presidential Election?","tags":["Politics"],"resolution_date":"2024-11-05"}
```

## Output

CSV/JSON output includes:

- `label`: `match`, `review`, or `no_match` when `--all-pairs` is used
- `score`: normalized 0-1 similarity score
- `cluster_id`: connected component ID for confident matches
- source/ID/title for both records
- `explanation`: top feature scores and shared signals

## Production Extensions

This first version is deterministic and dependency-free. For higher recall on very differently worded events, add an embedding feature after the canonicalization step, then keep the same explainable scoring and review thresholds. For high-stakes merges, also add a parser that extracts normalized event templates such as `{entity, action, metric, threshold, date, source_of_truth}` and require template compatibility before auto-merging.
