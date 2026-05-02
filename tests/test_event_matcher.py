import json
import tempfile
import unittest
from pathlib import Path

from event_matcher import Event, extract_pair_features, find_matches, load_scoring_model, score_pair


class EventMatcherTests(unittest.TestCase):
    def test_obvious_cross_platform_match_scores_high(self):
        left = Event(
            source="kalshi",
            event_id="KXPRESTRUMP-24",
            title="Will Donald Trump win the 2024 US presidential election?",
            tags=("Politics", "Elections"),
            date_fields=("2024-11-05",),
        )
        right = Event(
            source="polymarket",
            event_id="0xtrump2024",
            title="Donald Trump wins 2024 U.S. Presidential Election?",
            tags=("Politics",),
            date_fields=("2024-11-05",),
        )

        result = score_pair(left, right, threshold=0.78, review_threshold=0.62)

        self.assertEqual(result.label, "match")
        self.assertGreaterEqual(result.score, 0.78)
        self.assertIn("shared_tokens", result.explanation)

    def test_different_event_with_shared_year_stays_below_match_threshold(self):
        left = Event(
            source="kalshi",
            event_id="KXPRESTRUMP-24",
            title="Will Donald Trump win the 2024 US presidential election?",
            tags=("Politics", "Elections"),
            date_fields=("2024-11-05",),
        )
        right = Event(
            source="polymarket",
            event_id="0xsenate2024",
            title="Republicans win control of the Senate in 2024?",
            tags=("Politics",),
            date_fields=("2024-11-05",),
        )

        result = score_pair(left, right, threshold=0.78, review_threshold=0.62)

        self.assertNotEqual(result.label, "match")

    def test_cluster_ids_attach_to_confident_matches(self):
        events = [
            Event("kalshi", "k1", "Will CPI inflation be above 3% in March 2025?"),
            Event("polymarket", "p1", "US CPI YoY > 3% for Mar 2025?"),
            Event("polymarket", "p2", "Will the Chiefs win the 2025 Super Bowl?"),
        ]

        results = find_matches(events, threshold=0.70, review_threshold=0.55)
        matches = [result for result in results if result.label == "match"]

        self.assertEqual(len(matches), 1)
        self.assertTrue(matches[0].cluster_id.startswith("C"))

    def test_structured_conflict_keeps_same_topic_non_match_low(self):
        left = Event(
            source="kalshi",
            event_id="president",
            title="Will Donald Trump win the 2024 US presidential election?",
            date_fields=("2024-11-05",),
        )
        right = Event(
            source="polymarket",
            event_id="senate",
            title="Republicans win control of the Senate in 2024?",
            date_fields=("2024-11-05",),
        )

        result = score_pair(left, right, threshold=0.78, review_threshold=0.62)

        self.assertEqual(result.label, "no_match")
        self.assertLess(result.score, 0.62)
        self.assertIn("conflicts=entity_conflict", result.explanation)

    def test_month_mismatch_sets_date_conflict(self):
        left = Event("kalshi", "mar", "Will CPI be above 3% in March 2025?")
        right = Event("polymarket", "apr", "US CPI > 3% for April 2025?")

        features = extract_pair_features(left, right)

        self.assertEqual(features["date_conflict"], 1.0)
        self.assertLess(features["date_score"], 1.0)

    def test_json_model_can_score_without_sklearn_runtime(self):
        payload = {
            "features": ["title_token_jaccard"],
            "weights": {"title_token_jaccard": 5.0},
            "intercept": -2.0,
            "threshold": 0.7,
            "review_threshold": 0.4,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            model = load_scoring_model(path)

        left = Event("kalshi", "a", "Donald Trump wins 2024 election")
        right = Event("polymarket", "b", "Donald Trump wins 2024 election")
        result = score_pair(
            left,
            right,
            threshold=model.threshold or 0.7,
            review_threshold=model.review_threshold or 0.4,
            scoring_model=model,
        )

        self.assertEqual(result.label, "match")


if __name__ == "__main__":
    unittest.main()
