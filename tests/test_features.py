"""Tests for sourced event validation and event-feature aggregation."""

import unittest

import pandas as pd

from newsalpha.events import EventExtractor, ExtractedEvent, ExtractionResult, validate_extraction
from newsalpha.features import aggregate_event_features, carry_forward_news_features


class FeaturesTests(unittest.TestCase):
    def test_aggregate_event_features(self) -> None:
        events = pd.DataFrame(
            [
                {
                    "ticker": "ABC",
                    "date": "2024-01-02",
                    "article_id": "a1",
                    "impact_direction": 1,
                    "confidence": 0.8,
                },
                {
                    "ticker": "ABC",
                    "date": "2024-01-02",
                    "article_id": "a2",
                    "impact_direction": -1,
                    "confidence": 0.5,
                },
            ]
        )
        result = aggregate_event_features(events).iloc[0]
        self.assertEqual(result["event_count"], 2)
        self.assertEqual(result["positive_event_count"], 1)
        self.assertAlmostEqual(result["weighted_impact"], 0.15)

    def test_event_must_cite_supplied_article(self) -> None:
        result = ExtractionResult(
            events=(ExtractedEvent("unknown", "earnings", "event", 1, 0.8, "quote"),),
            input_tokens=10,
            output_tokens=5,
            cost_usd=None,
            latency_seconds=0.2,
            model_name="frozen-model",
        )
        with self.assertRaisesRegex(ValueError, "not supplied"):
            validate_extraction(result, {"known"})


if __name__ == "__main__":
    unittest.main()


class CarryForwardTests(unittest.TestCase):
    def test_decays_until_max_days_and_never_fills_backwards(self) -> None:
        counts = [0, 2, 0, 0, 0, 1, 0]
        daily = pd.DataFrame(
            {
                "ticker": "ABC",
                "date": pd.bdate_range("2023-01-02", periods=len(counts)).date,
                "news_count": counts,
                "sentiment": [9.0, 1.0, 9.0, 9.0, 9.0, -1.0, 9.0],
            }
        )
        result = carry_forward_news_features(daily, ["sentiment"], decay=0.5, max_days=2)
        self.assertEqual(result["sentiment"].tolist(), [0.0, 1.0, 0.5, 0.25, 0.0, -1.0, -0.5])
        self.assertEqual(result["days_since_news"].tolist(), [3, 0, 1, 2, 3, 0, 1])

    def test_long_silence_is_marked_uncovered(self) -> None:
        daily = pd.DataFrame(
            {
                "ticker": ["A"] * 4 + ["B"] * 4,
                "date": list(pd.bdate_range("2023-01-02", periods=4).date) * 2,
                "news_count": [1, 0, 0, 0, 0, 0, 1, 0],
                "sentiment": [1.0, 0, 0, 0, 0, 0, 1.0, 0],
            }
        )
        result = carry_forward_news_features(daily, ["sentiment"], coverage_days=2)
        self.assertEqual(result["news_covered"].tolist(), [True, True, False, False, False, False, True, True])
