"""Tests for market feature construction and split-boundary handling."""

import unittest

import numpy as np
import pandas as pd

from newsalpha.pipeline import _assign_prediction_dates, build_market_features, evaluate_market_baseline


class PipelineTests(unittest.TestCase):
    def test_feature_builder_excludes_targets_crossing_split_boundaries(self) -> None:
        dates = pd.bdate_range("2022-12-20", "2023-01-10")
        prices = pd.DataFrame(
            {
                "date": dates.date,
                "ticker": "ABC",
                "Adj Close": [100.0 + index for index in range(len(dates))],
                "Volume": [1000 + index * 10 for index in range(len(dates))],
                "Future_Return": [0.01] * len(dates),
            }
        )
        result = build_market_features(prices)
        training = result.loc[result["date"] < pd.Timestamp("2023-01-01").date()]
        validation = result.loc[
            (result["date"] >= pd.Timestamp("2023-01-01").date())
            & (result["date"] < pd.Timestamp("2023-07-01").date())
        ]
        self.assertFalse(training.empty)
        self.assertLess(training["date"].max(), pd.Timestamp("2022-12-30").date())
        self.assertLess(validation["date"].max(), pd.Timestamp("2023-01-10").date())
        self.assertFalse(result[["Return_1d", "Return_5d", "Volume_Ratio", "Volatility_5d"]].isna().any().any())

    def test_market_baseline_reports_raw_and_excess_targets(self) -> None:
        dates = pd.bdate_range("2022-10-03", "2023-02-28")
        generator = np.random.default_rng(0)
        frames = []
        for ticker in ["AAA", "BBB", "CCC"]:
            close = 100 * np.cumprod(1 + generator.normal(0, 0.01, len(dates)))
            frames.append(
                pd.DataFrame(
                    {
                        "date": dates.date,
                        "ticker": ticker,
                        "Adj Close": close,
                        "Volume": generator.integers(1000, 2000, len(dates)),
                        "Future_Return": np.append(close[1:] / close[:-1] - 1, np.nan),
                    }
                )
            )
        table = evaluate_market_baseline(pd.concat(frames, ignore_index=True))
        self.assertEqual(set(table["target"]), {"target_return", "excess_return"})
        self.assertEqual(set(table["model"]), {"price_volume_ridge", "zero"})
        self.assertTrue((table["n_tickers"] == 3).all())
        self.assertEqual(table["n_observations"].nunique(), 1)

    def test_news_dated_d_feeds_the_first_trading_day_after_d(self) -> None:
        market_dates = pd.Series(pd.bdate_range("2023-01-02", "2023-01-13").date)
        news = pd.DataFrame(
            {
                "article_id": ["tue", "fri", "sat", "timed"],
                "published_at": [
                    "2023-01-03T00:00:00Z",  # Tuesday
                    "2023-01-06T00:00:00Z",  # Friday
                    "2023-01-07T00:00:00Z",  # Saturday
                    "2023-01-09T15:00:00Z",  # Monday, during the session
                ],
            }
        )
        mapped = _assign_prediction_dates(news, market_dates).set_index("article_id")["date"]
        self.assertEqual(str(mapped["tue"]), "2023-01-04")
        self.assertEqual(str(mapped["fri"]), "2023-01-09")
        self.assertEqual(str(mapped["sat"]), "2023-01-09")
        self.assertEqual(str(mapped["timed"]), "2023-01-10")


if __name__ == "__main__":
    unittest.main()
