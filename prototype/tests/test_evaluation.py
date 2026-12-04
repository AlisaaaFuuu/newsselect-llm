"""Tests for date-aware splits and daily Rank IC calculations."""

import unittest

import numpy as np
import pandas as pd

from newsalpha.evaluation import (
    chronological_split,
    compare_predictions,
    daily_rank_ic,
    excess_returns,
    random_rank_ic_band,
)


class EvaluationTests(unittest.TestCase):
    def test_split_keeps_dates_in_order(self) -> None:
        frame = pd.DataFrame(
            {"date": ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"]}
        )
        train, test = chronological_split(frame, train_fraction=0.5)
        self.assertEqual(set(train["date"]), {"2024-01-01"})
        self.assertEqual(set(test["date"]), {"2024-01-02"})

    def test_daily_rank_ic_is_spearman(self) -> None:
        frame = pd.DataFrame(
            {
                "date": ["2024-01-01"] * 3,
                "prediction": [1.0, 2.0, 3.0],
                "target_return": [10.0, 20.0, 30.0],
            }
        )
        result = daily_rank_ic(frame)
        self.assertAlmostEqual(result.iloc[0]["rank_ic"], 1.0)

    def test_excess_returns_remove_the_daily_mean(self) -> None:
        frame = pd.DataFrame(
            {
                "date": ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02", "2024-01-03"],
                "target_return": [0.03, 0.01, -0.02, -0.04, 0.05],
            }
        )
        result = excess_returns(frame)
        self.assertEqual(list(result.iloc[:4].round(6)), [0.01, -0.01, 0.01, -0.01])
        self.assertTrue(np.isnan(result.iloc[4]))

    def test_random_band_is_centered_and_narrows_with_more_stocks(self) -> None:
        small = random_rank_ic_band([3] * 30)
        large = random_rank_ic_band([14] * 30)
        self.assertLess(small["noise_lower"], 0)
        self.assertGreater(small["noise_upper"], 0)
        self.assertLess(large["noise_upper"] - large["noise_lower"], small["noise_upper"] - small["noise_lower"])

    def test_compare_predictions_scores_columns_on_the_same_rows(self) -> None:
        dates = np.repeat(pd.bdate_range("2024-01-01", periods=10), 4)
        target = np.tile([0.02, 0.01, -0.01, -0.02], 10)
        frame = pd.DataFrame(
            {"date": dates, "target_return": target, "perfect": target * 0.5, "zero": 0.0}
        )
        table = compare_predictions(frame, ["perfect", "zero"]).set_index("model")
        self.assertAlmostEqual(table.loc["perfect", "mean_rank_ic"], 1.0)
        self.assertTrue(np.isnan(table.loc["zero", "mean_rank_ic"]))
        self.assertEqual(table.loc["zero", "rank_ic_dates"], 0)
        self.assertEqual(table.loc["perfect", "n_observations"], table.loc["zero", "n_observations"])


if __name__ == "__main__":
    unittest.main()
