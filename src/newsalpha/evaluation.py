"""Chronological data splitting and date-level Rank IC and bootstrap confidence intervals."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


def regression_metrics(
    frame: pd.DataFrame,
    prediction_column: str = "prediction",
    target_column: str = "target_return",
) -> dict[str, float | int]:
    """Return regression errors and sign-based directional accuracy."""
    required = {prediction_column, target_column}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Evaluation frame is missing columns: {', '.join(sorted(missing))}")
    valid = frame[[prediction_column, target_column]].dropna()
    if valid.empty:
        raise ValueError("At least one valid prediction and target pair is required")
    predictions = valid[prediction_column].to_numpy(dtype=float)
    targets = valid[target_column].to_numpy(dtype=float)
    return {
        "n_observations": int(len(valid)),
        "mae": float(mean_absolute_error(targets, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(targets, predictions))),
        "directional_accuracy": float(np.mean(np.sign(targets) == np.sign(predictions))),
    }


def chronological_split(
    frame: pd.DataFrame,
    date_column: str = "date",
    train_fraction: float = 0.7,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split unique dates in order so observations from a date cannot cross the boundary."""
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1")
    if date_column not in frame.columns:
        raise ValueError(f"Missing date column: {date_column}")
    dates = pd.Index(frame[date_column].dropna().unique()).sort_values()
    if len(dates) < 2:
        raise ValueError("At least two distinct non-null dates are required")
    split_index = min(max(int(len(dates) * train_fraction), 1), len(dates) - 1)
    boundary = dates[split_index]
    return (
        frame.loc[frame[date_column] < boundary].copy(),
        frame.loc[frame[date_column] >= boundary].copy(),
    )


def daily_rank_ic(
    frame: pd.DataFrame,
    prediction_column: str = "prediction",
    target_column: str = "target_return",
    date_column: str = "date",
) -> pd.DataFrame:
    """Compute daily Spearman rank correlation; dates with fewer than two names are omitted."""
    required = {prediction_column, target_column, date_column}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Evaluation frame is missing columns: {', '.join(sorted(missing))}")
    records: list[dict[str, object]] = []
    for date, daily in frame.groupby(date_column):
        valid = daily[[prediction_column, target_column]].dropna()
        # Constant cross-sections, such as a zero prediction, have no defined rank correlation.
        if len(valid) < 2 or valid[prediction_column].nunique() < 2 or valid[target_column].nunique() < 2:
            continue
        value = valid[prediction_column].corr(valid[target_column], method="spearman")
        if pd.notna(value):
            records.append({"date": date, "rank_ic": float(value), "n_stocks": len(valid)})
    return pd.DataFrame(records, columns=["date", "rank_ic", "n_stocks"])


def bootstrap_rank_ic(
    daily_ics: pd.DataFrame,
    confidence: float = 0.95,
    repetitions: int = 2000,
    seed: int = 42,
) -> dict[str, float | int]:
    """Bootstrap daily IC values (resampling dates) and return mean and percentile interval."""
    if "rank_ic" not in daily_ics.columns:
        raise ValueError("daily_ics must contain a rank_ic column")
    values = daily_ics["rank_ic"].dropna().to_numpy(dtype=float)
    if len(values) == 0:
        raise ValueError("At least one daily Rank IC value is required")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    if repetitions <= 0:
        raise ValueError("repetitions must be positive")
    generator = np.random.default_rng(seed)
    samples = generator.choice(values, size=(repetitions, len(values)), replace=True).mean(axis=1)
    tail = (1 - confidence) / 2
    lower, upper = np.quantile(samples, [tail, 1 - tail])
    return {
        "n_dates": int(len(values)),
        "mean_rank_ic": float(values.mean()),
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "confidence": confidence,
    }


def excess_returns(
    frame: pd.DataFrame,
    target_column: str = "target_return",
    date_column: str = "date",
) -> pd.Series:
    """Subtract each date's cross-sectional mean so market-wide moves cannot score as skill."""
    required = {target_column, date_column}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Evaluation frame is missing columns: {', '.join(sorted(missing))}")
    grouped = frame.groupby(date_column)[target_column]
    excess = frame[target_column] - grouped.transform("mean")
    # A single name on a date has no cross-section to be measured against.
    return excess.where(grouped.transform("count") >= 2)


def random_rank_ic_band(
    stocks_per_date: Sequence[int],
    confidence: float = 0.95,
    repetitions: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Simulate the mean daily Rank IC that random predictions reach on the same panel shape."""
    counts = np.asarray(stocks_per_date, dtype=int)
    if len(counts) == 0 or (counts < 2).any():
        raise ValueError("Each date needs at least two stocks")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    if repetitions <= 0:
        raise ValueError("repetitions must be positive")
    generator = np.random.default_rng(seed)
    means = np.zeros(repetitions)
    for n_stocks in counts:
        # Spearman correlation of a random permutation against fixed ranks 0..n-1.
        ranks = generator.permuted(np.tile(np.arange(n_stocks), (repetitions, 1)), axis=1)
        centered = np.arange(n_stocks) - (n_stocks - 1) / 2
        means += (ranks - (n_stocks - 1) / 2) @ centered / (centered @ centered)
    means /= len(counts)
    tail = (1 - confidence) / 2
    lower, upper = np.quantile(means, [tail, 1 - tail])
    return {"noise_lower": float(lower), "noise_upper": float(upper)}


def compare_predictions(
    frame: pd.DataFrame,
    prediction_columns: Sequence[str],
    target_column: str = "target_return",
    date_column: str = "date",
    confidence: float = 0.95,
    seed: int = 42,
) -> pd.DataFrame:
    """Score several prediction columns on identical rows, with Rank IC as the primary metric.

    The table also reports the band that random predictions reach on the same dates, so a
    Rank IC inside that band should not be read as evidence of predictive skill.
    """
    missing = set(prediction_columns).union({target_column, date_column}).difference(frame.columns)
    if missing:
        raise ValueError(f"Evaluation frame is missing columns: {', '.join(sorted(missing))}")
    valid = frame.dropna(subset=[*prediction_columns, target_column])
    if valid.empty:
        raise ValueError("At least one row with every prediction and the target is required")
    stocks_per_date = valid.groupby(date_column).size()
    band = random_rank_ic_band(
        stocks_per_date[stocks_per_date >= 2].to_numpy(), confidence=confidence, seed=seed
    )
    rows: list[dict[str, object]] = []
    for column in prediction_columns:
        row: dict[str, object] = {"model": column}
        row.update(regression_metrics(valid, prediction_column=column, target_column=target_column))
        daily = daily_rank_ic(valid, column, target_column, date_column)
        if daily.empty:
            # Constant predictions, such as the zero baseline, cannot be ranked.
            row.update({"mean_rank_ic": np.nan, "ci_lower": np.nan, "ci_upper": np.nan, "rank_ic_dates": 0})
        else:
            interval = bootstrap_rank_ic(daily, confidence=confidence, seed=seed)
            row.update(
                {
                    "mean_rank_ic": interval["mean_rank_ic"],
                    "ci_lower": interval["ci_lower"],
                    "ci_upper": interval["ci_upper"],
                    "rank_ic_dates": interval["n_dates"],
                }
            )
        row.update(band)
        rows.append(row)
    return pd.DataFrame(rows)
