"""Aggregate sourced event outputs and market variables into ticker/date model features."""

from __future__ import annotations

from typing import Sequence

import pandas as pd


EVENT_COLUMNS = {
    "ticker",
    "date",
    "article_id",
    "impact_direction",
    "confidence",
}


def aggregate_event_features(events: pd.DataFrame) -> pd.DataFrame:
    """Create one event-feature row per ticker/date, including an explicit empty-news default."""
    missing = EVENT_COLUMNS.difference(events.columns)
    if missing:
        raise ValueError(f"Events are missing required columns: {', '.join(sorted(missing))}")
    if events.empty:
        return pd.DataFrame(
            columns=[
                "ticker", "date", "event_count", "positive_event_count",
                "negative_event_count", "weighted_impact",
            ]
        )

    frame = events.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="raise").dt.date
    if not frame["impact_direction"].isin([-1, 0, 1]).all():
        raise ValueError("impact_direction values must be -1, 0, or 1")
    if not frame["confidence"].between(0, 1).all():
        raise ValueError("confidence values must be between 0 and 1")
    frame["_weighted_impact"] = frame["impact_direction"] * frame["confidence"]
    return (
        frame.groupby(["ticker", "date"], as_index=False)
        .agg(
            event_count=("article_id", "nunique"),
            positive_event_count=("impact_direction", lambda values: int((values == 1).sum())),
            negative_event_count=("impact_direction", lambda values: int((values == -1).sum())),
            weighted_impact=("_weighted_impact", "mean"),
        )
    )


def build_model_frame(
    event_features: pd.DataFrame,
    market_features: pd.DataFrame,
    targets: pd.DataFrame,
) -> pd.DataFrame:
    """Join events, cutoff-safe market features, and realized targets by ticker/date."""
    keys = ["ticker", "date"]
    for label, frame in (
        ("event_features", event_features),
        ("market_features", market_features),
        ("targets", targets),
    ):
        missing = set(keys).difference(frame.columns)
        if missing:
            raise ValueError(f"{label} is missing join keys: {', '.join(sorted(missing))}")
        if frame.duplicated(keys).any():
            raise ValueError(f"{label} must have at most one row per ticker/date")

    merged = event_features.merge(market_features, on=keys, how="outer", validate="one_to_one")
    merged = merged.merge(targets, on=keys, how="inner", validate="one_to_one")
    event_numeric = [
        column for column in
        ("event_count", "positive_event_count", "negative_event_count", "weighted_impact")
        if column in merged.columns
    ]
    merged[event_numeric] = merged[event_numeric].fillna(0)
    return merged.sort_values(["date", "ticker"]).reset_index(drop=True)


def carry_forward_news_features(
    daily: pd.DataFrame,
    feature_columns: Sequence[str],
    count_column: str = "news_count",
    decay: float = 0.5,
    max_days: int = 5,
    coverage_days: int = 20,
) -> pd.DataFrame:
    """Carry each ticker's latest news features into following no-news days with decay.

    ``daily`` must hold one row per ticker per trading date, including days without news.
    A value seen k trading days ago is multiplied by ``decay ** k`` and dropped after
    ``max_days``. Only earlier rows are used, so no future news can leak backwards.

    ``news_covered`` marks rows with at least one article in the trailing ``coverage_days``
    trading days. Longer silences are far more likely to be gaps in the news archive than
    genuinely quiet periods, so callers should exclude uncovered rows rather than treat
    them as "no news".
    """
    required = {"ticker", "date", count_column, *feature_columns}
    missing = required.difference(daily.columns)
    if missing:
        raise ValueError(f"Daily news frame is missing columns: {', '.join(sorted(missing))}")
    if not 0 <= decay <= 1:
        raise ValueError("decay must be between 0 and 1")
    if max_days < 0 or coverage_days < 1:
        raise ValueError("max_days must be non-negative and coverage_days positive")
    if daily.duplicated(["ticker", "date"]).any():
        raise ValueError("daily must have at most one row per ticker/date")

    frame = daily.sort_values(["ticker", "date"]).reset_index(drop=True)
    tickers = frame["ticker"]
    position = frame.groupby("ticker").cumcount()
    has_news = frame[count_column].gt(0)
    last_news = position.where(has_news).groupby(tickers).ffill()
    days_since = position - last_news
    weight = (decay ** days_since).where(days_since <= max_days, 0.0).fillna(0.0)
    for column in feature_columns:
        latest = frame[column].where(has_news).groupby(tickers).ffill()
        frame[column] = (latest * weight).fillna(0.0)
    frame["days_since_news"] = days_since.fillna(max_days + 1).clip(upper=max_days + 1).astype(int)
    recent = has_news.astype(int).groupby(tickers).transform(
        lambda values: values.rolling(coverage_days, min_periods=1).sum()
    )
    frame["news_covered"] = recent.gt(0)
    return frame
