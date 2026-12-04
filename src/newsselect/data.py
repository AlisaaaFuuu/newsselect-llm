"""Data loading: news articles, prices, session alignment and targets.

Timing convention (no look-ahead)
---------------------------------
For trading session ``t`` we predict the open-to-close return
``r_t = close_t / open_t - 1``.  The candidate news for (stock, t) are the
articles published in ``(open_{t-1}, open_t]`` (09:30 New York time), i.e.
everything available before the session starts.  Market features use only
data known at ``open_t`` (past adjusted closes, today's overnight gap).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ALIASES, DATA_PROC, DATA_RAW, MARKET_TZ

NEWS_YEARS = (2020, 2021, 2022, 2023)


# --------------------------------------------------------------------- news
def _alias_regex(ticker: str) -> re.Pattern:
    names = sorted(ALIASES[ticker], key=len, reverse=True)
    alt = "|".join(re.escape(n) for n in names)
    tick = re.escape(ticker)
    # word-bounded alias, or "(AAPL)" / "NASDAQ: AAPL" / "NYSE:T" style tags
    pat = rf"(?<![A-Za-z])(?:{alt})(?![A-Za-z])|\({tick}\)|(?:NASDAQ|NYSE|Nasdaq)\s*:\s*{tick}\b"
    return re.compile(pat)


_ALIAS_RE = {t: _alias_regex(t) for t in ALIASES}


def mentions(ticker: str, text: str) -> bool:
    """True if ``text`` names the company behind ``ticker``."""
    return bool(_ALIAS_RE[ticker].search(text or ""))


def make_lead(title: str, description: str | None, maintext: str | None, max_chars: int = 700) -> str:
    """Lead paragraph used as the article's text unit (after the title)."""
    desc = (description or "").strip()
    if not desc or desc == title.strip():
        desc = (maintext or "").strip()
    desc = re.sub(r"\s+", " ", desc)
    return desc[:max_chars]


def load_raw_news(years=NEWS_YEARS, raw_dir: Path = DATA_RAW) -> pd.DataFrame:
    """Read the Yahoo Finance JSON dumps and return one row per (article, ticker)."""
    rows = []
    for y in years:
        with open(raw_dir / f"{y}_processed.json") as f:
            arts = json.load(f)
        for a in arts:
            title = (a.get("title") or "").strip()
            if not title or not a.get("date_publish"):
                continue
            tickers = [t for t in (a.get("mentioned_companies") or []) if t in ALIASES]
            if not tickers:
                continue
            lead = make_lead(title, a.get("description"), a.get("maintext"))
            probe = title + " " + lead[:400]
            body = a.get("maintext") or ""
            for t in tickers:
                primary = mentions(t, probe)
                # secondary: the company is discussed in the body (>=2 mentions),
                # not just named once in a sidebar / boilerplate block
                if primary or len(_ALIAS_RE[t].findall(body)) >= 2:
                    rows.append(
                        dict(
                            url=a.get("url"),
                            ticker=t,
                            published=a["date_publish"],
                            downloaded=a.get("date_download"),
                            title=title,
                            lead=lead,
                            n_tickers=len(tickers),
                            primary=bool(primary),
                        )
                    )
        del arts
    df = pd.DataFrame(rows)
    df["published"] = pd.to_datetime(df["published"], utc=True)
    df["downloaded"] = pd.to_datetime(df["downloaded"], utc=True, errors="coerce")
    df = df.drop_duplicates(["url", "ticker"]).reset_index(drop=True)
    return df


# ------------------------------------------------------------------- prices
def load_prices(tickers, raw_dir: Path = DATA_RAW) -> pd.DataFrame:
    """Long panel: date, ticker, open, close, adj_close, volume (2019-2023)."""
    frames = []
    for t in tickers:
        p = pd.read_csv(raw_dir / f"px_{t}.csv", parse_dates=["date"])
        p = p[(p.date >= "2019-06-01") & (p.date <= "2024-01-31")]
        p["ticker"] = t
        frames.append(p[["date", "ticker", "open", "close", "adj_close", "volume"]])
    return pd.concat(frames, ignore_index=True)


def trading_calendar(prices: pd.DataFrame) -> pd.DataFrame:
    """Trading days with their 09:30 New York open as a UTC timestamp."""
    days = pd.DatetimeIndex(sorted(prices.loc[prices.ticker == "SPY", "date"].unique()))
    opens = (days + pd.Timedelta(hours=9, minutes=30)).tz_localize(MARKET_TZ).tz_convert("UTC")
    return pd.DataFrame({"session": days, "open_utc": opens})


def assign_sessions(news: pd.DataFrame, cal: pd.DataFrame) -> pd.DataFrame:
    """Map every article to the first session whose open is at/after publication."""
    opens = cal["open_utc"].values
    idx = np.searchsorted(opens, news["published"].values, side="left")
    ok = idx < len(cal)
    out = news.loc[ok].copy()
    out["session"] = cal["session"].values[idx[ok]]
    out["open_utc"] = opens[idx[ok]]
    out["hours_before_open"] = (
        (pd.to_datetime(out["open_utc"], utc=True) - out["published"]).dt.total_seconds() / 3600.0
    )
    return out


def market_panel(prices: pd.DataFrame) -> pd.DataFrame:
    """Targets and market features, all known at the session open."""
    p = prices.sort_values(["ticker", "date"]).copy()
    g = p.groupby("ticker", group_keys=False)
    p["ret_oc"] = p["close"] / p["open"] - 1.0                      # target
    prev_adj = g["adj_close"].shift(1)
    # split/dividend-safe previous close in unadjusted units
    prev_close = g["close"].shift(1)
    p["gap"] = p["open"] / prev_close - 1.0                          # known at open
    r1 = g["adj_close"].pct_change()
    p["ret_1d"] = r1.groupby(p["ticker"]).shift(1)                   # r_{t-1}
    p["mom_5d"] = (prev_adj / g["adj_close"].shift(6) - 1.0)
    p["mom_20d"] = (prev_adj / g["adj_close"].shift(21) - 1.0)
    p["vol_20d"] = r1.groupby(p["ticker"]).transform(lambda s: s.shift(1).rolling(20).std())
    lv = np.log1p(p["volume"])
    p["vlm_z"] = (lv.groupby(p["ticker"]).shift(1) - lv.groupby(p["ticker"]).transform(lambda s: s.shift(2).rolling(20).mean()))
    p["oc_1d"] = g["ret_oc"].shift(1)                                # yesterday's intraday move
    # return over the news window (open_{t-1} -> open_t), split/dividend adjusted.
    # NOT a predictor: used only to measure how much price-relevant information
    # a selected news set captures (contemporaneous "information capture").
    adj_open = p["open"] * p["adj_close"] / p["close"]
    p["ret_win"] = adj_open / adj_open.groupby(p["ticker"]).shift(1) - 1.0
    spy = p.loc[p.ticker == "SPY", ["date", "gap", "ret_1d", "ret_win", "ret_oc"]].rename(
        columns={"gap": "mkt_gap", "ret_1d": "mkt_ret_1d", "ret_win": "mkt_win", "ret_oc": "mkt_oc"})
    p = p.merge(spy, on="date", how="left")
    # market-adjusted (abnormal) returns: firm-specific news should explain these
    p["ab_win"] = p["ret_win"] - p["mkt_win"]
    p["ab_oc"] = p["ret_oc"] - p["mkt_oc"]
    return p.rename(columns={"date": "session"})


MARKET_FEATURES = ["gap", "ret_1d", "oc_1d", "mom_5d", "mom_20d", "vol_20d", "vlm_z", "mkt_gap", "mkt_ret_1d"]


def save(df: pd.DataFrame, name: str) -> Path:
    DATA_PROC.mkdir(parents=True, exist_ok=True)
    path = DATA_PROC / f"{name}.parquet"
    df.to_parquet(path, index=False)
    return path


def load(name: str) -> pd.DataFrame:
    return pd.read_parquet(DATA_PROC / f"{name}.parquet")
