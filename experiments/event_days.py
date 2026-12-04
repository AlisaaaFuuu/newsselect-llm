"""Earnings-day subset: do selectors differ where the news matters most?

Usage: python experiments/event_days.py
Output: results/event_days.csv, results/event_days_paired.csv

Earnings dates are EDGAR 8-K Item 2.02 report dates (data/raw/fundamentals.csv,
from github.com/jiaren19/market-data), known in advance of the session, so the
subset uses no return information.  A release on date d moves the price in
the session whose window contains it: the first session on/after d (pre-market
release) or the next one (after-close release).  Both are marked as event
sessions.  Metrics are pooled over event stock-days where the budget binds,
with direct LLM labels, for the validation+test periods and for test alone.
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from evaluate import bootstrap_pooled_corr_diff  # noqa: E402
from newsselect import data  # noqa: E402
from newsselect.config import DATA_RAW, RESULTS, SPLITS  # noqa: E402
from newsselect.metrics import holm  # noqa: E402

METHODS = ["recency", "relevance", "mmr", "random", "ncs_v1", "ncs", "ncs-fact", "ncs_tuned", "ncs_tuned-fact"]
PROPOSED = ["ncs", "ncs-fact", "ncs_tuned", "ncs_tuned-fact"]
BASELINES = ["recency", "relevance", "mmr", "random"]
BUDGETS = [256, 512]


def event_sessions(mkt: pd.DataFrame) -> pd.DataFrame:
    f = pd.read_csv(DATA_RAW / "fundamentals.csv", parse_dates=["report_date"])
    f = f[f.symbol.isin(mkt.ticker.unique()) & f.report_date.notna()]
    days = np.array(sorted(mkt.session.unique()))
    rows = []
    for t, d in zip(f.symbol, f.report_date):
        i = np.searchsorted(days, np.datetime64(d), side="left")
        for k in (i, i + 1):
            if k < len(days):
                rows.append((t, pd.Timestamp(days[k])))
    return pd.DataFrame(rows, columns=["ticker", "session"]).drop_duplicates().assign(event=True)


def main() -> None:
    mkt = data.load("market")
    feats = data.load("features_teacher")
    ev = event_sessions(mkt)
    full = feats[feats.method == "full"][["ticker", "session", "sent_mean", "label_cov"]].rename(
        columns={"sent_mean": "sent_full", "label_cov": "cov_full"})
    full = full[full.cov_full > 0.999]
    rows, prow = [], []
    for name, (lo, hi) in {"val+test": (SPLITS.val[0], SPLITS.test[1]), "test": SPLITS.test}.items():
        src = {}
        for m, b in itertools.product(METHODS, BUDGETS):
            f = feats[(feats.method == m) & (feats.budget == b) & feats.binding & (feats.session >= lo)
                      & (feats.session <= hi)]
            df = (f.merge(ev, on=["ticker", "session"]).merge(mkt, on=["ticker", "session"])
                   .merge(full, on=["ticker", "session"]))
            src[(m, b)] = df.set_index(["ticker", "session"])
            rows.append(dict(period=name, method=m, budget=b, n_event_binding=len(df),
                             capture=spearmanr(df.sent_mean, df.ab_win).statistic,
                             signal=spearmanr(df.sent_mean, df.ab_oc).statistic,
                             fidelity=spearmanr(df.sent_mean, df.sent_full).statistic,
                             tokens=float(df.tokens.mean())))
        for prop, b, base in itertools.product(PROPOSED, BUDGETS, BASELINES):
            for metric, y in [("capture", "ab_win"), ("signal", "ab_oc")]:
                prow.append(dict(period=name, method=prop, budget=b, baseline=base, metric=metric,
                                 **bootstrap_pooled_corr_diff(src[(prop, b)], src[(base, b)], "sent_mean", y, 2000)))
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "event_days.csv", index=False)
    pr = pd.DataFrame(prow)
    pr["p_holm"] = np.nan
    for _, g in pr.groupby(["period", "method"]):
        pr.loc[g.index, "p_holm"] = holm(g.p_boot.values)
    pr.to_csv(RESULTS / "event_days_paired.csv", index=False)
    print(res.round(4).to_string())
    print(pr[pr.period == "val+test"].round(4).to_string())


if __name__ == "__main__":
    main()
