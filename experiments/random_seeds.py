"""Random-selection baseline over many seeds (how much of a difference is luck?).

Usage: python experiments/random_seeds.py [--seeds 20]
Output: results/random_seeds.csv, results/random_seeds_summary.csv

On held-out binding stock-days (direct LLM labels), each seed draws a random
feasible selection; we record pooled capture (abnormal news-window return),
signal (abnormal open-to-close) and fidelity.  Each deterministic method is
then placed in that distribution (share of seeds it beats).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from newsselect import data  # noqa: E402
from newsselect.config import DATA_PROC, RESULTS, SPLITS  # noqa: E402
from newsselect.pools import iter_pools  # noqa: E402
from newsselect.select import fits_all, select_random  # noqa: E402

BUDGETS = (256, 512)
METHODS = ["recency", "relevance", "mmr", "ncs_v1", "ncs", "ncs-fact", "ncs_tuned", "ncs_tuned-fact"]


def metrics(s_sel, s_full, ab_win, ab_oc):
    return dict(capture=spearmanr(s_sel, ab_win).statistic, signal=spearmanr(s_sel, ab_oc).statistic,
                fidelity=spearmanr(s_sel, s_full).statistic)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    args = ap.parse_args()
    arts = data.load("articles")
    emb = np.load(DATA_PROC / "doc_emb.npy").astype(np.float32)
    lab = pd.read_parquet(DATA_PROC / "teacher_scores.parquet").set_index("art_id")
    sent = (lab.p_pos - lab.p_neg)
    mkt = data.load("market").set_index(["ticker", "session"])
    feats = data.load("features_teacher").set_index(["ticker", "session", "method", "budget"])
    rows, summ = [], []
    for period, (lo, hi) in {"val+test": (SPLITS.val[0], SPLITS.test[1]), "test": SPLITS.test}.items():
        recs = list(iter_pools(arts, emb, lo, hi))
        for b in BUDGETS:
            pools = [r for r in recs if not fits_all(r.pool, b) and (r.ticker, r.session) in mkt.index]
            ab_w = np.array([mkt.ab_win[(r.ticker, r.session)] for r in pools])
            ab_o = np.array([mkt.ab_oc[(r.ticker, r.session)] for r in pools])
            s_full = np.array([sent.loc[r.art_ids].mean() for r in pools])
            ok = ~(np.isnan(ab_w) | np.isnan(ab_o))
            for seed in range(args.seeds):
                s_sel = []
                for k, r in enumerate(pools):
                    idx = select_random(r.pool, b, seed=seed * 100003 + k)
                    s_sel.append(sent.loc[r.art_ids[idx]].mean() if len(idx) else 0.0)
                rows.append(dict(period=period, budget=b, seed=seed,
                                 **metrics(np.array(s_sel)[ok], s_full[ok], ab_w[ok], ab_o[ok])))
            dist = pd.DataFrame([r for r in rows if r["period"] == period and r["budget"] == b])
            for m in METHODS:
                sm = np.array([feats.sent_mean.get((r.ticker, r.session, m, b), np.nan) for r in pools])
                mm = metrics(sm[ok], s_full[ok], ab_w[ok], ab_o[ok])
                for k, v in mm.items():
                    summ.append(dict(period=period, budget=b, method=m, metric=k, value=v,
                                     random_mean=dist[k].mean(), random_lo=dist[k].quantile(0.025),
                                     random_hi=dist[k].quantile(0.975), share_seeds_beaten=float((dist[k] < v).mean())))
            print(period, b, len(pools), "pools done", flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "random_seeds.csv", index=False)
    s = pd.DataFrame(summ)
    s.to_csv(RESULTS / "random_seeds_summary.csv", index=False)
    print(s[(s.period == "test")].round(3).to_string())


if __name__ == "__main__":
    main()
