"""Does fact-level novelty identify information that moves prices? (selector-free check)

Usage: python experiments/fact_novelty_check.py
Output: results/fact_novelty_check.csv, results/fact_novelty_examples.csv

Every headline-level candidate in the held-out periods (direct LLM labels) is
put in one class by its novelty relative to the stock's previous 7 days and
earlier same-window reports:
  repeat : semantically close to an earlier report AND its facts were already reported
  update : semantically close to an earlier report BUT carries new facts
  new    : not close to any earlier report
For each class we compute the Spearman correlation between the article's LLM
sentiment and the market-adjusted return over its news window, with a
stock-day bootstrap CI.  If fact novelty captures new information, updates
should carry more price-relevant signal than repeats.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from newsselect import data  # noqa: E402
from newsselect.config import DATA_PROC, RESULTS, SPLITS  # noqa: E402
from newsselect.pools import attach_facts, iter_pools  # noqa: E402

CLOSE = 0.6  # semantic novelty below 1 - CLOSE = "same story as an earlier report"


def boot_ci(df, n_boot=1000, seed=0):
    keys = df[["ticker", "session"]].drop_duplicates().reset_index(drop=True)
    groups = df.groupby(["ticker", "session"]).indices
    idx = [groups[tuple(k)] for k in keys.values]
    rng = np.random.default_rng(seed)
    s, r = df.sent.values, df.ab_win.values
    out = []
    for _ in range(n_boot):
        pick = np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])
        out.append(spearmanr(s[pick], r[pick]).statistic)
    return np.percentile(out, [2.5, 97.5])


def main() -> None:
    arts = attach_facts(data.load("articles"))
    emb = np.load(DATA_PROC / "doc_emb.npy").astype(np.float32)
    rows = []
    for rec in iter_pools(arts, emb, SPLITS.val[0], SPLITS.test[1]):
        sem = rec.pool.novelty(kind="semantic")
        fac = rec.pool.novelty(kind="fact")
        rows += [dict(art_id=a, sem_nov=s, fact_nov=f, n_facts=len(ff))
                 for a, s, f, ff in zip(rec.art_ids, sem, fac, rec.pool.facts)]
    nv = pd.DataFrame(rows)
    lab = pd.read_parquet(DATA_PROC / "teacher_scores.parquet")
    mkt = data.load("market")[["ticker", "session", "ab_win"]]
    d = (nv.merge(arts.drop(columns="facts"), on="art_id").merge(lab, on="art_id")
           .merge(mkt, on=["ticker", "session"]).dropna(subset=["ab_win"]))
    d["sent"] = d.p_pos - d.p_neg
    close = d.sem_nov < 1 - CLOSE
    d["cls"] = np.where(~close, "new", np.where(d.fact_nov >= 1 - CLOSE, "update", "repeat"))
    out = []
    for scope, q in [("headline-level", d[d.primary]), ("all", d)]:
        for c in ["repeat", "update", "new"]:
            g = q[q.cls == c]
            lo, hi = boot_ci(g)
            out.append(dict(scope=scope, cls=c, n=len(g), share=len(g) / len(q),
                            corr_sent_abwin=spearmanr(g.sent, g.ab_win).statistic, ci_lo=lo, ci_hi=hi,
                            mean_abs_abwin=float(g.ab_win.abs().mean())))
    # paired-by-resampling test of the class differences (stock-day cluster bootstrap)
    q = d[d.primary].reset_index(drop=True)
    keys = q[["ticker", "session"]].drop_duplicates().values
    groups = q.groupby(["ticker", "session"]).indices
    idx = [groups[tuple(k)] for k in keys]
    rng = np.random.default_rng(1)
    diffs = {"update-repeat": [], "update-new": []}
    for _ in range(1000):
        b = q.iloc[np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])]
        c = {k: spearmanr(g.sent, g.ab_win).statistic for k, g in b.groupby("cls")}
        diffs["update-repeat"].append(c["update"] - c["repeat"])
        diffs["update-new"].append(c["update"] - c["new"])
    for k, v in diffs.items():
        v = np.array(v)
        out.append(dict(scope="headline-level", cls=f"diff {k}", n=len(q), corr_sent_abwin=float(np.mean(v)),
                        ci_lo=np.percentile(v, 2.5), ci_hi=np.percentile(v, 97.5),
                        p_boot=float(min(1, 2 * min((v <= 0).mean(), (v >= 0).mean())))))
    res = pd.DataFrame(out)
    res.to_csv(RESULTS / "fact_novelty_check.csv", index=False)
    print(res.round(4).to_string())
    ex = d[d.primary & (d.cls == "update")].sort_values("ab_win", key=np.abs, ascending=False).head(15)
    ex[["ticker", "session", "title", "sem_nov", "fact_nov", "sent", "ab_win"]].to_csv(
        RESULTS / "fact_novelty_examples.csv", index=False)


if __name__ == "__main__":
    main()
