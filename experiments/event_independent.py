"""Independent checks for the event-level brief comparison (results/event_comparison.csv).

The event selector, the evidence writer and the new-fact recall metric all use the same
rule-based fact signatures, so that metric favours them by construction. This script scores the
same selections with three measures that do not use fact signatures:

  capture         Spearman correlation, pooled over stock-days, between the selected set's mean
                  LLM sentiment (direct teacher labels) and the abnormal news-window return;
                  95% CI of the difference to MMR from a day-cluster bootstrap
  coverage        mean over the day's on-topic candidates of the highest embedding similarity
                  to a selected article (how much of the company's news is represented)
  offtopic_share  share of selected tokens in articles not about the company

Usage:  python experiments/event_independent.py
Output: results/event_independent.csv (per selector), results/event_independent_paired.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from newsselect import data  # noqa: E402
from newsselect.config import DATA_PROC, RESULTS  # noqa: E402

BASE = "mmr"


def main(group: str = "remaining", n_boot: int = 1000) -> None:
    d = pd.read_csv(RESULTS / "event_comparison.csv")
    d = d[d.group == group]
    arts = data.load("articles").set_index("art_id")
    # the event-level comparison spends the budget on complete-sentence units (brief_cost)
    bc = pd.read_parquet(DATA_PROC / "brief_inputs.parquet").set_index("art_id").brief_cost
    arts["cost"] = bc.reindex(arts.index).fillna(arts.cost)
    emb = np.load(DATA_PROC / "doc_emb.npy").astype(np.float32)
    lab = pd.read_parquet(DATA_PROC / "teacher_scores.parquet").set_index("art_id")
    sent = lab.p_pos - lab.p_neg
    mk = data.load("market")
    mk["session"] = mk.session.astype(str).str[:10]
    ab = mk.set_index(["ticker", "session"]).ab_win
    arts["s"] = arts.session.astype(str).str[:10]
    by_day = {k: g for k, g in arts.groupby(["ticker", "s"])}
    rows = []
    for r in d.itertuples():
        ids = json.loads(r.art_ids)
        a = arts.loc[ids]
        tok = float(a.cost.sum())
        c = by_day.get((r.ticker, r.session[:10]))
        on = c[c.primary] if c is not None else c
        cov = (float((emb[on.doc_id.values] @ emb[a.doc_id.values].T).max(1).mean())
               if on is not None and len(on) and len(ids) else np.nan)
        s = sent.reindex(ids)
        rows.append(dict(ticker=r.ticker, session=r.session[:10], selector=r.selector,
                         offtopic_share=float(a.loc[~a.primary, "cost"].sum() / tok) if tok else np.nan,
                         coverage=cov, sent=float(s.mean()) if s.notna().any() else np.nan,
                         ab=ab.get((r.ticker, r.session[:10]), np.nan)))
    x = pd.DataFrame(rows)

    def cap(f):
        f = f.dropna(subset=["sent", "ab"])
        return f.sent.corr(f.ab, method="spearman")

    summ = x.groupby("selector")[["offtopic_share", "coverage"]].mean()
    summ["capture"] = [cap(x[x.selector == m]) for m in summ.index]
    summ["n_days"] = x.groupby("selector").size()
    summ.reset_index().to_csv(RESULTS / "event_independent.csv", index=False)

    rng = np.random.default_rng(0)
    days = x.session.unique()
    per = {m: x[x.selector == m].set_index(["ticker", "session"]) for m in x.selector.unique()}
    by_sess = {m: {s: g for s, g in x[x.selector == m].groupby("session")} for m in per}
    out = []
    for m in per:
        if m == BASE:
            continue
        for met in ["offtopic_share", "coverage"]:
            v = (per[m][met] - per[BASE][met]).dropna().values
            bs = [rng.choice(v, len(v)).mean() for _ in range(n_boot)]
            out.append(dict(selector=m, baseline=BASE, metric=met, diff=v.mean(),
                            ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5)))
        bs = []
        for _ in range(n_boot):
            pick = rng.choice(days, len(days))
            fm = pd.concat([by_sess[m][s] for s in pick if s in by_sess[m]])
            fb = pd.concat([by_sess[BASE][s] for s in pick if s in by_sess[BASE]])
            bs.append(cap(fm) - cap(fb))
        out.append(dict(selector=m, baseline=BASE, metric="capture", diff=cap(x[x.selector == m]) - cap(x[x.selector == BASE]),
                        ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5)))
    pd.DataFrame(out).to_csv(RESULTS / "event_independent_paired.csv", index=False)
    print(summ.round(3).to_string())
    print(pd.DataFrame(out).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
