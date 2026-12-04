"""Choose an NCS configuration on the VALIDATION half-year only (2022-07..2022-12).

Usage: python experiments/tune_selector.py
Output: results/selector_grid_val.csv, results/selected_config.json

The grid also covers the novelty definition: semantic, fact-level with all rule-based facts, and
fact-level with only company-linked facts (config.FACT_SCOPE). The best fact-level configuration
defines NCS-tuned-fact and the fact scope used everywhere else.

Criterion (pre-declared): information capture on stock-days where the budget
binds = Spearman correlation between the selected set's mean LLM sentiment
(direct teacher labels, available for every validation candidate) and the
market-adjusted return over the news window, averaged over budgets 256 and
512.  The test year is not touched.  The chosen configuration is evaluated
on the test year next to the default configuration (`ncs`), so the effect
of tuning is visible.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from newsselect import data  # noqa: E402
from newsselect.config import DATA_PROC, RESULTS, SPLITS, SelectorParams  # noqa: E402
from newsselect.pools import attach_facts, attach_prior, iter_pools  # noqa: E402
from newsselect.select import SELECTORS, fits_all, select_ncs, selection_metrics  # noqa: E402

BUDGETS = (256, 512)
GRID = dict(use_prior=[False, True], cost_exp=[0.0, 0.5, 1.0], w_nov=[0.3, 0.6, 1.2], w_cov=[0.5, 1.0, 2.0])


def main() -> None:
    base = attach_prior(data.load("articles"))
    val = base[(base.session >= pd.Timestamp(SPLITS.val[0]) - pd.Timedelta(days=14))
               & (base.session <= pd.Timestamp(SPLITS.val[1]))]  # val sessions + 14 days of history
    emb = np.load(DATA_PROC / "doc_emb.npy").astype(np.float32)
    lab = pd.read_parquet(DATA_PROC / "article_labels.parquet").query("label_src == 'teacher'").set_index("art_id")
    sent = (lab.p_pos - lab.p_neg)
    mkt = data.load("market").set_index(["ticker", "session"])
    recs_by_scope = {sc: list(iter_pools(attach_facts(val, sc), emb, *SPLITS.val)) for sc in ("all", "company")}
    recs = recs_by_scope["all"]
    missing = sum((~pd.Index(r.art_ids).isin(sent.index)).sum() for r in recs)
    assert missing == 0, f"{missing} validation candidates lack teacher labels; run run_teacher.py --all-between"
    configs, scope_of = {}, {}
    for kind, scope in [("semantic", "all"), ("fact", "all"), ("fact", "company")]:
        tag = "" if kind == "semantic" else f",fact={scope}"
        for up, ce, wn, wc in itertools.product(*GRID.values()):
            name = f"prior={int(up)},r={ce:g},nov={wn:g},cov={wc:g}{tag}"
            configs[name] = SelectorParams(use_prior=up, cost_exp=ce, w_nov=wn, w_cov=wc, novelty=kind)
            scope_of[name] = scope
    rows = []
    for b in BUDGETS:
        binding = {sc: [r for r in rs if not fits_all(r.pool, b)] for sc, rs in recs_by_scope.items()}
        pools = binding["all"]
        ab = np.array([mkt.ab_win.get((r.ticker, r.session), np.nan) for r in pools])
        ok = ~np.isnan(ab)
        cands = [(k, lambda pool, b, p=p: select_ncs(pool, b, p)) for k, p in configs.items()]
        cands += [(m, SELECTORS[m]) for m in ("recency", "relevance", "mmr", "random", "ncs", "ncs_v1")]
        for name, fn in cands:
            s_sel, cov = [], []
            for r in binding[scope_of.get(name, "all")]:
                idx = fn(r.pool, b)
                s_sel.append(sent.loc[r.art_ids[idx]].mean() if len(idx) else 0.0)
                cov.append(selection_metrics(r.pool, idx)["story_coverage"] if len(idx) else 0.0)
            rows.append(dict(config=name, budget=b, n_pools=int(ok.sum()),
                             capture_val=spearmanr(np.array(s_sel)[ok], ab[ok]).statistic,
                             story_coverage=float(np.mean(cov))))
        print(f"budget {b}: {len(pools)} binding pools", flush=True)
    df = pd.DataFrame(rows)
    piv = df.pivot_table(index="config", columns="budget", values="capture_val")
    piv["mean"] = piv.mean(1)
    piv = piv.sort_values("mean", ascending=False)
    piv.to_csv(RESULTS / "selector_grid_val.csv")
    best = next(c for c in piv.index if c in {k for k in configs})
    best_fact = next(c for c in piv.index if c in configs and configs[c].novelty == "fact")
    p, pf = configs[best], configs[best_fact]
    (RESULTS / "selected_config.json").write_text(json.dumps(dict(
        config=best, params=p.__dict__, val_capture=piv.loc[best].to_dict(),
        fact_config=best_fact, fact_params=pf.__dict__, fact_scope=scope_of[best_fact],
        fact_val_capture=piv.loc[best_fact].to_dict()), indent=2, default=str))
    sc = {s: piv.loc[[c for c in piv.index if scope_of.get(c) == s and configs[c].novelty == "fact"], "mean"].max()
          for s in ("all", "company")}
    print("best fact config per scope (mean val capture):", {k: round(v, 4) for k, v in sc.items()})
    print("best fact config:", best_fact)
    print(piv.head(12).round(4).to_string())
    print("baselines:\n", piv.loc[[i for i in piv.index if "=" not in i]].round(4).to_string())
    print("selected:", best)


if __name__ == "__main__":
    main()
