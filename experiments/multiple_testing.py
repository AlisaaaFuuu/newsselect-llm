"""Multiple-testing control for the paired comparisons.

Usage: python experiments/multiple_testing.py
Output: results/multiple_testing.csv

p-values: two-sided normal approximation from the bootstrap standard error
(se = CI width / 3.92), which is not limited by the number of bootstrap draws
like the counting p-value (min ~1/B).

Families (Holm within each):
  primary   : the proposal's question at the main budget (256 tokens, test year,
              direct LLM labels): variant vs {Recency, Relevance, MMR} on
              {fidelity, capture, signal}  -> 9 tests per variant
  full      : every budget x baseline (incl. Random, NCS-v1) x metric for the
              variant (conservative)
  predictive: Ridge Rank IC differences (mkt+llm), all budgets x baselines
  event     : earnings-day capture/signal, val+test, budgets 256/512 x baselines
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm  # noqa: E402

from newsselect.config import RESULTS  # noqa: E402
from newsselect.metrics import holm  # noqa: E402

METRIC_NAME = {"fidelity_binding_pooled": "fidelity", "capture_binding_pooled": "capture",
               "signal_ic_daily": "signal IC", "capture_ic_daily": "capture IC (daily)",
               "signal_binding_pooled": "signal (pooled)", "capture": "capture", "signal": "signal"}


def p_norm(est, lo, hi):
    se = (hi - lo) / (2 * 1.959964)
    return np.where(se > 0, 2 * norm.sf(np.abs(est) / se), np.nan)


def main() -> None:
    out = []
    mf = pd.read_csv(RESULTS / "labels_teacher" / "model_free_paired.csv")
    mf = mf[mf.period == "test"].copy()
    mf["est"] = mf["diff"].fillna(mf["mean_diff"])
    mf["p"] = p_norm(mf.est, mf.ci_lo, mf.ci_hi)
    for v in ["ncs", "ncs-fact", "ncs_tuned", "ncs_tuned-fact"]:
        g = mf[mf.method == v]
        prim = g[(g.budget == 256) & g.baseline.isin(["recency", "relevance", "mmr"])
                 & g.metric.isin(["fidelity_binding_pooled", "capture_binding_pooled", "signal_ic_daily"])].copy()
        prim["family"], prim["p_holm"] = "primary (256 tokens, 9 tests)", holm(prim.p.values)
        full = g.copy()
        full["family"], full["p_holm"] = f"full ({len(g)} tests)", holm(full.p.values)
        out += [prim, full]
    pt = pd.read_csv(RESULTS / "paired_tests.csv")
    pt = pt[pt.features == "mkt+llm"].copy()
    pt["method"], pt["metric"], pt["est"] = "ncs", "model Rank IC", pt.mean_diff
    pt["p"] = p_norm(pt.est, pt.ci_lo, pt.ci_hi)
    pt["family"], pt["p_holm"] = f"predictive ({len(pt)} tests)", holm(pt.p.values)
    out.append(pt)
    ev = pd.read_csv(RESULTS / "event_days_paired.csv")
    ev = ev[ev.period == "val+test"].copy()
    ev["est"] = ev["diff"]
    ev["p"] = p_norm(ev.est, ev.ci_lo, ev.ci_hi)
    for v, g in ev.groupby("method"):
        g = g.copy()
        g["family"], g["p_holm"] = f"earnings days ({len(g)} tests)", holm(g.p.values)
        out.append(g)
    res = pd.concat(out, ignore_index=True)
    res["metric"] = res.metric.map(lambda m: METRIC_NAME.get(m, m))
    res = res[["family", "method", "metric", "budget", "baseline", "est", "ci_lo", "ci_hi", "p", "p_holm"]]
    res.to_csv(RESULTS / "multiple_testing.csv", index=False)
    pd.set_option("display.width", 200)
    print(res[res.family.str.startswith("primary")].round(4).to_string(index=False))
    sig = res[res.p_holm < 0.05]
    print("\nHolm-significant (p_holm < 0.05):")
    print(sig.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
