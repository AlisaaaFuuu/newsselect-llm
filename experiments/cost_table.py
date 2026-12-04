"""Cost-quality frontier: how much to read, and what it buys.

Usage: python experiments/cost_table.py
Output: results/cost_table.csv, results/figures/frontier.png

For the test year (all stock-sessions with news, direct LLM labels):
  x = tokens the LLM reads per stock-session (mean), and the measured LLM time
      for per-article scoring (articles x measured s/article, cost_benchmark.py) and for
      one set-level extraction (prompt tokens x measured prefill rate),
  y = daily cross-sectional capture IC (all 35 stocks), so "all news" is
      on the same scale as every budgeted method.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from make_figures import COL, LAB  # noqa: E402
from newsselect.config import DATA_PROC, RESULTS, SPLITS  # noqa: E402

METHODS = ["recency", "relevance", "mmr", "ncs", "ncs_tuned"]


def main() -> None:
    bench = json.loads((RESULTS / "cost_benchmark_summary.json").read_text())
    ext = pd.read_csv(RESULTS / "extraction_check.csv")
    # measured prefill / decode cost of set-level extraction (least squares on the runs)
    X = np.c_[np.ones(len(ext)), ext.prompt_tokens, ext.completion_tokens]
    c0, c_in, c_out = np.linalg.lstsq(X, ext.seconds, rcond=None)[0]
    sel = pd.read_parquet(DATA_PROC / "selections.parquet")
    sel = sel[(sel.session >= SPLITS.test[0]) & (sel.session <= SPLITS.test[1])]
    sel["k"] = sel.sel.apply(len)
    feats = pd.read_parquet(DATA_PROC / "features_teacher.parquet", columns=["ticker", "session", "method", "budget", "tokens"])
    feats = feats[(feats.session >= SPLITS.test[0]) & (feats.session <= SPLITS.test[1])]
    mf = pd.read_csv(RESULTS / "labels_teacher" / "model_free.csv")
    mf = mf[mf.period == "test"].set_index(["method", "budget"])
    n_days = feats[feats.method == "full"].shape[0]
    rows = []
    for m, b in [("full", 0)] + [(m, b) for m in METHODS for b in (128, 256, 512, 1024)]:
        f = feats[(feats.method == m) & (feats.budget == b)]
        k = sel[(sel.method == m) & (sel.budget == b)].k.mean()
        tok = f.tokens.mean()
        rows.append(dict(method=m, budget=b, tokens_per_stock_day=tok, articles_per_stock_day=k,
                         tokens_per_year=tok * n_days,
                         score_seconds_per_stock_day=k * bench["slot_seconds_mean"],
                         extract_seconds_per_stock_day=c0 + c_in * (tok + 120) + c_out * 200,
                         capture_ic=mf.loc[(m, b), "capture_ic"], signal_ic=mf.loc[(m, b), "signal_ic"]))
    d = pd.DataFrame(rows)
    full = d[d.method == "full"].iloc[0]
    d["token_share_of_full"] = d.tokens_per_stock_day / full.tokens_per_stock_day
    d.to_csv(RESULTS / "cost_table.csv", index=False)
    print(f"stock-days with news in 2023: {n_days}; prefill {c_in*1000:.1f} ms/token, decode {c_out*1000:.0f} ms/token")
    print(d.round(3).to_string())
    q = feats[feats.method == "full"].tokens
    tail = dict(mean=float(q.mean()), median=float(q.median()), p90=float(q.quantile(.9)), p99=float(q.quantile(.99)),
                max=float(q.max()), top10pct_share=float(q.sort_values(ascending=False).head(int(len(q) * .1)).sum() / q.sum()),
                prefill_ms_per_token=float(c_in * 1000), decode_ms_per_token=float(c_out * 1000), stock_days=int(n_days))
    (RESULTS / "cost_tail.json").write_text(json.dumps(tail, indent=2))
    print(tail)

    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    for m in METHODS:
        q = d[d.method == m].sort_values("tokens_per_stock_day")
        ax.plot(q.tokens_per_stock_day, q.capture_ic, marker="o", ms=5, lw=2, color=COL[m], label=LAB[m])
    ax.scatter([full.tokens_per_stock_day], [full.capture_ic], s=70, color=COL["full"], zorder=5,
               label="All news (no budget)")
    ax.axhline(full.capture_ic, color=COL["full"], ls="--", lw=1)
    for b in (128, 256, 512, 1024):
        x = d[(d.budget == b)].tokens_per_stock_day.mean()
        ax.annotate(f"B={b}", (x, ax.get_ylim()[0] if False else d.capture_ic.min()), xytext=(0, -2),
                    textcoords="offset points", ha="center", va="top", fontsize=8, color="#666666")
    ax.set_xlabel("Tokens the LLM reads per stock-day (test 2023, mean)")
    ax.set_ylabel("Daily capture IC (all 35 stocks)")
    ax.set_title("Quality saturates early: relevance-first selection at 80–160 tokens is on par with all news\n"
                 "(differences between points are within noise; daily capture IC 95% CI ≈ ±0.036)",
                 fontsize=9.5, loc="left")
    ax.legend(fontsize=8, loc="lower right", ncol=2)
    fig.tight_layout()
    fig.savefig(RESULTS / "figures" / "frontier.png", bbox_inches="tight", dpi=150)


if __name__ == "__main__":
    main()
