"""Figures for the report and slides (reads results/*.csv, writes results/figures/*.png).

Usage: python experiments/make_figures.py
Palette: fixed categorical order (NCS blue, Recency orange, Relevance aqua,
MMR yellow); references (Random / Full / Market-only) in neutral grays.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RES = ROOT / "results"
FIG = RES / "figures"
COL = {"ncs": "#257de0", "recency": "#f47230", "relevance": "#00b894", "mmr": "#f2a600",
       "ncs_tuned": "#ee7fac", "ncs_tuned-fact": "#ee7fac", "ncs-fact": "#6a4ce2", "random": "#9a9a9a", "full": "#4d4d4d", "market_only": "#bdbdbd", "ncs_v1": "#6a4ce2"}
LAB = {"ncs": "NCS (ours)", "recency": "Recency", "relevance": "Relevance", "mmr": "MMR",
       "random": "Random", "full": "All news (no budget)", "market_only": "Market only",
       "ncs_tuned": "NCS-val (ours)", "ncs_v1": "NCS v1", "ncs_tuned-fact": "NCS-tuned-fact", "ncs-fact": "NCS-fact"}
MAIN = ["recency", "relevance", "mmr", "ncs", "ncs_tuned"]
TEACHER = RES / "labels_teacher"
TEXT, GRID = "#191919", "#e6e6e6"

plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#9c9c9c", "axes.labelcolor": TEXT, "xtick.color": "#666666",
                     "ytick.color": "#666666", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "figure.dpi": 150,
                     "legend.frameon": False})


def _budget_axis(ax):
    ax.set_xscale("log", base=2)
    ax.set_xticks([128, 256, 512, 1024])
    ax.set_xticklabels(["128", "256", "512", "1024"])
    ax.set_xlabel("Token budget")


def lines(ax, df, y, methods=MAIN, err=None, label_last=True):
    for m in methods:
        d = df[df.method == m].sort_values("budget")
        if d.empty:
            continue
        ax.plot(d.budget, d[y], color=COL[m], lw=2, marker="o", ms=5, label=LAB[m], zorder=3)
        if err:
            ax.fill_between(d.budget, d[err[0]], d[err[1]], color=COL[m], alpha=0.10, lw=0)
        if label_last:
            ax.annotate(LAB[m], (d.budget.iloc[-1], d[y].iloc[-1]), xytext=(5, 0), textcoords="offset points",
                        va="center", fontsize=8, color=TEXT)
    _budget_axis(ax)


def fig_intrinsic():
    d = pd.read_csv(RES / "intrinsic.csv")
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.2))
    for ax, (c, t) in zip(axs, [("story_coverage", "Distinct stories covered (share)"),
                                ("redundancy", "Redundancy (mean pairwise cosine)"),
                                ("novelty", "Novelty vs. last 7 days (mean)")]):
        lines(ax, d, c, MAIN + ["random"], label_last=False)
        ax.set_title(t, fontsize=10, loc="left", color=TEXT)
    axs[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Selection quality on stock-days where the budget binds", x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(FIG / "intrinsic.png", bbox_inches="tight")


def fig_model_free():
    d = pd.read_csv(TEACHER / "model_free.csv")
    d = d[d.period == "test"]
    full = d[d.method == "full"].iloc[0]
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.4))
    specs = [("fidelity_binding", "Fidelity to all-news sentiment\n(binding stock-days, Spearman)"),
             ("capture_binding", "Information captured: corr with abnormal\nreturn over the news window (binding)"),
             ("signal_ic", "Prediction without training: daily Rank IC\nwith next open-to-close return")]
    for ax, (c, t) in zip(axs, specs):
        lines(ax, d[d.method != "full"], c, MAIN + ["random"], label_last=False)
        if c == "signal_ic":
            ax.axhline(full.signal_ic, color=COL["full"], ls="--", lw=1)
            ax.axhline(0, color="#9c9c9c", lw=0.8)
        ax.set_title(t, fontsize=9.5, loc="left")
    axs[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Test year 2023, direct LLM (Qwen3-0.6B) labels", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "model_free.png", bbox_inches="tight")


def fig_capture_paired(metric="capture_binding_pooled", fname="paired_capture"):
    p = pd.read_csv(TEACHER / "model_free_paired.csv")
    p = p[(p.period == "test") & (p.metric == metric)]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
    for ax, prop in zip(axs, ["ncs", "ncs_tuned"]):
        q = p[p.method == prop]
        bases = ["recency", "relevance", "mmr", "random"]
        budgets = sorted(q.budget.unique())
        w = 0.18
        col = "diff" if "pooled" in metric else "mean_diff"
        for j, b in enumerate(bases):
            r = q[q.baseline == b].set_index("budget").reindex(budgets)
            x = np.arange(len(budgets)) + (j - 1.5) * w
            ax.errorbar(x, r[col], yerr=[r[col] - r.ci_lo, r.ci_hi - r[col]], fmt="o", ms=6, color=COL[b],
                        ecolor=COL[b], elinewidth=1.5, capsize=0, label=f"vs {LAB[b]}")
        ax.axhline(0, color="#9c9c9c", lw=0.8)
        ax.set_xticks(range(len(budgets)))
        ax.set_xticklabels([str(b) for b in budgets])
        ax.set_xlabel("Token budget")
        ax.set_title(f"{LAB[prop]} minus baseline", fontsize=10, loc="left")
    axs[0].set_ylabel("Difference (95% CI)")
    axs[0].legend(fontsize=8, ncol=2, loc="lower left")
    fig.suptitle(f"Paired test-year differences: {metric.replace('_', ' ')}", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / f"{fname}.png", bbox_inches="tight")


def fig_predictive(features="mkt+llm"):
    t = pd.read_csv(RES / "main_table.csv")
    d = t[(t.features == features) & t.method.isin(MAIN)]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    budgets = [128, 256, 512, 1024]
    w = 0.14
    for j, m in enumerate(MAIN):
        q = d[d.method == m].set_index("budget").reindex(budgets)
        x = np.arange(len(budgets)) + (j - (len(MAIN) - 1) / 2) * w
        ax.errorbar(x, q.mean_ic, yerr=[q.mean_ic - q.ci_lo, q.ci_hi - q.mean_ic], fmt="o", ms=5, color=COL[m],
                    ecolor=COL[m], elinewidth=1.4, capsize=0, label=LAB[m])
    mo = t[t.method == "market_only"].iloc[0]
    ax.axhline(mo.mean_ic, color="#666666", ls=":", lw=1.5, label=f"Market only ({mo.mean_ic:+.3f})")
    ax.axhline(0, color="#9c9c9c", lw=0.8)
    ax.set_xticks(range(len(budgets)))
    ax.set_xticklabels([str(b) for b in budgets])
    ax.set_xlabel("Token budget")
    ax.set_ylabel("Mean daily Rank IC (test 2023)")
    ax.set_title(f"Ridge model out-of-sample, features {features} (95% block-bootstrap CI)", fontsize=9.5, loc="left")
    ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    fig.tight_layout()
    fig.savefig(FIG / f"predictive_{features.replace('+', '_')}.png", bbox_inches="tight")


def fig_paired(features="mkt+llm"):
    p = pd.read_csv(RES / "paired_tests.csv")
    p = p[(p.features == features) & p.baseline.isin(["recency", "relevance", "mmr", "random"])]
    if "method" in p:
        p = p[p.method == "ncs"]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    bases = ["recency", "relevance", "mmr", "random"]
    budgets = sorted(p.budget.unique())
    w = 0.18
    for j, b in enumerate(bases):
        q = p[p.baseline == b].set_index("budget").reindex(budgets)
        x = np.arange(len(budgets)) + (j - 1.5) * w
        ax.errorbar(x, q.mean_diff, yerr=[q.mean_diff - q.ci_lo, q.ci_hi - q.mean_diff], fmt="o", ms=6,
                    color=COL[b], ecolor=COL[b], elinewidth=1.5, capsize=0, label=f"vs {LAB[b]}")
    ax.axhline(0, color="#9c9c9c", lw=0.8)
    ax.set_xticks(range(len(budgets)))
    ax.set_xticklabels([str(b) for b in budgets])
    ax.set_xlabel("Token budget")
    ax.set_ylabel("NCS minus baseline, daily Rank IC")
    ax.set_title("Paired differences on the same test days (95% CI)", fontsize=9.5, loc="left")
    ax.legend(fontsize=8, ncol=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / f"paired_{features.replace('+', '_')}.png", bbox_inches="tight")


def fig_cumulative(budget=256, features="mkt+llm"):
    dic = pd.read_parquet(RES / "daily_ic.parquet")
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for m in MAIN:
        c = f"{m}|{budget}|{features}"
        if c in dic:
            s = dic[c].dropna().cumsum()
            ax.plot(s.index, s.values, color=COL[m], lw=2, label=LAB[m])
    c = "market_only|0|mkt"
    if c in dic:
        s = dic[c].dropna().cumsum()
        ax.plot(s.index, s.values, color=COL["market_only"], lw=1.5, ls=":", label=LAB["market_only"])
    ax.set_ylabel("Cumulative daily Rank IC")
    ax.set_title(f"Test 2023, budget {budget}, features {features}", fontsize=9.5, loc="left")
    ax.legend(fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(FIG / f"cumulative_{budget}.png", bbox_inches="tight")


def fig_ablation(budget=256):
    d = pd.read_csv(RES / "intrinsic.csv")
    d = d[d.budget == budget].set_index("method")
    order = ["ncs", "ncs_v1", "ncs-no_cov", "ncs-no_nov", "ncs-no_hist", "ncs-no_fresh", "ncs-card", "ncs+sal",
             "ncs_tuned", "novelty_only", "mmr", "relevance"]
    order = [o for o in order if o in d.index]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, c, t in [(axs[0], "story_coverage", "Stories covered"), (axs[1], "redundancy", "Redundancy")]:
        vals = d.loc[order, c]
        colors = [COL["ncs"] if o == "ncs" else "#9a9a9a" for o in order]
        ax.barh(range(len(order)), vals, color=colors, height=0.6)
        for i, v in enumerate(vals):
            ax.annotate(f"{v:.3f}", (v, i), xytext=(3, 0), textcoords="offset points", va="center", fontsize=8)
        ax.set_title(t, fontsize=10, loc="left")
        ax.grid(axis="y", visible=False)
    axs[0].set_yticks(range(len(order)))
    axs[0].set_yticklabels(order)
    axs[0].invert_yaxis()
    fig.suptitle(f"Ablations at budget {budget} (binding stock-days)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / f"ablation_{budget}.png", bbox_inches="tight")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    figs = (fig_intrinsic, fig_model_free, fig_capture_paired,
            lambda: fig_capture_paired("fidelity_binding_pooled", "paired_fidelity"),
            fig_predictive, fig_paired, fig_cumulative, fig_ablation)
    for f in figs:
        try:
            f()
            print("ok", f.__name__)
        except FileNotFoundError as e:
            print("skip", f.__name__, e.filename)


if __name__ == "__main__":
    main()
