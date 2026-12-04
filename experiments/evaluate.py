"""Step 7: all evaluations.

Usage: python experiments/evaluate.py [--labels student|teacher] [--quick]

Writes to results/:
  main_table.csv          predictive Rank IC (test 2023) per method x budget x feature set
  paired_tests.csv        NCS minus baseline, daily IC differences, block bootstrap
  model_free.csv          no-training metrics over 2021-2023 (signal IC, information
                          capture, fidelity to the full pool)
  model_free_paired.csv   paired tests for the model-free metrics
  intrinsic.csv           selection quality (coverage, redundancy, novelty...) when binding
  daily_ic.parquet        daily series used by the figures
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from newsselect import data  # noqa: E402
from newsselect.config import RESULTS, SPLITS  # noqa: E402
from newsselect.data import MARKET_FEATURES  # noqa: E402
from newsselect.features import EMB_FEATURES, LLM_FEATURES, META_FEATURES, UPD_FEATURES  # noqa: E402
from newsselect.metrics import (  # noqa: E402
    block_bootstrap_mean, boot_p, daily_rank_ic, holm, long_short, paired_diff, sharpe, summarize_ic,
)
from newsselect.model import fit_predict, in_split  # noqa: E402

CFG = yaml.safe_load((ROOT / "experiments" / "config.yaml").read_text())
BLOCKS = {"market": MARKET_FEATURES, "llm": LLM_FEATURES, "emb": EMB_FEATURES, "meta": META_FEATURES,
          "upd": UPD_FEATURES}


def panel_for(mkt: pd.DataFrame, feats: pd.DataFrame, method: str, budget: int) -> pd.DataFrame:
    f = feats[(feats.method == method) & (feats.budget == budget)].drop(columns=["method", "budget"])
    df = mkt.merge(f, on=["ticker", "session"], how="left")
    news_cols = LLM_FEATURES + EMB_FEATURES + META_FEATURES + [c for c in UPD_FEATURES if c in df]
    df[news_cols] = df[news_cols].fillna(0.0)
    df["binding"] = df["binding"].fillna(False).astype(bool)
    return df


def cols_for(fs: str) -> list[str]:
    return [c for b in CFG["feature_sets"][fs] for c in BLOCKS[b]]


def predictive(mkt, feats, methods, budgets, fsets, n_boot, out=RESULTS):
    rows, daily, preds = [], {}, []
    configs = [("market_only", 0, "mkt")] + [("full", 0, fs) for fs in fsets if fs != "mkt"]
    configs += [(m, b, fs) for m in methods for b in budgets for fs in fsets if fs != "mkt"]
    for m, b, fs in configs:
        src_m, src_b = ("full", 0) if m == "market_only" else (m, b)
        df = panel_for(mkt, feats, src_m, src_b)
        res = fit_predict(df, cols_for(fs))
        te = df.loc[res.pred.index, ["session", "ticker", "ret_oc"]].assign(pred=res.pred)
        ic = daily_rank_ic(te, "pred", "ret_oc", CFG["min_names_per_day"])
        ls = long_short(te, "pred", "ret_oc", CFG["long_short"]["k"], CFG["long_short"]["cost_bps_per_side"])
        daily[(m, b, fs)] = ic
        if fs in (CFG["main_feature_set"], "mkt"):
            preds.append(te.assign(method=m, budget=b, features=fs))
        rows.append(dict(method=m, budget=b, features=fs, val_ic=res.val_ic, alpha=res.alpha,
                         **summarize_ic(ic, n_boot), ls_sharpe_gross=sharpe(ls.gross), ls_sharpe_net=sharpe(ls.net),
                         ls_mean_bps=float(ls.gross.mean() * 1e4)))
        print(f"{m:>14} {b:>5} {fs:>12}  IC={rows[-1]['mean_ic']:+.4f} "
              f"[{rows[-1]['ci_lo']:+.4f},{rows[-1]['ci_hi']:+.4f}] val={res.val_ic:+.4f}", flush=True)
    pd.concat(preds).to_parquet(out / "test_predictions.parquet", index=False)
    return pd.DataFrame(rows), daily


def model_free(mkt, feats, methods, budgets, period, full_labels_only=False):
    """Metrics that need no model training.

    signal_ic   : daily cross-sectional Rank IC of the selected set's LLM sentiment with
                  the NEXT open-to-close return (a predictive test without fitting).
    capture_ic  : daily Rank IC with the market-adjusted return over the news window
                  (open_{t-1} -> open_t): how much price-relevant information was read.
    *_binding   : the same correlations pooled over stock-days where the budget binds
                  (the only stock-days where selectors can differ); fidelity = corr with
                  the all-news sentiment of the same stock-day.
    """
    lo, hi = period
    mkt = mkt[(mkt.session >= lo) & (mkt.session <= hi)]
    feats = feats[(feats.session >= lo) & (feats.session <= hi)]
    full = feats[feats.method == "full"][["ticker", "session", "sent_mean", "label_cov"]].rename(
        columns={"sent_mean": "sent_full", "label_cov": "cov_full"})
    if full_labels_only:  # teacher labels: keep stock-days where every candidate was scored
        full = full[full.cov_full > 0.999]
    rows, src = [], {}
    for m in ["full"] + methods:
        for b in ([0] if m == "full" else budgets):
            f = feats[(feats.method == m) & (feats.budget == b)]
            df = mkt.merge(f, on=["ticker", "session"], how="inner").merge(full, on=["ticker", "session"])
            pred_ic = daily_rank_ic(df, "sent_mean", "ret_oc", CFG["min_names_per_day"])
            cap_ic = daily_rank_ic(df, "sent_mean", "ab_win", CFG["min_names_per_day"])
            bd = df[df.binding] if m != "full" else df.iloc[0:0]
            fid = spearmanr(bd.sent_mean, bd.sent_full).statistic if len(bd) > 10 else np.nan
            cap_b = spearmanr(bd.sent_mean, bd.ab_win).statistic if len(bd) > 10 else np.nan
            sig_b = spearmanr(bd.sent_mean, bd.ab_oc).statistic if len(bd) > 10 else np.nan
            src[(m, b)] = dict(pred=pred_ic, cap=cap_ic, bind=bd.set_index(["ticker", "session"]))
            rows.append(dict(period=f"{lo}..{hi}", method=m, budget=b, n_stock_days=len(df), n_binding=len(bd),
                             signal_ic=pred_ic.mean(), signal_ic_t=summarize_ic(pred_ic, 200).get("t_stat"),
                             capture_ic=cap_ic.mean(), capture_ic_t=summarize_ic(cap_ic, 200).get("t_stat"),
                             fidelity_binding=fid, capture_binding=cap_b, signal_binding=sig_b,
                             tokens_mean=float(df.tokens.mean())))
    return pd.DataFrame(rows), src


def paired_model_free(src, budgets, methods, n_boot, period_label):
    rows = []
    props = [v for v in CFG["proposed_variants"] if v in methods]
    bases = [m for m in CFG["baselines"] + ["random", "ncs_v1"] if m in methods]
    for prop, b, base in itertools.product(props, budgets, bases):
        if base == prop:
            continue
        A, B = src[(prop, b)], src[(base, b)]
        common = dict(period=period_label, method=prop, budget=b, baseline=base)
        rows.append(dict(**common, metric="signal_ic_daily", **paired_diff(A["pred"], B["pred"], n_boot)))
        rows.append(dict(**common, metric="capture_ic_daily", **paired_diff(A["cap"], B["cap"], n_boot)))
        rows.append(dict(**common, metric="capture_binding_pooled",
                         **bootstrap_pooled_corr_diff(A["bind"], B["bind"], "sent_mean", "ab_win", 2000)))
        rows.append(dict(**common, metric="signal_binding_pooled",
                         **bootstrap_pooled_corr_diff(A["bind"], B["bind"], "sent_mean", "ab_oc", 2000)))
        rows.append(dict(**common, metric="fidelity_binding_pooled",
                         **bootstrap_pooled_corr_diff(A["bind"], B["bind"], "sent_mean", "sent_full", 2000)))
    return rows


def bootstrap_pooled_corr_diff(a: pd.DataFrame, b: pd.DataFrame, col_x: str, col_y: str, n_boot: int, seed=0):
    """Difference in pooled Spearman corr(col_x, col_y) between two selections on
    the same binding stock-days, with a day-block bootstrap."""
    j = a[[col_x, col_y]].join(b[[col_x]], rsuffix="_b", how="inner").dropna()
    if len(j) < 20:
        return dict(n=len(j))
    j = j.reset_index()
    rx, ry, rb = (j[c].rank().values for c in (col_x, col_y, col_x + "_b"))
    days = j.session.values
    ud = np.unique(days)
    groups = [np.nonzero(days == d)[0] for d in ud]
    rng = np.random.default_rng(seed)
    diffs = []
    base = np.corrcoef(rx, ry)[0, 1] - np.corrcoef(rb, ry)[0, 1]
    for _ in range(n_boot):
        pick = rng.integers(0, len(ud), len(ud))
        idx = np.concatenate([groups[i] for i in pick])
        diffs.append(np.corrcoef(rx[idx], ry[idx])[0, 1] - np.corrcoef(rb[idx], ry[idx])[0, 1])
    diffs = np.array(diffs)
    return dict(n=len(j), diff=float(base), ci_lo=float(np.percentile(diffs, 2.5)),
                ci_hi=float(np.percentile(diffs, 97.5)), p_boot=boot_p(diffs))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="student")
    ap.add_argument("--quick", action="store_true", help="main feature set and proposal baselines only")
    args = ap.parse_args()
    out = RESULTS if args.labels == "student" else RESULTS / f"labels_{args.labels}"
    out.mkdir(parents=True, exist_ok=True)
    n_boot = CFG["bootstrap"]["n_boot"]

    mkt = data.load("market")
    mkt = mkt[(mkt.session >= SPLITS.train[0]) & (mkt.session <= SPLITS.test[1])].dropna(subset=MARKET_FEATURES + ["ret_oc"])
    feats = data.load(f"features_{args.labels}")
    methods = CFG["methods"] if not args.quick else CFG["baselines"] + [CFG["proposed"]]
    methods = [m for m in methods if m in set(feats.method)]  # e.g. ncs_tuned only after tuning
    budgets = CFG["budgets"]
    fsets = list(CFG["feature_sets"]) if not args.quick else ["mkt", CFG["main_feature_set"]]

    # ---- intrinsic selection quality (binding stock-days only)
    met = data.load("selection_metrics")
    intr = (met[met.method.isin(methods)].groupby(["method", "budget"])
            [["k", "tokens", "story_coverage", "coverage", "redundancy", "novelty", "relevance"]].mean().reset_index())
    intr.to_csv(out / "intrinsic.csv", index=False)

    # ---- model-free metrics
    if args.labels == "student":
        periods = {"all": (SPLITS.train[0], SPLITS.test[1]), "test": SPLITS.test}
    else:  # direct LLM labels exist for every candidate in the held-out periods
        periods = {"val": SPLITS.val, "test": SPLITS.test}
    mfs, prow = [], []
    for name, per in periods.items():
        mf, src = model_free(mkt, feats, methods, budgets, per, full_labels_only=args.labels != "student")
        mfs.append(mf.assign(period=name))
        prow += paired_model_free(src, budgets, methods, n_boot, name)
    mf = pd.concat(mfs)
    mf.to_csv(out / "model_free.csv", index=False)
    prow = pd.DataFrame(prow)
    # family = one proposed variant in one period: all budgets x baselines x metrics
    prow["p_holm"] = np.nan
    for _, g in prow.groupby(["period", "method"]):
        prow.loc[g.index, "p_holm"] = holm(g.p_boot.values)
    prow.to_csv(out / "model_free_paired.csv", index=False)
    print(mf.round(4).to_string())
    if args.labels != "student":
        return  # predictive ridge models need training-period labels (student run)

    # ---- predictive models (train/val/test)
    table, daily = predictive(mkt, feats, methods, budgets, fsets, n_boot, out)
    table.to_csv(out / "main_table.csv", index=False)
    rows = []
    for fs in fsets:
        if fs == "mkt":
            continue
        for b in budgets:
            for base in CFG["baselines"] + ["random", "full"]:
                key_b = ("full", 0, fs) if base == "full" else (base, b, fs)
                if key_b not in daily:
                    continue
                rows.append(dict(features=fs, budget=b, baseline=base,
                                 **paired_diff(daily[(CFG["proposed"], b, fs)], daily[key_b], n_boot)))
            rows.append(dict(features=fs, budget=b, baseline="market_only",
                             **paired_diff(daily[(CFG["proposed"], b, fs)], daily[("market_only", 0, "mkt")], n_boot)))
    pt = pd.DataFrame(rows)
    pt["p_holm"] = np.nan
    for _, g in pt.groupby("features"):
        pt.loc[g.index, "p_holm"] = holm(g.p_boot.values)
    pt.to_csv(out / "paired_tests.csv", index=False)
    dic = pd.concat({f"{m}|{b}|{fs}": s for (m, b, fs), s in daily.items()}, axis=1)
    dic.to_parquet(out / "daily_ic.parquet")
    (out / "run_info.json").write_text(json.dumps(dict(labels=args.labels, methods=methods, budgets=budgets,
                                                        feature_sets=fsets, n_test_days=int(len(dic))), indent=2))


if __name__ == "__main__":
    main()
