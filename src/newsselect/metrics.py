"""Evaluation statistics: daily Rank IC, block bootstrap CIs, paired tests."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def daily_rank_ic(df: pd.DataFrame, pred: str, target: str, min_names: int = 5,
                  date_col: str = "session") -> pd.Series:
    """Spearman correlation between ``pred`` and ``target`` within each date."""
    out = {}
    for d, g in df.groupby(date_col):
        g = g[[pred, target]].dropna()
        if len(g) < min_names or g[pred].nunique() < 2 or g[target].nunique() < 2:
            continue
        out[d] = spearmanr(g[pred], g[target]).statistic
    return pd.Series(out, dtype=float).sort_index()


def block_bootstrap_mean(x: np.ndarray, n_boot: int = 2000, block: int = 5, seed: int = 0) -> np.ndarray:
    """Moving-block bootstrap distribution of the mean (keeps short autocorrelation)."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n == 0:
        return np.array([np.nan])
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, max(n - block + 1, 1), size=(n_boot, n_blocks))
    idx = (starts[..., None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :n]
    return x[np.minimum(idx, n - 1)].mean(1)


def summarize_ic(ic: pd.Series, n_boot: int = 2000, seed: int = 0) -> dict:
    x = ic.dropna().values
    if len(x) == 0:
        return dict(n_days=0)
    boots = block_bootstrap_mean(x, n_boot=n_boot, seed=seed)
    sd = x.std(ddof=1) if len(x) > 1 else np.nan
    return dict(
        n_days=int(len(x)),
        mean_ic=float(x.mean()),
        ci_lo=float(np.percentile(boots, 2.5)),
        ci_hi=float(np.percentile(boots, 97.5)),
        icir=float(x.mean() / sd) if sd and sd > 0 else np.nan,
        t_stat=float(x.mean() / (sd / np.sqrt(len(x)))) if sd and sd > 0 else np.nan,
        hit_rate=float((x > 0).mean()),
    )


def paired_diff(ic_a: pd.Series, ic_b: pd.Series, n_boot: int = 2000, seed: int = 0) -> dict:
    """Mean of (a - b) over common days with block-bootstrap CI and two-sided p."""
    j = pd.concat([ic_a.rename("a"), ic_b.rename("b")], axis=1).dropna()
    d = (j.a - j.b).values
    if len(d) == 0:
        return dict(n_days=0)
    boots = block_bootstrap_mean(d, n_boot=n_boot, seed=seed)
    return dict(n_days=int(len(d)), mean_diff=float(d.mean()), ci_lo=float(np.percentile(boots, 2.5)),
                ci_hi=float(np.percentile(boots, 97.5)), p_boot=boot_p(boots),
                share_days_different=float((np.abs(d) > 1e-12).mean()))


def long_short(df: pd.DataFrame, pred: str, ret: str, k: int = 5, cost_bps: float = 5.0,
               date_col: str = "session") -> pd.DataFrame:
    """Daily equal-weight top-k minus bottom-k return, gross and net of costs.

    The position is opened at the open and closed at the close each day, so
    every day pays a round trip on both legs: 2 sides x 2 legs x cost_bps.
    """
    rows = []
    for d, g in df.groupby(date_col):
        g = g[[pred, ret]].dropna().sort_values(pred)
        if len(g) < 2 * k:
            continue
        gross = g[ret].iloc[-k:].mean() - g[ret].iloc[:k].mean()
        rows.append((d, gross, gross - 4 * cost_bps / 1e4))
    return pd.DataFrame(rows, columns=[date_col, "gross", "net"]).set_index(date_col)


def sharpe(x: pd.Series) -> float:
    x = x.dropna()
    return float(np.sqrt(252) * x.mean() / x.std(ddof=1)) if len(x) > 2 and x.std() > 0 else float("nan")


def boot_p(diffs: np.ndarray) -> float:
    """Two-sided bootstrap p-value with the (k + 1) / (B + 1) correction (never exactly 0)."""
    d = np.asarray(diffs, dtype=float)
    d = d[~np.isnan(d)]
    k = min((d <= 0).sum(), (d >= 0).sum())
    return float(min(1.0, 2 * (k + 1) / (len(d) + 1)))


def holm(pvals) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (controls the family-wise error rate)."""
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    q = p[ok]
    order = np.argsort(q)
    m = len(q)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * q[i])
        adj[i] = min(1.0, running)
    out[ok] = adj
    return out
