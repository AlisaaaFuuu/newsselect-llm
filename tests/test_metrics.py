import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from newsselect.metrics import block_bootstrap_mean, daily_rank_ic, long_short, paired_diff, summarize_ic  # noqa: E402


def _panel(signal_strength=1.0, n_days=60, n_names=20, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for d in pd.bdate_range("2023-01-02", periods=n_days):
        x = rng.normal(size=n_names)
        y = signal_strength * x + rng.normal(size=n_names)
        rows += [dict(session=d, pred=a, ret=b) for a, b in zip(x, y)]
    return pd.DataFrame(rows)


def test_rank_ic_detects_signal_and_noise():
    assert daily_rank_ic(_panel(1.0), "pred", "ret").mean() > 0.4
    assert abs(daily_rank_ic(_panel(0.0), "pred", "ret").mean()) < 0.1


def test_min_names_filter():
    df = _panel(1.0, n_names=3)
    assert len(daily_rank_ic(df, "pred", "ret", min_names=5)) == 0


def test_bootstrap_ci_covers_mean():
    x = np.random.default_rng(1).normal(0.05, 0.2, 400)
    b = block_bootstrap_mean(x, n_boot=500)
    assert np.percentile(b, 2.5) < x.mean() < np.percentile(b, 97.5)
    s = summarize_ic(pd.Series(x))
    assert s["ci_lo"] < s["mean_ic"] < s["ci_hi"]


def test_paired_diff_identical_series_is_zero():
    ic = daily_rank_ic(_panel(0.5), "pred", "ret")
    r = paired_diff(ic, ic)
    assert r["mean_diff"] == 0 and r["share_days_different"] == 0


def test_long_short_costs():
    ls = long_short(_panel(1.0), "pred", "ret", k=5, cost_bps=5)
    assert (ls.gross - ls.net).round(10).eq(0.002).all()
    assert ls.gross.mean() > 0


def test_holm_matches_definition():
    from newsselect.metrics import holm
    adj = holm([0.01, 0.04, 0.03, 0.5])
    assert np.allclose(adj, [0.04, 0.09, 0.09, 0.5])


def test_boot_p_never_zero():
    from newsselect.metrics import boot_p
    assert 0 < boot_p(np.ones(999)) <= 0.002
