"""Ridge return model trained on chronological splits."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import SPLITS
from .metrics import daily_rank_ic

ALPHAS = (1.0, 10.0, 100.0, 1000.0, 10000.0)


def cs_rank_target(df: pd.DataFrame, col: str = "ret_oc") -> pd.Series:
    """Cross-sectional rank of the target scaled to [-0.5, 0.5] (robust to outliers)."""
    return df.groupby("session")[col].rank(pct=True) - 0.5


def in_split(df: pd.DataFrame, split: tuple[str, str]) -> pd.Series:
    return (df.session >= split[0]) & (df.session <= split[1])


@dataclass
class FitResult:
    alpha: float
    val_ic: float
    pred: pd.Series  # predictions on the test split (index aligned with df)
    coef: dict


def fit_predict(df: pd.DataFrame, features: list[str], target: str = "ret_oc") -> FitResult:
    """Pick alpha on validation (train -> val), refit on train+val, predict test."""
    df = df.copy()
    df["_y"] = cs_rank_target(df, target)
    tr, va, te = in_split(df, SPLITS.train), in_split(df, SPLITS.val), in_split(df, SPLITS.test)
    X = df[features].fillna(0.0).values
    best = (None, -np.inf)
    for a in ALPHAS:
        m = make_pipeline(StandardScaler(), Ridge(alpha=a)).fit(X[tr], df.loc[tr, "_y"])
        v = df.loc[va, ["session", target]].copy()
        v["_p"] = m.predict(X[va])
        ic = daily_rank_ic(v, "_p", target).mean()
        if ic > best[1]:
            best = (a, ic)
    trva = tr | va
    m = make_pipeline(StandardScaler(), Ridge(alpha=best[0])).fit(X[trva], df.loc[trva, "_y"])
    pred = pd.Series(m.predict(X[te]), index=df.index[te])
    coef = dict(zip(features, m[-1].coef_ / m[0].scale_))
    return FitResult(alpha=best[0], val_ic=float(best[1]), pred=pred, coef=coef)
