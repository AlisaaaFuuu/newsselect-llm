"""Step 6: aggregate selected sets into stock-day features.

Usage: python scripts/build_features.py [--labels student|teacher] [--grid]
Output: data/processed/features_<labels>[_grid].parquet
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from newsselect import data  # noqa: E402
from newsselect.config import DATA_PROC, SPLITS  # noqa: E402
from newsselect.features import (EMB_FEATURES, KEY_TYPES, LLM_FEATURES, META_FEATURES, N_PCA,  # noqa: E402
                                 UPD_FEATURES, PCABasis)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="student", choices=["student", "teacher"])
    ap.add_argument("--grid", action="store_true")
    args = ap.parse_args()

    arts = data.load("articles").set_index("art_id").sort_index()
    emb = np.load(DATA_PROC / "doc_emb.npy").astype(np.float32)
    lab = pd.read_parquet(DATA_PROC / "article_labels.parquet")
    lab = lab[lab.label_src == args.labels].set_index("art_id")
    nov = pd.read_parquet(DATA_PROC / "novelty.parquet").set_index("art_id").novelty

    n = int(arts.index.max()) + 1
    sent = np.full(n, np.nan)
    sent[lab.index] = (lab.p_pos - lab.p_neg).values
    ptype = np.full((n, len(KEY_TYPES)), np.nan)
    ptype[lab.index] = lab[[f"p_{t}" for t in KEY_TYPES]].values
    novv = np.zeros(n)
    novv[nov.index] = nov.values
    doc = np.zeros(n, dtype=int)
    doc[arts.index] = arts.doc_id.values
    cls = np.full(n, "", dtype=object)
    cl = pd.read_parquet(DATA_PROC / "article_class.parquet")
    cls[cl.art_id.values] = cl.cls.values

    tr_docs = arts.loc[arts.session <= SPLITS.train[1], "doc_id"].unique()
    pca = PCABasis(emb[tr_docs])
    pcs_doc = pca.transform(emb.astype(np.float64))  # mean of projections == projection of mean

    sel = pd.read_parquet(DATA_PROC / f"selections{'_grid' if args.grid else ''}.parquet")
    cols = LLM_FEATURES + EMB_FEATURES + META_FEATURES + ["label_cov"] + UPD_FEATURES
    cache: dict[tuple, list] = {}
    out = np.zeros((len(sel), len(cols)))
    t0 = time.time()
    for r, ids in enumerate(sel.sel.values):
        key = tuple(ids)
        if key not in cache:
            ids = np.asarray(ids, dtype=int)
            k = len(ids)
            if k == 0:  # every candidate is longer than the budget: nothing is read
                cache[key] = [0.0] * len(cols)
                out[r] = cache[key]
                continue
            s = sent[ids]
            have = ~np.isnan(s)          # teacher labels exist only for a sample
            sv, pv = s[have], ptype[ids][have]
            kk = max(int(have.sum()), 1)
            f = [
                sv.mean() if have.any() else 0.0,
                np.tanh(sv.sum() / 2.0) if have.any() else 0.0,
                (sv > 0.5).mean() if have.any() else 0.0,
                (sv < -0.5).mean() if have.any() else 0.0,
                *[(pv[:, j] * sv).sum() / kk for j in range(len(KEY_TYPES))],
                *pcs_doc[doc[ids]].mean(0)[:N_PCA],
                1.0, np.log1p(k), novv[ids].mean(),
                have.mean(),
                sv[cls[ids][have] == "update"].sum() / kk if have.any() else 0.0,
                sv[cls[ids][have] == "new"].sum() / kk if have.any() else 0.0,
                float((cls[ids] == "update").mean()),
            ]
            cache[key] = f
        out[r] = cache[key]
    feats = pd.concat([sel[["ticker", "session", "method", "budget", "binding"]].reset_index(drop=True),
                       pd.DataFrame(out, columns=cols)], axis=1)
    cost = np.zeros(n)
    cost[arts.index] = arts.cost.values
    feats["tokens"] = [float(cost[np.asarray(i, dtype=int)].sum()) for i in sel.sel.values]
    name = f"features_{args.labels}{'_grid' if args.grid else ''}"
    data.save(feats, name)
    print(name, feats.shape, f"{time.time() - t0:.0f}s, unique sets {len(cache)}")


if __name__ == "__main__":
    main()
