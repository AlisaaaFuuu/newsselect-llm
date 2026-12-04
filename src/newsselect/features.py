"""Turn a selected article set into stock-day features.

Feature blocks
--------------
* ``LLM_FEATURES``: aggregated soft labels from the cached per-article LLM
  scores (sentiment = P(positive) - P(negative); event-type-specific
  sentiment for the most price-relevant event types).
* ``EMB_FEATURES``: mean embedding of the selected set projected onto a PCA
  basis fitted on *training-period* articles only ("pooled embeddings").
* ``META_FEATURES``: how much news was selected and how novel it was.

Stock-days without news get zeros (and ``has_news = 0``).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .llm import EVENT_TYPES

KEY_TYPES = ["earnings", "guidance", "analyst", "legal", "product", "deal"]
LLM_FEATURES = ["sent_mean", "sent_sum", "pos_frac", "neg_frac"] + [f"sent_{t}" for t in KEY_TYPES]
N_PCA = 16
EMB_FEATURES = [f"pc{i}" for i in range(N_PCA)]
META_FEATURES = ["has_news", "n_sel", "nov_mean"]
# Story-type split of the selected set (scripts/classify_articles.py): sentiment carried by same-story
# updates with new facts vs. by new stories, and the share of updates. Used by the "mkt+llm+upd" set.
UPD_FEATURES = ["sent_update", "sent_newstory", "upd_frac"]


class PCABasis:
    """PCA fitted with numpy SVD on training embeddings."""

    def __init__(self, emb_train: np.ndarray, k: int = N_PCA):
        x = emb_train.astype(np.float64)
        self.mu = x.mean(0)
        _, _, vt = np.linalg.svd(x - self.mu, full_matrices=False)
        self.v = vt[:k].T

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mu) @ self.v


def aggregate(sel_ids: list[int], scores: pd.DataFrame, emb_rows: np.ndarray, nov: np.ndarray,
              pca: PCABasis) -> dict:
    """Features for one selected set.

    ``scores`` is indexed by art_id (columns p_pos, p_neg, p_<type>), ``emb_rows``
    are the embeddings of the selected articles, ``nov`` their novelty.
    """
    k = len(sel_ids)
    f = {c: 0.0 for c in LLM_FEATURES + EMB_FEATURES + META_FEATURES}
    if k == 0:
        return f
    sc = scores.loc[sel_ids]
    sent = (sc.p_pos - sc.p_neg).values
    f.update(
        has_news=1.0, n_sel=float(np.log1p(k)), nov_mean=float(np.mean(nov)),
        sent_mean=float(sent.mean()), sent_sum=float(np.tanh(sent.sum() / 2.0)),
        pos_frac=float((sc.p_pos.values > 0.5).mean()), neg_frac=float((sc.p_neg.values > 0.5).mean()),
    )
    for t in KEY_TYPES:
        f[f"sent_{t}"] = float((sc[f"p_{t}"].values * sent).sum() / k)
    pcs = pca.transform(emb_rows.mean(0, keepdims=True))[0]
    for i in range(N_PCA):
        f[f"pc{i}"] = float(pcs[i])
    return f


assert set(KEY_TYPES) <= set(EVENT_TYPES)
