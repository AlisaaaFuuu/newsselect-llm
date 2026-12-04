"""Sensitivity: keep only articles that had been crawled before the session opened.

Publication times place every candidate before its session's open, but some pages
were captured by Common Crawl only after the open, so the stored text may include
later updates. This check removes every article whose crawl (collection) time is
after the open of its own session -- from the candidate pools and from the
history used for novelty -- re-runs the main selectors on the held-out periods
and recomputes the model-free metrics with direct LLM labels.

Usage:  python experiments/crawl_time_check.py
Output: results/crawl_time_check.csv         (metrics: full pools vs. crawled-before-open pools)
        results/crawl_time_check_paired.csv  (paired differences on the restricted pools)
        results/crawl_time_check.json        (how many candidates were removed)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from evaluate import model_free, paired_model_free  # noqa: E402
from newsselect import data  # noqa: E402
from newsselect.config import DATA_PROC, RESULTS, SPLITS, SelectorParams  # noqa: E402
from newsselect.pools import attach_facts, attach_prior, iter_pools  # noqa: E402
from newsselect.select import SELECTORS, fits_all, select_ncs  # noqa: E402

BUDGETS = [128, 256, 512]
BASE = ["recency", "relevance", "mmr", "random", "ncs"]


def selectors() -> dict:
    out = {m: SELECTORS[m] for m in BASE}
    from newsselect.select import tuned_params

    tp, tpf = tuned_params()
    out["ncs_tuned"] = lambda pool, b, tp=tp: select_ncs(pool, b, tp)
    out["ncs_tuned-fact"] = lambda pool, b, tp=tpf: select_ncs(pool, b, tp)
    return out


def main() -> None:
    arts = attach_facts(attach_prior(data.load("articles")))
    crawled_late = pd.to_datetime(arts.downloaded, utc=True) > pd.to_datetime(arts.open_utc, utc=True)
    held = (arts.session >= SPLITS.val[0]) & (arts.session <= SPLITS.test[1])
    info = dict(candidates_heldout=int(held.sum()), removed_heldout=int((held & crawled_late).sum()),
                candidates_test=int((arts.session >= SPLITS.test[0]).sum()),
                removed_test=int(((arts.session >= SPLITS.test[0]) & crawled_late).sum()))
    arts = arts[~crawled_late]
    emb = np.load(DATA_PROC / "doc_emb.npy").astype(np.float32)
    lab = pd.read_parquet(DATA_PROC / "article_labels.parquet").query("label_src == 'teacher'").set_index("art_id")
    sent = (lab.p_pos - lab.p_neg)
    cost = arts.set_index("art_id").cost
    methods = selectors()

    rows = []
    for rec in iter_pools(arts, emb, SPLITS.val[0], SPLITS.test[1]):
        pool, ids = rec.pool, rec.art_ids

        def add(m, b, chosen, binding):
            sel = ids[chosen]
            s = sent.reindex(sel)
            rows.append(dict(ticker=rec.ticker, session=rec.session, method=m, budget=b, binding=binding,
                             sent_mean=float(s.mean()) if s.notna().any() else 0.0,
                             label_cov=float(s.notna().mean()) if len(sel) else 1.0,
                             tokens=float(cost.reindex(sel).sum())))

        add("full", 0, list(range(pool.n)), False)
        for b in BUDGETS:
            binding = not fits_all(pool, b)
            for m, fn in methods.items():
                add(m, b, fn(pool, b) if binding else list(range(pool.n)), binding)
    feats = pd.DataFrame(rows)

    mkt = data.load("market")
    out, prow = [], []
    for name, per in {"val": SPLITS.val, "test": SPLITS.test}.items():
        mf, src = model_free(mkt, feats, list(methods), BUDGETS, per, full_labels_only=True)
        out.append(mf.assign(period=name))
        prow += paired_model_free(src, BUDGETS, list(methods), 1000, name)
    restricted = pd.concat(out)
    orig = pd.read_csv(RESULTS / "labels_teacher" / "model_free.csv")
    keep = ["period", "method", "budget", "capture_ic", "signal_ic", "fidelity_binding", "n_stock_days"]
    cmp_ = orig[keep].merge(restricted[keep], on=["period", "method", "budget"], suffixes=("_all", "_crawled_before_open"))
    cmp_.to_csv(RESULTS / "crawl_time_check.csv", index=False)
    pd.DataFrame(prow).to_csv(RESULTS / "crawl_time_check_paired.csv", index=False)
    (RESULTS / "crawl_time_check.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info))
    print(cmp_[cmp_.period == "test"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
