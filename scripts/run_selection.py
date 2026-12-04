"""Step 5: run every selector x budget on every (stock, session) pool.

Usage: python scripts/run_selection.py [--grid]
Outputs:
  data/processed/selections.parquet  (ticker, session, method, budget, sel, binding)
  data/processed/selection_metrics.parquet  (intrinsic quality per selection)
  data/processed/novelty.parquet     (art_id -> historical novelty)

``--grid`` additionally runs a small grid of NCS weights used for tuning on
the validation period (see experiments/config.yaml).
"""
from __future__ import annotations

import argparse
import itertools
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from newsselect import data  # noqa: E402
from newsselect.config import BUDGETS, DATA_PROC, SelectorParams  # noqa: E402
from newsselect.pools import attach_facts, attach_prior, iter_pools  # noqa: E402
from newsselect.select import SELECTORS, fits_all, select_ncs, selection_metrics  # noqa: E402

GRID = dict(w_cov=[0.5, 1.0, 2.0], w_nov=[0.3, 0.6, 1.2], tau_hours=[6.0, 12.0, 24.0])


def grid_selectors():
    out = {}
    for wc, wn, tau in itertools.product(GRID["w_cov"], GRID["w_nov"], GRID["tau_hours"]):
        p = SelectorParams(w_cov=wc, w_nov=wn, tau_hours=tau)
        out[f"ncs[c{wc},n{wn},t{tau:g}]"] = (lambda pool, b, p=p: select_ncs(pool, b, p))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--start", default="2021-01-04")
    ap.add_argument("--end", default="2023-12-29")
    args = ap.parse_args()

    arts = attach_facts(attach_prior(data.load("articles")))
    emb = np.load(DATA_PROC / "doc_emb.npy").astype(np.float32)
    methods = {k: v for k, v in SELECTORS.items()}
    from newsselect.select import tuned_params

    tp, tpf = tuned_params()   # chosen on the validation period (experiments/tune_selector.py)
    if tp is not None:
        methods["ncs_tuned"] = lambda pool, b, tp=tp: select_ncs(pool, b, tp)
        methods["ncs_tuned-fact"] = lambda pool, b, tp=tpf: select_ncs(pool, b, tp)
    if args.grid:
        methods = grid_selectors()
    sel_rows, met_rows, nov_rows = [], [], []
    t0 = time.time()
    timing = {m: 0.0 for m in methods}
    for n_pool, rec in enumerate(iter_pools(arts, emb, args.start, args.end), 1):
        pool, ids = rec.pool, rec.art_ids
        if not args.grid:
            nov = pool.novelty()
            nov_rows += list(zip(ids.tolist(), nov.tolist()))
            sel_rows.append((rec.ticker, rec.session, "full", 0, ids.tolist(), False))
            met_rows.append(dict(ticker=rec.ticker, session=rec.session, method="full", budget=0, pool_n=pool.n,
                                 **selection_metrics(pool, list(range(pool.n)))))
        for b in BUDGETS:
            binding = not fits_all(pool, b)
            for m, fn in methods.items():
                if binding:
                    ts = time.perf_counter()
                    chosen = fn(pool, b) if args.grid else fn(pool, b)
                    timing[m] += time.perf_counter() - ts
                else:
                    chosen = list(range(pool.n))  # everything fits: all methods agree
                assert pool.cost[chosen].sum() <= b + 1e-9
                sel_rows.append((rec.ticker, rec.session, m, b, ids[chosen].tolist(), binding))
                if binding and not args.grid:
                    met_rows.append(dict(ticker=rec.ticker, session=rec.session, method=m, budget=b, pool_n=pool.n,
                                         **selection_metrics(pool, chosen)))
        if n_pool % 1000 == 0:
            print(f"{n_pool} pools  {time.time() - t0:.0f}s", flush=True)

    sel = pd.DataFrame(sel_rows, columns=["ticker", "session", "method", "budget", "sel", "binding"])
    suffix = "_grid" if args.grid else ""
    sel.to_parquet(DATA_PROC / f"selections{suffix}.parquet", index=False)
    if not args.grid:
        pd.DataFrame(met_rows).to_parquet(DATA_PROC / "selection_metrics.parquet", index=False)
        pd.DataFrame(nov_rows, columns=["art_id", "novelty"]).to_parquet(DATA_PROC / "novelty.parquet", index=False)
        n_bind = sel[sel.method == "ncs"].groupby("budget").binding.mean()
        print("share of stock-days where the budget binds:\n", n_bind)
    pd.Series(timing).to_json(DATA_PROC / f"selector_timing{suffix}.json")
    print("done", len(sel), "selections", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
