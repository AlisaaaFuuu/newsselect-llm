"""Set-level extraction check: budgeted context vs. all news.

Usage: python experiments/extraction_check.py [--n 20] [--budget 256]
Output: results/extraction_check.csv, results/extraction_check_summary.json,
        results/extraction_examples.jsonl

For n randomly drawn test-year stock-days where the budget binds, the LLM
reads (a) the NCS selection and (b) every candidate (capped at the model
context), and must return JSON events citing article numbers.  We record JSON
validity, citation validity, number of events, tokens and latency.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from newsselect.config import RESULTS, SPLITS  # noqa: E402
from newsselect.llm import ContextExtractor, load_llm  # noqa: E402
from newsselect.service import NewsSelectService  # noqa: E402

MAX_CONTEXT_TOKENS = 1600  # leave room for instructions + output in a 2048 context


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--budget", type=int, default=256)
    args = ap.parse_args()
    svc = NewsSelectService()
    a = svc.arts[(svc.arts.session >= SPLITS.test[0]) & (svc.arts.session <= SPLITS.test[1])]
    g = a.groupby(["ticker", "session"]).cost.sum()
    days = g[g > args.budget].reset_index().sample(args.n, random_state=0)
    ext = ContextExtractor(load_llm(n_ctx=2048))
    rows, examples = [], []
    for r in days.itertuples():
        res = svc.run(r.ticker, r.session, args.budget, methods=["ncs"])
        cand = res.candidates.sort_values("published")
        sets = {"ncs": res.selections["ncs"].art_ids}
        allc, used = [], 0
        for aid, c in zip(cand.art_id, cand.cost):  # all news, oldest first, until the context is full
            if used + c > MAX_CONTEXT_TOKENS:
                break
            allc.append(aid)
            used += c
        sets["all_news"] = allc
        for name, ids in sets.items():
            texts = [cand.loc[cand.art_id == i, "unit"].iloc[0] for i in ids]
            t0 = time.perf_counter()
            out = ext.extract(r.ticker, texts)
            dt = time.perf_counter() - t0
            ev = out["events"]
            rows.append(dict(ticker=r.ticker, session=r.session, input=name, n_articles=len(ids),
                             truncated=(name == "all_news" and len(ids) < len(cand)),
                             prompt_tokens=out["prompt_tokens"], completion_tokens=out["completion_tokens"],
                             seconds=dt, parse_ok=out["parse_ok"], n_events=len(ev),
                             cite_valid=float(np.mean([e["citations_valid"] for e in ev])) if ev else np.nan,
                             share_articles_cited=len({s for e in ev for s in e["sources"] if 1 <= s <= len(ids)})
                             / max(len(ids), 1)))
            examples.append(dict(ticker=r.ticker, session=str(r.session.date()), input=name,
                                 titles=[cand.loc[cand.art_id == i, "title"].iloc[0] for i in ids],
                                 raw=out["raw"][:1500]))
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "extraction_check.csv", index=False)
    with open(RESULTS / "extraction_examples.jsonl", "w") as f:
        for e in examples:
            f.write(json.dumps(e) + "\n")
    summ = df.groupby("input").agg(n=("parse_ok", "size"), parse_rate=("parse_ok", "mean"),
                                   cite_valid=("cite_valid", "mean"), n_events=("n_events", "mean"),
                                   articles=("n_articles", "mean"), share_cited=("share_articles_cited", "mean"),
                                   prompt_tokens=("prompt_tokens", "mean"), seconds=("seconds", "mean"),
                                   truncated=("truncated", "mean")).round(3)
    print(summ.to_string())
    (RESULTS / "extraction_check_summary.json").write_text(summ.to_json(indent=2))


if __name__ == "__main__":
    main()
