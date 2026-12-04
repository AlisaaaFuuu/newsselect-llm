"""Step 4a: score a stratified article sample with the frozen LLM (teacher).

Usage: python scripts/run_teacher.py --n 6000 [--threads 2] [--max-tokens 160]
       python scripts/run_teacher.py --all-between 2022-07-01 2023-12-29   # direct labels, held-out periods
Output: data/processed/teacher_scores.parquet (appends; safe to resume)

Sampling: stratified by (ticker, half-year) so every stock and period is
represented; the sample is drawn with a fixed seed and is independent of
returns (no label leakage).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from newsselect import data  # noqa: E402
from newsselect.config import DATA_PROC, UNIT_MAX_TOKENS  # noqa: E402
from newsselect.llm import EventScorer, load_llm  # noqa: E402

OUT = DATA_PROC / "teacher_scores.parquet"


def sample_articles(arts: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    a = arts[arts.session >= "2021-01-01"].copy()
    a["half"] = a.session.dt.year.astype(str) + "H" + ((a.session.dt.month > 6) + 1).astype(str)
    frac = n / len(a)
    s = a.groupby(["ticker", "half"]).sample(frac=frac, random_state=seed)
    return s.sample(frac=1.0, random_state=seed)  # shuffle so partial runs stay stratified


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2400)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=UNIT_MAX_TOKENS)  # read the whole unit the budget pays for
    ap.add_argument("--all-between", nargs=2, metavar=("START", "END"),
                    help="score every candidate with session in [START, END] (newest first) instead of a sample")
    args = ap.parse_args()

    arts = data.load("articles")
    if args.all_between:
        lo, hi = args.all_between
        todo = arts[(arts.session >= lo) & (arts.session <= hi)].sort_values("session", ascending=False)
    else:
        todo = sample_articles(arts, args.n)
    done = pd.read_parquet(OUT) if OUT.exists() else pd.DataFrame(columns=["art_id"])
    todo = todo[~todo.art_id.isin(done.art_id)]
    print(f"to score: {len(todo)} (already {len(done)})", flush=True)

    scorer = EventScorer(load_llm(n_threads=args.threads), max_article_tokens=args.max_tokens)
    rows, t0 = [], time.time()
    for i, r in enumerate(todo.itertuples(), 1):
        sc = scorer.score(r.ticker, r.unit)
        rows.append(dict(art_id=r.art_id, **sc.to_row()))
        if i % 50 == 0 or i == len(todo):
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
            done.to_parquet(OUT, index=False)
            rows = []
            el = time.time() - t0
            print(f"{i}/{len(todo)}  {el / i:.2f}s/art  eta {(len(todo) - i) * el / i / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
