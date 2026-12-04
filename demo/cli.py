"""Command-line demo (backup for the Streamlit UI).

Usage:
  python demo/cli.py --ticker AAPL --date 2023-08-04 --budget 256 [--llm]
  python demo/cli.py --sample            # runs the cases in demo/sample_inputs.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from newsselect.service import METHOD_LABELS, NewsSelectService, ServiceError  # noqa: E402


def show(svc: NewsSelectService, ticker: str, date: str, budget: int, llm: bool) -> int:
    try:
        res = svc.run(ticker, date, budget)
    except ServiceError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    c = res.candidates
    print(f"\n{ticker} before the open of {res.session.date()} | {len(c)} candidates, "
          f"{int(c.cost.sum())} tokens if all read | budget {budget}")
    if res.actual:
        print(f"actual open-to-close: {res.actual['ret_oc'] * 100:+.2f}%")
    for m in res.selections:
        s = res.selections[m]
        mt = s.metrics
        print(f"\n== {METHOD_LABELS[m]}: {mt['k']} art, {int(mt['tokens'])} tok, stories {mt['story_coverage']:.0%}, "
              f"redundancy {mt['redundancy']:.2f}, novelty {mt['novelty']:.2f}")
        for a in s.art_ids:
            r = c[c.art_id == a].iloc[0]
            print(f"   {r.hours_before_open:5.1f}h  nov={r.novelty:.2f}  {r.title[:95]}")
        if m in res.predictions:
            print(f"   precomputed model rank: {res.predictions[m]['rank_pct']:.0%}")
    selected_ids = res.selections["ncs"].art_ids
    if not selected_ids:
        print(f"No article fits the {budget}-token budget. The shortest candidate has "
              f"{int(c.cost.min())} tokens. Increase the budget or choose another session.")
        return 0
    if llm:
        try:
            lab, secs = svc.score_live(ticker, c, selected_ids)
            print(f"\nLLM labels for the NCS selection ({secs:.1f}s):")
            print(lab.merge(c[["art_id", "title"]], on="art_id")[["event", "sentiment", "title"]].to_string(index=False))
            ev = svc.extract_events(ticker, c, selected_ids)
            print(f"\nEvents with citations ({ev['seconds']:.1f}s, parsed={ev['parse_ok']}):")
            print(json.dumps(ev["events"], indent=1))
        except ServiceError as e:
            print(f"(LLM skipped: {e})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", default="AAPL")
    ap.add_argument("--date")
    ap.add_argument("--budget", type=int, default=256)
    ap.add_argument("--llm", action="store_true")
    ap.add_argument("--sample", action="store_true")
    a = ap.parse_args()
    svc = NewsSelectService()
    if a.sample:
        cases = json.loads((ROOT / "demo" / "sample_inputs.json").read_text())
        return max(show(svc, c["ticker"], c["date"], c["budget"], a.llm) for c in cases)
    date = a.date
    if date is None:
        days = svc.busiest_sessions(a.ticker, 1)
        if not days:
            ap.error(f"No demo sessions for {a.ticker}. Choose one of: {', '.join(svc.tickers)}")
        date = str(days[0].date())
    return show(svc, a.ticker, date, a.budget, a.llm)


if __name__ == "__main__":
    sys.exit(main())
