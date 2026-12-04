"""Paired Daily Brief comparison on the original 40 stratified days plus separately labeled showcase days."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from newsselect.brief import day_fact_sets, informative
from newsselect.config import RESULTS
from newsselect.facts import extract_facts
from newsselect.llm import BriefWriter, brief_input_hash, parse_brief
from newsselect.service import NewsSelectService

METHODS = ["mmr", "ncs-fact", "ncs-fact-r0", "ncs-metric-r0"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=40, choices=range(1, 41), metavar="1..40")
    args = parser.parse_args()
    svc = NewsSelectService()
    reference = pd.read_csv(RESULTS / "brief_generation.csv")
    cohort = reference[reference.method == "mmr"][["ticker", "session"]].drop_duplicates()
    sampled = cohort.iloc[:40].iloc[:args.days].assign(group="stratified")
    examples = pd.DataFrame(
        [("LLY", "2023-04-28"), ("AMZN", "2023-08-04"), ("CRM", "2023-08-31"), ("MRNA", "2023-08-03")],
        columns=["ticker", "session"],
    )
    days = pd.concat([sampled, cohort.iloc[40:].assign(group="showcase"), examples.assign(group="showcase")])
    days = days.drop_duplicates(["ticker","session"]).copy()
    stratified = set(cohort.iloc[:40].itertuples(index=False, name=None))
    days["group"] = ["stratified" if (t, d) in stratified else "showcase" for t, d in zip(days.ticker, days.session)]
    path = RESULTS / "briefs_complete.jsonl"
    cache = {}
    if path.exists():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            cache[row["input_hash"]] = row["raw"]
    writer = None
    outputs, scores = [], []
    # Reuse an output only for identical ticker, ordered texts and writer configuration.
    for day in days.itertuples():
        result = svc.run(day.ticker, day.session, 256, methods=METHODS, complete=True)
        c = result.candidates.set_index("art_id")
        pool, cand = svc.pool(day.ticker, day.session, complete=True)
        _, new_facts = day_fact_sets(pool.facts, pool.hist_facts, cand.primary.to_numpy(bool))
        for method, sel in result.selections.items():
            texts = c.loc[sel.art_ids].unit.tolist()
            key = brief_input_hash(day.ticker, texts)
            if key not in cache:
                if writer is None:
                    writer = BriefWriter()
                cache[key] = writer.write(day.ticker, texts)["raw"] if texts else ""
            raw = cache[key]
            bullets = parse_brief(raw,len(texts))
            row = dict(ticker=day.ticker, session=day.session, method=method, budget=256,
                       art_ids=sel.art_ids, input_hash=key, raw=raw, bullets=bullets, group=day.group)
            outputs.append(row)
            facts = informative(extract_facts(" ".join(b["text"] for b in bullets),max_chars=10000))
            selected = set().union(*(informative(f) for f in c.loc[sel.art_ids].facts))
            scores.append(dict(ticker=day.ticker,session=day.session,group=day.group,method=method,
                               article_tokens=int(sel.metrics["tokens"]),n_new=len(new_facts),
                               selection_new_recall=len(selected & new_facts)/len(new_facts) if new_facts else np.nan,
                               brief_new_recall=len(facts & new_facts)/len(new_facts) if new_facts else np.nan))
        print(day.ticker, day.session, flush=True)
    # Publish only a completed run. Keep previously generated days when running a subset.
    previous = {}
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            previous[r["ticker"], r["session"], r["method"], r["budget"]] = r
    for r in outputs:
        previous[r["ticker"], r["session"], r["method"], r["budget"]] = r
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r)+"\n" for r in previous.values()))
    tmp.replace(path)
    df = pd.DataFrame(scores)
    score_path = RESULTS / "brief_upgrade_paired.csv"
    if score_path.exists() and args.days < 40:
        old = pd.read_csv(score_path)
        df = pd.concat([old, df]).drop_duplicates(["ticker", "session", "method"], keep="last")
    tmp = score_path.with_suffix(".tmp.csv")
    df.to_csv(tmp, index=False)
    tmp.replace(score_path)
    print(df.query("group=='stratified'").groupby("method")[["selection_new_recall","brief_new_recall"]].agg(["count","mean"]))


if __name__ == "__main__":
    main()
