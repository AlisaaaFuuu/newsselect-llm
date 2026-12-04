"""Paired event-selector evaluation on prior samples and all remaining eligible calendar dates."""
import argparse
import json
from functools import partial
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from newsselect.brief import day_fact_sets, informative
from newsselect.config import RESULTS
from newsselect.evidence import evidence_brief, evidence_key
from newsselect.facts import extract_facts
from newsselect.service import NewsSelectService

METHODS = ["mmr", "ncs-fact-r0", "ncs_tuned-fact", "ncs-event"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ablation", action="store_true", help="Run the two single-component controls.")
    ablation = parser.parse_args().ablation
    svc = NewsSelectService()
    methods = METHODS
    if ablation:
        from newsselect.select import select_ncs
        from newsselect.config import SelectorParams
        params = SelectorParams(novelty="fact", cost_exp=0)
        svc.selectors["new-facts-only"] = partial(select_ncs, params=params, event_aware=True, discount_repeats=False)
        svc.selectors["repeat-discount-only"] = partial(select_ncs, params=params, event_aware=True, reward_updates=False)
        methods = ["ncs-event", "new-facts-only", "repeat-discount-only"]
    known = pd.read_csv(RESULTS / "evidence_comparison.csv")[["ticker", "session", "group"]].drop_duplicates()
    frame = pd.read_csv(RESULTS / "brief_selection.csv").query("budget == 256 and method == 'mmr'")
    rest = frame[~frame.session.isin(known.session)][["ticker", "session"]].drop_duplicates().assign(group="remaining")
    rows, briefs = [], {}
    for ticker, session, group in pd.concat([known, rest]).itertuples(index=False, name=None):
        run = svc.run(ticker, session, 256, methods=methods, complete=True)
        pool, cand = svc.pool(ticker, session, complete=True)
        history = set().union(*pool.hist_facts)
        _, reference = day_fact_sets(pool.facts, pool.hist_facts, cand.primary.values)
        for method, selection in run.selections.items():
            if ablation and method == "ncs-event":
                continue
            news = cand.set_index("art_id").loc[selection.art_ids]
            articles = list(zip(news.title, news.unit))
            key = evidence_key(ticker, articles, history)
            if key not in briefs:
                briefs[key] = dict(key=key, **evidence_brief(ticker, articles, history, svc.count_brief_tokens))
            brief = briefs[key]
            selected = set().union(*(informative(f) for f in news.facts))
            written = informative(extract_facts(" ".join(b["text"] for b in brief["bullets"]), max_chars=10000))
            rows.append(dict(ticker=ticker, session=session, group=group, selector=method, new_facts=len(reference),
                             selected_recall=len(selected & reference)/len(reference) if reference else None,
                             brief_recall=len(written & reference)/len(reference) if reference else None,
                             input_tokens=int(news.cost.sum()), output_tokens=brief["output_tokens"],
                             evidence_key=key, art_ids=json.dumps(selection.art_ids)))
    scores = pd.DataFrame(rows)
    outputs = [("event_ablation.csv" if ablation else "event_comparison.csv", scores.to_csv(index=False))]
    if not ablation:
        outputs.append(("event_evidence.jsonl", "".join(json.dumps(r)+"\n" for r in briefs.values())))
    for name, content in outputs:
        path = RESULTS / name
        tmp = path.with_suffix(".tmp")
        tmp.write_text(content)
        tmp.replace(path)
    print(scores.groupby(["group", "selector"])[["selected_recall","brief_recall"]].agg(["count","mean"]))


if __name__ == "__main__":
    main()
