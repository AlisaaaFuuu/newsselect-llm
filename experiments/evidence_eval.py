"""Paired extractive and Qwen briefs for the exact same ordered article inputs."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from newsselect.brief import day_fact_sets, informative
from newsselect.config import RESULTS
from newsselect.evidence import evidence_brief, evidence_key
from newsselect.facts import extract_facts
from newsselect.llm import brief_input_hash
from newsselect.service import NewsSelectService


def measure(bullets, units, reference):
    extracted = informative(extract_facts(" ".join(b["text"] for b in bullets), max_chars=10000))
    grounded = set()
    for b in bullets:
        cited = [units[i - 1] for i in b["sources"] if 1 <= i <= len(units)]
        supported = set().union(*(extract_facts(text, max_chars=10000) for text in cited))
        grounded |= supported & extract_facts(b["text"], max_chars=10000)
    return dict(brief_recall=len(reference & extracted) / len(reference) if reference else None,
                cited_recall=len(reference & grounded) / len(reference) if reference else None)


def main():
    svc = NewsSelectService()
    rows, cached = [], {}
    for file in ["briefs_complete.jsonl", "qwen_holdout.jsonl"]:
        for line in (RESULTS / file).read_text().splitlines():
            base = json.loads(line)
            t, d, m = base["ticker"], base["session"], base["method"]
            if m not in {"mmr", "ncs-fact-r0"}:
                continue
            result = svc.run(t, d, 256, methods=[m], complete=True)
            ids = result.selections[m].art_ids
            pool, candidates = svc.pool(t, d, complete=True)
            selected = candidates.set_index("art_id").loc[ids]
            units = selected.unit.tolist()
            if ids != base["art_ids"] or brief_input_hash(t, units) != base["input_hash"]:
                raise ValueError(f"Baseline inputs changed for {t} {d} {m}")
            inputs = list(zip(selected.title, units))
            history = set().union(*pool.hist_facts)
            key = evidence_key(t, inputs, history)
            if key not in cached:
                cached[key] = dict(key=key, **evidence_brief(t, inputs, history, svc.count_brief_tokens))
            out = cached[key]
            _, reference = day_fact_sets(pool.facts, pool.hist_facts, candidates.primary.to_numpy(bool))
            for writer, response in [("Qwen", base), ("Evidence", out)]:
                rows.append(dict(ticker=t, session=d, selector=m, group=base["group"], writer=writer,
                                 input_hash=base["input_hash"], evidence_key=key, input_tokens=int(selected.cost.sum()),
                                 output_tokens=svc.count_brief_tokens(response["raw"]),
                                 bullets=len(response["bullets"]), n_new=len(reference),
                                 **measure(response["bullets"], units, reference)))
    frame = pd.DataFrame(rows)
    for path, content in [(RESULTS / "evidence_briefs.jsonl", "".join(json.dumps(v)+"\n" for v in cached.values())),
                          (RESULTS / "evidence_comparison.csv", frame.to_csv(index=False))]:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(content)
        tmp.replace(path)
    print(frame.groupby(["group","selector","writer"]).agg(eligible=("brief_recall","count"),
          recall=("brief_recall","mean"), cited=("cited_recall","mean"), mean_output_tokens=("output_tokens","mean")))


if __name__ == "__main__":
    main()
