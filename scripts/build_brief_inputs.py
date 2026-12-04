"""Build sentence-complete article units for the Daily brief tab from packaged data."""
import json
import sys
from pathlib import Path

import pandas as pd
from llama_cpp import Llama

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from newsselect import data
from newsselect.facts import extract_facts
from newsselect.brief_inputs import complete_unit, metric_updates
from newsselect.config import DATA_PROC, FACT_SCOPE, LLM_PATH, UNIT_MAX_TOKENS
from newsselect.pools import company_facts


def main():
    articles = data.load("articles")
    tokenizer = Llama(model_path=str(LLM_PATH), vocab_only=True, verbose=False)
    result = {}
    for unit, title in articles[["unit", "title"]].drop_duplicates().itertuples(index=False):
        text = complete_unit(title, unit)
        cost = len(tokenizer.tokenize(text.encode(), add_bos=False))
        if cost > UNIT_MAX_TOKENS:
            text = title if unit.startswith(title) else ""
            cost = len(tokenizer.tokenize(text.encode(), add_bos=False))
        result[unit, title] = (text, cost) if 0 < cost <= UNIT_MAX_TOKENS else ("", 0)
    units = [result[u,t] for u,t in zip(articles.unit, articles.title)]
    articles[["brief_unit", "brief_cost"]] = pd.DataFrame(units, index=articles.index)
    if FACT_SCOPE == "company":   # same fact scope as the main pipeline (chosen on validation)
        articles["brief_facts"] = [sorted(company_facts(t, ti, u)) for t, ti, u in
                                   zip(articles.ticker, articles.title, articles.brief_unit)]
    else:
        articles["brief_facts"] = articles.brief_unit.map(lambda text: sorted(extract_facts(text)))
    changes = metric_updates(articles)
    articles["metric_updates"] = [json.dumps(changes.get(a, [])) for a in articles.art_id]
    path = DATA_PROC / "brief_inputs.parquet"
    tmp = path.with_suffix(".tmp.parquet")
    articles[["art_id","brief_unit","brief_cost","brief_facts","metric_updates"]].to_parquet(tmp,index=False)
    tmp.replace(path)
    print(f"{len(articles)} units; {len(changes)} articles with explicit guidance revisions")


if __name__ == "__main__":
    main()
