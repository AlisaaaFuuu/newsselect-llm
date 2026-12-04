"""Generate Qwen controls for 20 seeded stock-days outside the previous brief sample."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from newsselect.config import RESULTS
from newsselect.llm import BriefWriter, brief_input_hash
from newsselect.service import NewsSelectService

METHODS = ("mmr", "ncs-fact-r0")


def main():
    comparisons = pd.read_csv(RESULTS / "brief_selection.csv")
    old = pd.read_csv(RESULTS / "brief_upgrade_paired.csv")
    days = comparisons.query("budget == 256 and method == 'mmr'")[["ticker", "session"]]
    days = days[~days.session.isin(old.session)].drop_duplicates().sort_values(["ticker", "session"])
    days = days.sample(n=20, random_state=712)
    svc = NewsSelectService()
    path = RESULTS / "qwen_holdout.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    prior = {r["input_hash"]: r for r in rows}
    writer = None
    rows = []
    for ticker, session in days.itertuples(index=False):
        result = svc.run(ticker, session, 256, methods=METHODS, complete=True)
        for method, selection in result.selections.items():
            texts = result.candidates.set_index("art_id").loc[selection.art_ids].unit.tolist()
            key = brief_input_hash(ticker, texts)
            if key not in prior:
                if writer is None:
                    writer = BriefWriter()
                prior[key] = writer.write(ticker, texts) if texts else {"raw": "", "bullets": []}
            rows.append(dict(ticker=ticker, session=session, budget=256, method=method, group="holdout",
                             input_hash=key, art_ids=selection.art_ids, bullets=prior[key]["bullets"], raw=prior[key]["raw"]))
        print(ticker, session, flush=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(row) + "\n" for row in rows))
    tmp.replace(path)


if __name__ == "__main__":
    main()
