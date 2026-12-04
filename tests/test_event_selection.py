import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from newsselect.event_selection import event_multipliers, event_signals
from newsselect.facts import extract_facts


def test_repeat_discount_protects_an_updated_amount():
    matrix = np.array([[1, .8, .8, .2], [.8, 1, .8, .2], [.8, .8, 1, .2], [.2, .2, .2, 1]])
    facts = [{"2m"}, {"2m"}, {"2m", "3m"}, {"5%"}]
    cues = [{"recall"}, {"recall"}, {"recall"}, set()]
    gains = event_multipliers(matrix, facts, cues, set(), [0])
    assert gains[1] < 1 < gains[2] and gains[3] > 1
    assert event_multipliers(matrix, facts, cues, {"5%"}, [0])[3] == 1


def test_event_credit_uses_company_sentences():
    articles = [("Tesla issues a recall", "Tesla issues a recall. Ford spent $3.5 billion on batteries."),
                ("Tesla recalls 2 million cars", "Tesla recalls 2 million cars.")]
    facts, cues = event_signals("TSLA", articles)
    assert "3.5b" not in facts[0] and "2m" in facts[1] and cues[0] == cues[1]


def test_packaged_results_and_attribution():
    path = ROOT / "results"
    scores = pd.read_csv(path / "event_comparison.csv")
    dated = scores.groupby(["ticker","session","group"])
    import sys as _s; _s.path.insert(0, str(ROOT / "experiments"))
    from event_brief_eval import METHODS
    assert (dated.selector.nunique() == len(METHODS)).all() and (dated.new_facts.nunique() == 1).all()
    assert (scores.input_tokens <= 256).all() and (scores.output_tokens <= 260).all()
    assert len(scores.query("group == 'remaining' and selector == 'ncs-event'")) == 958
    assert set(scores.query("group == 'remaining'").session).isdisjoint(scores.query("group != 'remaining'").session)
    # evidence_comparison.csv was produced with the previous fact scope (all facts); it is kept as a
    # record of that run and is no longer expected to match event_comparison.csv exactly.
    sources = pd.read_parquet(ROOT / "data/processed/brief_inputs.parquet").set_index("art_id")
    review = pd.read_csv(path / "number_attribution_review.csv")
    assert review["sample"].value_counts().to_dict() == {"random numeric mentions": 20, "diagnostic examples": 8}
    for row in review.itertuples():
        assert row.sentence in sources.loc[row.art_id, "brief_unit"]
        assert row.fact in extract_facts(row.sentence)
    briefs = {r["key"]: r for r in map(json.loads, (path / "event_evidence.jsonl").read_text().splitlines())}
    for row in scores.itertuples():
        ids = json.loads(row.art_ids)
        for bullet in briefs[row.evidence_key]["bullets"]:
            assert bullet["text"] in sources.loc[ids[bullet["sources"][0]-1], "brief_unit"]
