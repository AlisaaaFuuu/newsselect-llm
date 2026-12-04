import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from newsselect.evidence import MAX_TOKENS, evidence_brief, evidence_key


def count(text):
    return len(text.encode())


def test_each_bullet_is_cited_and_other_issuer_is_excluded():
    articles = [("JPMorgan reports earnings", "JPMorgan reports earnings. Its revenue grew 8%."),
                ("NTG expands buybacks", "NTG expands buybacks. The company repurchased 10% of its shares.")]
    out = evidence_brief("JPM", articles, set(), count)
    assert any("8%" in b["text"] for b in out["bullets"])
    assert "10%" not in out["raw"]
    for b in out["bullets"]:
        assert b["text"] in articles[b["sources"][0] - 1][1]
    assert evidence_brief("C", articles, set(), count)["bullets"] == []


def test_evidence_key_and_caps():
    articles = [(f"Apple sold {i} million phones", f"Apple sold {i} million phones") for i in range(8)]
    out = evidence_brief("AAPL", articles, set(), count)
    assert 1 <= len(out["bullets"]) <= 5 and count(out["raw"]) <= MAX_TOKENS
    assert evidence_brief("AAPL", articles, set(), lambda s: 261 if s else 0)["bullets"] == []
    assert evidence_key("AAPL", articles, []) != evidence_key("AAPL", articles[::-1], [])
    assert evidence_key("AAPL", articles, []) != evidence_key("AAPL", articles, ["42%"])


def test_packaged_evaluation_has_identical_inputs_and_distinct_dates():
    df = pd.read_csv(ROOT / "results/evidence_comparison.csv")
    prior = df[df.group != "holdout"]
    extra = df[df.group == "holdout"]
    assert set(prior.session).isdisjoint(extra.session)
    assert len(extra[["ticker", "session"]].drop_duplicates()) == 20
    for _, pair in df.groupby(["group", "selector", "ticker", "session"]):
        assert set(pair.writer) == {"Qwen", "Evidence"} and pair.input_hash.nunique() == 1
        assert pair.n_new.nunique() == 1 and pair.input_tokens.max() <= 256
    extractive = df[df.writer == "Evidence"]
    assert extractive.bullets.max() <= 5 and extractive.output_tokens.max() <= MAX_TOKENS
    assert all(r["bullets"] or not r["raw"] for r in
               map(json.loads, (ROOT / "results/evidence_briefs.jsonl").read_text().splitlines()))
