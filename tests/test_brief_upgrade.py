from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from newsselect.brief_inputs import complete_unit, explicit_updates, numeric_evidence


def test_complete_text_and_numbers():
    title = "Lilly reports trial results"
    raw = title + ". In the U.S. the rate was 15.7%. The trial evaluated 9"
    clean = complete_unit(title, raw)
    assert clean == title + ". In the U.S. the rate was 15.7%."
    assert complete_unit(title, "Lilly reports tr") == ""
    assert complete_unit(title, title) == title
    evidence, missing = numeric_evidence("15.7% in 9 patients", [(2, title, clean)])
    assert evidence == [(2, "In the U.S. the rate was 15.7%.")]
    assert missing == ["9"]


def test_guidance_preserves_bounds_and_attribution():
    text = "Moderna raised its annual COVID-19 vaccine sales forecast to up to $8 billion."
    update, = explicit_updates("MRNA", text, text)
    assert update["after"] == "up to $8 billion" and update["before"] is None
    assert update["direction"] == "up" and update["issuer"] == "MRNA"
    assert explicit_updates("PFE", text, text) == []
    for text in ("Moderna raised its annual sales forecast to $8 billion to $10 billion.",
                 "Analysts raised Moderna's annual sales forecast to $8 billion.",
                 "Moderna raised its annual forecasts for sales and EPS to $8 billion."):
        assert explicit_updates("MRNA", text, text) == []


def test_guidance_values_in_both_orders():
    for pair in ("from 30% to 28%", "to 28% from 30%"):
        text = f"Salesforce cut its annual forecast for adjusted operating margin {pair}."
        update, = explicit_updates("CRM", text, text)
        assert (update["before"], update["after"], update["direction"]) == ("30%", "28%", "down")


@pytest.mark.skipif(not (ROOT / "data/processed/brief_inputs.parquet").exists(), reason="build brief inputs")
def test_real_trial_and_selector_budget():
    from newsselect.service import NewsSelectService
    svc = NewsSelectService()
    r = svc.run("LLY", "2023-04-28", 256, methods=["mmr", "ncs-fact", "ncs-fact-r0", "ncs-metric-r0"],
                complete=True)
    original = svc.arts[svc.arts.unit.str.endswith("The trial evaluated 9")]
    assert not original.empty
    clean = r.candidates[r.candidates.art_id.isin(original.art_id)]
    assert not clean.empty and clean.unit.str.endswith("efficacy estimand.").any()
    assert all(s.metrics["tokens"] <= 256 for s in r.selections.values())
    assert not r.predictions


def test_numeric_evidence_compares_units_in_cited_sources():
    title = "Revenue was $1.2 billion"
    evidence, missing = numeric_evidence("Revenue was $1.2B, up 12%.", [(3, title, title)])
    assert evidence == [(3, title)]
    assert missing == ["12%"]


def test_archived_comparison_is_paired():
    import pandas as pd
    path = ROOT / "results/brief_upgrade_paired.csv"
    if not path.exists():
        pytest.skip("run experiments/brief_upgrade.py")
    df = pd.read_csv(path).query("group == 'stratified'")
    assert len(df) == 40 * 4
    assert set(df.groupby(["ticker", "session"]).method.nunique()) == {4}
    assert set(df.groupby(["ticker", "session"]).n_new.nunique()) == {1}
    assert (df.article_tokens <= 256).all()


@pytest.mark.skipif(__import__("os").environ.get("RUN_LLM_TESTS") != "1", reason="requires Qwen weights")
def test_live_daily_brief_and_original_inputs():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "demo" / "app.py"), default_timeout=300).run()
    assert not at.exception
    assert at.selectbox(key="br").value == "ncs-event"
    at.radio[0].set_value("Qwen").run()
    next(b for b in at.button if "Write both briefs" in b.label).click().run()
    assert not at.exception
    assert sum("Live brief" in item.value for item in at.caption) == 2
    at.checkbox[0].uncheck().run()
    assert not at.exception
    assert not any("Live brief" in item.value for item in at.caption)
