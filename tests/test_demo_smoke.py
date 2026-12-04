"""Integration / demo smoke tests on the committed processed data.

Skipped automatically when the processed artifacts are not present.
The live-LLM test is opt-in (RUN_LLM_TESTS=1) because it needs the GGUF weights.
"""
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from newsselect.config import DATA_PROC  # noqa: E402

pytestmark = pytest.mark.skipif(not (DATA_PROC / "articles.parquet").exists() or
                                not (DATA_PROC / "doc_emb.npy").exists(), reason="processed data not built")


@pytest.fixture(scope="module")
def svc():
    from newsselect.service import NewsSelectService
    return NewsSelectService()


def test_sample_inputs_run_end_to_end(svc):
    cases = json.loads((ROOT / "demo" / "sample_inputs.json").read_text())
    for c in cases:
        res = svc.run(c["ticker"], c["date"], c["budget"])
        assert len(res.candidates) > 0
        for m, s in res.selections.items():
            assert s.metrics["tokens"] <= c["budget"]
            assert set(s.art_ids) <= set(res.candidates.art_id)
        assert "ret_oc" in res.actual


def test_invalid_inputs_raise_readable_errors(svc):
    from newsselect.service import ServiceError
    with pytest.raises(ServiceError, match="Unknown ticker"):
        svc.run("ZZZZ", "2023-02-02", 256)
    with pytest.raises(ServiceError, match="No news"):
        svc.run("META", "2023-02-04", 256)  # Saturday: no session
    with pytest.raises(ServiceError, match="at least"):
        svc.run("META", "2023-02-02", 4)


def test_cli_sample_runs():
    import subprocess
    r = subprocess.run([sys.executable, str(ROOT / "demo" / "cli.py"), "--ticker", "META", "--date", "2023-02-02",
                        "--budget", "256"], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    assert "NCS (ours)" in r.stdout


@pytest.mark.skipif(os.environ.get("RUN_LLM_TESTS") != "1", reason="set RUN_LLM_TESTS=1 to run the live LLM")
def test_live_llm_scores_and_cites(svc):
    res = svc.run("META", "2023-02-02", 256)
    ids = res.selections["ncs"].art_ids
    lab, secs = svc.score_live("META", res.candidates, ids)
    assert len(lab) == len(ids) and lab.sentiment.between(-1, 1).all()
    out = svc.extract_events("META", res.candidates, ids)
    assert "events" in out


def test_streamlit_app_renders_without_exceptions():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "demo" / "app.py"), default_timeout=180).run()
    assert not at.exception, at.exception
    assert any("NCS (ours)" in m.value for m in at.markdown)
    at.sidebar.select_slider[0].set_value(512).run()      # change the budget
    assert not at.exception, at.exception


def test_streamlit_labels_prediction_as_precomputed():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "demo" / "app.py"), default_timeout=180).run()
    assert not at.exception, at.exception
    caps = " ".join(c.value for c in at.caption)
    assert "Precomputed model rank" in caps and "does not change the precomputed" in caps


def test_live_llm_failure_falls_back_to_cached_labels(svc, monkeypatch):
    """If the LLM is missing or crashes, the service raises a readable error and cached labels still load."""
    from newsselect.service import ServiceError
    res = svc.run("META", "2023-02-02", 256)
    ids = res.selections["ncs"].art_ids
    monkeypatch.setattr(svc, "llm_available", lambda: False)
    with pytest.raises(ServiceError, match="cached labels"):
        svc.score_live("META", res.candidates, ids)
    assert len(svc.cached_labels(ids)) == len(ids)


@pytest.mark.skipif(os.environ.get("RUN_LLM_TESTS") != "1", reason="set RUN_LLM_TESTS=1 to run the live LLM")
def test_streamlit_live_llm_button_end_to_end():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "demo" / "app.py"), default_timeout=600).run()
    btn = [b for b in at.button if "Run LLM" in b.label]
    assert btn, "LLM button not shown"
    btn[0].click().run()
    assert not at.exception, at.exception
    assert not at.warning, [w.value for w in at.warning]
    assert any("s for" in c.value for c in at.caption)     # timing caption after live scoring


def test_cli_skips_live_llm_when_budget_is_too_small():
    import subprocess

    r = subprocess.run([sys.executable, str(ROOT / "demo" / "cli.py"), "--ticker", "AAPL",
                        "--date", "2023-01-05", "--budget", "128", "--llm"],
                       capture_output=True, text=True, timeout=90)
    assert r.returncode == 0, r.stderr
    assert "shortest candidate has 129 tokens" in r.stdout
    assert "Events with citations" not in r.stdout


def test_streamlit_empty_selection_recovers_at_larger_budget():
    import pandas as pd
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "demo" / "app.py"), default_timeout=90).run()
    at.sidebar.selectbox[0].select("AAPL").run()
    at.sidebar.toggle[0].set_value(False).run()
    at.sidebar.selectbox[1].select(pd.Timestamp("2023-01-05")).run()
    at.sidebar.select_slider[0].set_value(128).run()
    assert not at.exception
    assert any("shortest candidate has 129 tokens" in entry.value for entry in at.info)
    assert not at.tabs[0].button
    at.sidebar.select_slider[0].set_value(256).run()
    assert not at.exception
    assert not any("No article fits" in entry.value for entry in at.info)
    assert any("Cached labels used" in entry.value for entry in at.caption)


def test_brief_scores_match_evaluation_file(svc):
    import pandas as pd
    f = ROOT / "results" / "brief_selection.csv"
    if not f.exists():
        pytest.skip("run experiments/brief_eval.py --selection first")
    d = pd.read_csv(f)
    row = d[(d.ticker == "AMZN") & (d.session == "2023-08-04") & (d.budget == 256) & (d.method == "mmr")].iloc[0]
    res = svc.run("AMZN", "2023-08-04", 256, methods=["mmr"])
    s = svc.brief_scores("AMZN", "2023-08-04", res.selections["mmr"].art_ids)
    assert abs(s["fact_recall"] - row.fact_recall) < 1e-9 and abs(s["new_fact_recall"] - row.new_fact_recall) < 1e-9


def test_what_changed_finds_an_earlier_report(svc):
    res = svc.run("AMZN", "2023-08-04", 256, methods=["ncs-fact"])
    w = svc.what_changed("AMZN", "2023-08-04", res.selections["ncs-fact"].art_ids[0])
    assert w is not None and 0 <= w["similarity"] <= 1 and isinstance(w["new"], list)


def test_streamlit_brief_tab_renders():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "demo" / "app.py"), default_timeout=180).run()
    assert not at.exception, at.exception
    assert [s.label for s in at.selectbox if s.label in ("Left", "Right")] == ["Left", "Right"]
    assert any(m.label == "New facts covered" for m in at.metric)
