"""Daily brief: AdaGReS baseline, brief parsing, fact-based scores."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from newsselect.brief import day_fact_sets, pretty_fact, selection_scores  # noqa: E402
from newsselect.facts import extract_facts  # noqa: E402
from newsselect.llm import parse_brief  # noqa: E402
from newsselect.select import Pool, select_adagres  # noqa: E402


def _pool(rel, cost, emb):
    emb = np.asarray(emb, float)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    return Pool(emb=emb, cost=np.asarray(cost, float), age_h=np.arange(len(rel), dtype=float),
                rel=np.asarray(rel, float), hist_emb=np.zeros((0, emb.shape[1])))


def test_adagres_respects_budget_and_prefers_relevant_first():
    p = _pool([0.9, 0.8, 0.3], [50, 50, 50], [[1, 0], [1, 0.05], [0, 1]])
    sel = select_adagres(p, 100)
    assert sel[0] == 0 and p.cost[sel].sum() <= 100


def test_adagres_penalises_near_duplicates():
    # item 1 duplicates item 0; item 2 is distinct and still relevant
    p = _pool([0.9, 0.85, 0.6], [40, 40, 40], [[1, 0], [1, 0.01], [0.3, 1]])
    sel = select_adagres(p, 80)
    assert sel[0] == 0 and 1 not in sel


def test_adagres_empty_pool_and_tiny_budget():
    p = _pool([0.5], [100], [[1, 0]])
    assert select_adagres(p, 50) == []


def test_parse_brief_extracts_bullets_and_validates_citations():
    raw = "- Revenue rose 12% [1]\n- Guidance raised [2, 3]\n* New CEO named [9]\nnot a bullet\n- [1]"
    out = parse_brief(raw, n_sources=3)
    assert [b["sources"] for b in out] == [[1], [2, 3], [9]]
    assert [b["citations_valid"] for b in out] == [True, True, False]
    assert out[0]["text"] == "Revenue rose 12%"


def test_parse_brief_caps_bullets():
    raw = "\n".join(f"- point {i} [1]" for i in range(9))
    assert len(parse_brief(raw, 1, max_bullets=5)) == 5


def test_fact_scores_count_new_facts_against_history():
    facts = [extract_facts("Acme raises 2023 guidance to 5% growth"), extract_facts("Acme shares rise"),
             extract_facts("Weather is nice")]
    hist = [extract_facts("Acme raises guidance")]
    on = np.array([True, True, False])
    U, Unew = day_fact_sets(facts, hist, on)
    assert "5%" in U and "5%" in Unew and "act:raise" in U and "act:raise" not in Unew
    assert "act:up" not in U                                  # generic price verbs are not facts
    s = selection_scores(facts, hist, on, np.array([10.0, 10.0, 10.0]), [0, 2])
    assert s["fact_recall"] == 1.0 and s["new_fact_recall"] == 1.0 and abs(s["offtopic_share"] - 0.5) < 1e-9


def test_pretty_fact():
    assert pretty_fact("act:beat") == "beat" and pretty_fact("per:q2") == "Q2" and pretty_fact("6%") == "6%"


def test_parse_brief_strips_doubled_markers():
    assert parse_brief("- - Sales rose [1]", 1)[0]["text"] == "Sales rose"
