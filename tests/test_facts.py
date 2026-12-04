import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from newsselect.config import SelectorParams  # noqa: E402
from newsselect.facts import extract_facts, fact_overlap  # noqa: E402
from newsselect.select import Pool, select_ncs  # noqa: E402


def test_extract_numbers_periods_actions():
    f = extract_facts("Amazon beats on Q2 earnings and outlook, stock climbs 6%. EPS of $0.65 per share")
    assert {"6%", "0.65/sh", "per:q2", "act:beat", "act:guidance", "act:up"} <= f
    assert "2023" not in extract_facts("Results for 2023 are out")      # years are not facts
    assert extract_facts("Amazon Fresh installs self-checkout") == frozenset()


def test_second_quarter_normalizes_to_q2():
    assert "per:q2" in extract_facts("second-quarter results")


def test_overlap_update_vs_repeat():
    old = extract_facts("Company expects full-year growth of 10%, according to guidance")
    repeat = extract_facts("Firm reiterates guidance: full-year growth of 10%")
    update = extract_facts("Company cuts full-year growth guidance to 2% from 10%")
    assert fact_overlap(repeat, old) == 1.0
    assert fact_overlap(update, old) < 1.0
    assert fact_overlap(frozenset(), old) == 1.0  # no facts -> topic similarity decides


def _u(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def test_fact_novelty_keeps_same_story_updates():
    hist = _u([[1, 0, 0]])
    emb = _u([[1, 0.05, 0], [1, 0.06, 0]])          # both look like yesterday's story
    hf = [extract_facts("guidance growth of 10%")]
    f = [extract_facts("guidance growth of 10% reiterated"), extract_facts("cuts guidance to 2% from 10%")]
    pool = Pool(emb=emb, cost=np.array([60.0, 60.0]), age_h=np.array([2.0, 2.0]), rel=np.array([0.6, 0.6]),
                hist_emb=hist, about=np.array([0.8, 0.8]), facts=f, hist_facts=hf)
    sem, fact = pool.novelty(kind="semantic"), pool.novelty(kind="fact")
    assert sem.max() < 0.01                          # semantic novelty calls both stale
    assert fact[1] > 0.3 and fact[0] < 0.05          # fact novelty keeps the update
    assert select_ncs(pool, 60, SelectorParams(novelty="fact", w_nov=1.0)) == [1]
