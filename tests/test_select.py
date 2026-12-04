import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from newsselect.config import SelectorParams  # noqa: E402
from newsselect.select import (  # noqa: E402
    SELECTORS, Pool, ncs_objective_parts, ncs_value, select_ncs, selection_metrics,
)


def _unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def make_pool(seed=0, n=8, d=16, n_hist=4):
    rng = np.random.default_rng(seed)
    emb = _unit(rng.normal(size=(n, d)))
    return Pool(emb=emb, cost=rng.integers(30, 160, n).astype(float), age_h=rng.uniform(0, 24, n),
                rel=rng.uniform(0, 1, n), hist_emb=_unit(rng.normal(size=(n_hist, d))))


@pytest.mark.parametrize("name", list(SELECTORS))
@pytest.mark.parametrize("budget", [50, 128, 256, 1024])
def test_budget_respected_and_unique(name, budget):
    for seed in range(5):
        pool = make_pool(seed)
        chosen = SELECTORS[name](pool, budget)
        assert len(set(chosen)) == len(chosen)
        assert pool.cost[chosen].sum() <= budget + 1e-9


def test_ncs_prefers_distinct_story_over_duplicate():
    # three articles: 0 and 1 are near-duplicates, 2 is a different story
    e = _unit([[1, 0, 0], [0.99, 0.05, 0], [0, 1, 0]])
    pool = Pool(emb=e, cost=np.array([50.0, 50.0, 50.0]), age_h=np.array([3.0, 1.0, 2.0]),
                rel=np.array([0.9, 0.9, 0.6]), hist_emb=np.zeros((0, 3)))
    chosen = select_ncs(pool, 100)
    assert 2 in chosen and len(set(chosen) & {0, 1}) == 1


def test_ncs_prefers_novel_over_previously_reported():
    # article 0 repeats yesterday's story (in history), article 1 is new
    e = _unit([[1, 0, 0], [0, 0, 1]])
    pool = Pool(emb=e, cost=np.array([60.0, 60.0]), age_h=np.array([2.0, 2.0]), rel=np.array([0.7, 0.7]),
                hist_emb=_unit([[1, 0.01, 0]]))
    assert select_ncs(pool, 60) == [1]


def test_novelty_first_report_within_window():
    e = _unit([[1, 0], [1, 0.001]])
    pool = Pool(emb=e, cost=np.ones(2), age_h=np.array([5.0, 1.0]), rel=np.ones(2), hist_emb=np.zeros((0, 2)))
    nov = pool.novelty()
    assert nov[0] > 0.99 and nov[1] < 0.01  # the later re-report is stale


def test_objective_is_monotone_submodular():
    pool = make_pool(3, n=6)
    p = SelectorParams()
    s, rho, mod, _ = ncs_objective_parts(pool, p)
    f = lambda S: ncs_value(list(S), s, rho, mod, p.w_cov)  # noqa: E731
    items = range(pool.n)
    for A in itertools.chain.from_iterable(itertools.combinations(items, k) for k in range(4)):
        for B_extra in itertools.combinations([i for i in items if i not in A], 1):
            B = set(A) | set(B_extra)
            for x in items:
                if x in B:
                    continue
                gA = f(set(A) | {x}) - f(A)
                gB = f(B | {x}) - f(B)
                assert gA >= -1e-9 and gB >= -1e-9          # monotone
                assert gA >= gB - 1e-9                      # diminishing returns


def test_greedy_close_to_optimum_on_small_pools():
    p = SelectorParams()
    ratios = []
    for seed in range(20):
        pool = make_pool(seed, n=7)
        s, rho, mod, _ = ncs_objective_parts(pool, p)
        b = 256
        best = 0.0
        for k in range(1, 8):
            for S in itertools.combinations(range(7), k):
                if pool.cost[list(S)].sum() <= b:
                    best = max(best, ncs_value(list(S), s, rho, mod, p.w_cov))
        got = ncs_value(select_ncs(pool, b, p), s, rho, mod, p.w_cov)
        ratios.append(got / best)
    assert min(ratios) >= 1 - np.exp(-0.5)   # theoretical guarantee
    assert np.mean(ratios) > 0.9


def test_selection_metrics_fields():
    pool = make_pool(1)
    m = selection_metrics(pool, [0, 1])
    assert set(m) >= {"k", "tokens", "story_coverage", "redundancy", "coverage", "novelty"}
    assert 0 <= m["story_coverage"] <= 1


def test_v2_gate_does_not_reward_offtopic_novelty():
    # article 0: on-topic, repeats yesterday; article 1: off-topic but "novel"
    e = _unit([[1, 0, 0], [0, 0, 1]])
    pool = Pool(emb=e, cost=np.array([60.0, 60.0]), age_h=np.array([2.0, 2.0]), rel=np.array([0.6, 0.1]),
                hist_emb=_unit([[0.9, 0.3, 0]]), about=np.array([0.8, 0.05]))
    assert select_ncs(pool, 60, SelectorParams(gate=True)) == [0]
    assert select_ncs(pool, 60, SelectorParams(gate=False)) == [1]   # v1 failure mode


def test_gated_objective_is_monotone_submodular():
    pool = make_pool(5, n=6)
    pool.about = np.random.default_rng(0).uniform(0, 1, pool.n)
    p = SelectorParams(gate=True)
    s, rho, mod, _ = ncs_objective_parts(pool, p)
    f = lambda S: ncs_value(list(S), s, rho, mod, p.w_cov)  # noqa: E731
    for A in itertools.chain.from_iterable(itertools.combinations(range(6), k) for k in range(3)):
        for b in [i for i in range(6) if i not in A]:
            B = set(A) | {b}
            for x in [i for i in range(6) if i not in B]:
                assert f(set(A) | {x}) - f(A) >= f(B | {x}) - f(B) - 1e-9
