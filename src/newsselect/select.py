"""Budgeted news selection.

Every selector receives a ``Pool`` (the candidate articles for one stock and
one pre-open window plus the stock's recent history) and a token budget, and
returns the indices of the chosen articles.  All selectors respect the same
knapsack constraint ``sum(cost[S]) <= budget`` so differences in downstream
quality come from *which* articles are chosen, not from how many tokens are
used.

Proposed method: NCS (Novelty-Coverage Selection)
-------------------------------------------------
    F(S) = w_cov * Cov(S) + sum_{i in S} f_i * g_i * (w_rel + w_nov * nov_i)

    Cov(S) = sum_j rho_j * max_{i in S} sim+(i, j) / sum_j rho_j     (facility location)

* ``sim+`` = cosine similarity clipped at 0, over today's pool C.
* ``rho_j = f_j * g_j``: pool items that are fresh and about the company
  matter more to cover; ``g_j = P(about | rel_j)`` (v2).  The modular term is
  ``f_i * g_i * (w_rel + w_nov * nov_i)`` in v2, so novelty only counts for
  on-topic articles.  v1 (``ncs_v1``) used ``rho = f (0.5 + 0.5 rel+)`` and an
  additive ``f (w_nov nov + w_rel rel+)``, which rewarded off-topic articles
  for being "novel" (diagnosed in docs/report, Sec. 6).
* ``nov_i = 1 - max(sim to the stock's articles in the previous 7 days,
  sim to earlier articles in the same window)`` -- "is this new relative to
  what was already reported?" (cf. Tetlock 2011 on stale news).
* ``f_i = 0.5 + 0.5 * 2^(-age_i / tau)`` freshness, ``age`` = hours before open.

F is monotone submodular (facility location + non-negative modular terms),
so the cost-scaled greedy with a best-singleton check (Lin & Bilmes 2010,
Khuller et al. 1999) has a constant-factor guarantee (1 - e^{-1/2}) for the
knapsack constraint.  MMR (Carbonell & Goldstein 1998) is the special case
with a pairwise redundancy penalty and no history, coverage or budget-aware
gain, and it is not submodular-monotone.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import SelectorParams


@dataclass
class Pool:
    emb: np.ndarray            # (n, d) unit vectors of today's candidates
    cost: np.ndarray           # (n,) token cost of each news unit
    age_h: np.ndarray          # (n,) hours between publication and the open
    rel: np.ndarray            # (n,) cosine to the stock's entity profile
    hist_emb: np.ndarray       # (m, d) the stock's articles in the look-back
    order: np.ndarray = field(default=None)  # publication rank (0 = earliest)
    about: np.ndarray = field(default=None)  # (n,) P(article is about the company), see pools.AboutnessModel
    prior: np.ndarray = field(default=None)  # (n,) materiality prior in [0.5, 1] from the distilled LLM
    facts: list = field(default=None)        # (n,) fact signatures (facts.extract_facts)
    hist_facts: list = field(default=None)   # (m,) fact signatures of the history

    metric_changed: np.ndarray | None = None
    event_signals: tuple | None = None

    def __post_init__(self):
        if self.order is None:
            self.order = np.argsort(np.argsort(-self.age_h, kind="stable"), kind="stable")

    @property
    def n(self) -> int:
        return len(self.cost)

    def sim(self) -> np.ndarray:
        return self.emb @ self.emb.T

    def novelty(self, use_history: bool = True, use_within: bool = True, kind: str = "semantic") -> np.ndarray:
        """1 - max similarity to anything reported earlier (history + earlier today).

        kind="fact": similarity is discounted by how many of the article's facts
        the earlier report already contained, so a same-story *update* (new
        figure, new action) stays novel while a re-report does not.
        """
        if kind == "fact" and self.facts is not None:
            return self._fact_novelty(use_history, use_within)
        n = self.n
        best = np.zeros(n)
        if use_history and len(self.hist_emb):
            best = np.maximum(best, (self.emb @ self.hist_emb.T).max(1))
        if use_within and n > 1:
            s = self.sim()
            earlier = self.order[None, :] < self.order[:, None]  # j published before i
            s = np.where(earlier, s, -1.0)
            best = np.maximum(best, s.max(1))
        return np.clip(1.0 - best, 0.0, 1.0)

    def _fact_novelty(self, use_history: bool, use_within: bool) -> np.ndarray:
        from .facts import fact_overlap

        n = self.n
        best = np.zeros(n)
        if use_history and len(self.hist_emb):
            sh = np.clip(self.emb @ self.hist_emb.T, 0, None)
            for i in range(n):
                for j in np.nonzero(sh[i] > 0.2)[0]:
                    best[i] = max(best[i], sh[i, j] * fact_overlap(self.facts[i], self.hist_facts[j]))
        if use_within and n > 1:
            s = np.clip(self.sim(), 0, None)
            for i in range(n):
                for j in range(n):
                    if self.order[j] < self.order[i] and s[i, j] > 0.2:
                        best[i] = max(best[i], s[i, j] * fact_overlap(self.facts[i], self.facts[j]))
        return np.clip(1.0 - best, 0.0, 1.0)

    def freshness(self, tau_hours: float) -> np.ndarray:
        if not np.isfinite(tau_hours):
            return np.ones(self.n)
        return 0.5 + 0.5 * np.power(2.0, -np.maximum(self.age_h, 0.0) / tau_hours)


# ---------------------------------------------------------------- helpers
def _fill_by_rank(rank_order: np.ndarray, cost: np.ndarray, budget: float) -> list[int]:
    """Take items in the given order, skipping any that no longer fit."""
    chosen, used = [], 0.0
    for i in rank_order:
        if used + cost[i] <= budget:
            chosen.append(int(i))
            used += cost[i]
    return chosen


def fits_all(pool: Pool, budget: float) -> bool:
    return float(pool.cost.sum()) <= budget


# ---------------------------------------------------------------- baselines
def select_recency(pool: Pool, budget: float, **_) -> list[int]:
    return _fill_by_rank(np.argsort(pool.age_h, kind="stable"), pool.cost, budget)


def select_relevance(pool: Pool, budget: float, **_) -> list[int]:
    return _fill_by_rank(np.argsort(-pool.rel, kind="stable"), pool.cost, budget)


def select_random(pool: Pool, budget: float, seed: int = 0, **_) -> list[int]:
    rng = np.random.default_rng(seed)
    return _fill_by_rank(rng.permutation(pool.n), pool.cost, budget)


def select_mmr(pool: Pool, budget: float, lam: float = 0.7, **_) -> list[int]:
    """Maximal Marginal Relevance under a token budget."""
    s = pool.sim()
    chosen: list[int] = []
    used = 0.0
    remaining = set(range(pool.n))
    while remaining:
        best, best_val = None, -np.inf
        for i in remaining:
            if used + pool.cost[i] > budget:
                continue
            red = max((s[i, j] for j in chosen), default=0.0)
            val = lam * pool.rel[i] - (1 - lam) * red
            if val > best_val:
                best, best_val = i, val
        if best is None:
            break
        chosen.append(best)
        used += pool.cost[best]
        remaining.discard(best)
    return chosen


def select_adagres(pool: Pool, budget: float, alpha: float = 1.0, top_n: int = 20, **_) -> list[int]:
    """AdaGReS (Peng et al., arXiv:2512.25052), adapted: query = the stock's entity profile.

    Gain of x given the chosen set C: alpha*sim(q, x) - beta*sum_{c in C} sim(x, c), with the
    instance-adaptive beta of their Eq. 7: beta = alpha*E[sim(q, x)] / (((k-1)/2)*E[sim(x, y)]),
    k = budget / mean token length (Eq. 4). As in their retrieval setting, statistics and
    selection use the top-N candidates by relevance (N = 20, a common retrieval depth).
    Greedy without cost normalization; items that do not fit are skipped; stop when no
    remaining item that fits has a positive gain.
    """
    if pool.n == 0:
        return []
    top = np.argsort(-pool.rel, kind="stable")[:top_n]
    rel, cost = pool.rel[top], pool.cost[top]
    s = pool.sim()[np.ix_(top, top)]
    n = len(top)
    k = budget / max(float(cost.mean()), 1.0)
    off = s[~np.eye(n, dtype=bool)] if n > 1 else np.zeros(1)
    mean_pair = float(np.clip(off.mean(), 1e-6, None))
    beta = 0.0 if k <= 1 else alpha * float(rel.mean()) / (((k - 1) / 2) * mean_pair)
    beta = max(beta, 0.0)
    chosen: list[int] = []
    used = 0.0
    red = np.zeros(n)
    remaining = set(range(n))
    while remaining:
        fit = [i for i in remaining if used + cost[i] <= budget]
        if not fit:
            break
        gains = {i: alpha * rel[i] - beta * red[i] for i in fit}
        best = max(gains, key=gains.get)
        if gains[best] <= 0:
            break
        chosen.append(best)
        used += cost[best]
        remaining.discard(best)
        red += s[:, best]
    return [int(top[i]) for i in chosen]


def select_novelty_only(pool: Pool, budget: float, **_) -> list[int]:
    return _fill_by_rank(np.argsort(-pool.novelty(), kind="stable"), pool.cost, budget)


# ---------------------------------------------------------------- proposed
def ncs_objective_parts(pool: Pool, p: SelectorParams, use_history=True):
    s = np.clip(pool.sim(), 0.0, None)
    f = pool.freshness(p.tau_hours)
    rel_pos = np.clip(pool.rel, 0.0, None)
    kind = "fact" if p.novelty == "metric" else p.novelty
    nov = pool.novelty(use_history=use_history, kind=kind)
    if p.novelty == "metric" and pool.metric_changed is not None:
        nov = np.where(pool.metric_changed, 1.0, nov)
    if p.gate and pool.about is not None:
        # v2: an article only earns novelty / coverage credit to the extent it is
        # about the company -- an off-topic article is "novel" but useless.
        g = pool.about
        if p.use_prior and pool.prior is not None:
            g = g * pool.prior  # select-then-extract: cheap student guides what the LLM reads
        rho = f * g + 1e-6
        modular = f * g * (p.w_rel + p.w_nov * nov)
    else:
        # v1 (pre-specified): additive relevance and novelty rewards
        rho = f * (0.5 + 0.5 * rel_pos)
        modular = f * (p.w_nov * nov + p.w_rel * rel_pos)
    return s, rho, modular, nov


def ncs_value(chosen: list[int], s, rho, modular, w_cov) -> float:
    if not chosen:
        return 0.0
    cov = (rho * s[chosen].max(0)).sum() / rho.sum()
    return float(w_cov * cov + modular[chosen].sum())


def select_ncs(pool: Pool, budget: float, params: SelectorParams | None = None,
               use_history: bool = True, event_aware: bool = False,
               reward_updates: bool = True, discount_repeats: bool = True, **_) -> list[int]:
    """Cost-scaled greedy for the budgeted submodular NCS objective."""
    p = params or SelectorParams()
    n = pool.n
    if n == 0:
        return []
    s, rho, modular, _ = ncs_objective_parts(pool, p, use_history)
    rho_sum = rho.sum()
    cover = np.zeros(n)  # current max_{i in S} s(i, j) for every pool item j
    chosen: list[int] = []
    used = 0.0
    cand = np.ones(n, dtype=bool)
    if event_aware:
        from .event_selection import event_multipliers
        if pool.event_signals is None:
            raise ValueError("Event selection requires sentence-complete article inputs.")
        event_facts, event_cues = pool.event_signals
        history = set().union(*(pool.hist_facts or []))
    cost_r = np.power(np.maximum(pool.cost, 1.0), p.cost_exp)
    while True:
        feasible = cand & (used + pool.cost <= budget)
        if not feasible.any():
            break
        # marginal coverage gain of each candidate, vectorised over the pool
        cov_gain = (rho[None, :] * np.maximum(s - cover[None, :], 0.0)).sum(1) / rho_sum
        gain = p.w_cov * cov_gain + modular
        if event_aware:
            gain *= event_multipliers(s, event_facts, event_cues, history, chosen,
                                      reward_updates=reward_updates, discount_repeats=discount_repeats)
        ratio = np.where(feasible, gain / cost_r, -np.inf)
        i = int(np.argmax(ratio))
        if gain[i] <= 1e-12:
            break
        chosen.append(i)
        used += pool.cost[i]
        cand[i] = False
        cover = np.maximum(cover, s[i])
    # best feasible singleton check (needed for the approximation guarantee)
    singles = [i for i in range(n) if pool.cost[i] <= budget]
    if singles and not event_aware:
        vals = [ncs_value([i], s, rho, modular, p.w_cov) for i in singles]
        j = singles[int(np.argmax(vals))]
        if max(vals) > ncs_value(chosen, s, rho, modular, p.w_cov):
            chosen = [j]
    return chosen


# registry -----------------------------------------------------------------
def _ncs_variant(**overrides):
    def f(pool, budget, params: SelectorParams | None = None, **kw):
        base = params or SelectorParams()
        q = SelectorParams(**{**base.__dict__, **{k: v for k, v in overrides.items() if k != "use_history"}})
        return select_ncs(pool, budget, q, use_history=overrides.get("use_history", True))
    return f


SELECTORS = {
    "recency": select_recency,
    "relevance": select_relevance,
    "mmr": select_mmr,
    "adagres": select_adagres,
    "random": select_random,
    "novelty_only": select_novelty_only,
    "ncs": select_ncs,                        # v2: relevance-gated (final method)
    "ncs_v1": _ncs_variant(gate=False),       # v1: pre-specified additive objective
    # ablations of the final objective
    "ncs-no_gate": _ncs_variant(gate=False),
    "ncs-no_cov": _ncs_variant(w_cov=0.0),
    "ncs-no_nov": _ncs_variant(w_nov=0.0),
    "ncs-no_hist": _ncs_variant(use_history=False),
    "ncs-no_fresh": _ncs_variant(tau_hours=float("inf")),
    "ncs-card": _ncs_variant(cost_exp=0.0),  # ignore token cost in the gain ratio
    "ncs+sal": _ncs_variant(use_prior=True),  # exploratory: materiality prior from the student
    "ncs-fact": _ncs_variant(novelty="fact"),  # fact-level novelty instead of semantic novelty
}
SELECTORS.pop("ncs-no_gate")  # identical to ncs_v1; kept under one name


# ---------------------------------------------------------------- metrics
def selection_metrics(pool: Pool, chosen: list[int], cluster_thr: float = 0.6) -> dict:
    """Intrinsic quality of a selection (no returns involved)."""
    n = pool.n
    if n == 0:
        return {}
    s = pool.sim()
    nov = pool.novelty()
    k = len(chosen)
    # story clusters in the pool: connected components at cosine >= thr
    lab = _components(s >= cluster_thr)
    cov_story = len(set(lab[chosen])) / len(set(lab)) if k else 0.0
    red = 0.0
    if k > 1:
        sub = s[np.ix_(chosen, chosen)]
        red = float(sub[~np.eye(k, dtype=bool)].mean())
    cov_fl = float(np.clip(s[chosen], 0, None).max(0).mean()) if k else 0.0
    return dict(k=k, tokens=float(pool.cost[chosen].sum()) if k else 0.0, story_coverage=cov_story,
                redundancy=red, coverage=cov_fl, novelty=float(nov[chosen].mean()) if k else 0.0,
                relevance=float(pool.rel[chosen].mean()) if k else 0.0)


def _components(adj: np.ndarray) -> np.ndarray:
    n = adj.shape[0]
    lab = -np.ones(n, dtype=int)
    c = 0
    for i in range(n):
        if lab[i] >= 0:
            continue
        stack = [i]
        lab[i] = c
        while stack:
            u = stack.pop()
            for v in np.nonzero(adj[u])[0]:
                if lab[v] < 0:
                    lab[v] = c
                    stack.append(v)
        c += 1
    return lab


def tuned_params():
    """(NCS-tuned, NCS-tuned-fact) parameters chosen on the validation period, or (None, None).

    NCS-tuned-fact is the best fact-level configuration of the validation grid when the grid
    contained fact-level configurations; older result files reuse NCS-tuned's weights.
    """
    import json

    from .config import RESULTS, SelectorParams

    path = RESULTS / "selected_config.json"
    if not path.exists():
        return None, None
    cfg = json.loads(path.read_text())
    tp = SelectorParams(**{k: v for k, v in cfg["params"].items() if k != "extra"})
    if "fact_params" in cfg:
        tpf = SelectorParams(**{k: v for k, v in cfg["fact_params"].items() if k != "extra"})
    else:
        tpf = SelectorParams(**{**tp.__dict__, "novelty": "fact"})
    return tp, tpf
