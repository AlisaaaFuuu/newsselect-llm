"""Daily-brief helpers shared by the demo and experiments/brief_eval.py.

Definitions (same as the evaluation):
* the day's on-topic facts U = rule-based fact signatures (facts.extract_facts) of the
  headline-level candidates, without generic price verbs ("up", "down");
* new facts = U minus every fact in the stock's previous 7 days of news;
* an *update* = an article semantically close to an earlier report (similarity > 0.6)
  that still carries facts the earlier reports did not.
"""
from __future__ import annotations

import numpy as np

GENERIC = {"act:up", "act:down"}
CLOSE = 0.6


def informative(f) -> set:
    return set(f) - GENERIC


def day_fact_sets(facts: list, hist_facts: list, on_topic: np.ndarray) -> tuple[set, set]:
    fs = [informative(f) for f in facts]
    hist = set().union(*[informative(f) for f in hist_facts]) if hist_facts else set()
    on = np.nonzero(on_topic)[0]
    U = set().union(*[fs[i] for i in on]) if len(on) else set()
    return U, U - hist


def selection_scores(facts: list, hist_facts: list, on_topic: np.ndarray, cost: np.ndarray, idx: list[int]) -> dict:
    U, Unew = day_fact_sets(facts, hist_facts, on_topic)
    F = set().union(*[informative(facts[i]) for i in idx]) if idx else set()
    tok = float(cost[idx].sum()) if idx else 0.0
    off = float(cost[[i for i in idx if not on_topic[i]]].sum()) if idx else 0.0
    return dict(fact_recall=len(F & U) / len(U) if U else float("nan"),
                new_fact_recall=len(F & Unew) / len(Unew) if Unew else float("nan"),
                n_facts=len(U), n_new_facts=len(Unew), offtopic_share=off / tok if tok else float("nan"))


def pretty_fact(f: str) -> str:
    if f.startswith("act:"):
        return f[4:]
    if f.startswith("per:"):
        return f[4:].upper()
    return f
