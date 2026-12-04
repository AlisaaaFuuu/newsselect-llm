"""Adjust NCS gains for distinct, company-linked updates in the selected set."""
import re

import numpy as np

from .evidence import passages

# Headline cues supplement embedding similarity for recurring event types.
_CUES = {
    "recall": r"\brecall(?:s|ed|ing)?\b",
    "buyback": r"\b(?:buy[- ]?back|repurchas\w*)\b",
    "guidance": r"\b(?:guidance|outlook|forecasts?)\b",
    "results": r"\b(?:earnings|quarterly results)\b",
    "acquisition": r"\b(?:acquir\w*|acquisition|takeover)\b",
    "rating": r"\b(?:upgrad\w*|downgrad\w*)\b",
}
_CUES = {name: re.compile(pattern, re.I) for name, pattern in _CUES.items()}


def event_signals(ticker, articles):
    signatures, cues = [], []
    for title, unit in articles:
        candidates = passages(ticker, [(title, unit)])
        signatures.append(set().union(*(p.facts for p in candidates)))
        cues.append({name for name, pattern in _CUES.items() if pattern.search(title)})
    return signatures, cues


def event_multipliers(sim, signatures, cues, history, chosen, *, reward_updates=True, discount_repeats=True):
    """Discount an echo only against selected reports of a similar event."""
    covered = set().union(*(signatures[j] for j in chosen))
    factors = np.ones(len(signatures))
    for i, facts in enumerate(signatures):
        new = facts - history - covered
        if reward_updates:
            factors[i] += 0.30 * min(len(new), 3)
        related = [j for j in chosen if sim[i, j] >= 0.74 or
                   (sim[i, j] >= 0.50 and cues[i] & cues[j])]
        if discount_repeats and related:
            event_facts = set().union(*(signatures[j] for j in related))
            if not (facts - event_facts):
                factors[i] *= 0.15
    return factors
