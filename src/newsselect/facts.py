"""Cheap, rule-based fact signatures for fact-level novelty.

An article's *facts* are the checkable items in its title and lead:
normalized numbers with units ("6%", "0.65/sh", "134.4b"), reporting
periods ("q2", "fy2023") and typed actions ("act:beat", "act:cut",
"act:downgrade", ...).  Two reports of the same event share most facts; an
*update* (new figure, new guidance, new action) does not.

These run in microseconds per article, so they can be used at selection
time, before any LLM call (select-then-extract).
"""
from __future__ import annotations

import re

_NUM = re.compile(
    r"(?<![A-Za-z0-9])\$?(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*"
    r"(%|percent|per\s+share|a\s+share|cents?|billion|million|trillion|bn|mln|[bmk](?![a-z]))?",
    re.I,
)
_UNIT = {"%": "%", "percent": "%", "per share": "/sh", "a share": "/sh", "cent": "c", "cents": "c",
         "billion": "b", "bn": "b", "b": "b", "million": "m", "mln": "m", "m": "m", "trillion": "t", "k": "k"}
_PERIOD = re.compile(r"\b(q[1-4]|(?:first|second|third|fourth)[- ]quarter|fy\s?\d{2,4}|fiscal\s+20\d\d|h[12])\b", re.I)
_ORD = {"first": "q1", "second": "q2", "third": "q3", "fourth": "q4"}
_ACTIONS = {
    "beat": r"beats?|topp?(?:ed|s)?|exceed(?:s|ed)?|surpass(?:es|ed)?|better[- ]than[- ]expected|above (?:estimates|expectations)",
    "miss": r"miss(?:es|ed)?|falls? short|worse[- ]than[- ]expected|below (?:estimates|expectations)|lower[- ]than[- ](?:expected|anticipated)",
    "raise": r"raises?|raised|lifts?|hikes?|boosts? (?:its )?(?:outlook|forecast|guidance)",
    "cut": r"cuts?|lowers?|lowered|slash(?:es|ed)?|trims?|reduces?",
    "guidance": r"outlook|forecast|guidance",
    "upgrade": r"upgrade[sd]?",
    "downgrade": r"downgrade[sd]?",
    "layoff": r"layoffs?|job cuts|lay(?:s|ing)? off",
    "deal": r"acquir(?:e|es|ed|ing|isition)|merger|buyout|takeover|stake",
    "legal": r"lawsuit|sues?|sued|antitrust|probe|investigation|fine[ds]?|settle(?:s|d|ment)?|ban",
    "launch": r"launch(?:es|ed)?|unveil(?:s|ed)?|introduc(?:es|ed)|rolls? out",
    "buyback": r"buyback|repurchase|dividend",
    "up": r"surg(?:es|ed|ing)|jump(?:s|ed)?|soar(?:s|ed)?|climb(?:s|ed)?|rall(?:y|ies|ied)|pops?|gains?",
    "down": r"fall(?:s|ing)?|fell|drops?|dropped|slid(?:es)?|plung(?:es|ed)|tumbl(?:es|ed)|sinks?|sank|slump(?:s|ed)?",
}
_ACT_RE = {k: re.compile(rf"\b(?:{v})\b", re.I) for k, v in _ACTIONS.items()}


def _norm_number(num: str, unit: str | None) -> str | None:
    n = num.replace(",", "")
    try:
        val = float(n)
    except ValueError:
        return None
    u = _UNIT.get(re.sub(r"\s+", " ", (unit or "").lower()), "")
    if not u and (1900 <= val <= 2100 or val < 2):  # years and tiny bare numbers carry no fact
        return None
    return f"{val:g}{u}"


def extract_facts(text: str, max_chars: int = 600) -> frozenset[str]:
    """Fact signature of an article (title + lead)."""
    t = (text or "")[:max_chars]
    facts = set()
    for m in _NUM.finditer(t):
        f = _norm_number(m.group(1), m.group(2))
        if f:
            facts.add(f)
    for m in _PERIOD.finditer(t):
        p = m.group(1).lower().replace(" ", "")
        p = _ORD.get(p.split("-")[0].replace("quarter", ""), p)
        facts.add("per:" + re.sub(r"fiscal", "fy", p))
    for k, rx in _ACT_RE.items():
        if rx.search(t):
            facts.add("act:" + k)
    return frozenset(facts)


def fact_overlap(fi: frozenset, fj: frozenset) -> float:
    """Share of i's facts that j already reported (1 if i has no facts: fall back to topic similarity)."""
    if not fi:
        return 1.0
    return len(fi & fj) / len(fi)
