"""Extract a short cited brief from the selected articles and earlier news only."""
import hashlib
import json
import re
from dataclasses import dataclass
from functools import lru_cache

from .brief import informative
from .brief_inputs import sentences
from .config import ALIASES
from .facts import extract_facts

VERSION = 1
MAX_BULLETS = 5
MAX_TOKENS = 260
_WORD = re.compile(r"[a-z0-9]+", re.I)
_CONTINUES = re.compile(
    r"^(?:it\b|its\b|the (?:company|firm|bank|retailer|drugmaker|chipmaker|automaker)\b|"
    r"(?:net income|quarterly revenue|earnings per share|revenue|sales) (?:rose|fell|grew|was|were)\b)", re.I)
_BOILERPLATE = re.compile(r"\b(?:click here|sign up|read more|advertisement|all rights reserved)\b", re.I)
_FINANCE = re.compile(r"\b(?:revenue|sales|earnings|guidance|forecast|margin|profit|trial|approved|acquisition|dividend)s?\b", re.I)


@lru_cache(maxsize=None)
def _company(ticker):
    aliases = ALIASES[ticker]
    names = r"\b(?:" + "|".join(re.escape(a) for a in aliases) + r")\b"
    # Short ticker symbols also occur as ordinary letters or words.
    symbol = r"\b" + re.escape(ticker) + r"\b" if len(ticker) > 2 else r"(?<=[:(])" + ticker + r"\b"
    return re.compile("(?i:" + names + ")|" + symbol)


@dataclass(frozen=True)
class Passage:
    text: str
    source: int
    position: int
    facts: frozenset
    words: frozenset
    direct: bool


def passages(ticker, articles):
    company = _company(ticker)
    for source, (title, unit) in enumerate(articles, 1):
        if not title or not unit.startswith(title):
            continue
        body = unit[len(title):].lstrip(" .\t\n")
        anchor = False
        for pos, text in enumerate([title, *sentences(body)]):
            direct = bool(company.search(text))
            inherited = anchor and bool(_CONTINUES.match(text))
            # Do not carry a pronoun across a sentence naming another tracked issuer.
            if direct or inherited:
                anchor = not any(_company(t).search(text) for t in ALIASES if t != ticker)
            else:
                anchor = False
            if not (direct or inherited) or _BOILERPLATE.search(text):
                continue
            words = frozenset(w.lower() for w in _WORD.findall(text))
            if len(words) < 3:
                continue
            yield Passage(text, source, pos, frozenset(informative(extract_facts(text))), words, direct)


def evidence_key(ticker, articles, history):
    inputs = [VERSION, ticker, list(articles), sorted(history), MAX_BULLETS, MAX_TOKENS]
    return hashlib.sha256(json.dumps(inputs, ensure_ascii=False).encode()).hexdigest()


def _render(selected):
    return "\n".join(f"- {p.text} [{p.source}]" for p in selected)


def evidence_brief(ticker, articles, history, count_tokens):
    """Greedily cover distinct, previously unseen facts within the rendered output cap."""
    remaining = list(passages(ticker, articles))
    selected = []
    covered = set()
    while remaining and len(selected) < MAX_BULLETS:
        best, best_score = None, -1
        for p in remaining:
            overlap = max((len(p.words & q.words) / len(p.words | q.words) for q in selected), default=0)
            if overlap >= 0.70:
                continue
            gain = p.facts - covered
            if not gain and any(q.source == p.source for q in selected):
                continue
            if count_tokens(_render([*selected, p])) > MAX_TOKENS:
                continue
            score = (2 * len(gain - history) + 0.5 * len(gain) + int(p.direct)
                     + bool(_FINANCE.search(p.text)) + 0.5 * all(q.source != p.source for q in selected)
                     - overlap)
            if score > best_score:
                best, best_score = p, score
        if best is None:
            break
        remaining.remove(best)
        selected.append(best)
        covered.update(best.facts)
    # Preserve order within an article so contextual sentences remain intelligible.
    selected.sort(key=lambda p: (p.source, p.position))
    while selected and count_tokens(_render(selected)) > MAX_TOKENS:
        selected.pop()
    return dict(raw=_render(selected),
                bullets=[dict(text=p.text, sources=[p.source], citations_valid=True) for p in selected],
                output_tokens=count_tokens(_render(selected)))
