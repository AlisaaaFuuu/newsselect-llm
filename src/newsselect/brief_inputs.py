"""Prepare complete headline/lead units and auditable financial metric updates."""
from __future__ import annotations

import re

from .config import ALIASES

# Periods inside numbers and common abbreviations are not sentence boundaries.
_END = re.compile(r"""[.!?]+["'”’)]*(?=\s|$)""")
_ABBREV = re.compile(r"(?:\b(?:Mr|Mrs|Ms|Dr|Inc|Corp|Co|Ltd|vs|e\.g|i\.e)|(?:\b[A-Z]\.)+[A-Z])\.$", re.I)


def sentences(text):
    start = 0
    for end in _END.finditer(text):
        clause = text[start:end.end()].strip()
        if _ABBREV.search(clause):
            continue
        if clause:
            yield clause
        start = end.end()


def complete_unit(title, unit):
    """The packaged lead was already capped. Never extend it beyond that prefix."""
    title = title.strip()
    if not title or not unit.startswith(title):
        return ""
    body = unit[len(title):].lstrip(" .\t\n")
    complete = " ".join(sentences(body))
    if not complete:
        return title
    separator = " " if title.endswith((".", "?", "!")) else ". "
    return title + separator + complete


# Accept a company as the grammatical subject of the revision, with an explicit
# metric and destination. Keep ranges and ambiguous attributions out of the signal.
_DIGITS = r"\d+(?:,\d{3})*(?:\.\d+)?"
_SCALE = r"(?:trillion|billion|million|bln|mln|bn|[bm])\b"
_VALUE = rf"(?:\$\s*{_DIGITS}(?:\s*{_SCALE})?|{_DIGITS}\s*(?:%|percent\b))"
_FROM_VALUE = re.compile(rf"\s+from\s+({_VALUE})", re.I)
_REVISION = re.compile(
    r"\s+(?:(?:Inc\.?|Corp\.?|on (?:Monday|Tuesday|Wednesday|Thursday|Friday))\s+){0,2}"
    r"(?P<verb>raised|raises|boosted|boosts|lifted|lifts|cut|cuts|lowered|lowers|trimmed|trims)\b"
    rf"(?P<context>[^,;:!?$]{{1,150}}?)\s+(?:from\s+(?P<before>{_VALUE})\s+)?to\s+"
    rf"(?P<bound>up to |at least |about |around |approximately )?(?P<after>{_VALUE})",
    re.I,
)
_METRIC = re.compile(r"\b(?:adjusted operating margin|operating margin|(?:COVID-19 vaccine |vaccine )?sales|revenue|earnings per share|EPS)\b", re.I)
_GUIDE = re.compile(r"\b(?:guidance|outlook|forecasts?|forecasting|projection|target)\b", re.I)
_PERIOD = re.compile(r"\b(?:FY\s*20\d{2}|20\d{2}|Q[1-4]|(?:first|second|third|fourth)[ -]quarter|annual|full[ -]year|quarterly)\b", re.I)
_EXTRA_NAMES = {"GOOGL": ["Alphabet"], "LLY": ["Lilly"], "META": ["Meta"], "MRK": ["Merck & Co."]}
_ISSUERS = {
    t: re.compile(r"\b(?:" + "|".join(map(re.escape, [names[0], *_EXTRA_NAMES.get(t, [])] + ([t] if len(t) > 1 else []))) + r")\b", re.I)
    for t, names in ALIASES.items()
}


def explicit_updates(ticker, title, unit):
    """Extract a company's own quantified revision. Retain qualifiers and exact evidence."""
    if not unit:
        return []
    body = unit[len(title):].lstrip(" .") if unit.startswith(title) else unit
    changes = []
    for line in [title, *sentences(body)]:
        subject = _ISSUERS[ticker].match(line)
        if subject is None:
            continue
        revision = _REVISION.match(line, subject.end())
        if revision is None:
            continue
        context = revision["context"]
        metrics = _METRIC.findall(context)
        if len(metrics) != 1 or not _GUIDE.search(context):
            continue
        if any(rx.search(context) for t, rx in _ISSUERS.items() if t != ticker):
            continue
        after, before = revision["after"], revision["before"]
        tail = line[revision.end():]
        if re.match(r"\s*(?:[-–—]|to\s+|and\s+|or\s+)\s*\$?\d", tail, re.I):
            continue
        if not before:
            reverse = _FROM_VALUE.match(tail)
            if reverse:
                before = reverse[1]
        if before and before.startswith("$") != after.startswith("$"):
            continue
        periods = _PERIOD.findall(context)
        direction = "down" if revision["verb"].lower() in {"cut","cuts","lowered","lowers","trimmed","trims"} else "up"
        changes.append(dict(issuer=ticker, metric=metrics[0], period=" ".join(periods) or "unspecified",
                            kind="guidance", direction=direction, before=before,
                            after=(revision["bound"] or "") + after, current_source=line))
    return changes


def metric_updates(frame):
    updates = {}
    for row in frame.itertuples():
        changes = explicit_updates(row.ticker, row.title, row.brief_unit)
        if changes:
            updates[row.art_id] = changes
    return updates


def numeric_evidence(bullet, sources):
    """Show exact source sentences containing each number, for manual semantic review."""
    pattern = re.compile(
        rf"(?<![\w.])(?P<number>[-+]?{_DIGITS})(?P<unit>\s*(?:%|percent\b|{_SCALE}))?(?![\w]|\.\d)",
        re.I,
    )
    equivalent = {"percent": "%", "b": "billion", "bln": "billion", "bn": "billion",
                  "m": "million", "mln": "million"}

    def numbers(text):
        values = set()
        for match in pattern.finditer(text):
            number = match["number"].replace(",", "")
            unit = (match["unit"] or "").strip().lower()
            unit = equivalent.get(unit, unit)
            values.add(number + ((" " if unit != "%" else "") + unit if unit else ""))
        return values

    claimed = numbers(bullet)
    evidence = []
    seen = set()
    for source_id, title, unit in sources:
        body = unit[len(title):].lstrip(" .") if unit.startswith(title) else unit
        for sentence in [title, *sentences(body)]:
            overlap = numbers(sentence) & claimed
            if overlap:
                evidence.append((source_id, sentence))
                seen.update(overlap)
    return evidence, sorted(claimed - seen)
