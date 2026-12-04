"""Frozen-LLM event extraction with Qwen3-0.6B (GGUF, llama.cpp).

Two modes
---------
1. ``EventScorer`` (used in the experiments): *per-article, cached* scoring.
   Instead of free-text generation we read the model's next-token
   distribution at fixed answer slots:

       Event type: <one of EVENT_TYPES>
       Impact on <TICKER>: <positive | negative | neutral>
       About <company> mainly: <yes | no>

   One forward pass per slot gives calibrated soft labels (probabilities),
   no parsing failures, and 2.5x less time than generating a minimal JSON
   answer (measured 0.57 s vs 1.39 s per article on 2 vCPUs; experiments/cost_benchmark.py).  The
   shared instruction prefix is evaluated once and kept in the KV cache.
   Because extraction is per article, its output is cached and *reused by
   every selection method and budget*: the LLM cost is O(#articles), not
   O(#days x #methods x #budgets).

2. ``ContextExtractor`` (demo + extraction checks): the LLM reads the
   *selected set* as numbered articles and generates a JSON list of events,
   each of which must cite article ids; citations are validated.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import COMPANY_NAMES, LLM_PATH

EVENT_TYPES = [
    "earnings",     # results, revenue, EPS
    "guidance",     # outlook, forecast
    "analyst",      # rating / price-target change
    "deal",         # M&A, partnership, contract
    "product",      # launches, demand, product issues
    "legal",        # lawsuits, regulation, antitrust, fines
    "management",   # executive changes, governance
    "capital",      # buyback, dividend, financing, stock split
    "operations",   # layoffs, supply chain, production
    "market",       # macro / sector / market-wide moves
    "other",
]
DIRECTIONS = ["positive", "negative", "neutral"]

SYSTEM = (
    "You are a financial news analyst. For the article, answer the questions with one word each.\n"
    "Event types: " + ", ".join(EVENT_TYPES) + ".\n"
    "Impact is the likely effect of the news on the company's stock price: positive, negative or neutral."
)


def _chat_prefix() -> str:
    return f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n"


@dataclass
class EventScore:
    p_type: np.ndarray   # (len(EVENT_TYPES),)
    p_dir: np.ndarray    # (3,) positive, negative, neutral
    p_about: float       # P(article is mainly about the company)

    @property
    def sentiment(self) -> float:
        return float(self.p_dir[0] - self.p_dir[1])

    def to_row(self) -> dict:
        row = {f"p_{t}": float(p) for t, p in zip(EVENT_TYPES, self.p_type)}
        row.update(p_pos=float(self.p_dir[0]), p_neg=float(self.p_dir[1]), p_neu=float(self.p_dir[2]),
                   p_about=float(self.p_about))
        return row


def load_llm(path: Path = LLM_PATH, n_ctx: int = 2048, n_threads: int = 2):
    from llama_cpp import Llama

    if not Path(path).exists():
        raise FileNotFoundError(
            f"LLM weights not found at {path}. See README 'Models' for the download command."
        )
    return Llama(model_path=str(path), n_ctx=n_ctx, n_threads=n_threads, n_batch=512,
                 verbose=False, logits_all=False)


class EventScorer:
    """Per-article soft event labels from next-token probabilities."""

    def __init__(self, llm=None, max_article_tokens: int = 160):
        self.llm = llm or load_llm()
        self.max_article_tokens = max_article_tokens
        tok = lambda s: self.llm.tokenize(s.encode(), add_bos=False, special=True)  # noqa: E731
        self._tok = tok
        self.prefix = tok(_chat_prefix())
        self.llm.reset()
        self.llm.eval(self.prefix)
        self.n_prefix = self.llm.n_tokens
        # first token of each answer word (with leading space)
        self.type_ids = [tok(" " + t)[0] for t in EVENT_TYPES]
        self.dir_ids = [tok(" " + d)[0] for d in DIRECTIONS]
        self.yes_no = [tok(" yes")[0], tok(" no")[0]]
        assert len(set(self.type_ids)) == len(EVENT_TYPES), "event words must have distinct first tokens"

    def _ensure_prefix(self) -> None:
        """Reuse the cached instruction prefix; re-evaluate it if another caller
        (e.g. a completion on the same model) overwrote the KV cache."""
        n = self.n_prefix
        if self.llm.n_tokens >= n and list(self.llm.input_ids[:n]) == list(self.prefix):
            self.llm.n_tokens = n
        else:
            self.llm.reset()
            self.llm.eval(self.prefix)

    def _logits_after(self, tokens: list[int]) -> np.ndarray:
        # llama-cpp-python >=0.3 no longer copies logits into ``scores`` unless
        # logits_all=True, so read the last-token logits from the context.
        self.llm.eval(tokens)
        n_vocab = self.llm.n_vocab()
        return np.ctypeslib.as_array(self.llm._ctx.get_logits(), shape=(n_vocab,)).astype(np.float64)

    @staticmethod
    def _softmax_sub(logits: np.ndarray, ids: list[int]) -> np.ndarray:
        z = logits[ids]
        z = np.exp(z - z.max())
        return z / z.sum()

    def score(self, ticker: str, text: str) -> EventScore:
        name = COMPANY_NAMES.get(ticker, ticker)
        art = self._tok(text)[: self.max_article_tokens]
        body = (
            self._tok(f"Company: {name} ({ticker})\nArticle: ")
            + art
            + self._tok("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nEvent type:")
        )
        self._ensure_prefix()
        p_type = self._softmax_sub(self._logits_after(body), self.type_ids)
        best = EVENT_TYPES[int(p_type.argmax())]
        p_dir = self._softmax_sub(self._logits_after(self._tok(f" {best}\nImpact on {ticker}:")), self.dir_ids)
        # A third "mainly about <company>: yes/no" slot was piloted and dropped:
        # the 0.6B model's answers were unreliable (e.g. 0.12 for an article
        # titled "Apple faces EU antitrust fine"), so entity relevance comes
        # from embeddings instead.  p_about is kept as NaN for schema stability.
        return EventScore(p_type=p_type, p_dir=p_dir, p_about=float("nan"))


# ---------------------------------------------------------------------------
CONTEXT_PROMPT = """You are a financial news analyst. Read the numbered articles about {name} ({ticker}) published before the market open.
List the distinct events that could move {ticker} today. Merge duplicate reports of the same event.
Answer ONLY with JSON: a list of objects with keys "event" (short phrase), "type" (one of: {types}), "impact" (positive/negative/neutral) and "sources" (list of article numbers that report it).

{articles}"""


class ContextExtractor:
    """Set-level extraction with citation validation (used by the demo)."""

    def __init__(self, llm=None):
        self.llm = llm or load_llm()

    def extract(self, ticker: str, texts: list[str], max_tokens: int = 320) -> dict:
        name = COMPANY_NAMES.get(ticker, ticker)
        arts = "\n".join(f"[{i + 1}] {t}" for i, t in enumerate(texts))
        prompt = (
            "<|im_start|>user\n"
            + CONTEXT_PROMPT.format(name=name, ticker=ticker, types=", ".join(EVENT_TYPES), articles=arts)
            + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        out = self.llm.create_completion(prompt, max_tokens=max_tokens, temperature=0.0, stop=["<|im_end|>"])
        raw = out["choices"][0]["text"]
        usage = out.get("usage", {})
        events, ok = parse_events(raw, n_sources=len(texts))
        return dict(raw=raw, events=events, parse_ok=ok,
                    prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"))


def parse_events(raw: str, n_sources: int) -> tuple[list[dict], bool]:
    """Parse the JSON list and validate each event's citations.

    Each event gets ``citations_valid`` = all cited ids exist and at least one is
    given.  Returns (events, parsed_ok).
    """
    m = re.search(r"\[.*\]", raw, flags=re.S)
    if not m:
        return [], False
    try:
        items = json.loads(m.group(0))
    except json.JSONDecodeError:
        return [], False
    events = []
    for it in items if isinstance(items, list) else []:
        if not isinstance(it, dict):
            continue
        src = it.get("sources", [])
        if isinstance(src, (int, str)):
            src = [src]
        ids = []
        for s in src:
            try:
                ids.append(int(str(s).strip("[] ")))
            except ValueError:
                pass
        valid = bool(ids) and all(1 <= i <= n_sources for i in ids)
        events.append(dict(event=str(it.get("event", ""))[:200], type=str(it.get("type", "other")),
                           impact=str(it.get("impact", "neutral")), sources=ids, citations_valid=valid))
    return events, True


# ------------------------------------------------------------------ daily brief
BRIEF_PROMPT = """You are writing a pre-market news brief on {name} ({ticker}) for an investor.
Read the numbered articles. Write at most {k} bullet points about {name} only: what happened and any new
figures, guidance or decisions. Merge duplicate reports. Skip general market news unless it is about {name}.
End every bullet with the numbers of the articles that support it, e.g. [1] or [2, 3].
Answer only with the bullets, one per line, each starting with "- ".

{articles}"""

def brief_input_hash(ticker, texts, max_tokens=260, k=5):
    """Cache identity for the packaged Qwen writer and ordered source texts."""
    inputs = [ticker, BRIEF_PROMPT, max_tokens, k, texts]
    return hashlib.sha256(json.dumps(inputs, ensure_ascii=False).encode()).hexdigest()


_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+(.*)$")
_CITE = re.compile(r"\[(\s*\d+(?:\s*,\s*\d+)*\s*)\]")


def parse_brief(raw: str, n_sources: int, max_bullets: int = 5) -> list[dict]:
    """Bullets with their cited article numbers; ``citations_valid`` = at least one, all in range."""
    out = []
    for line in raw.splitlines():
        m = _BULLET.match(line)
        if not m:
            continue
        text = m.group(1).strip()
        while (m2 := _BULLET.match(text)):          # "- - text": the model sometimes doubles the marker
            text = m2.group(1).strip()
        ids = sorted({int(x) for g in _CITE.findall(text) for x in g.split(",") if x.strip().isdigit()})
        body = _CITE.sub("", text).strip(" .;")
        if not body:
            continue
        out.append(dict(text=body, sources=ids,
                        citations_valid=bool(ids) and all(1 <= i <= n_sources for i in ids)))
        if len(out) >= max_bullets:
            break
    return out


class BriefWriter:
    """Pre-market company brief from the selected articles, with cited sources."""

    def __init__(self, llm=None):
        self.llm = llm or load_llm()

    def write(self, ticker: str, texts: list[str], k: int = 5, max_tokens: int = 260) -> dict:
        name = COMPANY_NAMES.get(ticker, ticker)
        arts = "\n".join(f"[{i + 1}] {t}" for i, t in enumerate(texts))
        prompt = ("<|im_start|>user\n" + BRIEF_PROMPT.format(name=name, ticker=ticker, k=k, articles=arts)
                  + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        out = self.llm.create_completion(prompt, max_tokens=max_tokens, temperature=0.0, stop=["<|im_end|>"])
        raw = out["choices"][0]["text"]
        usage = out.get("usage", {})
        return dict(raw=raw, bullets=parse_brief(raw, len(texts), k),
                    prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"))
