"""Application layer shared by the Streamlit demo and the CLI.

``NewsSelectService`` loads the processed artifacts once and answers one
question: *for stock S before the open of session D, with a budget of B
tokens, which news should the LLM read, what does it extract, and what does
the model predict?*  All failure modes (unknown stock/date, empty pool,
missing LLM weights) raise ``ServiceError`` with a user-readable message.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import data
from .config import COMPANY_NAMES, DATA_PROC, HISTORY_DAYS, LLM_PATH, RESULTS, SPLITS, UNIT_MAX_TOKENS
from .select import SELECTORS, Pool, selection_metrics

DEMO_METHODS = ["recency", "relevance", "mmr", "ncs", "ncs_tuned"]
METHOD_LABELS = {"recency": "Recency", "relevance": "Relevance", "mmr": "MMR", "ncs": "NCS (ours)",
                 "ncs_tuned": "NCS-val (ours)", "ncs-fact": "NCS-fact (ours)", "adagres": "AdaGReS"}
BRIEF_METHODS = ["recency", "relevance", "mmr", "adagres", "ncs", "ncs-fact"]
# shown in the demo's brief tab: baselines plus one NCS setting per input mode
BRIEF_BASELINES = ["recency", "relevance", "mmr", "adagres"]


BRIEF_VARIANTS = {"ncs-fact-r0": "NCS-fact (no length penalty)",
                  "ncs-metric-r0": "NCS-fact (no length penalty + metric updates)",
                  "ncs-event": "NCS-event (ours)"}
METHOD_LABELS.update(BRIEF_VARIANTS)


def _selectors() -> dict:
    """Built-in selectors plus the configuration frozen on the validation period."""
    from .config import SelectorParams
    from .select import select_ncs

    sel = dict(SELECTORS)
    for name, kind in [("ncs-fact-r0", "fact"), ("ncs-metric-r0", "metric")]:
        params = SelectorParams(novelty=kind, cost_exp=0.0)
        sel[name] = lambda pool, budget, p=params: select_ncs(pool, budget, p)
    sel["ncs-event"] = lambda pool, budget: select_ncs(
        pool, budget, SelectorParams(novelty="fact", cost_exp=0), event_aware=True)
    from .select import tuned_params

    tp, tpf = tuned_params()
    if tp is not None:
        sel["ncs_tuned"] = lambda pool, budget, tp=tp: select_ncs(pool, budget, tp)
        sel["ncs_tuned-fact"] = lambda pool, budget, tp=tpf: select_ncs(pool, budget, tp)
    return sel


class ServiceError(Exception):
    """A problem the user can fix (bad input, missing file)."""


@dataclass
class Selection:
    method: str
    art_ids: list[int]
    metrics: dict
    latency_ms: float


@dataclass
class DemoResult:
    ticker: str
    session: pd.Timestamp
    budget: int
    candidates: pd.DataFrame
    selections: dict[str, Selection]
    actual: dict = field(default_factory=dict)
    predictions: dict = field(default_factory=dict)


class NewsSelectService:
    def __init__(self):
        try:
            from .pools import attach_prior

            from .pools import attach_facts

            self.arts = attach_facts(attach_prior(data.load("articles")))
            self.emb = np.load(DATA_PROC / "doc_emb.npy").astype(np.float32)
            self.mkt = data.load("market")
        except FileNotFoundError as e:  # pragma: no cover - environment problem
            raise ServiceError(f"Processed data missing ({e.filename}). Run the pipeline in README step 2.") from e
        nov = DATA_PROC / "novelty.parquet"
        self.novelty = pd.read_parquet(nov).set_index("art_id").novelty if nov.exists() else None
        lab = DATA_PROC / "article_labels.parquet"
        self.labels = (pd.read_parquet(lab).query("label_src == 'student'").set_index("art_id")
                       if lab.exists() else None)
        pred = RESULTS / "test_predictions.parquet"
        self.preds = pd.read_parquet(pred) if pred.exists() else None
        self._scorer = None
        self._extractor = None
        self._brief = None
        self.complete_articles = None
        path = DATA_PROC / "brief_inputs.parquet"
        if path.exists():
            cleaned = self.arts.merge(pd.read_parquet(path), on="art_id", validate="one_to_one")
            cleaned = cleaned[cleaned.brief_cost > 0].copy()
            cleaned["unit"] = cleaned.pop("brief_unit")
            cleaned["cost"] = cleaned.pop("brief_cost")
            cleaned["facts"] = cleaned.pop("brief_facts").map(frozenset)
            cleaned["updates"] = cleaned.pop("metric_updates").map(json.loads)
            self.complete_articles = cleaned
        self._evidence_tokenizer = None
        self._evidence_cache = {}
        path = RESULTS / "evidence_briefs.jsonl"
        if path.exists():
            for line in path.read_text().splitlines():
                item = json.loads(line)
                self._evidence_cache[item["key"]] = item
        path = RESULTS / "event_evidence.jsonl"
        if path.exists():
            for line in path.read_text().splitlines():
                item = json.loads(line)
                self._evidence_cache[item["key"]] = item
        self._complete_cache = {}
        path = RESULTS / "briefs_complete.jsonl"
        if path.exists():
            for line in path.read_text().splitlines():
                row = json.loads(line)
                self._complete_cache[(row["ticker"], row["session"], row["method"], row["budget"])] = row
        extra = RESULTS / "qwen_holdout.jsonl"
        if extra.exists():
            for line in extra.read_text().splitlines():
                row = json.loads(line)
                self._complete_cache[(row["ticker"], row["session"], row["method"], row["budget"])] = row
        self._qwen_by_input = {(row["input_hash"], tuple(row["art_ids"])): row
                               for row in self._complete_cache.values()}
        bp = RESULTS / "briefs_sample.jsonl"
        self._briefs = None
        if bp.exists():
            self._briefs = {}
            for line in bp.read_text().splitlines():
                r = json.loads(line)
                self._briefs[(r["ticker"], r["session"], r["method"])] = r
        self.selectors = _selectors()

    # ------------------------------------------------------------- lookups
    @property
    def tickers(self) -> list[str]:
        return sorted(self.arts.ticker.unique())

    def sessions(self, ticker: str, start: str = SPLITS.test[0], min_candidates: int = 1) -> list[pd.Timestamp]:
        a = self.arts[(self.arts.ticker == ticker) & self.arts.session.between(start, SPLITS.test[1])]
        c = a.groupby("session").size()
        return list(c[c >= min_candidates].index)

    def busiest_sessions(self, ticker: str, n: int = 15, start: str = SPLITS.test[0]) -> list[pd.Timestamp]:
        a = self.arts[(self.arts.ticker == ticker) & self.arts.session.between(start, SPLITS.test[1])]
        return list(a.groupby("session").size().sort_values(ascending=False).index[:n])

    def _pool_and_history(self, ticker: str, session, complete=False):
        if ticker not in COMPANY_NAMES or ticker not in set(self.arts.ticker):
            raise ServiceError(f"Unknown ticker '{ticker}'. Choose one of: {', '.join(self.tickers)}")
        try:
            session = pd.Timestamp(session)
        except (ValueError, TypeError) as e:
            raise ServiceError("Enter a valid session date in YYYY-MM-DD format.") from e
        articles = self.complete_articles if complete else self.arts
        if articles is None:
            raise ServiceError("Prepare complete sentences with python scripts/build_brief_inputs.py.")
        g = articles[articles.ticker == ticker]
        cur = g[g.session == session].sort_values("published")
        if cur.empty:
            raise ServiceError(f"No news for {ticker} before the open on {session.date()}. Pick another date.")
        lo = cur.published.min() - pd.Timedelta(days=HISTORY_DAYS)
        h = g[(g.published < cur.published.min()) & (g.published >= lo)]
        pool = Pool(emb=self.emb[cur.doc_id.values], cost=cur.cost.values.astype(float),
                    age_h=cur.hours_before_open.values.astype(float), rel=cur.rel.values.astype(float),
                    about=cur.about.values.astype(float) if "about" in cur else None,
                    prior=cur.prior.values.astype(float) if "prior" in cur else None,
                    hist_emb=self.emb[h.doc_id.values] if len(h) else np.zeros((0, self.emb.shape[1]), np.float32),
                    facts=list(cur.facts.values), hist_facts=list(h.facts.values))
        if complete:
            pool.metric_changed = cur.updates.map(bool).to_numpy()
        cand = cur[["art_id", "published", "hours_before_open", "title", "unit", "cost", "rel", "primary", "url",
                    "facts"]].copy()
        if complete:
            cand["updates"] = list(cur.updates)
        cand["novelty"] = pool.novelty()
        cand = cand.reset_index(drop=True)
        cand["history_n"] = len(h)
        return pool, cand, h

    def pool(self, ticker: str, session, complete=False) -> tuple[Pool, pd.DataFrame]:
        pool, cand, _ = self._pool_and_history(ticker, session, complete)
        return pool, cand

    # ------------------------------------------------------------- core
    def run(self, ticker: str, session, budget: int, methods=DEMO_METHODS, complete=False) -> DemoResult:
        if budget < 16:
            raise ServiceError("Budget must be at least 16 tokens.")
        pool, cand = self.pool(ticker, session, complete)
        methods = [m for m in methods if m in self.selectors]
        if "ncs-event" in methods:
            if not complete:
                raise ServiceError("Choose complete sentences for the event-aware selector.")
            from .event_selection import event_signals
            pool.event_signals = event_signals(ticker, zip(cand.title, cand.unit))
        sels = {}
        for m in methods:
            t0 = time.perf_counter()
            idx = self.selectors[m](pool, budget)
            dt = (time.perf_counter() - t0) * 1000
            sels[m] = Selection(m, cand.art_id.values[idx].tolist(), selection_metrics(pool, idx), dt)
        res = DemoResult(ticker, pd.Timestamp(session), budget, cand, sels)
        row = self.mkt[(self.mkt.ticker == ticker) & (self.mkt.session == pd.Timestamp(session))]
        if len(row):
            r = row.iloc[0]
            res.actual = dict(open=float(r.open), close=float(r.close), ret_oc=float(r.ret_oc), gap=float(r.gap))
        if self.preds is not None and not complete:
            p = self.preds[(self.preds.ticker == ticker) & (self.preds.session == pd.Timestamp(session))]
            for m in methods:
                q = p[(p.method == m) & (p.budget == budget)]
                if len(q):
                    day = self.preds[(self.preds.session == pd.Timestamp(session)) & (self.preds.method == m)
                                     & (self.preds.budget == budget)]
                    res.predictions[m] = dict(score=float(q.pred.iloc[0]),
                                              rank_pct=float((day.pred < q.pred.iloc[0]).mean()))
        return res

    # ------------------------------------------------------------- daily brief
    def brief_scores(self, ticker: str, session, art_ids: list[int], complete=False) -> dict:
        """Fact recall / new-fact recall / off-topic share of a selection (brief.py definitions)."""
        from .brief import selection_scores

        pool, cand = self.pool(ticker, session, complete)
        idx = [int(np.nonzero(cand.art_id.values == a)[0][0]) for a in art_ids]
        return selection_scores(pool.facts, pool.hist_facts, cand.primary.values.astype(bool), pool.cost, idx)

    def what_changed(self, ticker: str, session, art_id: int, complete=False) -> dict | None:
        """Closest earlier report (previous 7 days or earlier today) and how the facts differ."""
        from .brief import informative

        _, cand, h = self._pool_and_history(ticker, session, complete)
        row = cand[cand.art_id == art_id].iloc[0]
        today = self.arts[self.arts.art_id == art_id].iloc[0]
        earlier = cand[cand.published < row.published][["art_id", "published", "title", "facts"]]
        prev = pd.concat([h[["art_id", "published", "title", "facts"]], earlier])
        if prev.empty:
            return None
        ids = self.arts.set_index("art_id").doc_id
        sims = self.emb[ids.loc[prev.art_id].values] @ self.emb[today.doc_id]
        j = int(np.argmax(sims))
        old = prev.iloc[j]
        f_new, f_old = informative(row.facts), informative(old.facts)
        return dict(old_title=old.title, old_published=old.published, similarity=float(sims[j]),
                    new=sorted(f_new - f_old), shared=sorted(f_new & f_old), dropped=sorted(f_old - f_new),
                    same_story=float(sims[j]) > 0.6)

    def write_brief(self, ticker: str, cand: pd.DataFrame, art_ids: list[int]) -> dict:
        if not self.llm_available():
            raise ServiceError("LLM weights or llama-cpp-python not installed; showing precomputed briefs only.")
        from .llm import BriefWriter

        if self._brief is None:
            llm = (self._scorer.llm if self._scorer else (self._extractor.llm if self._extractor else None))
            self._brief = BriefWriter(llm)
        t0 = time.perf_counter()
        out = self._brief.write(ticker, [cand.loc[cand.art_id == a, "unit"].iloc[0] for a in art_ids])
        out["seconds"] = time.perf_counter() - t0
        return out

    def count_brief_tokens(self, text):
        if not self.llm_available():
            raise ServiceError("Install the local Qwen tokenizer with bash scripts/download_models.sh --demo-only.")
        if self._evidence_tokenizer is None:
            from llama_cpp import Llama
            self._evidence_tokenizer = Llama(model_path=str(LLM_PATH), vocab_only=True, verbose=False)
        return len(self._evidence_tokenizer.tokenize(text.encode(), add_bos=False))

    def evidence_output(self, ticker, session, cand, ids):
        from .evidence import evidence_brief, evidence_key
        pool, _ = self.pool(ticker, session, complete=True)
        history = set().union(*pool.hist_facts)
        articles = list(cand.set_index("art_id").loc[ids, ["title", "unit"]].itertuples(index=False, name=None))
        key = evidence_key(ticker, articles, history)
        if key in self._evidence_cache:
            return self._evidence_cache[key]
        return dict(key=key, **evidence_brief(ticker, articles, history, self.count_brief_tokens))

    def cached_brief(self, ticker: str, session, method: str, budget: int, complete=False, input_hash=None, art_ids=()) -> dict | None:
        """Brief written in the evaluation run (results/briefs_sample.jsonl; 256 tokens only)."""
        if complete:
            if input_hash is not None:
                return self._qwen_by_input.get((input_hash, tuple(art_ids)))
            return self._complete_cache.get((ticker, str(pd.Timestamp(session).date()), method, budget))
        if budget != 256 or self._briefs is None:
            return None
        return self._briefs.get((ticker, str(pd.Timestamp(session).date()), method))

    def cached_labels(self, art_ids: list[int]) -> pd.DataFrame:
        if self.labels is None:
            raise ServiceError("Article labels not built yet (README step 4).")
        return self.labels.loc[art_ids]

    # ------------------------------------------------------------- live LLM
    def llm_available(self) -> bool:
        try:
            import llama_cpp  # noqa: F401
        except ImportError:
            return False
        return LLM_PATH.exists()

    def score_live(self, ticker: str, cand: pd.DataFrame, art_ids: list[int]) -> tuple[pd.DataFrame, float]:
        """Run the frozen LLM on the selected articles only; returns (labels, seconds)."""
        if not self.llm_available():
            raise ServiceError("LLM weights or llama-cpp-python not installed; showing cached labels instead.")
        from .llm import EVENT_TYPES, EventScorer

        if self._scorer is None:
            self._scorer = EventScorer(max_article_tokens=UNIT_MAX_TOKENS)
        t0 = time.perf_counter()
        rows = []
        for a in art_ids:
            unit = cand.loc[cand.art_id == a, "unit"].iloc[0]
            sc = self._scorer.score(ticker, unit)
            rows.append(dict(art_id=a, event=EVENT_TYPES[int(sc.p_type.argmax())], p_event=float(sc.p_type.max()),
                             sentiment=sc.sentiment))
        return pd.DataFrame(rows), time.perf_counter() - t0

    def extract_events(self, ticker: str, cand: pd.DataFrame, art_ids: list[int]) -> dict:
        """Set-level extraction with cited sources (validated)."""
        if not self.llm_available():
            raise ServiceError("LLM weights or llama-cpp-python not installed.")
        from .llm import ContextExtractor

        if self._extractor is None:
            self._extractor = ContextExtractor(self._scorer.llm if self._scorer else None)
        texts = [cand.loc[cand.art_id == a, "unit"].iloc[0] for a in art_ids]
        t0 = time.perf_counter()
        out = self._extractor.extract(ticker, texts)
        out["seconds"] = time.perf_counter() - t0
        return out
