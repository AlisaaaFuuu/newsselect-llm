"""Build candidate pools (one per stock x session) from the article table."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import pandas as pd

from .config import HISTORY_DAYS, SPLITS
from .select import Pool


def attach_prior(arts: pd.DataFrame) -> pd.DataFrame:
    """Add the materiality prior 0.5 + 0.5 |student sentiment| if labels exist.

    The student is an embedding ridge distilled from the LLM teacher, so the
    prior costs no LLM calls at selection time.
    """
    from .config import DATA_PROC

    path = DATA_PROC / "article_labels.parquet"
    if not path.exists():
        return arts
    lab = pd.read_parquet(path).query("label_src == 'student'")
    pr = (0.5 + 0.5 * (lab.p_pos - lab.p_neg).abs()).rename("prior")
    return arts.merge(pd.DataFrame({"art_id": lab.art_id.values, "prior": pr.values}), on="art_id", how="left")


def company_facts(ticker: str, title: str, unit: str) -> frozenset:
    """Facts only from the headline/sentences that are about the company (evidence.passages)."""
    from .evidence import passages
    from .facts import extract_facts

    out = set()
    for p in passages(ticker, [(title, unit)]):
        out |= extract_facts(p.text, max_chars=10_000)
    return frozenset(out)


def attach_facts(arts: pd.DataFrame, scope: str | None = None) -> pd.DataFrame:
    """Add rule-based fact signatures (object column of frozensets; not persisted).

    scope "all": every fact in the unit; "company": only company-linked passages (config.FACT_SCOPE).
    """
    from .config import FACT_SCOPE
    from .facts import extract_facts

    scope = scope or FACT_SCOPE
    arts = arts.copy()
    if scope == "company":
        arts["facts"] = [company_facts(t, ti, u) for t, ti, u in zip(arts.ticker.values, arts.title.values,
                                                                     arts.unit.values)]
    else:
        arts["facts"] = [extract_facts(t) for t in arts["unit"].values]
    return arts


def token_costs(texts: list[str], max_tokens: int) -> tuple[np.ndarray, list[str]]:
    """Token cost of each news unit with the downstream LLM's tokenizer.

    Units longer than ``max_tokens`` are truncated, and the truncated text is
    what the LLM sees, so costs and LLM inputs are consistent.
    """
    from llama_cpp import Llama

    from .config import LLM_PATH

    tok = Llama(model_path=str(LLM_PATH), vocab_only=True, verbose=False)
    costs, out = [], []
    for t in texts:
        ids = tok.tokenize(t.encode(), add_bos=False)
        if len(ids) > max_tokens:
            ids = ids[:max_tokens]
            t = tok.detokenize(ids).decode("utf-8", errors="ignore")
        costs.append(len(ids))
        out.append(t)
    return np.array(costs), out


def entity_profiles(arts: pd.DataFrame, emb: np.ndarray) -> dict[str, np.ndarray]:
    """Per-stock profile = mean embedding of its *training-period* primary articles."""
    tr = arts[(arts.session <= SPLITS.train[1]) & arts.primary]
    prof = {}
    for t, g in tr.groupby("ticker"):
        v = emb[g.doc_id.values].astype(np.float32).mean(0)
        prof[t] = v / np.linalg.norm(v)
    return prof


class AboutnessModel:
    """P(article is about the company | entity relevance), logistic, train period only.

    Supervision is free: an article is 'about' the company when the company is
    named in its title or lead (``primary``); the model maps the embedding
    relevance score to that probability so it can be applied to any text.
    """

    def __init__(self, arts: pd.DataFrame):
        from sklearn.linear_model import LogisticRegression

        tr = arts[arts.session <= SPLITS.train[1]]
        self.m = LogisticRegression().fit(tr[["rel"]].values, tr["primary"].values)

    def __call__(self, rel: np.ndarray) -> np.ndarray:
        return self.m.predict_proba(np.asarray(rel, dtype=float).reshape(-1, 1))[:, 1]


@dataclass
class PoolRecord:
    ticker: str
    session: pd.Timestamp
    art_ids: np.ndarray
    pool: Pool


def iter_pools(arts: pd.DataFrame, emb: np.ndarray, start: str, end: str,
               history_days: int = HISTORY_DAYS) -> Iterator[PoolRecord]:
    """Yield a Pool for every (ticker, session) in [start, end] with >= 1 candidate.

    History = the stock's articles published in the ``history_days`` before
    the window opens (i.e. before the previous session's open).
    """
    arts = arts.sort_values("published")
    for tkr, g in arts.groupby("ticker", sort=True):
        for sess, cur in g[(g.session >= start) & (g.session <= end)].groupby("session", sort=True):
            win_start = cur.published.min()  # earliest candidate bounds the window from below
            # previous session open = upper bound for history
            lo = win_start - pd.Timedelta(days=history_days)
            h = g[(g.published < win_start) & (g.published >= lo) & (g.session < sess)]
            e = emb[cur.doc_id.values].astype(np.float32)
            he = emb[h.doc_id.values].astype(np.float32) if len(h) else np.zeros((0, e.shape[1]), np.float32)
            pool = Pool(emb=e, cost=cur.cost.values.astype(float), age_h=cur.hours_before_open.values.astype(float),
                        rel=cur.rel.values.astype(float), hist_emb=he,
                        about=cur.about.values.astype(float) if "about" in cur else None,
                        prior=cur.prior.values.astype(float) if "prior" in cur else None,
                        facts=list(cur.facts.values) if "facts" in cur else None,
                        hist_facts=list(h.facts.values) if "facts" in h else None)
            yield PoolRecord(tkr, pd.Timestamp(sess), cur.art_id.values, pool)
