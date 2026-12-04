"""Sensitivity: remove articles that report the stock's own price move.

An article such as "Tesla soars 10% after ..." has sentiment that matches the news-window return
because it describes that return (reverse causality), not because it carries price-moving
information. This inflates contemporaneous measures (capture, the fact check of Table 3); the
predictive inputs are unaffected because they are published before the open.

Three definitions of a price-move report:
  facts     the rule-based fact signature of the unit (all facts, not only company-linked)
            contains a price-move action (act:up / act:down); broad: also catches "gains" etc.
  headline  the headline matches a narrow pattern: shares/stock + a move verb, or "up/down N%"
  own_move  the headline names the company and contains a move word or "up/down N%" (the
            stock's own move; closest to the concern)
Each definition removes those articles from the candidate pools and from the history, then
re-runs (1) the fact check (Table 3; validation + test, headline-level articles), (2) the
all-news capture / signal IC and (3) the paired selector comparisons at 256 tokens (test).

Usage:  python experiments/price_move_check.py
Output: results/price_move_check.json, results/price_move_check_model_free.csv,
        results/price_move_check_paired.csv
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from evaluate import model_free, paired_model_free  # noqa: E402
from newsselect import data  # noqa: E402
from newsselect.config import DATA_PROC, RESULTS, SPLITS  # noqa: E402
from newsselect.facts import extract_facts  # noqa: E402
from newsselect.pools import attach_facts, attach_prior, iter_pools  # noqa: E402
from newsselect.select import SELECTORS, fits_all, select_ncs, tuned_params  # noqa: E402

CLOSE = 0.6
MOVE_VERBS = (r"rise|rises|rising|rose|jump|jumps|jumped|soar|soars|soared|surge|surges|surged|rall(?:y|ies|ied)|"
              r"climb|climbs|climbed|gain|gains|gained|fall|falls|fell|drop|drops|dropped|slide|slides|slid|"
              r"sink|sinks|sank|plunge|plunges|plunged|tumble|tumbles|tumbled|slump|slumps|slumped|dip|dips|dipped|"
              r"sink|tank|tanks|tanked|pop|pops|popped|spike|spikes|spiked|sell-off|selloff")
HEADLINE = re.compile(rf"\b(?:shares?|stock|stocks)\b[^.]{{0,40}}\b(?:{MOVE_VERBS})\b|\b(?:up|down)\s+\d+(?:\.\d+)?\s?%",
                      re.IGNORECASE)
BASE = ["recency", "relevance", "mmr", "random", "ncs"]


OWN_MOVE = re.compile(rf"\b(?:{MOVE_VERBS})\b|\b(?:up|down)\s+\d+(?:\.\d+)?\s?%|\b(?:higher|lower)\b", re.IGNORECASE)


def names_company(title: str, ticker: str) -> bool:
    from newsselect.config import ALIASES

    t = title.lower()
    return any(re.search(rf"\b{re.escape(a.lower())}\b", t) for a in ALIASES[ticker]) or ticker in title.split()


def flags(arts: pd.DataFrame) -> dict[str, np.ndarray]:
    facts = [extract_facts(u) for u in arts.unit.values]
    titles = arts.title.fillna("")
    return {"facts": np.array([("act:up" in f) or ("act:down" in f) for f in facts]),
            "headline": titles.str.contains(HEADLINE).values,
            # the stock's own move: the headline names the company and has a move word
            "own_move": np.array([bool(OWN_MOVE.search(t)) and names_company(t, k)
                                  for t, k in zip(titles.values, arts.ticker.values)])}


def fact_check(arts: pd.DataFrame, emb: np.ndarray, flag: pd.Series | None) -> dict:
    rows = []
    for rec in iter_pools(arts, emb, SPLITS.val[0], SPLITS.test[1]):
        sem, fac = rec.pool.novelty(kind="semantic"), rec.pool.novelty(kind="fact")
        rows += [dict(art_id=a, sem_nov=s, fact_nov=f) for a, s, f in zip(rec.art_ids, sem, fac)]
    nv = pd.DataFrame(rows)
    lab = pd.read_parquet(DATA_PROC / "teacher_scores.parquet")
    mkt = data.load("market")[["ticker", "session", "ab_win"]]
    d = (nv.merge(arts.drop(columns="facts"), on="art_id").merge(lab, on="art_id")
           .merge(mkt, on=["ticker", "session"]).dropna(subset=["ab_win"]))
    d["sent"] = d.p_pos - d.p_neg
    close = d.sem_nov < 1 - CLOSE
    d["cls"] = np.where(~close, "new", np.where(d.fact_nov >= 1 - CLOSE, "update", "repeat"))
    q = d[d.primary].reset_index(drop=True)
    out = {c: dict(n=int((q.cls == c).sum()), corr=float(spearmanr(q[q.cls == c].sent, q[q.cls == c].ab_win).statistic))
           for c in ["update", "repeat", "new"]}
    if flag is not None:
        for c in out:
            out[c]["price_move_share"] = float(flag.reindex(q[q.cls == c].art_id).mean())
    keys = q[["ticker", "session"]].drop_duplicates().values
    groups = q.groupby(["ticker", "session"]).indices
    idx = [groups[tuple(k)] for k in keys]
    rng = np.random.default_rng(1)
    diffs = {"update-repeat": [], "update-new": []}
    for _ in range(1000):
        b = q.iloc[np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])]
        c = {k: spearmanr(g.sent, g.ab_win).statistic for k, g in b.groupby("cls")}
        diffs["update-repeat"].append(c["update"] - c["repeat"])
        diffs["update-new"].append(c["update"] - c["new"])
    for k, v in diffs.items():
        v = np.array(v)
        out[k] = dict(diff=float(v.mean()), ci_lo=float(np.percentile(v, 2.5)), ci_hi=float(np.percentile(v, 97.5)),
                      p=float(min(1, 2 * min((v <= 0).mean(), (v >= 0).mean()))))
    return out


def selectors() -> dict:
    out = {m: SELECTORS[m] for m in BASE}
    out["ncs-fact"] = SELECTORS["ncs-fact"]
    tp, tpf = tuned_params()
    out["ncs_tuned"] = lambda pool, b, tp=tp: select_ncs(pool, b, tp)
    out["ncs_tuned-fact"] = lambda pool, b, tp=tpf: select_ncs(pool, b, tp)
    return out


def model_free_run(arts: pd.DataFrame, emb: np.ndarray, name: str) -> tuple[pd.DataFrame, list]:
    lab = pd.read_parquet(DATA_PROC / "article_labels.parquet").query("label_src == 'teacher'").set_index("art_id")
    sent = lab.p_pos - lab.p_neg
    cost = arts.set_index("art_id").cost
    methods = selectors()
    rows = []
    for rec in iter_pools(arts, emb, SPLITS.test[0], SPLITS.test[1]):
        pool, ids = rec.pool, rec.art_ids

        def add(m, b, chosen, binding):
            sel = ids[chosen]
            s = sent.reindex(sel)
            rows.append(dict(ticker=rec.ticker, session=rec.session, method=m, budget=b, binding=binding,
                             sent_mean=float(s.mean()) if s.notna().any() else 0.0,
                             label_cov=float(s.notna().mean()) if len(sel) else 1.0,
                             tokens=float(cost.reindex(sel).sum())))

        add("full", 0, list(range(pool.n)), False)
        binding = not fits_all(pool, 256)
        for m, fn in methods.items():
            add(m, 256, fn(pool, 256) if binding else list(range(pool.n)), binding)
    feats = pd.DataFrame(rows)
    mf, src = model_free(data.load("market"), feats, list(methods), [256], SPLITS.test, full_labels_only=True)
    paired = paired_model_free(src, [256], list(methods), 1000, "test")
    return mf.assign(variant=name), [dict(p, variant=name) for p in paired]


def main() -> None:
    arts0 = attach_facts(attach_prior(data.load("articles")))
    emb = np.load(DATA_PROC / "doc_emb.npy").astype(np.float32)
    fl = flags(arts0)
    test = (arts0.session >= SPLITS.test[0]).values
    info = {k: dict(removed_test=int((v & test).sum()), test_candidates=int(test.sum())) for k, v in fl.items()}
    mfs, prs = [], []
    for name, mask in [("all", np.zeros(len(arts0), bool))] + list(fl.items()):
        arts = arts0[~mask]
        flag = pd.Series(fl["facts"], index=arts0.art_id.values) if name == "all" else None
        info.setdefault(name, {})["fact_check"] = fact_check(arts, emb, flag)
        mf, pr = model_free_run(arts, emb, name)
        mfs.append(mf)
        prs += pr
        print(name, json.dumps(info[name]["fact_check"], indent=None)[:600], flush=True)
    pd.concat(mfs).to_csv(RESULTS / "price_move_check_model_free.csv", index=False)
    pd.DataFrame(prs).to_csv(RESULTS / "price_move_check_paired.csv", index=False)
    (RESULTS / "price_move_check.json").write_text(json.dumps(info, indent=2))
    m = pd.concat(mfs)
    print(m[["variant", "method", "budget", "capture_ic", "signal_ic", "capture_binding", "fidelity_binding",
             "n_binding"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
