"""Daily brief evaluation: does the selector change what a pre-market brief can say?

No human references are used. Two automatic layers on the test year (2023):

1. Selection level (all stock-days where the budget binds; no LLM):
   fact_recall      share of the day's on-topic facts (rule-based fact signatures of
                    headline-level candidates) present in the selected articles
   new_fact_recall  same, for facts absent from the stock's previous 7 days of news
   update_hit       if the day has an on-topic *update* (same story as an earlier
                    report, with new facts), was at least one selected?
   offtopic_share   share of selected tokens in articles not about the company
   repeat_share     share of selected articles that only repeat known facts
   fact_redundancy  1 - distinct facts / all facts in the selection
2. Generation level (stratified sample of stock-days, half earnings days): the same
   Qwen3-0.6B writes up to 5 cited bullets from each method's selection, and we score
   the brief text: fact recall and new-fact recall of the brief, citation validity,
   unsupported numbers (numbers in a bullet that none of its cited articles contains),
   bullets about the company.

Also writes showcase candidates: days where NCS-fact keeps an on-topic update that MMR drops.

Usage:
  python experiments/brief_eval.py --selection        # ~5 min, CPU only
  python experiments/brief_eval.py --generate [--n 40] # ~35 min with the local LLM
Outputs: results/brief_selection.csv, brief_selection_summary.csv, brief_selection_paired.csv,
         brief_showcase.csv, briefs_sample.jsonl, brief_generation_summary.csv
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from newsselect import data  # noqa: E402
from newsselect.config import ALIASES, DATA_PROC, RESULTS, SPLITS  # noqa: E402
from newsselect.facts import extract_facts  # noqa: E402
from newsselect.pools import attach_facts, attach_prior, iter_pools  # noqa: E402
from newsselect.select import SELECTORS, fits_all  # noqa: E402

METHODS = ["recency", "relevance", "mmr", "adagres", "random", "ncs", "ncs-fact"]
GEN_METHODS = ["recency", "mmr", "adagres", "ncs", "ncs-fact"]
BUDGETS = [128, 256, 512]
CLOSE = 0.6        # same definition as experiments/fact_novelty_check.py
GENERIC = {"act:up", "act:down"}   # price-move verbs: not informative facts on their own
OUT_SEL = RESULTS / "brief_selection.csv"


def informative(f: frozenset) -> set:
    return set(f) - GENERIC


def classify(pool) -> np.ndarray:
    sem = pool.novelty(kind="semantic")
    fac = pool.novelty(kind="fact")
    close = sem < 1 - CLOSE
    return np.where(~close, "new", np.where(fac >= 1 - CLOSE, "update", "repeat"))


# ------------------------------------------------------------------ selection level
def selection_level() -> pd.DataFrame:
    arts = attach_facts(attach_prior(data.load("articles")))
    emb = np.load(DATA_PROC / "doc_emb.npy").astype(np.float32)
    prim = arts.set_index("art_id").primary
    rows, show = [], []
    for rec in iter_pools(arts, emb, SPLITS.test[0], SPLITS.test[1]):
        pool, ids = rec.pool, np.asarray(rec.art_ids)
        on = prim.reindex(ids).fillna(False).values.astype(bool)
        if not on.any():
            continue
        facts = [informative(f) for f in pool.facts]
        hist = set().union(*[informative(f) for f in pool.hist_facts]) if pool.hist_facts else set()
        U = set().union(*[facts[i] for i in np.nonzero(on)[0]])
        Unew = U - hist
        cls = classify(pool)
        upd = np.nonzero(on & (cls == "update"))[0]
        for b in BUDGETS:
            if fits_all(pool, b):
                continue
            sel = {}
            for m in METHODS:
                idx = SELECTORS[m](pool, b)
                sel[m] = idx
                F = set().union(*[facts[i] for i in idx]) if idx else set()
                allf = sum(len(facts[i]) for i in idx)
                tok = float(pool.cost[idx].sum()) if idx else 0.0
                rows.append(dict(
                    ticker=rec.ticker, session=rec.session, budget=b, method=m, n_cand=pool.n,
                    n_sel=len(idx), tokens=tok,
                    fact_recall=len(F & U) / len(U) if U else np.nan,
                    new_fact_recall=len(F & Unew) / len(Unew) if Unew else np.nan,
                    has_update=len(upd) > 0, update_hit=bool(set(idx) & set(upd)) if len(upd) else np.nan,
                    offtopic_share=float(pool.cost[[i for i in idx if not on[i]]].sum()) / tok if tok else np.nan,
                    repeat_share=float(np.mean([cls[i] == "repeat" for i in idx])) if idx else np.nan,
                    fact_redundancy=1 - len(F) / allf if allf else 0.0,
                ))
            if b == 256 and len(upd):
                kept = sorted(set(sel["ncs-fact"]) & set(upd) - set(sel["mmr"]))
                for i in kept:
                    sh = pool.emb[i] @ pool.hist_emb.T if len(pool.hist_emb) else np.zeros(0)
                    j = int(np.argmax(sh)) if len(sh) else -1
                    new_f = sorted(facts[i] - (hist | set().union(*[facts[k] for k in range(pool.n)
                                                                    if pool.order[k] < pool.order[i]])))
                    show.append(dict(ticker=rec.ticker, session=rec.session, art_id=int(ids[i]),
                                     sim_to_history=float(sh[j]) if j >= 0 else np.nan,
                                     new_facts=" ".join(new_f), n_new_numbers=sum(f[0].isdigit() for f in new_f)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT_SEL, index=False)
    if show:
        s = pd.DataFrame(show).merge(arts[["art_id", "title"]], on="art_id")
        s.sort_values(["n_new_numbers", "sim_to_history"], ascending=False).to_csv(RESULTS / "brief_showcase.csv",
                                                                                 index=False)
    return df


def day_bootstrap(a: pd.Series, b: pd.Series, n_boot=2000, seed=0) -> tuple[float, float, float, float]:
    d = (a - b).dropna().values
    rng = np.random.default_rng(seed)
    bs = np.array([rng.choice(d, len(d)).mean() for _ in range(n_boot)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
    return float(d.mean()), float(lo), float(hi), float(max(p, 1 / n_boot))


def summarize_selection(df: pd.DataFrame) -> None:
    metrics = ["fact_recall", "new_fact_recall", "update_hit", "offtopic_share", "repeat_share",
               "fact_redundancy", "tokens", "n_sel"]
    summ = df.groupby(["budget", "method"])[metrics].mean().reset_index()
    summ["n_days"] = df.groupby(["budget", "method"]).size().values
    summ.to_csv(RESULTS / "brief_selection_summary.csv", index=False)
    rows = []
    for b in BUDGETS:
        w = {m: df[(df.budget == b) & (df.method == m)].set_index(["ticker", "session"]) for m in METHODS}
        for m in ["ncs-fact", "ncs"]:
            for base in ["recency", "relevance", "mmr", "adagres"]:
                for met in ["fact_recall", "new_fact_recall", "update_hit", "offtopic_share"]:
                    est, lo, hi, p = day_bootstrap(w[m][met].astype(float), w[base][met].astype(float))
                    rows.append(dict(budget=b, method=m, baseline=base, metric=met, diff=est, ci_lo=lo, ci_hi=hi, p=p))
    pd.DataFrame(rows).to_csv(RESULTS / "brief_selection_paired.csv", index=False)
    print(summ[summ.budget == 256].round(3).to_string(index=False))


# ------------------------------------------------------------------ generation level
_WORD = re.compile(r"[A-Za-z][A-Za-z\-']{3,}")


def number_facts(text: str) -> set:
    return {f for f in extract_facts(text, max_chars=10_000) if f[0].isdigit()}


def about_company(text: str, ticker: str) -> bool:
    t = text.lower()
    return any(a.lower() in t for a in ALIASES[ticker]) or ticker.lower() in t.split()


def generation_level(n: int, seed: int = 0) -> None:
    from newsselect.llm import BriefWriter

    df = pd.read_csv(OUT_SEL, parse_dates=["session"])
    days = df[(df.budget == 256) & (df.method == "mmr")][["ticker", "session"]].drop_duplicates()
    sys.path.insert(0, str(ROOT / "experiments"))
    from event_days import event_sessions

    ev = event_sessions(data.load("market"))
    earn = set(map(tuple, ev[["ticker", "session"]].values))
    days["earn"] = [(t, s) in earn for t, s in days.values]
    rng = np.random.default_rng(seed)
    pick = pd.concat([g.sample(min(len(g), n // 2), random_state=int(rng.integers(1e9))) for _, g in days.groupby("earn")])
    must = [("AMZN", pd.Timestamp("2023-08-04"))]
    sc = RESULTS / "brief_showcase.csv"
    if sc.exists():
        must += [(r.ticker, pd.Timestamp(r.session)) for r in pd.read_csv(sc).head(3).itertuples()]
    pick = pd.concat([pick, pd.DataFrame([dict(ticker=t, session=s, earn=(t, s) in earn) for t, s in must])])
    pick = pick.drop_duplicates(["ticker", "session"])
    sys.path.insert(0, str(ROOT / "src"))
    from newsselect.service import NewsSelectService

    svc = NewsSelectService()
    bw = BriefWriter()
    out_path = RESULTS / "briefs_sample.jsonl"
    done = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            r = json.loads(line)
            done.add((r["ticker"], r["session"], r["method"]))
    with out_path.open("a") as fh:
        for k, (t, s, e) in enumerate(pick[["ticker", "session", "earn"]].values):
            res = svc.run(t, s, 256, methods=GEN_METHODS)
            c = res.candidates.set_index("art_id")
            for m in GEN_METHODS:
                key = (t, str(pd.Timestamp(s).date()), m)
                if key in done:
                    continue
                ids = res.selections[m].art_ids
                o = bw.write(t, [c.loc[i].unit for i in ids]) if ids else dict(bullets=[], raw="", completion_tokens=0)
                fh.write(json.dumps(dict(ticker=t, session=key[1], method=m, earnings_day=bool(e), art_ids=ids,
                                         bullets=o["bullets"], raw=o["raw"],
                                         completion_tokens=o.get("completion_tokens"))) + "\n")
                fh.flush()
            print(f"{k + 1}/{len(pick)} {t} {pd.Timestamp(s).date()}", flush=True)
    score_generation()


def score_generation() -> None:
    arts = attach_facts(data.load("articles")).set_index("art_id")
    emb = np.load(DATA_PROC / "doc_emb.npy").astype(np.float32)
    briefs = [json.loads(x) for x in (RESULTS / "briefs_sample.jsonl").read_text().splitlines()]
    a2 = attach_facts(attach_prior(data.load("articles")))
    rows = []
    cache = {}
    for b in briefs:
        t, s = b["ticker"], pd.Timestamp(b["session"])
        if (t, s) not in cache:
            g = a2[(a2.ticker == t)]
            cur = g[g.session == s]
            lo = cur.published.min() - pd.Timedelta(days=7)
            h = g[(g.published < cur.published.min()) & (g.published >= lo)]
            U = set().union(*[informative(f) for f in cur[cur.primary].facts]) if cur.primary.any() else set()
            H = set().union(*[informative(f) for f in h.facts]) if len(h) else set()
            cache[(t, s)] = (U, U - H)
        U, Unew = cache[(t, s)]
        ids = b["art_ids"]
        texts = [arts.loc[i].unit for i in ids]
        bl = b["bullets"]
        btxt = " ".join(x["text"] for x in bl)
        F = informative(extract_facts(btxt, max_chars=10_000))
        unsup = tot_num = 0
        for x in bl:
            nums = number_facts(x["text"])
            src = set().union(*[number_facts(texts[i - 1]) for i in x["sources"] if 1 <= i <= len(texts)]) \
                if x["sources"] else set()
            tot_num += len(nums)
            unsup += len(nums - src)
        rows.append(dict(ticker=t, session=s, method=b["method"], earnings_day=b["earnings_day"],
                         n_bullets=len(bl),
                         brief_fact_recall=len(F & U) / len(U) if U else np.nan,
                         brief_new_fact_recall=len(F & Unew) / len(Unew) if Unew else np.nan,
                         citation_valid=np.mean([x["citations_valid"] for x in bl]) if bl else np.nan,
                         unsupported_number_rate=unsup / tot_num if tot_num else np.nan,
                         about_company=np.mean([about_company(x["text"], t) for x in bl]) if bl else np.nan,
                         distinct_sources=len({i for x in bl for i in x["sources"]})))
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "brief_generation.csv", index=False)
    cols = ["n_bullets", "brief_fact_recall", "brief_new_fact_recall", "citation_valid",
            "unsupported_number_rate", "about_company", "distinct_sources"]
    summ = d.groupby("method")[cols].mean()
    summ["n_days"] = d.groupby("method").size()
    summ.reset_index().to_csv(RESULTS / "brief_generation_summary.csv", index=False)
    pr = []
    w = {m: d[d.method == m].set_index(["ticker", "session"]) for m in GEN_METHODS}
    for base in ["recency", "mmr", "adagres", "ncs"]:
        for met in ["brief_fact_recall", "brief_new_fact_recall", "about_company"]:
            est, lo, hi, p = day_bootstrap(w["ncs-fact"][met].astype(float), w[base][met].astype(float))
            pr.append(dict(method="ncs-fact", baseline=base, metric=met, diff=est, ci_lo=lo, ci_hi=hi, p=p))
    pd.DataFrame(pr).to_csv(RESULTS / "brief_generation_paired.csv", index=False)
    print(summ.round(3).to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", action="store_true")
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--score", action="store_true", help="re-score existing briefs_sample.jsonl")
    ap.add_argument("--n", type=int, default=40)
    a = ap.parse_args()
    if a.selection:
        summarize_selection(selection_level())
    if a.generate:
        generation_level(a.n)
    if a.score:
        score_generation()


if __name__ == "__main__":
    main()
