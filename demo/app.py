"""Streamlit demo: budgeted news selection for one stock before the open.

Run:  streamlit run demo/app.py
Flow: pick stock -> pick a 2023 session -> pick a token budget ->
      compare what Recency / Relevance / MMR / NCS would send to the LLM ->
      run the LLM live on the NCS selection -> compare with the outcome.
Daily brief (opening tab): two selection rules side by side, a cited pre-market brief from each,
and for every cited article "what changed" against the closest earlier report.
Selection runs live. The model rank shown is a PRECOMPUTED historical prediction
(results/test_predictions.parquet: Ridge on cached labels); live LLM output is
shown for inspection only and is not fed back into that prediction.
"""
from __future__ import annotations

import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from newsselect.config import COMPANY_NAMES  # noqa: E402
from newsselect.brief import pretty_fact  # noqa: E402
from newsselect.brief_inputs import numeric_evidence
from newsselect.llm import brief_input_hash
from newsselect.service import (BRIEF_BASELINES, DEMO_METHODS, METHOD_LABELS, NewsSelectService,  # noqa: E402
                                ServiceError)

st.set_page_config(page_title="Budgeted news selection", layout="wide")


@st.cache_resource(show_spinner="Loading articles, embeddings and model outputs...")
def get_service() -> NewsSelectService:
    return NewsSelectService()


try:
    svc = get_service()
except ServiceError as e:
    st.error(str(e))
    st.stop()

st.title("Which news should the LLM read before the open?")
st.caption("In Daily brief, compare cited evidence sentences with the Qwen brief on the same articles.")
st.caption("Same token budget, five selection rules. Candidates = articles published between the previous "
           "and this session's 09:30 ET open. Data: Yahoo Finance news (2023 test period).")

with st.sidebar:
    default = "NFLX" if "NFLX" in svc.tickers else svc.tickers[0]
    ticker = st.selectbox("Stock", svc.tickers, index=svc.tickers.index(default),
                          format_func=lambda t: f"{t} - {COMPANY_NAMES.get(t, t)}")
    busy = st.toggle("Only busy news days", value=True, help="Show the 25 sessions with the most candidate articles.")
    days = svc.busiest_sessions(ticker, 25) if busy else svc.sessions(ticker)
    days = sorted(days)
    if not days:
        st.warning("No 2023 news for this stock.")
        st.stop()
    pref = {
        "NFLX": pd.Timestamp("2023-10-19"),
        "META": pd.Timestamp("2023-07-26"),
        "LLY": pd.Timestamp("2023-04-28"),
        "AMZN": pd.Timestamp("2023-08-04"),
    }.get(ticker)
    start = days.index(pref) if pref in days else len(days) - 1
    session = st.selectbox("Session (2023)", days, index=start, format_func=lambda d: d.strftime("%a %Y-%m-%d"))
    budget = st.select_slider("Token budget", options=[128, 256, 512, 1024], value=256)
    st.markdown("---")
    st.markdown("**NCS** = budgeted submodular selection: coverage of today's stories "
                "+ novelty vs. the last 7 days + freshness + relevance.")

try:
    res = svc.run(ticker, session, budget)
except ServiceError as e:
    st.error(str(e))
    st.stop()

cand = res.candidates
c1, c2, c3, c4 = st.columns(4)
c1.metric("Candidates", len(cand))
c2.metric("Tokens in original candidates", int(cand.cost.sum()))
c3.metric("Budget", budget)
if res.actual:
    c4.metric("Actual open-to-close", f"{res.actual['ret_oc'] * 100:+.2f}%", help=f"Overnight gap {res.actual['gap'] * 100:+.2f}%")

tab_brief, tab_sel = st.tabs(["Daily brief", "Selection & LLM"])


def selection_tab() -> None:
    # ---------------------------------------------------------------- comparison
    st.subheader("What each method sends to the LLM")
    cols = st.columns(len(res.selections))
    for col, m in zip(cols, [m for m in DEMO_METHODS if m in res.selections]):
        s = res.selections[m]
        with col:
            st.markdown(f"**{METHOD_LABELS[m]}**")
            mt = s.metrics
            st.caption(f"{mt['k']} articles, {int(mt['tokens'])} tok | stories covered {mt['story_coverage']:.0%} | "
                       f"redundancy {mt['redundancy']:.2f} | novelty {mt['novelty']:.2f} | {s.latency_ms:.1f} ms")
            for a in s.art_ids:
                r = cand[cand.art_id == a].iloc[0]
                st.markdown(f"- `{r.hours_before_open:4.1f}h` {r.title[:110]}  \n"
                            f"  <span style='color:gray;font-size:0.8em'>nov {r.novelty:.2f} · rel {r.rel:.2f} · {r.cost} tok</span>",
                            unsafe_allow_html=True)
            if m in res.predictions:
                p = res.predictions[m]
                st.caption(f"Precomputed model rank (historical experiment, cached labels): "
                           f"{p['rank_pct']:.0%} of the universe (score {p['score']:+.3f})")

    with st.expander(f"All {len(cand)} candidates (sorted by publication time)"):
        show = cand[["published", "hours_before_open", "title", "cost", "novelty", "rel", "primary"]].copy()
        for m in res.selections:
            show[METHOD_LABELS[m]] = cand.art_id.isin(res.selections[m].art_ids).map({True: "✓", False: ""})
        st.dataframe(show, use_container_width=True, hide_index=True)

    # ---------------------------------------------------------------- LLM
    st.subheader("LLM reading of the NCS selection")
    st.caption("Live LLM output is for inspection; it does not change the precomputed model rank above.")
    sel_ids = res.selections["ncs"].art_ids
    if not sel_ids:
        st.info(f"No article fits the {budget}-token budget. The shortest candidate has "
                f"{int(cand.cost.min())} tokens. Increase the budget or choose another session.")
        return

    key = (ticker, str(session), budget)          # results survive Streamlit reruns
    store = st.session_state.setdefault("llm_results", {})
    left, right = st.columns(2)
    with left:
        st.markdown("**Per-article event labels** (Qwen3-0.6B, next-token probabilities)")
        if svc.llm_available():
            if st.button("Run LLM on selected articles", type="primary"):
                with st.spinner(f"Scoring {len(sel_ids)} articles on CPU..."):
                    try:
                        store[key + ("score",)] = svc.score_live(ticker, cand, sel_ids)
                    except ServiceError as e:
                        st.warning(str(e))
            if key + ("score",) in store:
                lab, secs = store[key + ("score",)]
                lab = lab.merge(cand[["art_id", "title"]], on="art_id")
                lab["title"] = lab.title.str.slice(0, 70)
                st.dataframe(lab[["title", "event", "sentiment"]].round(2), hide_index=True, use_container_width=True,
                             column_config={"title": st.column_config.TextColumn(width="large")})
                st.caption(f"{secs:.1f}s for {len(sel_ids)} articles ({secs / max(len(sel_ids), 1):.1f}s each). "
                           f"Reading all {len(cand)} candidates would take ~{secs / max(len(sel_ids), 1) * len(cand):.0f}s.")
        else:
            st.info("LLM not installed here; showing cached (distilled) labels.")
        if key + ("score",) not in store:
            try:
                cl = svc.cached_labels(sel_ids)
                cl = cl.assign(sentiment=cl.p_pos - cl.p_neg).reset_index().merge(cand[["art_id", "title"]], on="art_id")
                cl["title"] = cl.title.str.slice(0, 70)
                st.caption("Cached labels used in the experiments (student distilled from the LLM):")
                st.dataframe(cl[["title", "sentiment"]].round(2), hide_index=True, use_container_width=True)
            except ServiceError as e:
                st.caption(str(e))
    with right:
        st.markdown("**Set-level event extraction with citations**")
        for i, a in enumerate(sel_ids, 1):
            st.caption(f"[{i}] {cand[cand.art_id == a].title.iloc[0][:100]}")
        if svc.llm_available() and st.button("Extract events (cites article numbers)"):
            with st.spinner("Generating..."):
                try:
                    store[key + ("events",)] = svc.extract_events(ticker, cand, sel_ids)
                except ServiceError as e:
                    st.warning(str(e))
        if key + ("events",) in store:
            out = store[key + ("events",)]
            if out["parse_ok"] and out["events"]:
                ev = pd.DataFrame(out["events"])
                ev["sources"] = ev.sources.apply(lambda s: ", ".join(f"[{i}]" for i in s))
                ev["cited ok"] = ev.citations_valid.map({True: "yes", False: "no"})
                st.dataframe(ev[["event", "type", "impact", "sources", "cited ok"]], hide_index=True,
                             use_container_width=True, column_config={"event": st.column_config.TextColumn(width="large")})
                st.caption(f"{ev.citations_valid.mean():.0%} of events cite valid article numbers · "
                           f"{out['prompt_tokens']} prompt + {out['completion_tokens']} output tokens · {out['seconds']:.1f}s")
            else:
                st.warning("The model's output was not valid JSON (usually: it hit the output cap); raw output below.")
                st.code(out["raw"])


with tab_sel:
    selection_tab()

# ---------------------------------------------------------------- daily brief
FACT_HELP = ("Facts = numbers with units, reporting periods and typed actions (beat, cut, guidance, ...) found "
             "by rules in titles and leads. 'New' = not in this stock's news of the previous 7 days.")


def show_brief(m: str, ids: list[int], cand: pd.DataFrame, out: dict, label: str, complete: bool) -> None:
    from newsselect.brief import day_fact_sets, informative
    from newsselect.facts import extract_facts
    st.caption(label)
    pool, day = svc.pool(ticker, session, complete=complete)
    _, reference = day_fact_sets(pool.facts, pool.hist_facts, day.primary.to_numpy(bool))
    facts = informative(extract_facts(" ".join(b["text"] for b in out["bullets"]), max_chars=10000))
    matched = len(facts & reference)
    if reference:
        st.metric("New facts in final brief", f"{matched}/{len(reference)} ({matched / len(reference):.0%})")
    else:
        st.caption("No rule-extracted new facts for scoring this stock-day.")
    if not out["bullets"] and "key" in out:
        st.info("No complete headline or sentence could be attributed to this company within the output budget.")
        return
    if not out["bullets"]:
        st.warning("No usable bullets in the model output; raw output below.")
        st.code(out.get("raw", ""))
        return
    for b in out["bullets"]:
        src = ", ".join(f"[{i}]" for i in b["sources"]) or "no source"
        st.markdown(f"- {escape(b['text'])} <span style='color:gray'>{src}</span>", unsafe_allow_html=True)
        valid = [i for i in b["sources"] if 1 <= i <= len(ids)]
        if not b["citations_valid"]:
            st.caption("⚠ cites an article number that does not exist")
        cited = cand.set_index("art_id").loc[[ids[i - 1] for i in valid]]
        evidence, missing = numeric_evidence(b["text"], zip(valid, cited.title, cited.unit))
        if missing:
            st.caption("Numbers absent from cited text: " + ", ".join(missing))
        if evidence:
            with st.expander("Compare numbers with cited text"):
                for source_id, sentence in evidence:
                    st.write(f"[{source_id}] {sentence}")
                st.caption("Matching digits alone cannot establish the company, units or meaning.")
        for i in valid:
            with st.expander(f"[{i}] {cand[cand.art_id == ids[i - 1]].title.iloc[0][:80]}"):
                article_detail(ids[i - 1], cand, complete)


def article_detail(a: int, cand: pd.DataFrame, complete: bool) -> None:
    r = cand[cand.art_id == a].iloc[0]
    st.markdown(f"**{r.title}**  \n{r.unit[len(r.title):].strip()[:600]}")
    for update in r.get("updates", []):
        before = update["before"] or "prior value unspecified"
        st.write(f"{update['issuer']} · {update['metric']} · {update['period']} · guidance "
                 f"{update['direction']} · {before} → {update['after']}")
        st.caption(update["current_source"])
    w = svc.what_changed(ticker, session, a, complete=complete)
    if w is None:
        st.caption("No earlier report on this stock in the previous 7 days.")
        return
    kind = "same story as" if w["same_story"] else "closest earlier report (different story)"
    st.markdown(f"**What changed?** {kind}: *{w['old_title'][:110]}* "
                f"({pd.Timestamp(w['old_published']).strftime('%b %d %H:%M')}, similarity {w['similarity']:.2f})")
    chips = ([f"<span style='background:#d9f2e3;padding:1px 6px;border-radius:4px'>new: {pretty_fact(f)}</span>"
              for f in w["new"]] +
             [f"<span style='background:#eee;padding:1px 6px;border-radius:4px'>already reported: {pretty_fact(f)}</span>"
              for f in w["shared"]] +
             [f"<span style='background:#fde2e1;padding:1px 6px;border-radius:4px'>earlier only: {pretty_fact(f)}</span>"
              for f in w["dropped"]])
    st.markdown(" ".join(chips) if chips else "<span style='color:gray'>no checkable facts in either headline</span>",
                unsafe_allow_html=True)


def brief_tab() -> None:
    st.markdown("**Pre-market company brief.** Both columns share article and output budgets and the same writer; only the "
                "selection rule differs. Click a source to see the article and what changed since the closest "
                "earlier report.")
    available = svc.complete_articles is not None
    complete = st.checkbox("Use complete sentences", value=available, disabled=not available,
                           help="Use full headlines and complete lead sentences. Recount article tokens before selection.")
    writer = st.radio("Brief writer", ["Evidence sentences", "Qwen"] if complete else ["Qwen"],
                      horizontal=True, help="Evidence sentences quotes selected articles directly. Qwen writes a free-text brief.")
    ours = "ncs-event" if complete else "ncs-fact"
    methods = BRIEF_BASELINES + [ours]
    st.caption("NCS-event favours articles with company facts absent from the last seven days and "
               "down-weights reports that repeat an already selected event." if complete else
               "NCS-fact measures novelty by new company facts rather than new wording.")
    try:
        bres = svc.run(ticker, session, budget, methods=methods, complete=complete)
    except ServiceError as e:
        st.error(str(e))
        return
    cand = bres.candidates
    opts = [m for m in methods if m in bres.selections]
    l, r = st.columns(2)
    # default comparison: the strongest baseline (MMR) on the left, our best brief selector on the right
    picks = [l.selectbox("Left", opts, index=opts.index("mmr"), format_func=METHOD_LABELS.get, key="bl"),
             r.selectbox("Right", opts, index=opts.index(ours), format_func=METHOD_LABELS.get, key="br")]
    if all(not bres.selections[m].art_ids for m in picks):
        st.info(f"No article fits the {budget}-token budget. The shortest candidate has "
                f"{int(cand.cost.min())} tokens. Increase the budget or choose another session.")
        return
    if picks[0] != picks[1] and bres.selections[picks[0]].art_ids == bres.selections[picks[1]].art_ids:
        st.caption("Both selectors picked the same articles in the same order for this stock-day.")
    store = st.session_state.setdefault("briefs", {})
    live = svc.llm_available()
    if writer == "Qwen" and live and st.button("Write both briefs (LLM, ~5-15 s each)", type="primary"):
        for m in dict.fromkeys(picks):
            if not bres.selections[m].art_ids:
                continue
            with st.spinner(f"Writing the {METHOD_LABELS[m]} brief..."):
                try:
                    store[(ticker, str(session), budget, m, complete)] = svc.write_brief(ticker, cand, bres.selections[m].art_ids)
                except ServiceError as e:
                    st.warning(str(e))
    for col, m in zip((l, r), picks):
        ids = bres.selections[m].art_ids
        sc = svc.brief_scores(ticker, session, ids, complete=complete)
        with col:
            st.markdown(f"### {METHOD_LABELS[m]}")
            a, b, c = st.columns(3)
            a.metric("Article tokens", int(cand[cand.art_id.isin(ids)].cost.sum()), help=f"{len(ids)} articles")
            b.metric("Day's facts covered", "-" if pd.isna(sc["fact_recall"]) else f"{sc['fact_recall']:.0%}",
                     help=FACT_HELP + f" Today: {sc['n_facts']} facts.")
            c.metric("New facts covered", "-" if pd.isna(sc["new_fact_recall"]) else f"{sc['new_fact_recall']:.0%}",
                     help=FACT_HELP + f" Today: {sc['n_new_facts']} new facts.")
            if not ids:
                st.info("This method selected no articles at this budget.")
                continue
            out = store.get((ticker, str(session), budget, m, complete))
            if writer == "Evidence sentences":
                try:
                    evidence = svc.evidence_output(ticker, session, cand, ids)
                    show_brief(m, ids, cand, evidence, f"Cited source sentences · {evidence['output_tokens']} output tokens", complete)
                except ServiceError as error:
                    st.info(str(error))
            elif out is not None:
                show_brief(m, ids, cand, out, f"Live brief · {out['seconds']:.1f}s · {out['completion_tokens']} output tokens", complete)
            elif ((cb := svc.cached_brief(ticker, session, m, budget, complete=complete,
                                         input_hash=brief_input_hash(ticker, cand.set_index("art_id").loc[ids].unit.tolist()) if complete else None,
                                         art_ids=ids)) is not None
                  and cb["art_ids"] == ids
                  and (not complete or cb["input_hash"] == brief_input_hash(ticker, cand.set_index("art_id").loc[ids].unit.tolist()))):
                show_brief(m, ids, cand, cb, "Precomputed brief (same model and prompt, from the evaluation run)", complete)
            else:
                st.info("No cached Qwen brief for these articles. Use the local Qwen writer or choose Evidence sentences.")
            with st.expander(f"All {len(ids)} selected articles"):
                for i, a_ in enumerate(ids, 1):
                    st.caption(f"Source [{i}]")
                    article_detail(a_, cand, complete)
    st.caption("Automatic, reference-free scores. NCS optimizes the same rule-based fact signatures that "
               "'new facts covered' counts, so that score favours it; see the report for the full evaluation.")

    experiments = ROOT / "results" / "event_comparison.csv"
    if experiments.exists():
        with st.expander("Event selection results at 256 tokens"):
            groups = {"remaining": "Other eligible 2023 dates", "holdout": "Previous 20 stock-days",
                      "stratified": "Original 40 stock-days", "showcase": "Showcase examples"}
            group = st.selectbox("Event selection sample", list(groups), format_func=groups.get)
            rows = pd.read_csv(experiments).query("group == @group and selector in ['mmr', 'ncs-event']")
            scores = rows.groupby("selector").agg(days=("session", "size"), eligible=("new_facts", lambda a: (a > 0).sum()),
                                                 selection=("selected_recall", "mean"), brief=("brief_recall", "mean"))
            scores.index = scores.index.map(METHOD_LABELS.get)
            st.dataframe(scores.style.format({"selection": "{:.1%}", "brief": "{:.1%}"}))
    review_path = ROOT / "results" / "number_attribution_review.csv"
    if review_path.exists():
        with st.expander("Which company does the number refer to?"):
            review = pd.read_csv(review_path)
            scope = st.selectbox("Numeric attribution examples", ["Current stock-day", "20 sampled mentions", "8 diagnostic examples"])
            if scope == "Current stock-day":
                review = review[(review.ticker == ticker) & (review.session == str(pd.Timestamp(session).date()))]
            else:
                review = review[review["sample"] == ("random numeric mentions" if scope.startswith("20") else "diagnostic examples")]
            if review.empty:
                st.caption("No reviewed mention for this stock-day. Choose either sample to inspect the source excerpts.")
            else:
                st.dataframe(review[["ticker", "session", "fact", "classification", "interpretation", "sentence"]], hide_index=True)
            st.caption("Source-reviewed examples of numeric mentions. These labels are used only for inspection.")

with tab_brief:
    brief_tab()
