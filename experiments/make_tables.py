"""Generate the LaTeX tables of the report from results/*.csv (no hand-copied numbers).

Usage: python experiments/make_tables.py   ->  docs/tables/*.tex
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "docs" / "tables"
NAMES = {"recency": "Recency", "relevance": "Relevance", "mmr": "MMR", "random": "Random", "ncs": "NCS (ours)",
         "ncs_tuned": "NCS-val (ours)", "ncs_v1": "NCS-v1", "full": "All news (no budget)", "market_only": "Market only",
         "novelty_only": "Novelty only", "ncs-no_cov": "-- coverage", "ncs-no_nov": "-- novelty",
         "ncs-no_hist": "-- history", "ncs-no_fresh": "-- freshness", "ncs-card": "-- cost scaling",
         "ncs+sal": "+ materiality prior", "ncs-fact": "NCS-fact", "ncs_tuned-fact": "NCS-tuned-fact"}
# development variants (NCS-v1, fact-level novelty) appear only in the ablation table
ABL_NAMES = {"ncs": "NCS", "ncs_tuned": "NCS-val"}
ORDER = ["recency", "relevance", "mmr", "random", "ncs", "ncs_tuned"]


def f(x, d=3, sign=True):
    if pd.isna(x):
        return "--"
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def star(p):
    return "$^{**}$" if p < 0.01 else ("$^{*}$" if p < 0.05 else "")


def table_model_free():
    d = pd.read_csv(RES / "labels_teacher" / "model_free.csv")
    d = d[d.period == "test"]
    full = d[d.method == "full"].iloc[0]
    lines = [r"\begin{tabular}{l" + "ccc" * 2 + "}", r"\toprule",
             r" & \multicolumn{3}{c}{Budget 256} & \multicolumn{3}{c}{Budget 512}\\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
             r"Method & Fidelity & Capture & Signal IC & Fidelity & Capture & Signal IC\\", r"\midrule"]
    for m in [k for k in ORDER if k != "random"]:
        cells = []
        for b in (256, 512):
            r = d[(d.method == m) & (d.budget == b)].iloc[0]
            cells += [f(r.fidelity_binding, 3, False), f(r.capture_binding), f(r.signal_ic)]
        lines.append(f"{NAMES[m]} & " + " & ".join(cells) + r"\\")
    rs = pd.read_csv(RES / "random_seeds_summary.csv")
    rs = rs[rs.period == "test"].groupby(["metric", "budget"])[["random_mean", "random_lo", "random_hi"]].first()
    cells = []
    for b in (256, 512):
        fi, ca = rs.loc[("fidelity", b)], rs.loc[("capture", b)]
        cells += [f"{fi.random_mean:.3f} [{fi.random_lo:.3f}, {fi.random_hi:.3f}]",
                  f"{ca.random_mean:+.3f} [{ca.random_lo:+.3f}, {ca.random_hi:+.3f}]", "--"]
    lines += [r"\midrule", r"Random, 20 seeds: mean [95\% range] & " + " & ".join(cells) + r"\\",
              f"{NAMES['full']} & 1 & -- & {f(full.signal_ic)} & 1 & -- & {f(full.signal_ic)}" + r"\\",
              r"\bottomrule", r"\end{tabular}"]
    n = d[(d.method == "ncs") & d.budget.isin([256, 512])].set_index("budget").n_binding
    note = (f"Binding stock-days: {int(n[256])} (256), {int(n[512])} (512). All-news daily capture IC "
            f"{full.capture_ic:+.3f} ($t={full.capture_ic_t:.1f}$); all-news signal IC $t={full.signal_ic_t:.1f}$. "
            "Random draws an independent order for each stock-day; 20 seeds.")
    return "\n".join(lines), note


def table_paired():
    m = pd.read_csv(RES / "multiple_testing.csv")
    m = m[m.family.str.startswith("primary")]
    lines = [r"\begin{tabular}{llrrr}", r"\toprule",
             r"Variant & Metric & vs Recency & vs Relevance & vs MMR\\", r"\midrule"]
    for v in ["ncs", "ncs_tuned"]:
        for k, met in enumerate(["fidelity", "capture", "signal IC"]):
            cells = []
            for base in ["recency", "relevance", "mmr"]:
                r = m[(m.method == v) & (m.metric == met) & (m.baseline == base)].iloc[0]
                cells.append(f(r.est) + (r"$^{\dagger}$" if r.p_holm < 0.05 else (r"$^{*}$" if r.p < 0.05 else "")))
            lines.append(f"{NAMES[v] if k == 0 else ''} & {met} & " + " & ".join(cells) + r"\\")
        lines.append(r"\midrule" if v != "ncs_tuned" else r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines)


def table_fact_check():
    d = pd.read_csv(RES / "fact_novelty_check.csv")
    d = d[d.scope == "headline-level"]
    lines = [r"\begin{tabular}{lrrc}", r"\toprule",
             r"Article class (vs.\ earlier reports) & Share & Corr.\ with abnormal move & 95\% CI\\", r"\midrule"]
    lab = {"repeat": "Same story, facts already reported", "update": "Same story, new facts (update)",
           "new": "Semantically new story"}
    for c in ["update", "repeat", "new"]:
        r = d[d.cls == c].iloc[0]
        lines.append(f"{lab[c]} & {r.share:.0%} & {f(r.corr_sent_abwin)} & [{f(r.ci_lo)}, {f(r.ci_hi)}]".replace("%", r"\%")
                     + r"\\")
    lines.append(r"\midrule")
    for c, lab2 in [("diff update-repeat", "Update $-$ repeat"), ("diff update-new", "Update $-$ new")]:
        r = d[d.cls == c].iloc[0]
        pv = f"$p={r.p_boot:.3f}$" if r.p_boot > 0 else "$p<0.002$"  # 1,000 cluster-bootstrap draws
        lines.append(f"{lab2} & & {f(r.corr_sent_abwin)} & [{f(r.ci_lo)}, {f(r.ci_hi)}], {pv}" + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def table_events():
    e = pd.read_csv(RES / "event_days.csv")
    e = e[e.period == "val+test"]
    mt = pd.read_csv(RES / "multiple_testing.csv")
    mt = mt[mt.family.str.startswith("earnings") & (mt.metric == "capture")]
    lines = [r"\begin{tabular}{lcccc}", r"\toprule",
             r" & \multicolumn{2}{c}{Budget 256} & \multicolumn{2}{c}{Budget 512}\\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
             r"Method & Capture & Fidelity & Capture & Fidelity\\", r"\midrule"]
    for m in [k for k in ORDER if k != "random"]:
        cells = []
        for b in (256, 512):
            r = e[(e.method == m) & (e.budget == b)].iloc[0]
            sig = ""
            q = mt[(mt.method == m) & (mt.budget == b) & (mt.baseline == "recency")]
            if len(q) and q.p_holm.iloc[0] < 0.05:
                sig = r"$^{\dagger}$"
            cells += [f(r.capture) + sig, f(r.fidelity, 3, False)]
        lines.append(f"{NAMES[m]} & " + " & ".join(cells) + r"\\")
    n = e.groupby("budget").n_event_binding.first()
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines), int(n[256]), int(n[512])


def table_predictive():
    t = pd.read_csv(RES / "main_table.csv")
    mo = t[t.method == "market_only"].iloc[0]
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule", r"Method & 128 & 256 & 512 & 1024\\", r"\midrule",
             rf"Market only & \multicolumn{{4}}{{c}}{{{f(mo.mean_ic)} [{f(mo.ci_lo)}, {f(mo.ci_hi)}]}}\\"]
    for m in [k for k in ORDER if k != "random"]:
        cells = []
        for b in (128, 256, 512, 1024):
            q = t[(t.method == m) & (t.budget == b) & (t.features == "mkt+llm")]
            cells.append(f(q.mean_ic.iloc[0]) if len(q) else "--")
        lines.append(f"{NAMES[m]} & " + " & ".join(cells) + r"\\")
    fu = t[(t.method == "full") & (t.features == "mkt+llm")].iloc[0]
    lines += [rf"All news (no budget) & \multicolumn{{4}}{{c}}{{{f(fu.mean_ic)}}}\\", r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def table_ablation():
    i = pd.read_csv(RES / "intrinsic.csv")
    i = i[i.budget == 256].set_index("method")
    mf = pd.read_csv(RES / "labels_teacher" / "model_free.csv")
    cap = mf[mf.budget == 256].pivot_table(index="method", columns="period", values="capture_binding")
    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"Variant & Stories & Redund. & Novelty & Relev. & Capture val & Capture test\\", r"\midrule"]
    for m in ["ncs", "ncs_tuned", "ncs-no_cov", "ncs-no_nov", "ncs-no_hist", "ncs-no_fresh", "ncs-card", "ncs+sal",
              "ncs_v1", "novelty_only", "ncs-fact", "ncs_tuned-fact", "relevance", "mmr"]:
        r = i.loc[m]
        lines.append(f"{ABL_NAMES.get(m, NAMES[m])} & {r.story_coverage:.3f} & {r.redundancy:.3f} & {r.novelty:.3f} & "
                     f"{r.relevance:.3f} & {f(cap.loc[m, 'val'])} & {f(cap.loc[m, 'test'])}" + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def table_extraction():
    p = RES / "extraction_check.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p)
    s = d.groupby("input").agg(n=("parse_ok", "size"), parse=("parse_ok", "mean"), cite=("cite_valid", "mean"),
                               ev=("n_events", "mean"), art=("n_articles", "mean"),
                               cited=("share_articles_cited", "mean"), tok=("prompt_tokens", "mean"),
                               sec=("seconds", "mean"))
    lines = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
             r"Input & Articles & Prompt tok. & Latency (s) & Valid JSON & Valid citations & Events & Articles cited\\",
             r"\midrule"]
    for k, lab in [("ncs", "NCS, 256-token budget"), ("all_news", "All news")]:
        r = s.loc[k]
        lines.append(f"{lab} & {r.art:.1f} & {r.tok:.0f} & {r.sec:.1f} & {r.parse:.0%} & {r.cite:.0%} & "
                     f"{r.ev:.1f} & {r.cited:.0%}".replace("%", r"\%") + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def table_cost():
    d = pd.read_csv(RES / "cost_table.csv")
    rows = [("full", 0, "All news (no budget)")]
    rows += [(m, b, f"{n}, {b} tok") for m, n in [("relevance", "Relevance"), ("ncs_tuned", "NCS-val")]
             for b in (128, 256, 512)]
    rows += [("recency", 128, "Recency, 128 tok")]
    lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Configuration & Tokens & Share & Articles & Scoring time & Capture IC\\",
             r" & /stock-day & of all & /stock-day & /stock-day (s) & (daily)\\", r"\midrule"]
    for m, b, lab in rows:
        r = d[(d.method == m) & (d.budget == b)].iloc[0]
        lines.append((f"{lab} & {r.tokens_per_stock_day:.0f} & {r.token_share_of_full:.0%} & "
                      f"{r.articles_per_stock_day:.1f} & {r.score_seconds_per_stock_day:.2f} & {r.capture_ic:+.3f}")
                     .replace("%", r"\%") + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


BRIEF_LABELS = [("recency", "Recency"), ("adagres", "AdaGReS"), ("relevance", "Relevance"),
                ("mmr", "MMR"), ("ncs-fact", "NCS-fact (ours)")]


def table_brief_selection(budget=256):
    d = pd.read_csv(RES / "brief_selection_summary.csv")
    d = d[d.budget == budget].set_index("method")
    lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Selector & Facts & New facts & Update kept & Off-topic & Tokens\\", r"\midrule"]
    for m, lab in BRIEF_LABELS:
        r = d.loc[m]
        lines.append(f"{lab} & {r.fact_recall:.3f} & {r.new_fact_recall:.3f} & {r.update_hit:.3f} & "
                     f"{r.offtopic_share:.3f} & {r.tokens:.0f}" + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def table_brief_generation():
    d = pd.read_csv(RES / "brief_generation_summary.csv").set_index("method")
    lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Selector & Facts & New facts & On company & Valid cites & Unsupp.\ numbers\\", r"\midrule"]
    for m, lab in [x for x in BRIEF_LABELS if x[0] in d.index]:
        r = d.loc[m]
        lines.append(f"{lab} & {r.brief_fact_recall:.3f} & {r.brief_new_fact_recall:.3f} & {r.about_company:.2f} & "
                     f"{r.citation_valid:.2f} & {r.unsupported_number_rate:.2f}" + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    mf, note = table_model_free()
    (OUT / "model_free.tex").write_text(mf)
    (OUT / "model_free_caption.tex").write_text(
        r"\caption{Test year 2023, direct LLM labels. Fidelity and Capture are pooled over stock-days where "
        r"the budget binds; Signal IC is the mean daily cross-sectional Rank IC with the next open-to-close "
        r"return (all 35 stocks). " + note + "}")
    (OUT / "paired.tex").write_text(table_paired())
    if (RES / "brief_selection_summary.csv").exists():
        (OUT / "brief_selection.tex").write_text(table_brief_selection())
    if (RES / "brief_generation_summary.csv").exists():
        (OUT / "brief_generation.tex").write_text(table_brief_generation())
    (OUT / "fact_check.tex").write_text(table_fact_check())
    ev, n256, n512 = table_events()
    (OUT / "events.tex").write_text(ev)
    (OUT / "events_caption.tex").write_text(
        r"\caption{Earnings days (two sessions around each EDGAR 8-K report date), validation+test, binding "
        f"stock-days: {n256} (256 tokens) and {n512} (512 tokens). " + r"$^{\dagger}$Holm-significant gain over Recency.}")
    (OUT / "predictive.tex").write_text(table_predictive())
    (OUT / "ablation.tex").write_text(table_ablation())
    ex = table_extraction()
    if ex:
        (OUT / "extraction.tex").write_text(ex)
    if (RES / "cost_table.csv").exists():
        (OUT / "cost.tex").write_text(table_cost())
    fid = json.loads((RES / "student_fidelity.json").read_text())
    (OUT / "student.tex").write_text(
        f"CV Pearson {fid['sentiment_pearson_cv']:.2f}, sign agreement {fid['sentiment_sign_agreement_cv']:.0%}, "
        f"event-type top-1 {fid['event_type_top1_agreement_cv']:.0%} (majority class "
        f"{fid['majority_type_share']:.0%}); out-of-time (2023) Pearson {fid['test_2023']['sentiment_pearson']:.2f} "
        f"on {fid['test_2023']['n']:,} articles".replace("%", r"\%"))
    print("tables written to", OUT)


if __name__ == "__main__":
    sys.exit(main())
