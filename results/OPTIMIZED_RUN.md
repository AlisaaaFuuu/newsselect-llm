# Optimized run (hyperparameters chosen on the 2022 H2 validation half-year; some method designs were
# prompted by earlier 2023 results, so the related results are reported as exploratory)

Naming in the final report: `ncs_tuned` (the overall validation winner) is reported as **NCS-val**;
`ncs_tuned-fact` (the best fact-level configuration) is a development variant in the ablation table.

Changes:
1. Validation grid now also covers the novelty definition: semantic, fact-level with all rule-based
   facts, fact-level with only company-linked facts (sentences that name the company).
   Length penalty (cost exponent 0 / 0.5 / 1) was already in the grid; both tuned variants use 0.
   - NCS-tuned unchanged: semantic novelty, prior=1, r=0, nov=0.6, cov=2 (val capture 0.071).
   - NCS-tuned-fact now its own best fact-level configuration: company facts, prior=1, r=0, nov=0.3,
     cov=1 (val capture 0.0697 vs 0.0682 for all facts: a difference within noise).
   - The fact scope "company" is used everywhere facts are used (config.FACT_SCOPE).
2. Story-type features for Ridge (sentiment of same-story updates / new stories, share of updates;
   feature set mkt+llm+upd). Rejected: validation IC lower for every selector (e.g. all news
   -0.032 vs -0.030); test IC also lower.
3. Everything re-run: classification, student, selection, features, Ridge, model-free metrics,
   fact check, earnings days, random seeds, Holm, cost, crawl-time check, brief selection metrics,
   event-level brief comparison, and new independent checks (experiments/event_independent.py).
   LLM labels unchanged (the LLM already reads the full 160-token unit).

Test-year results, previous -> optimized:
| Result | Previous | Optimized |
|---|---|---|
| NCS-tuned-fact capture, 256 / 512 tokens | 0.112 / 0.087 | 0.111 / 0.085 |
| NCS-tuned-fact vs MMR capture (256) | +0.017, p = 0.24 | +0.016, p = 0.25 |
| Ridge Rank IC, NCS-tuned-fact 256 (mkt+llm) | +0.015 | +0.018 (market only +0.017) |
| Fact check: update vs repeat (val+test) | +0.084, p = 0.012 | +0.099, p = 0.002 |
| Fact check: update vs new story | +0.087, p = 0.004 | +0.109, p = 0.004 |
| Brief selection, NCS-fact vs MMR new facts kept (128/256/512) | +0.013 / +0.001 / +0.031 | +0.050 / +0.080 / +0.083 (all p < 0.001)* |
| Earnings days, NCS variants vs Recency (Holm) | +0.22 to +0.25 | +0.22 to +0.26 (Holm-significant for 3 of 4; NCS-tuned p_Holm = 0.08) |
| Event brief (complete inputs, 958 days): capture / coverage vs MMR | tie / tie | tie / tie (all NCS variants) |

*The fact-scope change also changes this metric (only company facts count) and NCS-fact optimizes
the same facts, so this comparison favours it. On measures that do not use facts (price capture,
semantic coverage) every NCS variant ties MMR; NCS variants use 0.9 to 2.1 points fewer off-topic tokens (counted on the complete-sentence units read).

Bottom line: price-related results and return prediction are unchanged; the update-vs-repeat finding
is stronger with company-linked facts; fact-level novelty now keeps clearly more company facts than MMR.

## Addendum: price-move sensitivity (`experiments/price_move_check.py`)

A teammate pointed out that capture (sentiment vs. the abnormal news-window return) also rewards
articles that *report* the stock's move. We flag such articles three ways and re-run the checks on
test 2023 (14,945 candidates):

| Filter (articles removed) | update corr | repeat | new | update − repeat (p) |
|---|---|---|---|---|
| none | 0.157 | 0.058 | 0.047 | +0.099 (0.002) |
| price-move headline (699) | 0.118 | 0.041 | 0.037 | +0.077 (0.028) |
| company named + own-move wording (637) | 0.071 | 0.028 | 0.030 | +0.043 (0.24) |
| any up/down action fact (3,037) | 0.048 | 0.015 | 0.019 | +0.032 (0.42) |

30% of updates carry a price-move flag (21% of repeats, 14% of new stories). Conclusion: the
update advantage is **not robust** and is now reported as a hypothesis. All-news capture falls from
0.067 to 0.043 without own-move reports but stays positive. NCS fidelity results are unchanged under
every filter (fidelity uses no returns).

## Addendum: regenerated briefs (43 days, company-linked facts)

New-fact recall in the briefs: NCS-fact 0.479, NCS 0.436, MMR 0.349, AdaGReS 0.303, Recency 0.298
(NCS-fact − MMR +0.130, 95% CI [+0.007, +0.259]; partly circular). Valid citations: MMR 0.92, NCS-fact
0.90. Unsupported numbers 0.08 (NCS) – 0.28 (AdaGReS).
