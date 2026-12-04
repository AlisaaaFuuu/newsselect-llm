# Architecture

```
            raw news (Yahoo Finance, Common Crawl)          daily prices (Yahoo mirror)
                         │                                          │
                data.py: ticker validation, 09:30 ET session        │
                alignment (no look-ahead), news units                ▼
                         │                               data.py: market panel, targets
                         ▼                                 (open-to-close, abnormal returns)
   embed.py (MiniLM, numpy)   pools.py: token costs (Qwen tokenizer),
   ───────────────────────►   entity relevance, aboutness model,
                               one Pool per (stock, session) + 7-day history
                                          │
                                          ▼
                     select.py: Recency | Relevance | MMR | Random | NCS (+ablations)
                     every selector: Σ cost ≤ budget          (0.01–0.2 ms / call)
                                          │  selected article ids
                                          ▼
   llm.py  EventScorer (Qwen3-0.6B, answer-slot logits) ── cached per article ──┐
           ContextExtractor (JSON events + citation check, demo)                │
   scripts/train_student.py: LLM → embedding student (labels for all history) ─┤
                                          ▼                                     │
                     features.py: sentiment / event-type / pooled-embedding / meta features
                                          ▼
                     model.py: Ridge, alpha on validation; metrics.py: Rank IC, bootstrap, paired tests
                                          ▼
                     experiments/: evaluate.py, tune_selector.py, extraction_check.py,
                                   make_figures.py, make_tables.py → results/, docs/tables/
                                          ▼
                     service.py (shared app logic) → demo/app.py (Streamlit), demo/cli.py
```

## Key design decisions

| Decision | Why |
|---|---|
| Per-article LLM scoring, cached | LLM cost becomes O(#articles) instead of O(days × methods × budgets); every selector sees identical labels, so comparisons isolate selection. |
| Answer-slot logits instead of JSON generation | One forward pass per slot, calibrated probabilities, no parsing failures; measured 2.5× faster than generating a minimal JSON answer (0.57 s vs 1.39 s per article; generated JSON was invalid 10% of the time). |
| Teacher–student distillation | 0.5 s/article on 2 vCPUs made full-history LLM labelling infeasible (≈5.4 h); the student (ridge on MiniLM) reaches Pearson 0.68 with the LLM out-of-time. Direct LLM labels are used for all held-out evaluations. |
| Budget in tokens of the downstream LLM's tokenizer | Units vary 34–160 tokens; a count-based budget would hide the cost trade-off. |
| Fact-level novelty (`facts.py`) | Semantic novelty mostly finds off-topic or minor new stories; a selector-free test showed same-story updates with new facts carry ~3× the price signal. Regex facts run before any LLM call. |
| Aboutness gate (NCS v2) | v1 rewarded off-topic articles for being "novel"; gate learned from free supervision (company named in headline). |
| Layered evaluation (fidelity, capture, signal IC, Ridge IC) | Open-to-close prediction is too noisy to rank selectors alone; contemporaneous capture has far more power and directly measures "did the LLM read what moved the price". |
| numpy MiniLM | No PyTorch in the build environment; verified against published reference values. |
| `service.py` between core and UI | Streamlit and CLI share one code path; all user-facing errors are `ServiceError`s with actionable messages. |

## Data contracts (data/processed/)

| File | Key | Main columns |
|---|---|---|
| `articles.parquet` | `art_id` (article × stock) | ticker, session, published (UTC), hours_before_open, title, unit, cost, rel, about, primary, doc_id |
| `doc_emb.npy` | row = `doc_id` | 384-d float16 MiniLM embeddings |
| `market.parquet` | (ticker, session) | open, close, ret_oc, gap, ret_win, ab_win, ab_oc, market features |
| `teacher_scores.parquet` | `art_id` | p_pos, p_neg, p_neu, p_<event type> (direct LLM) |
| `article_labels.parquet` | (`art_id`, label_src) | same columns, student for all + teacher where scored |
| `selections.parquet` | (ticker, session, method, budget) | sel (art_ids), binding |
| `features_<labels>.parquet` | (ticker, session, method, budget) | LLM / embedding / meta features, tokens |
