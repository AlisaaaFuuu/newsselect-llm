# Budgeted News Selection for LLM-based Return Prediction

COMS E6998-007 (Fall 2026) course project — Wanzhen Fu, Tianqi Min, Lanai Zhang.

**Research question.** Under the same LLM token budget, does selecting pre-open company news for
*novelty* and *coverage* (instead of recency, relevance, or MMR) preserve more price-relevant
information and improve cross-sectional stock-return rankings?

**What is here.**

| Piece | Where |
|---|---|
| Data pipeline (news ↔ sessions, no look-ahead) | `src/newsselect/data.py`, `scripts/prepare_data.py` |
| Selectors: Recency, Relevance, MMR, Random, **NCS** (ours), fact-level novelty, ablations | `src/newsselect/select.py`, `src/newsselect/facts.py` |
| Frozen LLM event scoring (Qwen3-0.6B, llama.cpp) + set-level extraction with citations | `src/newsselect/llm.py` |
| LLM→embedding distillation (teacher/student) | `scripts/run_teacher.py`, `scripts/train_student.py` |
| Ridge model, Rank IC, block-bootstrap CIs, paired tests | `src/newsselect/{model,metrics}.py`, `experiments/evaluate.py` |
| Demo (Streamlit UI + CLI) | `demo/app.py`, `demo/cli.py` |
| Results, figures | `results/`, `results/figures/` |
| Report (LaTeX + PDF) | `docs/report.tex`, `docs/report.pdf` |

## Results at a glance (test year 2023, held out)

![test-year metrics](results/figures/model_free.png)

| Finding | Evidence |
|---|---|
| The LLM's reading of the news is informative about **contemporaneous** moves | all-news sentiment vs. market-adjusted return over the news window: daily Rank IC **+0.067** (t = 3.6); **0.043** after removing articles that report the stock's own price move |
| …but does **not** significantly predict the next open-to-close return | signal IC +0.019 (t = 0.9); Ridge models never beat market-only (+0.017, 95% CI [−0.011, +0.042]) |
| NCS is the most **faithful summary** of all news (robust to multiple-testing correction and to removing price-move reports) | fidelity +0.031 to +0.043 over Recency/Relevance/MMR at 256 tokens, Holm p ≤ 0.006; beats all 20 random seeds |
| **Semantic** novelty does not find price-relevant news | NCS capture 0.079 vs Relevance 0.100, MMR 0.096 (256 tokens, n.s.) |
| Same-story **updates** with new company facts correlate more with the move (selector-free test, exploratory) | updates 0.157 vs repeats 0.058 (p = 0.002) vs new stories 0.047, **but not significant once price-move reports are removed** (+0.043, p = 0.24) |
| Tuned on validation, NCS (**NCS-val**) trades fidelity for capture | capture 0.104 (256) / 0.075 (512) vs Relevance 0.100 / 0.070 and MMR 0.096 / 0.086 — not significant; fidelity gain over MMR shrinks to +0.007 (n.s.) |
| On **earnings days** news matters far more, and Recency fails (exploratory) | capture 0.20–0.52; NCS beats Recency by +0.22 (Holm p = 0.03), NCS-val by +0.22 (Holm p = 0.08); ≈ Relevance/MMR |
| At 128 tokens, read the most on-topic article | NCS signal IC −0.035 vs Relevance, −0.034 vs MMR (p = 0.002 unadjusted, Holm p ≥ 0.20) |
| **Quality saturates early** (cost–quality frontier, `results/figures/frontier.png`) | relevance-first selection at 24–47% of the tokens: daily capture IC 0.049–0.074 vs 0.067 for all news (within noise); Recency at 128 tokens: 0.035 |
| The budget caps a **heavy-tailed** cost | tokens per stock-day: median 189, p99 2,355, max 12,709; busiest 10% of days = 41% of all tokens |
| Answer-slot scoring vs JSON generation (**measured**) | 0.57 s vs 1.39 s per article (2.5×), 0% vs 10% invalid outputs |
| **Daily briefs** (exploratory application) | NCS-fact keeps more new company facts than MMR at 128/256/512 tokens (+0.050 / +0.080 / +0.083, p < 0.001) — the measure it optimizes; on measures without facts (price capture, semantic coverage) all NCS variants tie MMR |

Choices made on the validation half-year only (`results/OPTIMIZED_RUN.md`): novelty definition (semantic,
all facts, company-linked facts; semantic won), cost exponent (no length penalty won), and story-type Ridge
features (rejected). The winner is reported as NCS-val.

Full write-up: [`docs/report.pdf`](docs/report.pdf) (LaTeX source: `docs/acm/main.tex`).All tables are generated from `results/*.csv` by
`experiments/make_tables.py`.


## 1. Setup

Prerequisites: Python ≥ 3.11, a C/C++ toolchain + CMake (llama-cpp-python compiles on install),
~3 GB disk. No GPU and no API key are needed; every model runs locally on CPU.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # ~5-10 min (compiles llama.cpp)
bash scripts/download_models.sh            # Qwen3-0.6B GGUF (397 MB) + all-MiniLM-L6-v2 (91 MB), SHA-checked
```

`download_models.sh` tries HuggingFace first and falls back to mirrors (npm / PyPI) whose bytes are
verified against the official HuggingFace SHA-256.

### Windows

Tested on Windows with Python 3.11. Install [Git for Windows](https://git-scm.com/download/win) (provides Git Bash),
and Visual Studio Build Tools ("Desktop development with C++") + CMake so `llama-cpp-python` can compile.
In **cmd**, from the folder where you want the project (use `-3.12` if that is your Python version):

```bat
git clone https://github.com/AlisaaaFuuu/newsselect-llm.git && cd newsselect-llm && py -3.11 -m venv .venv && call .venv\Scripts\activate && python -m pip install -r requirements.txt && python -m pytest -q && python demo\cli.py --sample
```

Then, in **Git Bash** opened in the `newsselect-llm` folder (downloads the model and starts the demo UI):

```bash
source .venv/Scripts/activate && bash scripts/download_models.sh --demo-only && python -m streamlit run demo/app.py
```

The `.sh` scripts and the commands in section 2 run in Git Bash; replace `python3` with `python`.

## 2. Reproduce the experiments

Processed artifacts are committed under `data/processed/`, so you can skip steps 1–6 and start at step 7.
Step 12 additionally needs the earnings-date file from step 1; to get only that file (~4 MB) instead of the full raw download:

```bash
mkdir -p data/raw && curl -sSfL https://raw.githubusercontent.com/jiaren19/market-data/main/data/_fundamentals.csv -o data/raw/fundamentals.csv
```

To rebuild everything from raw data:

```bash
bash scripts/download_data.sh              # 1. raw news (Yahoo Finance, 2020-23) + daily prices   (~2 min)
python scripts/prepare_data.py             # 2. validate tickers, align to sessions, market panel  (~10 s)
python scripts/embed_articles.py           # 3. MiniLM embeddings of 29.9k articles                (~25 min CPU)
python scripts/build_units.py              # 4. token costs (Qwen tokenizer) + entity relevance    (~20 s)
python scripts/run_teacher.py --n 6000     # 5a. LLM labels, stratified sample                     (~50 min CPU)
python scripts/run_teacher.py --all-between 2022-07-01 2023-12-29   # 5b. direct LLM labels, held-out periods (~2.9 h)
python scripts/train_student.py            # 6. distil LLM -> embedding student (pre-test data only)  (~10 s)
python scripts/run_selection.py            # 7a. every selector x budget x stock-day                 (~1 min)
python experiments/tune_selector.py        # 7b. choose NCS config + fact scope on VALIDATION only   (~5 min)
python scripts/classify_articles.py        # 7c. update / repeat / new-story labels (no returns)      (~2 min)
python scripts/build_brief_inputs.py       # 7d. complete-sentence units for the brief tab           (~3 min)
python scripts/run_selection.py            # 7e. rerun to add the frozen ncs_tuned                   (~1 min)
python scripts/build_features.py --labels student && python scripts/build_features.py --labels teacher                          # 8. features
python experiments/evaluate.py --labels teacher   # 9a. selection quality with direct LLM labels   (~2 min)
python experiments/evaluate.py                    # 9b. + Ridge models (student labels)            (~10 min)
python experiments/extraction_check.py --n 20     # 10. set-level extraction with citations        (~10 min)
python experiments/fact_novelty_check.py          # 11. which novelty carries price information    (~30 s)
python experiments/event_days.py                  # 12. earnings-day subset (EDGAR report dates)    (~2 min)
python experiments/random_seeds.py                # 13. 20-seed Random baseline                     (~10 min)
python experiments/multiple_testing.py            # 14. Holm correction (primary + full families)  (~1 s)
python experiments/cost_benchmark.py              # 15. measured slot scoring vs JSON generation   (~2 min)
python experiments/cost_table.py                  # 16. cost table + cost-quality frontier figure  (~10 s)
python experiments/crawl_time_check.py            # 17. sensitivity: drop articles crawled after the open (~3 min)
python experiments/price_move_check.py            # 17b. sensitivity: drop articles reporting the stock's own move (~10 min)
python experiments/event_independent.py           # 17c. fact-free checks of the event-level brief comparison (~1 min)
python experiments/brief_eval.py --selection      # 18. daily-brief selection measures, all test days (~20 s)
python experiments/brief_eval.py --generate       # 19. cited briefs on 43 sampled days with the LLM   (~30 min)
python experiments/make_figures.py && python experiments/make_tables.py   # figures + LaTeX tables
cp docs/tables/*.tex docs/acm/tables/                                       # final report uses the ACM version
cd docs/acm && pdflatex main && bibtex main && pdflatex main && pdflatex main   # -> docs/acm/main.pdf (= docs/report.pdf)
```

All settings (splits, budgets, feature sets, bootstrap) are in `experiments/config.yaml`.
Timings are for a 2-vCPU Linux VM.

## Methods reported

The main tables compare the proposal baselines (Recency, Relevance, MMR, Random) with one method in
two settings: **NCS** (default weights, fixed before the experiments) and **NCS-val** (the best of 162
configurations on the 2022 H2 validation half-year; semantic novelty, no length penalty). Variants
explored during development (pre-specified NCS-v1, fact-level NCS-fact / NCS-tuned-fact, component
ablations) appear only in the ablation table. For the brief application the selector uses fact-level
novelty (**NCS-fact**), and with complete-sentence inputs **NCS-event** (company facts absent from the
last seven days raise an article's gain; repeats of an already selected event are down-weighted;
constants set by hand).

**Event-level briefs** (rule-defined new company-fact recall: selection / final evidence brief; days
without a new company fact are not scored):

| Calendar sample | Scored / sampled stock-days | MMR | NCS-event |
| --- | ---: | ---: | ---: |
| Stratified (used while designing NCS-event) | 34 / 40 | 72.3% / 72.3% | 89.1% / 89.1% |
| Hold-out sample | 15 / 20 | 82.8% / 82.8% | 88.9% / 88.9% |
| Remaining test stock-days (not used to design it) | 703 / 958 | 77.4% / 77.3% | 88.9% / 88.8% |

The reference facts and the evidence sentences use the same rule for company-linked sentences, so
these recalls measure what NCS-event optimizes, not overall brief quality. On the 958 remaining days the
fact-free checks (`experiments/event_independent.py`) show a tie with MMR on price capture (0.078 vs
0.086) and semantic coverage (0.885 vs 0.883); off-topic tokens, counted on the complete-sentence units
actually read, fall from 26.3% to 24.2% (−2.1 points, 95% CI [−3.0, −1.3]). Most of the gain comes from
the new-fact bonus (bonus only 88.6%, repeat discount only 83.6%).

```bash
python experiments/event_brief_eval.py              # results/event_comparison.csv, event_evidence.jsonl
python experiments/event_brief_eval.py --ablation   # results/event_ablation.csv
python experiments/event_independent.py             # results/event_independent*.csv
```

Files from earlier development rounds (`results/brief_upgrade_paired.csv`,
`results/evidence_comparison.csv`, `results/evidence_briefs.jsonl`) use an earlier fact definition
and are kept only as history. `results/number_attribution_review.csv` holds a single-reviewer check of
20 sampled numeric mentions (shown in the demo; never used by a selector or a metric).

## 3. Run the demo

For the demo alone, the archive includes the processed data, embeddings and historical predictions.
With Conda on macOS, open a terminal in the project folder and run:

```bash
conda create -n newsselect-demo python=3.11 cmake -y
conda activate newsselect-demo
python -m pip install "llama-cpp-python==0.3.38" -r requirements.txt
bash scripts/download_models.sh --demo-only
python -m streamlit run demo/app.py
```

If installation reports a missing C/C++ compiler, install the macOS command line tools with
`xcode-select --install`, then retry the pip command. The demo-only download verifies the
Qwen model (397 MB). Subsequent runs use the local file.

Start with **AMZN / 2023-08-04 / 256 tokens**. Expect **65 candidates / 7,297 tokens**.
Compare the selected articles, then click **Run LLM on selected articles** and **Extract events**.
Open the **Daily brief** tab to compare two selectors' cited briefs (default MMR vs NCS-event); click a
source to see what changed since the closest earlier report. A clear example: **LLY / 2023-04-28 / 256 tokens**.
Days from the evaluation sample show precomputed briefs; **Write both briefs** runs the LLM live.
The article selection and both LLM actions run locally. The displayed rank comes from the stored
historical experiment. To try an empty selection, turn off **Only busy news days** and choose
**AAPL / 2023-01-05 / 128 tokens**. The shortest candidate is 129 tokens. Raise the budget to
256 to resume scoring.

```bash
streamlit run demo/app.py                  # opens http://localhost:8501
# backup, no browser needed:
python demo/cli.py --sample                # the cases in demo/sample_inputs.json
python demo/cli.py --ticker AAPL --date 2023-08-04 --budget 256 --llm
```

In the UI: pick a stock, a 2023 session ("busy news days" lists days where the budget binds) and a
token budget. The page shows the candidate articles, what each method would send to the LLM (with
story coverage, redundancy, novelty, tokens and selection latency), the model's rank for that stock,
and the actual open-to-close return. **Run LLM on selected articles** scores only the selected
articles live (≈0.5 s/article on 2 CPU threads); **Extract events** asks the LLM for a JSON event
list that must cite article numbers, and reports how many citations are valid.

### Daily brief tab

Each column picks one selector: a baseline (Recency, Relevance, MMR, AdaGReS) or ours. With **Use
complete sentences** on, ours is **NCS-event** and the writer can be **Evidence sentences** (quoted,
cited sentences) or **Qwen**; with it off, ours is **NCS-fact** and briefs come from Qwen. Both
columns get the same budget. Good examples at 256 tokens: **LLY / 2023-04-28** and **TSLA /
2023-12-13** (turn off **Only busy news days** if a date is missing). Rebuild the inputs with
`python scripts/build_brief_inputs.py`.

## 4. Tests

```bash
pytest -q                                  # unit + integration + demo smoke tests (115 passed, 3 skipped)
RUN_LLM_TESTS=1 pytest -q                  # also run the 3 live-LLM tests (needs scripts/download_models.sh)
cd prototype && pip install -e . && pytest -q   # tests of the early pilot prototype (separate package)
```

Covers: no-look-ahead session alignment, ticker validation, budget feasibility of every selector,
monotone submodularity of the NCS objective (exhaustive on small pools), the greedy's approximation
guarantee, Rank IC / bootstrap / long-short statistics, citation validation, and a demo smoke test.

## 5. Troubleshooting

| Symptom | Fix |
|---|---|
| `pip install llama-cpp-python` fails | install CMake and a compiler (`xcode-select --install` on macOS, `build-essential cmake` on Linux). On Apple Silicon add `CMAKE_ARGS="-DGGML_METAL=on"` for GPU speed. |
| Demo says "LLM not installed" | run `bash scripts/download_models.sh`; the demo still works with cached labels. |
| LLM is very slow | do not run two CPU-heavy jobs at once; on 2 vCPUs llama.cpp drops from 0.5 s to >6 s per article under contention. |
| `Processed data missing` | run steps 1–4 of section 2, or pull the committed `data/processed/` files. |
| HuggingFace blocked | the download script falls back to verified mirrors automatically. |
| `FileNotFoundError: data/raw/fundamentals.csv` (step 12) | download the earnings-date file with the `curl` line at the top of section 2. |
| Windows: `python3` or `source` not found | use `py -3.11 -m venv .venv`, then `.venv\Scripts\activate` (cmd) or `source .venv/Scripts/activate` (Git Bash); run Python as `python`. |
| Windows: `bash scripts/*.sh` fails in cmd | run the `.sh` scripts in Git Bash (installed with Git for Windows). |
| Windows: `pip install llama-cpp-python` fails | install Visual Studio Build Tools ("Desktop development with C++") and CMake, then retry. |

## 6. Limitations (short)

See `docs/report.pdf` §8. Key ones: a 35-stock universe and one news source (Yahoo Finance via
Common Crawl), a 0.6B LLM (Lopez-Lira & Tang find return predictability needs larger models),
per-article labels distilled from the LLM for scale, and a single held-out year.
