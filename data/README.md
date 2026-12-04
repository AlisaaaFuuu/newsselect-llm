# Data

## Sources (both public; rebuilt by `scripts/download_data.sh`)
| Data | Source | Fields we keep |
|---|---|---|
| News, 2020–2023 | Yahoo Finance articles collected from Common Crawl, released by F. Drinkall: github.com/felixdrinkall/financial-news-dataset | title, description, main text, URL, publication time (UTC), crawl time, tagged tickers |
| Daily prices | Yahoo Finance daily bars mirrored at github.com/jiaren19/market-data | unadjusted open/close, adjusted close, volume |

The proposal (following the TA) planned to collect news via APIs and publisher archives, with FNSPID only to fill gaps and
public data as a fallback; the TA later again recommended collected, timestamped news over FNSPID. Collecting from now on cannot
supply 2021–2023 history, so the experiments use **public historical data**: a third-party extraction of Yahoo Finance pages
captured by Common Crawl. We did not crawl these articles ourselves; all cleaning and processing below is ours. The data keep
original text, URLs, identifiers and both publication and collection (crawl) times. A live collector is future work.

## Preprocessing (`scripts/prepare_data.py`, `scripts/build_units.py`)
1. **Ticker validation.** Keep an (article, stock) pair if a company alias is in the title/lead (`primary`, headline-level)
   or appears ≥ 2 times in the body. This removes single-letter-ticker noise (T, C, V) and sidebar boilerplate.
2. **Universe.** Stocks with ≥ 150 validated articles in 2021–2023 → 35 large caps.
3. **Sessions.** An article belongs to the first session whose 09:30 ET open is at or after its publication time.
   Publication precedes crawl time for 99.9% of articles (median lag 52 min).
4. **News unit.** Title + lead (description, else body start), truncated to 160 Qwen tokens; `cost` = its token count.
5. **Relevance / aboutness.** Cosine to the stock's training-period profile; logistic P(about | relevance) fitted on
   training data with `primary` as the label.

## Processed files (committed, `data/processed/`)
See `docs/ARCHITECTURE.md` for the schema. Everything except the LLM labels rebuilds in ~30 min on CPU; LLM labels
(`teacher_scores.parquet`) took ~3.4 CPU-hours and are committed so the evaluation can be reproduced quickly.

## Coverage limits
One source; 2021–2023; large caps only; Yahoo's tagger misses some articles; Common Crawl coverage varies by month
(2021–2023 dense, 2017–2020 sparse, hence not used).
