#!/usr/bin/env bash
# Step 0a: download raw news and prices into data/raw/ (about 1.4 GB uncompressed).
#   News  : Yahoo Finance articles 2017-2023, Drinkall et al. (github.com/felixdrinkall/financial-news-dataset)
#   Prices: daily OHLCV from Yahoo Finance mirrored at github.com/jiaren19/market-data
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw
tmp=$(mktemp -d)
echo "[news] cloning felixdrinkall/financial-news-dataset ..."
git clone --depth 1 -q https://github.com/felixdrinkall/financial-news-dataset "$tmp/yfn"
for y in 2020 2021 2022 2023; do
  xz -dc "$tmp/yfn/data/${y}_processed.json.xz" > "data/raw/${y}_processed.json"
done
rm -rf "$tmp"
echo "[prices] downloading daily bars ..."
for t in SPY AAPL MSFT AMZN GOOGL META TSLA NVDA V MA JPM GS BAC WFC C T VZ BA INTC MU NFLX DIS GE WMT ORCL KO \
         PYPL MRNA CVX PFE CRM COST JNJ MRK XOM HD ADBE CSCO QCOM LLY CMCSA AVGO PG UNH AMD; do
  curl -sSf "https://raw.githubusercontent.com/jiaren19/market-data/main/data/${t}.csv" -o "data/raw/px_${t}.csv"
done
curl -sSf "https://raw.githubusercontent.com/jiaren19/market-data/main/data/_fundamentals.csv" -o data/raw/fundamentals.csv  # EDGAR earnings report dates
echo "done: $(ls data/raw | wc -l) files in data/raw"
