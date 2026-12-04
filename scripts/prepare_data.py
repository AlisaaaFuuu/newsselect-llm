"""Step 1: build the article table and the market panel.

Usage: python scripts/prepare_data.py
Outputs: data/processed/{articles,market}.parquet, results/data_stats.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from newsselect import data  # noqa: E402
from newsselect.config import ALIASES, MIN_ARTICLES_FOR_UNIVERSE, RESULTS  # noqa: E402


def main() -> None:
    news = data.load_raw_news()
    print("validated (article, ticker) rows:", len(news))
    lag_h = (news["downloaded"] - news["published"]).dt.total_seconds() / 3600
    prices = data.load_prices(["SPY", *ALIASES])
    cal = data.trading_calendar(prices)
    arts = data.assign_sessions(news, cal)

    study = arts[(arts.session >= "2021-01-01") & (arts.session <= "2023-12-31")]
    counts = study.groupby("ticker").size().sort_values(ascending=False)
    universe = counts[counts >= MIN_ARTICLES_FOR_UNIVERSE].index.tolist()
    print("universe:", len(universe), universe)

    # keep 2020-12 onwards so the 7-day novelty history exists on day one
    arts = arts[arts.ticker.isin(universe) & (arts.session >= "2020-12-01")].copy()
    arts = arts.sort_values(["ticker", "published"]).reset_index(drop=True)
    arts["text"] = arts["title"] + ". " + arts["lead"]
    # one id per unique article text (shared across tickers for embeddings)
    arts["doc_id"] = pd.factorize(arts["url"])[0]
    arts["art_id"] = range(len(arts))
    data.save(arts, "articles")

    mkt = data.market_panel(prices[prices.ticker.isin(["SPY", *universe])])
    mkt = mkt[mkt.ticker.isin(universe)]
    data.save(mkt, "market")

    per_day = study[study.ticker.isin(universe)].groupby(["ticker", "session"]).size()
    stats = dict(
        n_rows_validated=int(len(news)),
        publish_to_crawl_lag_hours=dict(
            p01=float(lag_h.quantile(0.01)), median=float(lag_h.median()), share_negative=float((lag_h < 0).mean())
        ),
        universe=universe,
        articles_per_ticker_2021_2023={k: int(v) for k, v in counts[universe].items()},
        n_articles_study=int(study.ticker.isin(universe).sum()),
        n_unique_docs_study=int(study.loc[study.ticker.isin(universe), "url"].nunique()),
        candidates_per_stock_day=dict(
            mean=float(per_day.mean()), median=float(per_day.median()), p90=float(per_day.quantile(0.9)), max=int(per_day.max())
        ),
        n_stock_days_with_news=int(len(per_day)),
    )
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "data_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: v for k, v in stats.items() if k != "articles_per_ticker_2021_2023"}, indent=2))


if __name__ == "__main__":
    main()
