"""Command-line entry point for checking news data and comparing budgeted selectors."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

from newsalpha.ingestion import load_news, load_stock_prices_archive
from newsalpha.pipeline import evaluate_market_baseline
from newsalpha.selection import METHODS, select_news


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="newsalpha")
    commands = parser.add_subparsers(dest="command", required=True)

    validate = commands.add_parser("validate-news", help="validate a news CSV")
    validate.add_argument("--input", required=True, type=Path)

    select = commands.add_parser("select", help="select candidate news under a token budget")
    select.add_argument("--input", required=True, type=Path)
    select.add_argument("--ticker", required=True)
    select.add_argument("--candidate-start", required=True, help="Inclusive candidate-window start timestamp")
    select.add_argument("--as-of", required=True, help="Timestamp with timezone, e.g. 2024-01-03T09:30:00-05:00")
    select.add_argument("--budget", required=True, type=int)
    select.add_argument("--method", choices=METHODS, required=True)
    select.add_argument("--output", required=True, type=Path)

    evaluate = commands.add_parser(
        "evaluate-baseline", help="score the price-volume baseline on raw and excess Validation returns"
    )
    evaluate.add_argument("--prices", required=True, type=Path, help="stock_prices.zip archive")
    evaluate.add_argument("--tickers", nargs="+", help="defaults to every ticker in the archive")
    evaluate.add_argument("--start-date", help="first usable date, e.g. 2022-10-05")
    evaluate.add_argument("--alpha", type=float, default=1.0)
    evaluate.add_argument("--output", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "evaluate-baseline":
            prices = load_stock_prices_archive(args.prices)
            table = evaluate_market_baseline(prices, args.tickers, args.alpha, args.start_date)
            with pd.option_context("display.width", 200, "display.max_columns", None):
                print(table.round(4).to_string(index=False))
            if args.output is not None:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                table.to_csv(args.output, index=False)
            return 0

        news = load_news(args.input)
        if args.command == "validate-news":
            print(f"Valid news dataset: {len(news)} articles")
            return 0

        start = pd.to_datetime(args.candidate_start, utc=True, errors="coerce")
        cutoff = pd.to_datetime(args.as_of, utc=True, errors="coerce")
        if pd.isna(start) or pd.isna(cutoff) or start >= cutoff:
            raise ValueError("candidate-start and as-of must be valid timestamps with candidate-start before as-of")
        ticker_news = news.loc[news["ticker"].str.casefold() == args.ticker.casefold()]
        historical = ticker_news.loc[ticker_news["published_at"] < start]
        candidates = ticker_news.loc[
            (ticker_news["published_at"] >= start) & (ticker_news["published_at"] <= cutoff)
        ].copy()
        if candidates.empty:
            raise ValueError("No candidate articles fall within the requested ticker and time window")
        selected = select_news(
            candidates,
            args.method,
            args.budget,
            historical_articles=historical,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        selected.to_csv(args.output, index=False)
        tokens_used = int(selected["token_count_used"].sum())
        print(
            f"Selected {len(selected)} articles for {args.ticker}; "
            f"{tokens_used}/{args.budget} tokens; wrote {args.output}"
        )
        return 0
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
