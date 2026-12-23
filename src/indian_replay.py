"""Reproducible NSE announcement replay using local NLP and price-only quotes."""
from __future__ import annotations
from collections import Counter
from pathlib import Path
from .alpha_vantage import announcement_returns, fetch_daily_prices
from .ingest import ingest_nse_announcements
from .sentiment import local_lexicon_sentiment

def replay(csv_path: Path, api_key: str, fetcher=fetch_daily_prices) -> dict:
    rows, ingestion = ingest_nse_announcements(csv_path)
    for row in rows:
        row["sentiment"] = local_lexicon_sentiment(row["title"] + " " + row["body"])
    prices, fetched, failed = [], 0, 0
    for ticker in sorted({row["ticker_hint"] for row in rows}):
        try:
            prices.extend(fetcher(ticker + ".BSE", api_key))
            fetched += 1
        except Exception:
            failed += 1
    returns = announcement_returns(rows, prices)
    return {"ingestion": ingestion, "sentiment_counts": dict(Counter(row["sentiment"] for row in rows)),
            "price_symbols_fetched": fetched, "price_symbols_failed": failed,
            "matched_returns": len(returns),
            "return_mean": sum(row["return"] for row in returns) / len(returns) if returns else None}
