"""Reproducible NSE announcement replay using local NLP and price-only quotes."""
from __future__ import annotations
from collections import Counter
from pathlib import Path
from .alpha_vantage import announcement_returns, fetch_daily_prices
from .ingest import ingest_nse_announcements
from .sentiment import local_lexicon_sentiment
from .topics import classify_topic
from .entities import match_entities

def replay(csv_path: Path, api_key: str, fetcher=fetch_daily_prices, sentiment_predictor=None) -> dict:
    rows, ingestion = ingest_nse_announcements(csv_path)
    texts = [row["title"] + " " + row["body"] for row in rows]
    labels = sentiment_predictor(texts) if sentiment_predictor else [local_lexicon_sentiment(text) for text in texts]
    for row, text, label in zip(rows, texts, labels):
        row["sentiment"] = label
        row["topic"], row["topic_kind"] = classify_topic(text)
        row["entities"] = match_entities(text, {"RELIANCE": ["Reliance", "RELIANCE"]})
    prices, fetched, failed = [], 0, 0
    errors = Counter()
    for ticker in sorted({row["ticker_hint"] for row in rows}):
        try:
            prices.extend(fetcher(ticker + ".BSE", api_key))
            fetched += 1
        except Exception as exc:
            failed += 1
            message = str(exc).casefold()
            errors["rate_limited"] += int("spreading out" in message or "call frequency" in message)
            errors["invalid_or_unavailable_symbol"] += int("invalid api call" in message or "no daily price series" in message)
            if not ("spreading out" in message or "call frequency" in message or "invalid api call" in message or "no daily price series" in message):
                errors["other"] += 1
    returns = announcement_returns(rows, prices)
    return {"ingestion": ingestion, "sentiment_counts": dict(Counter(row["sentiment"] for row in rows)),
            "topic_counts": dict(Counter(row["topic"] for row in rows)),
            "entity_linked": sum(bool(row["entities"]) for row in rows),
            "price_symbols_fetched": fetched, "price_symbols_failed": failed, "provider_error_categories": dict(errors),
            "matched_returns": len(returns),
            "return_mean": sum(row["return"] for row in returns) / len(returns) if returns else None}
