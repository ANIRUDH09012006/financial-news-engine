"""Small Alpha Vantage price-only client. Sentiment is computed locally."""
from __future__ import annotations
import json
from datetime import date
from urllib.parse import urlencode
from urllib.request import urlopen
from datetime import datetime

def fetch_daily_prices(symbol: str, api_key: str, timeout: int = 30) -> list[dict]:
    if not symbol.strip() or not api_key.strip():
        raise ValueError("symbol and api_key are required")
    query = urlencode({"function": "TIME_SERIES_DAILY", "symbol": symbol.strip().upper(), "outputsize": "compact", "apikey": api_key.strip()})
    with urlopen("https://www.alphavantage.co/query?" + query, timeout=timeout) as response:
        payload = json.load(response)
    if payload.get("Information") or payload.get("Error Message"):
        raise RuntimeError(payload.get("Information") or payload.get("Error Message"))
    series = payload.get("Time Series (Daily)")
    if not isinstance(series, dict):
        raise RuntimeError("Alpha Vantage response has no daily price series")
    return [{"ticker": symbol.strip().upper(), "session_date": day, "adjusted_close": float(values["4. close"])}
            for day, values in sorted(series.items()) if _valid_date(day)]

def _valid_date(value: str) -> bool:
    try:
        date.fromisoformat(value)
        return True
    except ValueError:
        return False

def announcement_returns(announcements: list[dict], prices: list[dict]) -> list[dict]:
    """Join local announcement sentiment to the next available close-to-close return."""
    by_ticker = {}
    for quote in prices:
        ticker = quote["ticker"].upper().split(".", 1)[0]
        by_ticker.setdefault(ticker, {})[quote["session_date"]] = quote["adjusted_close"]
    output = []
    for row in announcements:
        ticker = row.get("ticker_hint", "").upper()
        published = datetime.strptime(row["published_at"], "%d-%b-%Y %H:%M:%S").date()
        sessions = sorted(day for day in by_ticker.get(ticker, {}) if date.fromisoformat(day) > published)
        if not sessions:
            continue
        after = sessions[0]
        prior = [day for day in by_ticker[ticker] if day < after]
        if not prior:
            continue
        before = max(prior)
        output.append({"article_id": row["article_id"], "ticker": ticker, "before": before,
                       "after": after, "return": by_ticker[ticker][after] / by_ticker[ticker][before] - 1,
                       "sentiment": row.get("sentiment")})
    return output
