"""Join scored news to an explicit exchange calendar and adjusted closes."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
from datetime import date, datetime, timezone
import json
import math
from pathlib import Path
import sqlite3

import numpy as np

SCORES = {'negative': -1, 'neutral': 0, 'positive': 1}


def timestamp(value):
    time = datetime.fromisoformat(value)
    if time.utcoffset() is None:
        raise ValueError('Timestamps must specify their UTC offset')
    return time.astimezone(timezone.utc)


def summarize(rows, calendar, prices):
    """Use the first session closing strictly after publication.

    Compare the prior session's adjusted close to that session's close.
    Missing close prices exclude the observation without extending its horizon.
    """
    sessions = [(date.fromisoformat(row['session_date']), timestamp(row['close_at'])) for row in calendar]
    dates = [day for day, _ in sessions]
    closes = [close for _, close in sessions]
    if len(dates) < 2 or sorted(set(dates)) != dates or sorted(set(closes)) != closes:
        raise ValueError('Calendar needs unique increasing sessions and close times')
    by_key = {}
    for quote in prices:
        key = (quote['ticker'].strip().upper(), date.fromisoformat(quote['session_date']))
        close = float(quote['adjusted_close'])
        if not key[0] or key in by_key or not math.isfinite(close) or close <= 0:
            raise ValueError('Each ticker/session needs one positive finite adjusted close')
        by_key[key] = close

    coverage = Counter()
    grouped = defaultdict(list)
    seen = set()
    for article, ticker, published, sentiment in rows:
        coverage['input_links'] += 1
        ticker = (ticker or '').strip().upper()
        key = (article, ticker)
        if key in seen:
            coverage['duplicate_links'] += 1
            continue
        seen.add(key)
        if not ticker or sentiment not in SCORES:
            coverage['missing_ticker_or_sentiment'] += 1
            continue
        try:
            at = timestamp(published)
        except (TypeError, ValueError):
            coverage['invalid_timestamp'] += 1
            continue
        index = bisect_right(closes, at)
        if index == 0 or index == len(dates):
            coverage['outside_calendar'] += 1
            continue
        before, after = by_key.get((ticker, dates[index-1])), by_key.get((ticker, dates[index]))
        if before is None or after is None:
            coverage['missing_adjacent_close'] += 1
            continue
        change = after / before - 1
        if not math.isfinite(change):
            coverage['invalid_return'] += 1
            continue
        grouped[ticker, dates[index], change].append(SCORES[sentiment])
        coverage['matched_links'] += 1
    per_day = defaultdict(list)
    for (_, day, change), scores in grouped.items():
        per_day[day].append((sum(scores) / len(scores), change))
    blocks = list(per_day.values())

    def corr(values):
        if len(values) < 3:
            return None
        score, change = np.array(values).T
        if not np.ptp(score) or not np.ptp(change):
            return None
        return float(np.corrcoef(score, change)[0, 1])

    point = corr([row for block in blocks for row in block])
    draws = []
    if point is not None and len(blocks) >= 10:
        rng = np.random.default_rng(42)
        for _ in range(1000):
            sampled = [row for idx in rng.integers(0, len(blocks), len(blocks)) for row in blocks[idx]]
            value = corr(sampled)
            if value is not None:
                draws.append(value)
    return {'coverage': dict(coverage), 'issuer_sessions': len(grouped),
            'sessions': len(blocks), 'pearson_r': point,
            'session_bootstrap_interval_95': np.quantile(draws, [.025, .975]).tolist() if draws else None,
            'valid_bootstrap_draws': len(draws),
            'return_window': 'previous close to first scheduled close strictly after publication'}


def run(database, calendar, prices, hint, tickers=()):
    relation = 'articles.ticker_hint' if hint else 'article_entities.ticker'
    join = '' if hint else 'JOIN article_entities USING (article_id)'
    uri = database.resolve().as_uri() + '?mode=ro'
    tickers = sorted({ticker.strip().upper() for ticker in tickers})
    where = f"WHERE UPPER(TRIM({relation})) IN ({','.join('?' for _ in tickers)})" if tickers else ''
    with sqlite3.connect(uri, uri=True) as db, calendar.open(newline='') as cal, prices.open(newline='') as quotes:
        rows = db.execute(f"""
            SELECT article_id, {relation}, published_at, sentiment
            FROM articles JOIN publication USING (article_id)
            JOIN predictions USING (article_id) {join} {where}
            ORDER BY article_id, {relation}
        """, tickers)
        result = summarize(rows, csv.DictReader(cal), csv.DictReader(quotes))
    result['link_source'] = 'source ticker hint' if hint else 'stored entity resolution'
    result['ticker_filter'] = tickers
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('database', type=Path)
    parser.add_argument('calendar', type=Path)
    parser.add_argument('prices', type=Path)
    parser.add_argument('--source-ticker-hints', action='store_true')
    parser.add_argument('--ticker', action='append', default=[])
    args = parser.parse_args()
    print(json.dumps(run(args.database, args.calendar, args.prices, args.source_ticker_hints, args.ticker), indent=2,
                     allow_nan=False))
