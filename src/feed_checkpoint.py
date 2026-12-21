"""Save one authorized provider page and its cursor in the same transaction."""
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
import sqlite3

from .incremental import NEWS_SCHEMA, insert_record
from .provider_retry import ProviderHTTPError, bounded_page_call

CHECKPOINT_SCHEMA = """
CREATE TABLE IF NOT EXISTS feed_checkpoint(
    feed TEXT PRIMARY KEY, cursor TEXT, complete INTEGER NOT NULL
)
"""
ERROR_SCHEMA = """CREATE TABLE IF NOT EXISTS feed_errors(
    feed TEXT NOT NULL, cursor_sha256 TEXT, status INTEGER NOT NULL,
    kind TEXT NOT NULL, observed_at TEXT NOT NULL
)"""


def poll_pages(database, feed, get_page, *, page_limit=10, sleep=None):
    """Run a bounded batch using get_page(cursor) → (list of rows, next cursor).

    The caller supplies an authorized fetch adapter with its own credentials
    and timeout policy. No credentials or provider response bodies are logged.
    """
    if not isinstance(feed, str) or not feed.strip() or len(feed) > 100 or not 1 <= page_limit <= 100:
        raise ValueError('Expected a feed name and a page limit between 1 and 100')
    totals = Counter(pages=0, read=0, appended=0, duplicates=0, rejected=0)
    with closing(sqlite3.connect(database)) as db:
        db.execute(NEWS_SCHEMA)
        db.execute(CHECKPOINT_SCHEMA)
        db.execute(ERROR_SCHEMA)

        def checkpoint():
            return db.execute('SELECT cursor, complete FROM feed_checkpoint WHERE feed=?', (feed,)).fetchone()

        seen = set()
        for _ in range(page_limit):
            state = checkpoint()
            cursor, complete = state or (None, 0)
            if complete:
                break
            try:
                page, retries = bounded_page_call(get_page, cursor, **({'sleep':sleep} if sleep else {}))
            except ProviderHTTPError as error:
                kind = 'retries_exhausted' if error.status == 429 or error.status >= 500 else 'permanent'
                with db:
                    db.execute('INSERT INTO feed_errors VALUES (?,?,?,?,?)',
                               (feed, sha256(cursor.encode()).hexdigest() if cursor else None,
                                error.status, kind, datetime.now(timezone.utc).isoformat()))
                raise
            rows, next_cursor = page
            totals['retries'] += retries
            seen.add(cursor)
            if not isinstance(rows, list) or len(rows) > 5000:
                raise ValueError('Unexpected provider page size')
            if next_cursor is not None and (
                not isinstance(next_cursor, str) or not next_cursor or len(next_cursor) > 2048 or next_cursor in seen
            ):
                raise ValueError('Provider gave an invalid or repeated cursor')
            with db:
                db.execute('BEGIN IMMEDIATE')
                if checkpoint() != state:
                    raise RuntimeError('Another process advanced this feed')
                for row in rows:
                    totals['read'] += 1
                    try:
                        if not isinstance(row, dict):
                            raise ValueError('Expected an article record')
                        totals[insert_record(db, row)] += 1
                    except ValueError:
                        totals['rejected'] += 1
                db.execute("""INSERT INTO feed_checkpoint VALUES (?,?,?)
                    ON CONFLICT(feed) DO UPDATE SET cursor=excluded.cursor, complete=excluded.complete""",
                           (feed, next_cursor, int(next_cursor is None)))
            totals['pages'] += 1
        state = checkpoint()
        return {**totals, 'complete': bool(state and state[1])}
