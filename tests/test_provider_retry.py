import sqlite3

import pytest

from src.feed_checkpoint import poll_pages
from src.provider_retry import ProviderHTTPError, retry_delay


def article(title):
    return {'title':title, 'published_at':'2025-01-01T12:00:00+00:00'}


def test_rate_limit_waits_for_retry_after_then_commits(tmp_path):
    database = tmp_path/'feed.sqlite'
    waits, calls = [], []

    def page(cursor):
        calls.append(cursor)
        if len(calls) == 1:
            raise ProviderHTTPError(429, '2')
        return [article('Quarterly results')], None

    result = poll_pages(database, 'fixture', page, sleep=waits.append)
    assert calls == [None, None] and waits == [2.0]
    assert result['retries'] == 1 and result['appended'] == 1 and result['complete']
    assert retry_delay('999', 1) == 60.0


def test_permanent_status_records_metadata_without_advancing_cursor(tmp_path):
    database = tmp_path/'feed.sqlite'
    with pytest.raises(ProviderHTTPError):
        poll_pages(database, 'fixture', lambda cursor: (_ for _ in ()).throw(ProviderHTTPError(403)))
    with sqlite3.connect(database) as db:
        assert db.execute('SELECT status,kind,cursor_sha256 FROM feed_errors').fetchall() == [(403,'permanent',None)]
        assert db.execute('SELECT COUNT(*) FROM feed_checkpoint').fetchone() == (0,)
    assert poll_pages(database, 'fixture', lambda cursor: ([article('Recovered')],None))['appended'] == 1


def test_retry_exhaustion_is_bounded_and_recorded(tmp_path):
    database = tmp_path/'feed.sqlite'
    waits, calls = [], []

    def unavailable(cursor):
        calls.append(cursor)
        raise ProviderHTTPError(503)

    with pytest.raises(ProviderHTTPError):
        poll_pages(database, 'fixture', unavailable, sleep=waits.append)
    assert calls == [None]*3 and waits == [1.0, 2.0]
    with sqlite3.connect(database) as db:
        assert db.execute('SELECT status,kind FROM feed_errors').fetchall() == [(503,'retries_exhausted')]
