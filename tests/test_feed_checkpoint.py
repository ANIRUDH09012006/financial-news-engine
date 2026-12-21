import sqlite3

import pytest

from src.feed_checkpoint import poll_pages


def article(title):
    return {'title': title, 'published_at': '2025-01-01T12:00:00+00:00'}


def test_interrupted_page_resumes_from_last_committed_checkpoint(tmp_path):
    database = tmp_path/'feed.sqlite'
    first, second = article('First quarterly results'), article('Second quarterly results')
    assert poll_pages(database, 'fixture', lambda cursor: ([first], 'page2'), page_limit=1)['appended'] == 1
    with sqlite3.connect(database) as db:
        db.execute("""CREATE TRIGGER require_success BEFORE INSERT ON incremental_news
            WHEN NEW.title='Second quarterly results'
            BEGIN SELECT RAISE(ABORT,'simulated write failure'); END""")

    def page(cursor):
        assert cursor == 'page2'
        return [article('Rolled back with page'), second], None

    with pytest.raises(sqlite3.IntegrityError):
        poll_pages(database, 'fixture', page)
    with sqlite3.connect(database) as db:
        assert db.execute('SELECT count(*) FROM incremental_news').fetchone() == (1,)
        assert db.execute('SELECT cursor FROM feed_checkpoint').fetchone() == ('page2',)
        db.execute('DROP TRIGGER require_success')
    recovered = poll_pages(database, 'fixture', page)
    assert recovered['appended'] == 2 and recovered['complete']
    replay = poll_pages(database, 'fixture', lambda cursor: pytest.fail('completed cursor was fetched'))
    assert replay['appended'] == 0
