import pytest
from src.ingest import article_id, ingest_csv, ingest_nse_announcements
from src.alpha_vantage import announcement_returns, fetch_daily_prices
from src.indian_replay import replay
def test_ingest_deduplicates_and_truncates(tmp_path):
    p=tmp_path/'news.csv'; p.write_text('title,body\n"AAPL earnings",profit\n"AAPL earnings",profit\n"B",123456789\n')
    rows, stats=ingest_csv(p, 3)
    assert len(rows)==2 and stats['duplicates']==1 and rows[-1]['truncated']==1
    assert article_id('A','B') == article_id('A','B')

def test_ingest_nse_announcements_maps_auditable_fields(tmp_path):
    p = tmp_path / 'nse.csv'
    p.write_text('SYMBOL,COMPANY NAME,SUBJECT,DETAILS,BROADCAST DATE/TIME,ATTACHMENT\n'
                 'ABC,ABC Ltd,Updates,Disclosure text,23-Dec-2026 10:00:00,https://example.test/a.pdf\n', encoding='utf-8')
    rows, stats = ingest_nse_announcements(p)
    assert stats['accepted'] == 1
    assert rows[0]['ticker_hint'] == 'ABC'
    assert rows[0]['source'] == 'NSE corporate announcement'
    assert rows[0]['url'].endswith('.pdf')

def test_alpha_vantage_rejects_missing_credentials():
    with pytest.raises(ValueError):
        fetch_daily_prices('', 'key')

def test_announcement_returns_uses_next_available_session():
    rows = [{'article_id': 'a', 'ticker_hint': 'ABC', 'published_at': '23-Dec-2026 10:00:00', 'sentiment': 'positive'}]
    prices = [{'ticker': 'ABC', 'session_date': '2026-12-22', 'adjusted_close': 100},
              {'ticker': 'ABC', 'session_date': '2026-12-24', 'adjusted_close': 110}]
    result = announcement_returns(rows, prices)
    assert result[0]['after'] == '2026-12-24' and result[0]['return'] == pytest.approx(0.1)

def test_indian_replay_uses_local_sentiment_and_isolates_provider_errors(tmp_path):
    p = tmp_path / 'nse.csv'
    p.write_text('SYMBOL,COMPANY NAME,SUBJECT,DETAILS,BROADCAST DATE/TIME,ATTACHMENT\n'
                 'ABC,ABC Ltd,Updates,Profit growth,23-Dec-2026 10:00:00,https://example.test/a.pdf\n'
                 'BAD,Bad Ltd,Updates,Warning issued,23-Dec-2026 10:00:00,https://example.test/b.pdf\n', encoding='utf-8')
    def fake_fetch(symbol, key):
        if symbol.startswith('BAD'):
            raise RuntimeError('provider failure')
        return [{'ticker': 'ABC.BSE', 'session_date': '2026-12-22', 'adjusted_close': 100},
                {'ticker': 'ABC.BSE', 'session_date': '2026-12-24', 'adjusted_close': 110}]
    result = replay(p, 'secret', fake_fetch)
    assert result['sentiment_counts'] == {'positive': 1, 'negative': 1}
    assert result['entity_linked'] == 0
    assert result['price_symbols_fetched'] == 1 and result['price_symbols_failed'] == 1
    assert result['matched_returns'] == 1
