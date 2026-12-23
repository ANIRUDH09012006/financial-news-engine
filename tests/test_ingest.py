from src.ingest import article_id, ingest_csv, ingest_nse_announcements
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
