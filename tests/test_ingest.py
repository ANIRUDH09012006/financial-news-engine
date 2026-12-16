from src.ingest import article_id, ingest_csv
def test_ingest_deduplicates_and_truncates(tmp_path):
    p=tmp_path/'news.csv'; p.write_text('title,body\n"AAPL earnings",profit\n"AAPL earnings",profit\n"B",123456789\n')
    rows, stats=ingest_csv(p, 3)
    assert len(rows)==2 and stats['duplicates']==1 and rows[-1]['truncated']==1
    assert article_id('A','B') == article_id('A','B')
