from __future__ import annotations
import argparse,csv,json
from pathlib import Path
from .ingest import ingest_csv
from .db import connect,insert_articles
from .pipeline import enrich_articles
from .sentiment import train_sentiment,evaluate_sentiment
def fixture(out:Path)->Path:
    out.mkdir(parents=True,exist_ok=True); source=out/'news.csv'
    rows=[('Apple earnings rise','profit grows strongly','positive'),('Apple revenue rises','strong revenue outlook','positive'),('Tesla losses deepen','weak outlook and losses','negative'),('Rates remain high','inflation and fed policy','neutral'),('Merger announced','company acquisition','neutral'),('Shares gain','stock market rally','positive')]
    with source.open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['title','body']); w.writerows((a,b) for a,b,_ in rows)
    articles,stats=ingest_csv(source); db=connect(out/'articles.sqlite'); insert_articles(db,articles)
    model=train_sentiment([a+' '+b for a,b,_ in rows],[y for _,_,y in rows]); metrics=evaluate_sentiment(model,[a+' '+b for a,b,_ in rows],[y for _,_,y in rows]); enriched=enrich_articles(articles,{'AAPL':['Apple'],'TSLA':['Tesla']},model)
    db.executemany('INSERT OR REPLACE INTO predictions(article_id,topic,sentiment) VALUES(?,?,?)',[(e['article_id'],e['topic'],e['sentiment']) for e in enriched]); db.commit()
    payload={'mode':'fixture','ingest':stats,'sentiment':metrics,'enriched_articles':len(enriched)}; (out/'metrics.json').write_text(json.dumps(payload,indent=2)); (out/'report.md').write_text('# Financial News Fixture Report\n\nMeasured fixture ingestion and enrichment only.\n'); return out
def main():
    p=argparse.ArgumentParser(); s=p.add_subparsers(dest='command',required=True); f=s.add_parser('fixture'); f.add_argument('--out',type=Path,default=Path('outputs/runs/fixture')); a=p.parse_args(); print(fixture(a.out))
if __name__=='__main__': main()
