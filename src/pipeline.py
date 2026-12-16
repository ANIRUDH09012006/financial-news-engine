from __future__ import annotations
from .entities import match_entities
from .topics import classify_topic
from .sentiment import SentimentModel

def enrich_articles(rows: list[dict], aliases: dict[str,list[str]], sentiment: SentimentModel | None = None) -> list[dict]:
    texts=[r['title']+' '+r.get('body','') for r in rows]
    predictions=sentiment.pipeline.predict(texts) if sentiment else [None]*len(rows)
    out=[]
    for row, text, pred in zip(rows,texts,predictions):
        topic, kind=classify_topic(text)
        out.append({"article_id":row['article_id'],"topic":topic,"topic_confidence_kind":kind,"sentiment":pred,"entities":match_entities(text,aliases)})
    return out
