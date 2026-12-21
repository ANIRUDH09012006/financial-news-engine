"""Append local financial CSV batches transactionally, with cross-batch deduplication."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import time
from urllib.parse import urlsplit,urlunsplit

from .ingest import article_id,normalize
from .topics import classify_topic

NEWS_SCHEMA = """CREATE TABLE IF NOT EXISTS incremental_news(
    id TEXT PRIMARY KEY, title TEXT NOT NULL, title_key TEXT UNIQUE NOT NULL,
    body TEXT NOT NULL, url TEXT UNIQUE, published_at TEXT NOT NULL, topic TEXT NOT NULL
)"""


def url_key(value):
    if not value:
        return None
    parts=urlsplit(value)
    if parts.scheme.lower() not in ("http","https") or not parts.netloc:
        raise ValueError("Expected HTTP(S) source URL")
    return urlunsplit((parts.scheme.lower(),parts.netloc.lower(),parts.path.rstrip("/"),parts.query,""))

def insert_record(db, row):
    fields = ('title', 'Article_title', 'url', 'Url', 'published_at', 'Date', 'body', 'Article')
    if any(row.get(key) is not None and not isinstance(row[key], str) for key in fields):
        raise ValueError("Article text fields must be strings")
    title = normalize(row.get("title") or row.get("Article_title"))
    if not title:
        raise ValueError("Missing title")
    url = url_key(normalize(row.get("url") or row.get("Url")))
    stamp = datetime.fromisoformat(
        normalize(row.get("published_at") or row.get("Date")).replace(" UTC", "+00:00"))
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    stamp = stamp.astimezone(timezone.utc).isoformat()
    body = normalize(row.get("body") or row.get("Article"))[:8000]
    topic, _ = classify_topic(title + " " + body)
    result = db.execute("INSERT INTO incremental_news VALUES (?,?,?,?,?,?,?) ON CONFLICT DO NOTHING",
                        (article_id(title, body), title, title.casefold(), body, url, stamp, topic))
    return "appended" if result.rowcount else "duplicates"


def ingest(source:Path,database:Path,limit:int|None=None):
    started=time.perf_counter()
    counters=Counter(read=0,appended=0,duplicates=0,rejected=0)
    if limit is not None and limit<1: raise ValueError("limit must be positive")
    previous=csv.field_size_limit(8_000_000)
    connection=sqlite3.connect(database)
    try:
        with connection, source.open(encoding="utf-8-sig",newline="") as handle:
            connection.execute(NEWS_SCHEMA)
            reader=csv.DictReader(handle)
            headers=reader.fieldnames or []
            if not ({"title","published_at"}<=set(headers) or {"Article_title","Date"}<=set(headers)):
                raise ValueError("CSV needs title/published_at or Article_title/Date")
            for row in reader:
                if limit is not None and counters["read"] >= limit:
                    break
                counters["read"]+=1
                if any(row.get(k) is None for k in headers):
                    counters["rejected"]+=1
                    continue
                try:
                    counters[insert_record(connection, row)]+=1
                except ValueError:
                    counters["rejected"]+=1
                if limit is not None and counters["read"]>=limit:
                    break
            stored=connection.execute("SELECT count(*) FROM incremental_news").fetchone()[0]
    finally:
        csv.field_size_limit(previous)
        connection.close()
    return {**dict(counters),"stored":stored,"seconds":time.perf_counter()-started}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path);p.add_argument("database",type=Path)
    p.add_argument("--limit",type=int)
    a=p.parse_args()
    print(json.dumps(ingest(a.source,a.database,a.limit),indent=2))


if __name__=="__main__":
    main()
