from __future__ import annotations
import sqlite3
from pathlib import Path

def connect(path: Path) -> sqlite3.Connection:
    db=sqlite3.connect(path); db.execute("PRAGMA foreign_keys=ON"); db.execute("PRAGMA journal_mode=WAL")
    db.executescript("CREATE TABLE IF NOT EXISTS articles(article_id TEXT PRIMARY KEY,title TEXT NOT NULL,body TEXT,text_kind TEXT NOT NULL,truncated INTEGER,ticker_hint TEXT,source_row INTEGER); CREATE TABLE IF NOT EXISTS predictions(article_id TEXT PRIMARY KEY REFERENCES articles(article_id),topic TEXT,sentiment TEXT); CREATE TABLE IF NOT EXISTS article_entities(article_id TEXT,ticker TEXT,evidence TEXT,method TEXT,PRIMARY KEY(article_id,ticker),FOREIGN KEY(article_id) REFERENCES articles(article_id));")
    return db

def insert_articles(db: sqlite3.Connection, rows: list[dict]) -> None:
    db.executemany("INSERT OR IGNORE INTO articles(article_id,title,body,text_kind,truncated,ticker_hint,source_row) VALUES(?,?,?,?,?,?,?)", [(r['article_id'],r['title'],r['body'],r['text_kind'],r['truncated'],r.get('ticker_hint'),r['source_row']) for r in rows]); db.commit()
