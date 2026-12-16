from __future__ import annotations
import csv, hashlib, re, unicodedata
from pathlib import Path
import pandas as pd

def normalize(value: str | None) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", value or "")).strip()

def article_id(title: str, body: str = "") -> str:
    key = normalize(title).casefold() + "\n" + normalize(body).casefold()
    return hashlib.sha256(key.encode()).hexdigest()

def ingest_csv(path: Path, max_body_chars: int = 8000) -> tuple[list[dict], dict]:
    rows, seen, rejected, duplicates = [], set(), 0, 0
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for source_row, raw in enumerate(csv.DictReader(handle)):
            title = normalize(raw.get("title") or raw.get("Article_title"))
            body = normalize(raw.get("body") or raw.get("Article") or raw.get("article_content"))
            if not title: rejected += 1; continue
            aid = article_id(title, body)
            if aid in seen: duplicates += 1; continue
            seen.add(aid); truncated = len(body) > max_body_chars
            rows.append({"article_id": aid, "source_row": source_row, "title": title, "body": body[:max_body_chars], "truncated": int(truncated), "ticker_hint": raw.get("Stock_symbol"), "text_kind": "full_text" if body else "headline"})
    return rows, {"accepted": len(rows), "rejected": rejected, "duplicates": duplicates}
