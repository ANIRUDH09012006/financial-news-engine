from __future__ import annotations
import csv, hashlib, re, unicodedata
from pathlib import Path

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

def ingest_nse_announcements(path: Path, max_body_chars: int = 8000) -> tuple[list[dict], dict]:
    """Normalize an NSE corporate-announcement export without mutating the source."""
    required = {"SYMBOL", "COMPANY NAME", "SUBJECT", "DETAILS", "BROADCAST DATE/TIME", "ATTACHMENT"}
    rows, seen, rejected, duplicates = [], set(), 0, 0
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = set(reader.fieldnames or [])
        if not required.issubset(columns):
            raise ValueError(f"NSE export missing columns: {sorted(required - columns)}")
        for source_row, raw in enumerate(reader):
            symbol = normalize(raw.get("SYMBOL"))
            company = normalize(raw.get("COMPANY NAME"))
            subject = normalize(raw.get("SUBJECT"))
            details = normalize(raw.get("DETAILS"))
            if not symbol or not subject:
                rejected += 1
                continue
            title = f"{company} - {subject}" if company else subject
            aid = article_id(title, details)
            if aid in seen:
                duplicates += 1
                continue
            seen.add(aid)
            truncated = len(details) > max_body_chars
            rows.append({
                "article_id": aid, "source_row": source_row, "title": title,
                "body": details[:max_body_chars], "truncated": int(truncated),
                "ticker_hint": symbol, "company_name": company,
                "published_at": normalize(raw.get("BROADCAST DATE/TIME")),
                "source": "NSE corporate announcement",
                "url": normalize(raw.get("ATTACHMENT")),
                "text_kind": "announcement_details" if details else "announcement_headline",
            })
    return rows, {"accepted": len(rows), "rejected": rejected, "duplicates": duplicates, "source": "NSE corporate announcement"}
