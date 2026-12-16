"""Reproduce external sentiment and streaming news benchmarks offline from public inputs."""
from __future__ import annotations

import argparse
import ast
import csv
from datetime import datetime, timezone
import hashlib
import json
import platform
import re
try:
    import resource
except ImportError:  # Windows
    resource = None
from pathlib import Path
import sqlite3
import subprocess
import time
from uuid import uuid4
from zipfile import ZipFile

from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from .db import connect, insert_articles
from .ingest import article_id, normalize
from .pipeline import enrich_articles
from .sentiment import SentimentModel

LABELS = ["negative", "neutral", "positive"]
SEED = 42


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def normalized_key(text: str) -> str:
    return re.sub(r"[^\w]+", " ", normalize(text).casefold()).strip()


def deduplicate(rows):
    groups = {}
    examples = {}
    for text, label in rows:
        key = normalized_key(text)
        if key and label in LABELS:
            groups.setdefault(key, set()).add(label)
            examples.setdefault(key, text)
    return {k: (examples[k], next(iter(v))) for k, v in groups.items() if len(v) == 1}, sum(len(v) > 1 for v in groups.values())


def phrasebank(path: Path):
    with ZipFile(path) as z:
        lines = z.read("FinancialPhraseBank-v1.0/Sentences_75Agree.txt").decode("latin1").splitlines()
    return deduplicate(line.rsplit("@", 1) for line in lines if "@" in line)


def independent_labels(path: Path):
    dropped_mixed = 0
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not {"Title", "Decisions"} <= set(reader.fieldnames or []):
            raise ValueError(f"Expected SEntFiN Title and Decisions; got {reader.fieldnames!r}")
        for row in reader:
            try:
                decisions = ast.literal_eval(row["Decisions"])
                labels = {str(v).lower() for v in decisions.values()}
            except (AttributeError, SyntaxError, TypeError, ValueError):
                dropped_mixed += 1
                continue
            if len(labels) != 1 or not labels <= set(LABELS):
                dropped_mixed += 1
                continue
            rows.append((row["Title"], labels.pop()))
    unique, conflicts = deduplicate(rows)
    return unique, dropped_mixed, conflicts


def classification(gold, pred) -> dict:
    p, r, f, n = precision_recall_fscore_support(gold, pred, labels=LABELS, zero_division=0)
    return {
        "n": len(gold),
        "accuracy": float(accuracy_score(gold, pred)),
        "macro_precision": float(p.mean()),
        "macro_recall": float(r.mean()),
        "macro_f1": float(f.mean()),
        "per_class": {name: {"precision": float(a), "recall": float(b), "f1": float(c), "n": int(d)} for name, a, b, c, d in zip(LABELS, p, r, f, n)},
        "confusion_matrix_gold_rows_pred_columns": confusion_matrix(gold, pred, labels=LABELS).tolist(),
    }


def finbert_predict(texts, model_dir: Path, threads: int):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(threads)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True).eval().to("cpu")
    out = []
    with torch.inference_mode():
        for i in range(0, len(texts), 32):
            tokens = tokenizer(texts[i:i+32], return_tensors="pt", padding=True, truncation=True, max_length=128)
            result = model(**tokens).logits.argmax(dim=1).tolist()
            out.extend(model.config.id2label[k].lower() for k in result)
    if not set(out) <= set(LABELS):
        raise ValueError("FinBERT id2label did not match benchmark labels")
    return out


def run_sentiment(args):
    training, train_conflicts = phrasebank(args.phrasebank)
    independent, excluded_mixed, test_conflicts = independent_labels(args.sentfin)
    # Exclude the broadest PhraseBank release for all models, including FinBERT.
    with ZipFile(args.phrasebank) as z:
        broad = z.read("FinancialPhraseBank-v1.0/Sentences_50Agree.txt").decode("latin1").splitlines()
    training_keys = {normalized_key(line.rsplit("@", 1)[0]) for line in broad if "@" in line}
    exact_overlap = len(training_keys & set(independent))
    # Fixed test seed and exact normalized overlap removal from the whole training source.
    eligible = [independent[k] for k in sorted(set(independent) - training_keys)]
    test = eligible
    if args.test_size and len(eligible) > args.test_size:
        test, _ = train_test_split(eligible, train_size=args.test_size, random_state=SEED, stratify=[x[1] for x in eligible])
    x_train, y_train = map(list, zip(*(training[k] for k in sorted(training))))
    x_test, y_test = map(list, zip(*test))
    models = {
        "majority": DummyClassifier(strategy="most_frequent"),
        "tfidf_cosine_1nn": make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000), KNeighborsClassifier(n_neighbors=1, metric="cosine", algorithm="brute")),
        "tfidf_logistic_regression": make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000), LogisticRegression(C=1, max_iter=1000, random_state=SEED)),
    }
    metrics = {}
    for name, model in models.items():
        start = time.perf_counter()
        model.fit(x_train, y_train)
        fitted = time.perf_counter()
        pred = model.predict(x_test)
        metrics[name] = {**classification(y_test, pred), "fit_seconds": fitted-start, "predict_seconds": time.perf_counter()-fitted}
    if args.finbert:
        start = time.perf_counter()
        pred = finbert_predict(x_test, args.finbert, args.threads)
        metrics["prosus_finbert"] = {**classification(y_test, pred), "load_and_predict_seconds": time.perf_counter()-start}
    return {
        "training_source": "Financial PhraseBank 75% agreement", "train_n": len(training),
        "train_conflicting_normalized_groups_excluded": train_conflicts,
        "test_source": "SEntFiN 1.0, only consistently labeled headlines",
        "test_mixed_or_invalid_excluded_rows": excluded_mixed,
        "test_conflicting_normalized_groups_excluded": test_conflicts,
        "test_exact_normalized_full_phrasebank_overlap_excluded": exact_overlap,
        "eligible_test_n": len(eligible), "test_n": len(test),
        "training_histogram": {k:y_train.count(k) for k in LABELS},
        "test_histogram": {k:y_test.count(k) for k in LABELS},
        "metrics": metrics,
    }, SentimentModel(models["tfidf_logistic_regression"], LABELS)


def run_news(path: Path, out: Path, limit: int, model: SentimentModel):
    start = time.perf_counter()
    counts = dict(source_rows=0, valid=0, invalid=0, duplicate=0, truncated=0, full_text=0, headline=0)
    seen_titles, seen_urls = set(), set()
    rows = []
    db = connect(out / "articles.sqlite")
    db.execute("CREATE TABLE publication(article_id TEXT PRIMARY KEY REFERENCES articles, published_at TEXT NOT NULL, url TEXT)")

    def flush():
        insert_articles(db, rows)
        db.executemany("INSERT INTO publication VALUES (?,?,?)", [(r["article_id"],r["published_at"],r["url"]) for r in rows])
        result = enrich_articles(rows, {}, model)
        db.executemany("INSERT INTO predictions VALUES (?,?,?)", [(r["article_id"],r["topic"],r["sentiment"]) for r in result])
        db.commit()
        rows.clear()

    try:
        with path.open(encoding="utf-8-sig", errors="replace", newline="") as f:
            csv.field_size_limit(8_000_000)
            reader = csv.DictReader(f)
            fields = reader.fieldnames or []
            if not {"Article_title","Date"} <= set(fields):
                raise ValueError(f"Unexpected FNSPID header: {fields!r}")
            for row in reader:
                counts["source_rows"] += 1
                title = normalize(row["Article_title"])
                url = normalize(row.get("Url") or row.get("URL"))
                try:
                    date = datetime.fromisoformat(normalize(row.get("Date")).replace(" UTC", "+00:00"))
                    date = date.replace(tzinfo=timezone.utc) if date.tzinfo is None else date.astimezone(timezone.utc)
                except ValueError:
                    counts["invalid"] += 1
                    continue
                if not title or any(row.get(k) is None for k in fields):
                    counts["invalid"] += 1
                    continue
                title_key = title.casefold()
                if title_key in seen_titles or (url and url in seen_urls):
                    counts["duplicate"] += 1
                    continue
                seen_titles.add(title_key)
                if url:
                    seen_urls.add(url)
                body = normalize(row.get("Article") or row.get("article_content"))
                kind = "full_text" if body and body.casefold() != title.casefold() else "headline"
                if kind == "headline":
                    body = ""
                counts["valid"] += 1
                counts[kind] += 1
                counts["truncated"] += int(len(body) > 8000)
                rows.append(dict(article_id=article_id(title, body), source_row=counts["source_rows"], title=title, body=body[:8000], ticker_hint=row.get("Stock_symbol"), truncated=int(len(body)>8000), text_kind=kind, published_at=date.isoformat(), url=url))
                if len(rows) >= 512 or counts["valid"] == limit:
                    flush()
                if counts["valid"] >= limit:
                    break
            if rows:
                flush()
        stored = db.execute("SELECT count(*) FROM articles JOIN predictions USING(article_id)").fetchone()[0]
        fk_violations = len(db.execute("PRAGMA foreign_key_check").fetchall())
        if stored != counts["valid"] or fk_violations:
            raise RuntimeError("Stored prediction count or foreign-key check failed")
        summary = {kind: {label: n for label,n in db.execute(f"SELECT {kind},count(*) FROM predictions GROUP BY {kind}")} for kind in ("topic","sentiment")}
    finally:
        db.close()
    elapsed = time.perf_counter() - start
    return {**counts,"rows_stored_with_predictions":stored,"foreign_key_violations":fk_violations,
            "target_n":limit,"target_reached":stored == limit,"seconds":elapsed,"records_per_second":stored / elapsed,
            "group_histograms": summary, "column_names": fields}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phrasebank", type=Path, required=True)
    p.add_argument("--sentfin", type=Path, required=True)
    p.add_argument("--news", type=Path)
    p.add_argument("--finbert", type=Path)
    p.add_argument("--out", type=Path, default=Path("outputs/runs") / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:6]))
    p.add_argument("--test-size",type=int,default=1200)
    p.add_argument("--limit",type=int,default=80000)
    p.add_argument("--threads",type=int,choices=range(1,5),default=4)
    args = p.parse_args()
    if args.test_size < 0 or args.limit <= 0:
        p.error("test-size must be nonnegative and limit must be positive")
    args.out.mkdir(parents=True,exist_ok=False)
    with threadpool_limits(limits=args.threads):
        sentiment, model = run_sentiment(args)
        news = run_news(args.news,args.out,args.limit,model) if args.news else None
    inputs = {name:{"path":str(path),"sha256":digest(path)} for name,path in {"phrasebank":args.phrasebank,"sentfin":args.sentfin,"news":args.news}.items() if path}
    if args.finbert:
        inputs["finbert"] = {str(p.name):digest(p) for p in args.finbert.iterdir() if p.is_file()}
    revision = subprocess.run(["git","rev-parse","HEAD"],capture_output=True,text=True,check=False).stdout.strip() or None
    import sklearn
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if resource else None
    result = {"mode":"public_data","seed":SEED,"inputs":inputs,
        "environment":{"platform":platform.platform(),"python":platform.python_version(),"sklearn":sklearn.__version__,"threads":args.threads,"pre_run_git_head":revision,
                       "peak_rss_mib":peak / (1048576 if platform.system()=="Darwin" else 1024) if peak is not None else None},
        "sentiment":sentiment,"corpus":news}
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n",encoding="utf-8")
    print(args.out / "metrics.json", flush=True)


if __name__ == "__main__":
    main()
