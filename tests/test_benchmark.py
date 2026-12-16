import csv
from sklearn.dummy import DummyClassifier

from src.benchmark import classification, deduplicate, independent_labels, run_news
from src.sentiment import SentimentModel


def test_global_dedup_conflict_and_macro_denominator():
    unique, conflicts = deduplicate([("Profit rises!", "positive"), ("PROFIT rises", "negative"), ("Rates hold", "neutral")])
    assert conflicts == 1 and list(unique) == ["rates hold"]
    result = classification(["negative", "neutral", "positive"], ["neutral"] * 3)
    assert result["accuracy"] == 1 / 3
    assert result["macro_recall"] == 1 / 3


def test_independent_only_consistent_headlines(tmp_path):
    data = tmp_path / "labels.csv"
    with data.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Title", "Decisions"])
        writer.writerows([["One", "{'A': 'neutral'}"], ["Two", "{'B': 'positive', 'C': 'negative'}"]])
    labels, dropped, conflicts = independent_labels(data)
    assert labels == {"one": ("One", "neutral")}
    assert dropped == 1 and conflicts == 0


def test_streaming_corpus_counts_and_foreign_keys(tmp_path):
    data = tmp_path / "corpus.csv"
    with data.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Date", "Article_title", "Article", "Url"])
        writer.writerows([
            ["bad date", "discard", "content", "https://example.test/0"],
            ["2024-01-01 10:00:00 UTC", "A headline", "content", "https://example.test/1"],
            ["2024-01-01 10:00:00 UTC", "A HEADLINE", "another body", "https://example.test/2"],
            ["2024-01-01 10:00:00 UTC", "New headline", "alternate headline", "https://example.test/1"],
            ["2024-01-01 10:00:00 UTC", "Headlines only", "", "https://example.test/3"],
        ])
    result = run_news(data, tmp_path, 2, SentimentModel(DummyClassifier().fit(["abc"], ["neutral"]), ["neutral"]))
    assert result["source_rows"] == 5
    assert result["invalid"] == 1 and result["duplicate"] == 2
    assert result["headline"] == result["full_text"] == 1
    assert result["rows_stored_with_predictions"] == 2 and result["foreign_key_violations"] == 0
