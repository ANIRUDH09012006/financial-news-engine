# Progress tracker

| Gate | State | Evidence |
| --- | --- | --- |
| Offline fixture ingestion and SQLite/alias/topic/sentiment core | PASS | `python -m src.cli fixture` |
| Benchmark regression suite | PASS | Seven tests, including deduplication and SQLite foreign-key checks |
| Public FNSPID ingestion and enrichment | PASS | `metrics.json` and `VALIDATION_REPORT.md` |
| PhraseBank training and external SEntFiN evaluation | PASS | `metrics.json` and `VALIDATION_REPORT.md` |
| CPU FinBERT and classical baseline comparison | PASS | `metrics.json` and `benchmark_results.csv` |
| Independent topic/entity labels and UI smoke test | Deferred | `UPGRADE_BACKLOG.md` |
