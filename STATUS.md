# Progress tracker

| Gate | State | Evidence |
| --- | --- | --- |
| Offline fixture ingestion and SQLite/alias/topic/sentiment core | PASS | `python -m src.cli fixture` |
| Benchmark regression suite | PASS | Seven tests, including deduplication and SQLite foreign-key checks |
| Public FNSPID ingestion and enrichment | PASS | `metrics.json` and `VALIDATION_REPORT.md` |
| PhraseBank training and external SEntFiN evaluation | PASS | `metrics.json` and `VALIDATION_REPORT.md` |
| CPU FinBERT and classical baseline comparison | PASS | `metrics.json` and `benchmark_results.csv` |
| Independent topic/entity labels and UI smoke test | Deferred | `UPGRADE_BACKLOG.md` |

| Advanced FinEntity span and known-target sentiment | PASS | 194 held-out paragraphs; see JSON/report |
| English MultiFin topic classifier | PASS | 386 held-out headlines; see JSON/report |
| Incremental replay + dashboard | PASS | 15,000 FNSPID source rows and Streamlit AppTest |

| FAISS exact index and retrieval metric regression checks | PASS | Included in 11 tests; public data benchmark separate |
| Public BEIR FiQA semantic retrieval | PASS | 100 held-out questions, 2,777 candidate documents |
| CPU FinBERT target-sentiment adaptation | PASS | Two epochs; fixed comparison on 407 held-out FinEntity mentions |
| Local LangChain FLAN generation | PASS (execution and measured evaluation) | Independent 30-question FinanceBench evidence-pool comparison |

Fresh Windows verification (Python 3.12.10): `.venv/Scripts/python.exe -m pytest -q` -> 18 passed, 2 skipped. Remaining company-ID labeling, live provider, and larger filing-corpus work remains externally dependent.

Backlog implementation: `src/company_eval.py` now preserves predicted Unicode offsets, resolves only unique aliases, keeps ambiguous/unknown companies unresolved, and scores exact document/span/company/polarity tuples. Focused tests: 5 passed, 2 skipped. Full suite: 20 passed, 2 skipped.

NSE announcement adapter: `src/ingest.py::ingest_nse_announcements` maps the public NSE corporate-announcement CSV schema to auditable article records with symbol, company, timestamp, details, and attachment URL. Replay of the supplied 23-Dec-2026 export: 20 accepted, 0 rejected, 0 duplicates, 19 unique symbols. The raw CSV remains outside Git. Verification: `.venv\\Scripts\\python.exe -m pytest -q` -> 21 passed, 2 skipped.
