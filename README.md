# Financial News Intelligence Engine
**Implementation specification v1.0 · Project 02 · repository: financial-news-engine**

> [Advanced: FinEntity, MultiFin, incremental SQLite and dashboard](ADVANCED_REPRODUCTION.md).

> Latest reproducible public-data benchmark: see [validation report](VALIDATION_REPORT.md), [machine-readable metrics](metrics.json), and [CV evidence](CV_POINTERS.md). The build specification below remains as design context.

> Coding model: implement the defined pipeline, not a stock-price predictor or paid LLM wrapper. This is a build specification, not an already measured result.

## 1. Mind map and aim

```text
Public financial news snapshot → streaming ingestion → normalized deduped records
  ├─ company extraction → ticker alias matching → evidence spans
  ├─ topic classification → transparent financial topic rules
  └─ sentiment classification → TF-IDF + logistic regression
          └─ optional local FinBERT comparison/on-demand inference
  → SQLite storage → aggregation → local dashboard
  → separate labeled evaluations + throughput → evidence report
```

Financial analysts must process large volumes of unstructured news. Convert headlines or articles into structured company, topic and sentiment records. This is an independent replication inspired by CV Pack p.207, which reported 86% average precision and 80,000+ news items using NLTK/GloVe. Its exact dataset, averaging rule, commercial deployment, and evaluation are unavailable. Our target is >=80,000 distinct real news records processed and independently measured task-specific precision. Do not conflate macro precision with PR average precision or report the original 86% as achieved. No investment recommendation, trading strategy, or actual stock prediction.

## Execution contract for the coding agent (read before writing code)

You are the implementer, not the architect. Follow project-specific settings when they differ from a shared default. At the beginning of each coding session, inspect existing files and STATUS.md; preserve working code, run the next outstanding gate, and write all required source files rather than returning pseudocode. Use the exact public interfaces and artifacts listed below; if a spec requires a minor implementation detail not explicitly named, choose the simplest deterministic implementation that satisfies its tests and document the decision. Treat this document as the authoritative task specification. Implement the required MVP in the stated order. Do not silently change the dataset, split, metric, algorithm, requirements, or deliverable format. If a required source is inaccessible, implement and test the offline fixtures, mark the real-data stage BLOCKED, provide the exact acquisition instruction, and do not invent results. Do not ask for decisions already fixed here. Ask only for unavailable inputs, permission, or an incompatibility that cannot be resolved safely. Optional features are not release blockers and must not delay the core pipeline.

### Global constraints and engineering conventions

- Target a normal Windows 10/11 or Linux laptop, Python 3.11 (64-bit), CPU only, 4+ logical cores, approximately 8 GB RAM; C++ project uses C++17. No billing, credits, keys, commercial API, mandatory GPU, cloud deployment, or paid service. Internet is needed once for public data/dependency/model downloads; all subsequent processing works locally. Manual download is acceptable. Respect source licenses, attribution, and terms; no secret keys, scraped paywalls, or private company data.
- Default project directory is the exact slug in this spec. Each project is independently runnable, with its own virtual environment and Git repository. Never depend on another project being installed. Path handling with pathlib or std::filesystem; relative to repo root, not a hard-coded user's home path. UTF-8. On Windows execute commands in PowerShell; use quoted paths and python -m forms. Avoid admin privileges.
- Data policy: raw sources are immutable. Write derived data to data/processed or outputs only; gitignore .venv, raw/cache data, models/weights, generated large files, .env, and personal details. Keep compact fixtures, source manifest, code, config, tests, small example outputs. Do not redistribute third-party data/models unless license permits. No real personally identifying healthcare or customer data. Do not upload input data externally.
- Reproducibility: seed 42 unless stated otherwise. Store model parameters, row counts at every filter, data split definitions, SHA-256 inputs, code revision (or unknown), OS, CPU, RAM if known, dependency versions and wall-clock measurements. Save every run in outputs/runs/<run_id>/, with run_id UTC YYYYMMDDTHHMMSSZ plus a unique suffix. Do not overwrite prior run. JSON must be valid (no NaN/Infinity; use null). CSV headers stable. Numeric metrics include units and denominator.
- For Python use explicit typing of public functions, docstrings with inputs/outputs, logging, clear user-facing error and nonzero exit status on invalid data, bounded memory, zero silent exception handlers. Keep business logic out of UI; UI invokes functions or reads verified artifacts. All dependency installs stay in .venv. Commit requirements.txt (initial tested version set listed per project) and create requirements-lock.txt using python -m pip freeze after a working installation. If a compatible patch is needed, record the reason in CHANGELOG.md; don't silently change library algorithms.
- CPU default max four workers; avoid concurrent model jobs and oversubscription. Set OMP_NUM_THREADS=4, OPENBLAS_NUM_THREADS=4, MKL_NUM_THREADS=4 before importing numeric packages if applicable (or use threadpoolctl); offer --threads 1..4. Free disk check before large download; no unlimited retries, huge model downloads or full-corpus RAM loading. Record actual resource usage/time; estimates are not claims.
- Every stage writes explicit artifacts. Validate schemas, ranges, foreign keys/duplicate rules where applicable; don't mix fixtures with real-data outputs. A test fixture may demonstrate logic only, never a CV-scale outcome. Distinguish run modes fixture, public_data, and synthetic_benchmark in run metadata and UI.
- For ML fit all preprocessing, feature selection, thresholds, scalers and models using training data only; validation selects configuration; test is held out, never used to optimize. Deduplicate or group BEFORE splitting where indicated. Report both successes and failures. Never tune data, labels, cherry-pick subsets or change the definition of a target to hit a CV number. Report realistic performance with baseline and uncertainty/limitations. No real-world operational cost or user-adoption claims from simulation.
- Use small numbered commits or progress checklist after each gate. Keep STATUS.md updated: phase, PASS/FAIL/BLOCKED, command run, output file, issue, next step. No placeholder code, unimplemented TODO in mandatory paths, fabricated log output, or claiming a test ran when it did not. A blocked data download does not excuse missing fixture tests.

### Standard report contract

Create outputs/runs/<run_id>/manifest.json with at least:
```json
{"run_id":"20261216T120000Z-a1","project":"PROJECT_SLUG","mode":"fixture","seed":42,"started_at_utc":"2026-12-16T12:00:00Z","sources":[{"path":"data/raw/input.csv","sha256":"<computed>","rows":null,"url":"<source>","license":"<verified or unknown>"}],"config":{},"environment":{"python_or_compiler":"<actual>","platform":"<actual>","cpu":"<actual>","threads":4},"status":"PASS|FAIL|BLOCKED"}
```
Create metrics.json, report.md, and any project-specific tables/charts. metrics.json includes actual numeric metrics, metric definition, baseline, sample sizes, split/mode, and whether benchmark target was met (true/false/null). report.md summarizes scope, method, preprocessing, metrics/baselines, checks, failure cases, hardware, elapsed time and limitations, with source attribution. cv_evidence.md includes one to three one-line XYZ bullets (Accomplished X, measured by Y, by doing Z), matched to artifact/metric keys. Only produce achievement language for successfully measured independent runs; otherwise mark as TARGET / NOT YET VERIFIED. The original CV numbers are reference benchmarks only. Do not assert a prior internship, organization deployment or savings.

### Mandatory completion sequence

1. Create repository tree, README with setup/commands, config, .gitignore, STATUS.md, small deterministic fixtures; implement testable modules before UI.
2. Write tests for normal + edge cases before/alongside module implementation; run fixture tests and fix regressions.
3. Implement data adapter and schema checks; acquire real public data where required, generate manifest, validate counts. If source absent, continue fixture development but mark the corresponding experiment blocked.
4. Implement reference/baseline then improved approach; run verification gate; save raw metrics and charts.
5. Connect UI only to tested interfaces; test empty input/error states, restart persistence, and sample workflow. No UI hard-coded figures.
6. Run complete command suite from clean checkout/environment; generate results and evidence; report exact commands, failures, and limitations. No success claim based solely on compiling or model fit.

**Python setup** (omit for C++): `python -m venv .venv`; Windows PowerShell `.\.venv\Scripts\Activate.ps1` or run `.\.venv\Scripts\python.exe` directly; Linux/macOS `source .venv/bin/activate`; `python -m pip install -r requirements.txt`; `python -m pytest -q`. UI via `python -m streamlit run app.py --server.address 127.0.0.1`. Do not expose the local server publicly.



## 2. Chosen stack and integration

Python 3.11; pandas==2.2.3, numpy==1.26.4, scipy==1.13.1, scikit-learn==1.5.2, joblib==1.4.2, requests==2.32.3, streamlit==1.40.2, plotly==5.24.1, pytest==8.3.4. sqlite3, csv, hashlib, unicodedata, re, pathlib are stdlib. TF-IDF and logistic model are the main batch inference path. Do not require torch or network during inference. Optional extra requirements-finbert.txt: torch==2.5.1 (CPU wheel), transformers==4.46.3, safetensors==0.4.5. Optional extra downloaded only explicitly; CPU FinBERT can be slower and applies only to sampled comparisons and on-demand articles. Use exact same cleaned text with model-specific tokenization, label mapping from model.config.id2label. Keep main app fully functional without extras. Do not use proprietary APIs, requests to a news API or scraping, Selenium, vector DB, or agent frameworks.

## 3. Data sources, import instructions and schema

A. Corpus: [FNSPID repository](https://github.com/zGeneral/fnspid), [paper](https://arxiv.org/abs/2402.06698), [news CSV](https://huggingface.co/datasets/Zihan1004/FNSPID/resolve/main/Stock_news/nasdaq_exteral_data.csv). Large file; **do not download entire archive by default**. Use requests.get(stream=True,timeout=(10,60)) with bounded 3 retries, decode response.raw using io.TextIOWrapper after setting decode_content=True, feed csv.DictReader (newline handling), process rows sequentially. Stop after 80,000 distinct valid records, 1 GiB read budget, or 20 minutes; report coverage/nonrepresentative first-valid-record sampling. If file schema different, print exact header, require explicit column mapping; do not guess silently. Manual alternative: download/extract a lawful subset to data/raw/news.csv. Source may include headlines and article text; record text_kind per row; cannot claim full-text article count if only titles. Hash bytes of saved subset. Respect license/source usage and preserve links, no redistribution of full-text unless allowed.

Canonical news fields: article_id (sha256 of normalized headline + normalized body if available; dedup normalized title globally for primary dataset), source_row, published_at (UTC ISO), ticker_hint (source Stock_symbol; nullable and NEVER used by extractor at inference), title, body (nullable), url (nullable), source, text_kind (headline or full_text), content_hash. Map source aliases case-insensitively by explicit config: date/Date -> published_at; Article_title/title -> title; Stock_symbol -> ticker_hint; Article/article_content/body -> body when present; Url/url -> url. Save exact mapping. Require nonempty title, parsable date; reject malformed rows to counts/reason logs, do not save private information. Unicode NFKC, strip, collapse whitespace, casefold for dedup only, not model input. Keep dates including time when present. Body limit 8,000 characters per item for inference; always keep original title. Cap stored body 8,000 chars and label truncation. Use digest and normalized title keys, skip duplicates (record counts); no fake filling to 80k.

B. Sentiment training/evaluation: [Financial PhraseBank](https://huggingface.co/datasets/takala/financial_phrasebank), originating Malo et al. Prefer original text or exported CSV of sentences_75agree (do not merge nested agreement subsets). Require manual download if dataset script unsupported, or use dataset page export. Read license (research/noncommercial restrictions may apply); local educational use only where permitted. Convert to data/raw/sentiment.csv, fields text,label with label in {negative,neutral,positive}; if raw lines use last @ as separator, reject unknown labels. No pseudo-labels as gold. Normalize text and group duplicate text before stratified train/validation/test 60/20/20 (group-duplicates together; conflicting labels quarantine). Save splits. PhraseBank is sentence sentiment; not proof of individual company sentiment or full-article accuracy.

C. Company aliases: use [SEC company tickers](https://www.sec.gov/files/company_tickers.json) as optional snapshot, manually downloaded following SEC access rules; normalize to data/raw/companies.csv, columns ticker,company_name,aliases (pipe separated, reviewed). For an offline fixture use 10 hand-written fictitious or real alias examples not represented as actual results. For real run require reviewed ticker mapping (at least all covered ticker universe or explicitly report how many covered). Remove indiscriminate short/common-word aliases (e.g. standalone A, IT, ON). Match case-sensitive dollar-prefixed ticker or uppercase ticker with boundary, full company names with casefold boundary; ambiguous aliases map to no result unless resolved by unique full name nearby. Do not feed source ticker_hint as model feature.

D. Gold sets: independent evaluation of company and topic modules requires human-reviewed data/raw/news_gold.csv, one row per article_id with entities (pipe-separated ticker or NONE), topic (one taxonomy class below), reviewer_id/annotation_date. Export 300 randomly sampled held-out records (seed 42, stratify by predicted topic/ticker when feasible; report strata, do not optimize thresholds on this set). User annotates from visible article text, not predictions. Optional [FinEntity](https://github.com/yixuantt/FinEntity) is a public entity-span and entity-level sentiment benchmark, useful for an optional separate evaluation adapter; do not assume its entities are exclusively stock tickers. Manual gold not required for building UI/processing; mark entity/topic precision and combined target BLOCKED until gold complete. Supply annotation sheet WITHOUT predictions/hints. Record disagreements and adjudication, ambiguous topic as OTHER; unique article aliases annotation guide (company explicitly mentioned, not inferred from source tag).

Fixture: 30 example headlines with known aliases/events/polarities and 60 short sentiment strings across classes (clearly fake) plus expected parsing, annotations and repeated titles. Test model only on fixture for execution, no performance claim.

## 4. Files and config

```text
financial-news-engine/
  README.md STATUS.md requirements.txt requirements-finbert.txt config.json
  data/raw/ data/processed/ tests/fixtures/ models/
  src/__init__.py
  src/ingest.py        # streaming reader, normalize, dedup; CLI data adapters
  src/db.py            # SQLite schema, parameterized batch writes
  src/entities.py      # alias dictionary matcher with evidence
  src/topics.py        # taxonomy/rule classifier
  src/sentiment.py     # train, predict, baseline, optional FinBERT
  src/evaluation.py    # separate labeled metrics and gold export
  src/pipeline.py      # batched corpus enrichment
  src/report.py src/cli.py
  app.py docs/annotation_guide.md docs/theory.md
  tests/test_ingest.py test_entities.py test_topics.py test_sentiment.py
  tests/test_db.py test_pipeline.py test_evaluation.py
  outputs/runs/<id>/
```

config.json:
```json
{"seed":42,"target_records":80000,"max_read_bytes":1073741824,"max_ingest_minutes":20,"batch_size":512,"max_body_chars":8000,"max_features":50000,"ngrams":[1,2],"min_df":2,"sentiment_C":1.0,"test_fraction":0.2,"validation_fraction":0.2,"threads":4,"gold_sample_size":300}
```

## 5. Module contracts, implement in this exact order

### A — SQL data layer and ingestion

SQLite local DB per run, WAL, foreign_keys=ON. Tables:
- articles(article_id TEXT PRIMARY KEY, content_hash UNIQUE, published_at TEXT, title TEXT NOT NULL, body TEXT, text_kind TEXT NOT NULL, ticker_hint TEXT, source TEXT, url TEXT, truncated INTEGER, source_row INTEGER);
- predictions(article_id PK/FK, topic TEXT, topic_confidence_kind TEXT, sentiment TEXT, sentiment_probability REAL, model_id TEXT, processed_at TEXT);
- article_entities(article_id FK,ticker TEXT,evidence TEXT, method TEXT, PRIMARY KEY(article_id,ticker));
- ingest_errors(reason TEXT,count INTEGER); run_info(key TEXT PRIMARY KEY,value TEXT).
Indexes articles(published_at), predictions(topic,sentiment), article_entities(ticker,article_id). SQLite placeholders for all filters; batch INSERT ON CONFLICT with deterministic no-op, no duplicate rows. Commit every 512. Read cursor batches, do not load whole corpus. Assert PRAGMA integrity_check=ok and foreign_key_check empty. Keep rows rejected vs duplicate vs accepted totals. Predictions only written after article exists. Do not store source ticker as a predicted entity.

### B — company recognition

Function load_aliases(csv) -> AliasIndex; extract_companies(title,body,index)-> list[Entity(ticker,evidence,start,end,method)]. Use compiled boundary regex for longest full aliases first; match against supplied text, ticker patterns with explicit casing and boundary; no substring "Meta" in "metabolism". Resolve duplicate evidence to unique ticker per article, stable sort by ticker. For common words and alias collisions, abstain; no hidden fallback to ticker_hint. Evaluate predicted ticker sets with micro precision = TP/(TP+FP), recall = TP/(TP+FN), F1; exact-set accuracy and coverage. Dataset ticker agreement (whether predicted set contains source ticker) is weak consistency only, not ground-truth precision. Report no-match rate. Source company list coverage report.

### C — topic classifier

Single-label deterministic baseline with fixed taxonomy:
- EARNINGS: earnings, revenue, profit, net income, quarterly results, EPS, forecast, guidance.
- MERGER_ACQUISITION: acquisition, acquire, merger, takeover, buyout, deal.
- MANAGEMENT: CEO, CFO, appoint, resign, board, leadership, succession.
- REGULATION_LEGAL: regulator, lawsuit, settlement, antitrust, fine, investigation, approval.
- PRODUCT_OPERATIONS: launch, product, factory, production, recall, shipment, supply chain.
- MARKET_MACRO: shares, stock, market, rally, selloff, inflation, interest rate, rate hike.
- OTHER: no evidence.
Normalize case, use boundary and phrase matching; count unique cue hits, title hit weight 2 and body 1; choose highest score, fixed order as listed for ties, OTHER for zero; return evidence and score (not probability). No claiming model-trained topic classifier. If gold has train/dev and test separately, optional TF-IDF multiclass classifier trained only on independently labeled train (>=1,000 total labels recommended, preserve split). Do not tune rules on final test. Evaluate macro precision/recall/F1, per-class support and confusion, coverage. Report evaluation sample counts. Use fixed rules for MVP, not zero-shot large models.

### D — sentiment model training and inference

Convert labels explicitly. Baseline DummyClassifier(strategy="most_frequent"); proposed sklearn Pipeline([
("tfidf", TfidfVectorizer(ngram_range=(1,2), max_features=50000, min_df=2, sublinear_tf=True, lowercase=True, strip_accents="unicode")),
("clf", LogisticRegression(C=1.0,class_weight="balanced",max_iter=1000,solver="lbfgs",random_state=42))
]).
Fit only training. Validation evaluates; choose no hyperparameter changes after test. Export model.joblib and labels JSON. For each headline (title primary) predict_proba; probability of predicted label; use title-only for corpus primary so article lengths comparable. If full-text, optional separate headline+body mode with explicit truncation and a separate run. Never use ticker/date/source as sentiment signal. Batch inference 512. Record model ID, deduped corpus count, runtime, processed rows/sec, distinct tickers, topics; no claim of financial trading accuracy.

Evaluate held-out labeled phrases: accuracy, macro precision_score(average="macro",zero_division=0, labels=all), macro recall, macro F1, per-class support/confusion. Optional one-vs-rest average_precision from predicted proba, report separately as ranking AUPRC, not macro precision. FinBERT model card [ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert): user-approved one-time download to models/finbert with pinned resolved revision recorded; local_files_only=True thereafter, max_length 128, batch 8, torch.inference_mode CPU. Compare on same test subset, label any overlap/training-data issue (FinBERT can have trained on PhraseBank; comparison not independent generalization); separately evaluate on gold sentence labels if available. No expensive full corpus FinBERT run required. A company mention and headline sentiment do not imply entity-specific sentiment.

### E — evaluation, aggregation and UI

Functions evaluate_gold(db,gold)-> metrics; export_gold_sample(db,n,seed)-> CSV; analyze_batch(db,model,index)-> count; aggregate SQL GROUP BY day,ticker,topic,sentiment (article may mention multiple tickers; distinct article counts where necessary). If gold lacks labels, do not compute. For 86% benchmark optionally define arithmetic mean of entity micro precision + topic macro precision + sentence sentiment macro precision /3, explicitly heterogeneous benchmark and not claimed equivalent to source; only compute if all observed with supports. Prefer task-specific metrics. 80,000 count is processed distinct real records, not labeled test articles. Avoid mixing metrics from fixture and real data.

Dashboard (Streamlit/Plotly): run selector and snapshot banner, overview distinct loaded/processed/duplicates, company filter (predicted only), date/topic/sentiment filter, timeline, topic counts, ticker-wise sentiment breakdown with sample counts, article table expandable title/evidence/source URL, interactive input headline using saved model with warning probability uncalibrated. Read-only parameterized SQL; limit 500 display rows with pagination. No actionable buy/sell recommendations. Add separate Evaluation panel with baseline + metrics and "gold pending" where blocked. Show no data message for empty results; no auto-loading full DB during startup.

## 6. CLI and verification gates

```bash
python -m src.cli fixture --out tests/fixtures/generated
python -m src.cli ingest --mode public_data --input data/raw/news.csv --limit 80000
# Alternatively: python -m src.cli ingest --mode public_data --stream-fnspid --limit 80000
python -m src.cli train-sentiment --input data/raw/sentiment.csv --run-id RUN
python -m src.cli enrich --run-id RUN --companies data/raw/companies.csv
python -m src.cli export-gold --run-id RUN --count 300
python -m src.cli evaluate --run-id RUN --gold data/raw/news_gold.csv
python -m src.cli report --run-id RUN
python -m src.cli run-fixture
python -m pytest -q
python -m streamlit run app.py --server.address 127.0.0.1
```

run-fixture uses separate small data + model + gold with same pipeline. Commands after ingest reuse RUN; print exact run ID. Dataset/model files are trusted local artifacts only.

| Gate/tests | Pass criteria |
|---|---|
| Ingest | CSV quoting/multiline text/date, Unicode, bad row count, duplicate title, missing title, partial stream; 80k count not achieved flagged |
| DB | repeated ingest idempotent; key uniqueness, FK checks, filter injection parameterized; truncated text tracked |
| Company | alias collisions abstain, no partial words, ticker hint withheld, correct multi-entity matching |
| Topics | each cue category and OTHER, deterministic tie, no substring false match |
| Sentiment | split disjoint by normalized text, train-only vocabulary; three labels, finite probabilities sum ~1; empty input error |
| Evaluation | known confusion case matches hand calculation, no gold -> BLOCKED; no use of predictions as labels |
| End-to-end | every valid fixture article exactly one prediction, entity table valid, aggregates reconciled to filtered DB, UI empty state works |

Outputs: corpus.sqlite, source_mapping.json, ingestion_summary.json, split_sentiment.csv, sentiment_model.joblib, sentiment_metrics.json, sentiment_confusion.csv, entity_metrics.json, topic_metrics.json, topic_confusion.csv, gold_annotation_template.csv, corpus_coverage.csv, throughput.json, manifest/metrics/report/cv_evidence. Final real-data release supports all required stages; missing independent gold is a documented blocker to precision claims, not a fake pass.

## 7. CV evidence, learning and scope

Truthful rationale: financial news is unstructured, so I built a CPU-friendly pipeline to extract company mentions, classify event categories and summarize sentiment, with separate evaluation of each task. CV: "Processed [N] distinct financial news headlines/articles using batched NLP and SQLite, at [R] records/sec." "Achieved [P]% macro precision on [N] held-out labeled financial sentiment sentences via TF-IDF and logistic regression." "Measured company extraction [P]% precision and topic classification [Q]% macro F1 on [N] independently annotated records." Do not state 86% across 80k labeled samples, or deployment at Innoplexus. Study TF-IDF, logistic regression, class imbalance, precision vs average precision, entity vs article sentiment, false positives, alias ambiguity, domain shift, weak supervision, batching, database indexes, data rights. No claims of commercial usage.

