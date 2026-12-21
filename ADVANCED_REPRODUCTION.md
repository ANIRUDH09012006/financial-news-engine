# Reproduce the advanced Financial News runs

The original 80,000 FNSPID corpus run and 1,200 SEntFiN sentiment evaluation remain documented in [REPRODUCE_BENCHMARK.md](REPRODUCE_BENCHMARK.md). The new studies use separate benchmarks; scores were not merged across datasets. Install Python 3.12, the CPU torch wheel and requirements in the original guide, and add `pyarrow`, `faiss-cpu` and `streamlit` for the optional stages. No models or research text are redistributed.

## Financial entities and target sentiment

Download the authors' [FinEntity.json](https://huggingface.co/datasets/yixuantt/FinEntity/resolve/main/FinEntity.json) (Tang et al., EMNLP 2023). Prepare the existing ProsusAI FinBERT safetensors directory as described in the original guide. Run:

```bash
HF_HUB_OFFLINE=1 python -m src.finentity data/raw/FinEntity.json --finbert data/raw/finbert --max-train 640 --epochs 2 --threads 2 > outputs/runs/finentity-advanced.json
```

A normalized exact-paragraph grouping keeps matching paragraphs together in a fixed seed-42 split. Token features + logistic BIO predicts character spans, evaluated by exact span match. TF-IDF sentiment conditions on a known target's surrounding text. FinBERT additionally fine-tunes its last encoder block, pooler and classifier at a fixed learning rate and compares to the unchanged checkpoint on the same held-out mentions. Pass `--checkpoint outputs/runs/entity-model` to save the adapted weights locally. These entity annotations are not a company-only corpus, and the sentiment test supplies gold spans; neither establishes end-to-end company sentiment accuracy.

## Financial headline topics

Use the [MultiFin](https://aclanthology.org/2023.findings-eacl.66/) public noncommercial data, distributed as parquet in the [dataset viewer](https://huggingface.co/datasets/awinml/MultiFin). Download the train and test files from configuration `all_languages_highlevel` as `data/raw/multi-train.parquet` and `data/raw/multi-test.parquet`. Then:

```bash
python -m src.topic_benchmark data/raw/multi-train.parquet data/raw/multi-test.parquet --model-out outputs/runs/topic.joblib > outputs/runs/topic-advanced.json
```

Only English rows are used. Conflicting duplicate labels are discarded within each partition, and normalized cross-split matches are removed from test. The benchmark compares TF-IDF logistic regression to a majority baseline; no claim about other languages or independently labeled whole articles.

## Incremental local ingestion and dashboard

Run twice on the same original bounded 768 MiB FNSPID prefix:

```bash
python -m src.incremental data/raw/fnspid-768MiB.prefix outputs/runs/incremental.sqlite --limit 15000
python -m streamlit run app.py --server.address 127.0.0.1
```

Use a fresh SQLite filename the first time. The second run may update wall-clock timings but must not duplicate previously stored rows. Exact normalized title or URL conflicts are ignored transactionally. URL fragments are stripped; syndicated rewrites, equivalent query parameters, and remote feed polling are out of scope. The dashboard reads the existing benchmark JSON and lets you explore the incremental database by topic or title.

## Dense retrieval and independent judgments

Download the [BEIR FiQA archive](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip) and save it as `data/raw/fiqa.zip`. Check archive completeness with `unzip -tq`; do not benchmark a truncated download. Download `config.json`, `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `vocab.txt`, and `model.safetensors` from the [all-MiniLM-L6-v2 model](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) into `data/raw/minilm`.

```bash
HF_HUB_OFFLINE=1 python -m src.retrieval data/raw/fiqa.zip data/raw/minilm --questions 100 --distractors 2500 --threads 2 > outputs/runs/retrieval-advanced.json
```

The exact FAISS inner-product index searches normalized MiniLM embeddings. A fixed seed selects 100 judged questions and a reduced candidate corpus containing all their judged positive documents plus 2,500 random distractors; neither the query set nor qrels are used for model fitting. Results are not comparable to full-corpus BEIR leaderboards. The top citation's binary relevance is not a generated-answer correctness score.

## Local generation check on finance questions

For the optional local LangChain experiment install `langchain-core==1.9.5` and `sentencepiece==0.2.3`. Fetch [FinanceBench's open sample](https://raw.githubusercontent.com/patronus-ai/financebench/main/data/financebench_open_source.jsonl) to `data/raw/financebench.jsonl`. Download the official [FLAN-T5-small checkpoints/tokenizer files](https://huggingface.co/google/flan-t5-small) to `data/raw/flan`: `config.json`, `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `spiece.model`, and `model.safetensors`.

```bash
HF_HUB_OFFLINE=1 LANGCHAIN_TRACING_V2=false python -m src.rag_benchmark \
  data/raw/financebench.jsonl data/raw/minilm data/raw/flan --questions 30 \
  > outputs/runs/rag-advanced.json
```

The chain gets its two candidate excerpts from FAISS and gives them to local FLAN, preserving candidate source IDs separately. Evaluation samples 30 author-labeled questions and builds an evidence pool from answer evidence for all selected questions plus evidence from 40 distractor records. Reference answers are used only in scoring. This is an evidence-excerpt protocol and normalization-based exact/token matching—not the original full-filing FinanceBench setup or human semantic grading. Data and models stay local.

## Exploratory adjusted-close study

The FNSPID authors include adjusted-close CSV members in their noncommercial
price archive. This script fetches only the requested members over bounded
HTTP ranges and records their digests. Exchange Calendars supplies the XNYS
session schedule, including holidays and early closes. The replay uses five
liquid US equities and the publisher's ticker hints.

```bash
python -m pip install exchange-calendars==4.11.1 requests
python scripts/fnspid_price_inputs.py outputs/stock-inputs AAL AAPL ABBV ABT ADBE
python -m src.price_study outputs/runs/RUN/articles.sqlite outputs/stock-inputs/calendar.csv outputs/stock-inputs/prices.csv --source-ticker-hints --ticker AAL --ticker AAPL --ticker ABBV --ticker ABT --ticker ADBE
```

Use the SQLite run from `src.benchmark`. Without the hints option the study
uses stored entity associations. Treat upstream ticker hints as source
metadata. The return is measured from the previous adjusted close to the
first scheduled close after publication. The measure can include intraday
movement before the story. Close-time and holiday handling, duplicate
articles, timestamp precision and repeated issuers all affect this analysis.
The exploratory bootstrap resamples session dates and keeps all observed
issuers within a sampled session together. Serial dependence may affect the
interval.

## Provider cursor recovery

Use `src.feed_checkpoint.poll_pages` with an approved provider's adapter.
It stores accepted rows and the next cursor together. A failed page leaves
the previous cursor in place and can be retried on the next run. Completed
cursors are never fetched again. The page callback owns provider
authentication, transport timeouts and permitted source usage. It may raise
`ProviderHTTPError(status, retry_after)` from `src.provider_retry`; the
poller retries 429 and 5xx up to three attempts, honoring bounded
`Retry-After`, and records terminal error metadata without a response body.
Fixture tests simulate failure before commit, failure after commit, rate
limiting and permanent provider errors. No remote scheduler is required
for these fixtures.
