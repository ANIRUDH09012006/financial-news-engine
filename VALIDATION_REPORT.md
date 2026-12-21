# Verified financial-news benchmarks

## Public news ingestion and enrichment

- Processed **80,000 distinct FNSPID news records** in **103.96 seconds** (769.5 records/second), not including source acquisition or logistic model training. Of these, 80,000 carried source article body text and 0 were headline-only.
- Examined 107,968 CSV rows, skipped 27,968 duplicate normalized titles or URLs and 0 invalid rows, and capped 5,658 bodies at 8,000 characters.
- Verified 80,000/80,000 topic-and-sentiment prediction rows linked to source records and 0 SQLite foreign-key violations.
- Sample: first eligible rows from a bounded 768 MiB prefix, not a representative sample of all FNSPID sources, years or securities. No issuer hints fed into sentiment/topic prediction. An article body in the source is not evidence that it contains the full original story.
- The pipeline uses the classical model at corpus scale; FinBERT was separately timed on gold headlines. Topic accuracy and entity coverage were not independently evaluated.

## Independent sentiment evaluation

| Model | Test n | Accuracy | Macro precision | Macro recall | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Majority class | 1,200 | 36.00% | 12.00% | 33.33% | 17.65% |
| TF-IDF + cosine nearest neighbor | 1,200 | 42.92% | 42.48% | 41.95% | 39.84% |
| TF-IDF + logistic regression | 1,200 | 40.75% | 62.98% | 38.06% | 28.09% |
| FinBERT (CPU, no fine-tuning) | 1,200 | 70.58% | 71.40% | 70.87% | 70.87% |

Trained the classical models on 3,447 deduplicated human-labeled Financial PhraseBank sentences (75% agreement). The TF-IDF baseline uses cosine 1-nearest-neighbor; the second classical model uses TF-IDF with logistic regression. Vectorizers are fit on training only with fixed hyperparameters. The independent SEntFiN test excludes mixed-entity labels, conflicting normalized labels and matches against the full Financial PhraseBank 50%-agreement release. Exclusions: 1,239 mixed/invalid rows, 8 conflicting normalized groups, 0 exact overlap groups. A seed-42 stratified sample of 1,200 from 9,446 eligible gold headlines is identical for all models. No test tuning or matching pseudo-labels. Macros are unweighted means over negative, neutral, positive; macro precision is **not** average precision (PR-AUC).

FinBERT improved macro F1 by **31.03 percentage points** over the TF-IDF cosine baseline on this test. It ran on CPU with public pretrained weights and offline inference, without fine-tuning. Its load plus prediction took **38.42 seconds** for this batch; this is not warm latency. FinBERT used Financial PhraseBank originally, so we did not evaluate it on PhraseBank. Cross-source normalized exact matching is not proof that near-duplicates or pretraining exposure are absent. Test labels were restricted to consistent headline-level sentiment and do not establish full-article or mixed-entity accuracy. No trading performance is implied.

## Reproduction and checks

- **7 regression tests passed**, and the six-record fixture command succeeded independently. The fixture did not contribute to public-data accuracy or scale counts.
- CPU: AMD EPYC 9V74, capped at 4 compute threads, Linux, Python 3.12.16, scikit-learn 1.8.0, PyTorch 2.7.1+cpu, Transformers 4.51.3.
- End-to-end process peak RSS: **874.5 MiB**, including CPU FinBERT and corpus stages.
- [Reproduction and source credits](REPRODUCE_BENCHMARK.md) · [Complete JSON including input hashes, class supports and confusion matrices](metrics.json) · [Metric CSV](benchmark_results.csv)

## Advanced benchmarks

- **FinEntity NER:** 63.92% exact-span precision, 85.75% recall and 73.24% F1 across 194 held-out paragraphs. Predicted 546 spans; 349/407 gold spans were recovered exactly. CPU inference 0.173s. These are financial entities, not exclusively company names.
- **FinEntity target-conditioned sentiment:** TF-IDF logistic regression obtained 72.97% accuracy and 68.44% macro F1 on 407 gold entity mentions with the target span supplied. This is not end-to-end sentiment on predicted spans.
- **MultiFin headline topics:** 80.05% accuracy and 79.86% macro F1 across six categories on 386 English headlines after removing 118 overlaps with training. TF-IDF logistic model classification took 0.005s on the test batch. Fixed official train/test partitions with exact-only overlap removal.
- **Incremental ingest:** Appended 13,797 unique records from 15,000 source rows in 8.21s; replay appended 0 in 6.98s and preserved 13,797 stored rows. This incremental benchmark is separate from the 80,000-record original run.
- **Tests:** 12 regression tests passed. Separate Streamlit AppTest loaded the real local database and verified macro-topic filtering.
- [Advanced command and source guide](ADVANCED_REPRODUCTION.md). No financial return or trading claim.

### BEIR FiQA retrieval

On 100 fixed test queries and 2,777 candidate documents, dense MiniLM + FAISS obtained **78.75% Recall@10, 0.7736 MRR@10 and 0.7105 nDCG@10** versus TF-IDF cosine at 50.54%, 0.5293 and 0.4397. Query encoding plus exact FAISS search took 0.76 s for 100 queries, after 102.32 s model load and index build (two CPU threads). The 277 judged positive documents and 2,500 random distractors form a reduced benchmark, not the full BEIR corpus. Human labels assess evidence relevance, not answer correctness.

### CPU FinBERT last-layer adaptation

Trained the last encoder block, pooler and classifier (7,680,771 parameters) for two fixed epochs on 640 known-target training mentions. The fit took 259.77 seconds on two CPU threads. The holdout uses 407 gold mentions from separate normalized-paragraph groups (194 held-out paragraphs), not the original SEntFiN external headline task. On the same held-out mentions, original FinBERT versus adapted FinBERT:

| Model | Accuracy | Macro precision | Macro recall | Macro F1 | Inference on 407 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original checkpoint | 66.58% | 69.47% | 76.41% | 67.21% | 51.95 s |
| Two-epoch adaptation | 80.84% | 79.45% | 82.06% | 80.44% | 55.42 s |

Macro F1 improved by 13.24 percentage points. Comparisons and splits are fixed; exact paragraph groups reduce leakage but near-duplicate articles and pretraining overlap are not ruled out. The test supplies gold entity spans and does not imply end-to-end company sentiment accuracy.

### Local LangChain + FLAN RAG

Evaluated 30 fixed FinanceBench questions using a reduced pool of 221 evidence excerpts, MiniLM/FAISS top-2 search and FLAN-T5-small on CPU. Top-2 contained a labeled evidence chunk for 76.67% of questions. Retrieval-augmented generation achieved **0.00% normalized answer exact match** and 5.40% mean token F1 versus 0.00% exact match and 7.71% token F1 without context. Two protocols completed together in 44.92 s including local initialization and indexing. These strict automatic scores are not human semantic grading; candidate evidence IDs are not verified citations of individual model claims. This is an evidence-excerpt pool, not complete source filings. No live trading, profitability or stock prediction claim.

The small generator failed to reproduce any benchmark answer exactly and did not improve token F1. Treat the implementation as a tested RAG baseline, not a reliable financial assistant.

The citation gate now accepts only numbered references to chunks actually
returned for the question. Missing, malformed or out-of-range references
produce an `insufficient evidence` abstention, while the retrieval candidate
IDs remain separately visible. Two focused tests cover valid repeated and
invalid references. The full local suite passed 14 tests with two optional
integration tests skipped because LangChain and FAISS were absent from that
temporary environment. A
[clean GitHub Actions run](https://github.com/ANIRUDH09012006/financial-news-engine/actions/runs/50927200050)
installed both optional dependencies and passed all 16 tests. The changed
prompt and gate have not yet been replayed with
the removed local FLAN weights. Citation existence alone does not establish
that a passage supports an individual claim; the earlier 30-question scores
remain the last measured generator results.

## Cloud CV replay

The same FNSPID prefix scanned 107,968 rows, skipped 27,968 duplicates and
stored 80,000 predictions with zero foreign-key violations and 5,658
truncated bodies. Classical corpus enrichment took 174.21 seconds on this
host. The prior 103.96 seconds was measured separately.

On the fixed, independently labeled 1,200-headline SEntFiN set, the untuned
CPU FinBERT again reached 71.40% macro precision and 70.58% accuracy. This
replay used Torch 2.6.0 CPU, Transformers 4.51.3 and scikit-learn 1.5.2.
FiQA MiniLM and FAISS reproduced 78.75% Recall@10, 0.7736 MRR@10 and
0.7105 nDCG@10 on the same 100-query, 2,777-document reduced pool.

The exploratory adjusted-close study matched 25,905 FNSPID ticker-hinted
article links across AAL, AAPL, ABBV, ABT and ADBE. It aggregated 7,699
issuer-session observations over 2,825 session dates. Pearson r was 0.0279,
with a session-bootstrap interval of [0.0090, 0.0477]. The five-ticker
sample, score encoding and close-to-close timing limit interpretation.
See ADVANCED_REPRODUCTION.md for the data and replay command.

### Advanced replays

The fixed FinEntity split reproduced 349 exact spans from 546 predictions
against 407 gold spans (73.24% F1). Repeating the two-epoch CPU FinBERT
experiment yielded 81.16% macro F1 with gold target spans. The original
80.44% came from the earlier environment. Gold-span scores remain separate
from end-to-end company sentiment accuracy.

MultiFin trained on 1,527 non-overlapping English headlines and evaluated
386 independently labeled headlines. The supervised topic classifier reached
80.05% accuracy. FinanceBench repeated the reduced 30-question LangChain
and FLAN-T5 experiment. Annotated evidence was present in the first two
chunks for 23 of 30 questions. Strict exact-match was 0/30 with and without
retrieval. Retrieval remains independently useful to surface provenance,
while answer generation requires further evaluation and improvement.

The combined predicted-span and TF-IDF polarity replay matched 253 exact
(offset, polarity) triples out of 407 gold mentions and 546 predictions,
for 53.10% micro F1. This evaluation feeds predicted spans into the
classifier. The public labels cover financial entity mentions and do
not identify canonical company IDs. A separately labeled company-resolution
benchmark is still needed.

### Transactional feed restart cases

The caller-owned provider adapter stores each page's deduplicated articles
and next cursor in one SQLite transaction. Fixture tests now interrupt a
page write before commit and separately fail the next fetch after a page
has committed. The first case rolls back both rows and cursor. The second
case resumes from the committed cursor, counts a repeated article as a
duplicate, and stops fetching after completion. These are local failure
simulations; a provider-authorized live schedule remains unobserved.

The provider-facing callback contract now supports `ProviderHTTPError`
with a status and optional `Retry-After`. A bounded wrapper retries HTTP
429 and 5xx at most three times, caps requested delay at 60 seconds and
records terminal status, error kind and a hashed cursor without storing
provider URLs, response bodies or credentials. Fixture tests covered a
successful 429 retry, an immediate 403 failure and exhausted 503 attempts.
These tests injected sleep instead of waiting; they do not establish a
working feed connection or scheduler. A provider-authorized live schedule
and actual HTTP adapter still require an approved source.
