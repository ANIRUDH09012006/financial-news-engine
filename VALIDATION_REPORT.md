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
