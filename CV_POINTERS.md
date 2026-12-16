# Financial News Intelligence Engine

**Implemented stack:** Python, SQLite, scikit-learn, TF-IDF, logistic regression, cosine nearest neighbors, PyTorch CPU, Hugging Face Transformers, FinBERT. [Repository](https://github.com/ANIRUDH09012006/financial-news-engine) · [Benchmark evidence](VALIDATION_REPORT.md)

- Processed 80,000 distinct public financial news records in 104.0 seconds by streaming and deduplicating FNSPID into 512-record SQLite batches.
- Verified 80,000 linked topic and sentiment outputs with 0 SQLite foreign-key violations using a batched enrichment pipeline.
- Achieved 71.40% macro precision and 70.58% accuracy on 1,200 independently labeled headlines using offline CPU FinBERT.
- Improved headline macro F1 by 31.03 percentage points over a TF-IDF cosine baseline by evaluating FinBERT on the same held-out sample.

**Scope:** The public corpus and independent gold headline benchmark are separate. No accuracy claim is made across the full FNSPID corpus, mixed-entity headlines, full article sentiment, or company/topic annotations.
