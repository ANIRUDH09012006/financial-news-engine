# Financial News Intelligence Engine

**Implemented stack:** Python, SQLite, scikit-learn, TF-IDF, logistic regression, CPU PyTorch, Hugging Face Transformers, FinBERT, Streamlit. [Repository](https://github.com/ANIRUDH09012006/financial-news-engine) · [Benchmark evidence](VALIDATION_REPORT.md)

- Processed 80,000 distinct public news records in 104.0 seconds by streaming, deduplicating and enriching FNSPID into SQLite.
- Achieved 70.87% macro F1 on 1,200 independently labeled headlines by evaluating pretrained FinBERT on CPU.
- Recovered 349 of 407 human-labeled financial entities with 73.24% exact-span F1 using BIO token classification.
- Reached 79.86% macro F1 across six financial topics on 386 held-out English headlines using TF-IDF logistic regression.

Each bullet uses a separate benchmark where specified. No claim about full-article sentiment accuracy, trading outcomes, or accuracy across the full corpus.
