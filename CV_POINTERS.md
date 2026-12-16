# Financial News Intelligence Engine

**Implemented stack:** Python, SQLite, scikit-learn, TF-IDF, logistic regression, CPU PyTorch, Hugging Face Transformers, FinBERT, MiniLM, FAISS, LangChain, FLAN-T5, Streamlit. [Repository](https://github.com/ANIRUDH09012006/financial-news-engine) · [Benchmark evidence](VALIDATION_REPORT.md)

- Processed 80,000 distinct public news records in 104.0 seconds by streaming, deduplicating and enriching FNSPID into SQLite.
- Improved Recall@10 from 50.54% to 78.75% on 100 held-out FiQA queries using MiniLM embeddings and an exact FAISS index.
- Recovered 349 of 407 human-labeled financial entities with 73.24% exact-span F1 using BIO token classification.
- Raised macro F1 from 67.21% to 80.44% across 407 held-out entity mentions by adapting FinBERT on CPU.

Each bullet uses a separate benchmark where specified. No claim about full-article sentiment accuracy, trading outcomes, or accuracy across the full corpus.
