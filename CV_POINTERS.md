# Financial News Intelligence Engine — CV pointers

**Title:** Financial News Intelligence Engine

**Description:** Built a local financial-news ingestion and enrichment pipeline combining SQLite, entity matching, topic rules and classical sentiment modeling.

- Processed 6 distinct fixture news records end to end into SQLite predictions by deduplicating normalized content and enriching each article with company, topic and sentiment outputs.
- Achieved measured fixture sentiment macro-F1 and balanced evaluation through TF-IDF n-grams plus logistic regression trained on labeled sentences; public-corpus performance is not yet claimed.
- Implemented bounded article ingestion, deterministic topic classification and alias evidence capture with 4 passing tests.

**Stack:** Python 3.11, pandas, NumPy, scikit-learn, SQLite, TF-IDF, Logistic Regression, PyTorch/Transformers integration pending execution, Streamlit/Plotly.
