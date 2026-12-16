from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, classification_report
from sklearn.pipeline import Pipeline

@dataclass
class SentimentModel:
    pipeline: Pipeline
    labels: list[str]

def train_sentiment(texts: list[str], labels: list[str]) -> SentimentModel:
    if len(set(labels)) < 2: raise ValueError("sentiment training requires at least two classes")
    pipe=Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1,2), min_df=1, max_features=50000)), ("model", LogisticRegression(C=1.0, max_iter=1000, random_state=42))])
    pipe.fit(texts, labels)
    return SentimentModel(pipe, sorted(set(labels)))

def evaluate_sentiment(model: SentimentModel, texts: list[str], labels: list[str]) -> dict:
    pred=model.pipeline.predict(texts)
    return {"balanced_accuracy": float(balanced_accuracy_score(labels,pred)), "macro_f1": float(f1_score(labels,pred,average="macro")), "support": len(labels), "report": classification_report(labels,pred,output_dict=True,zero_division=0)}
