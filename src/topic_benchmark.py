"""Train and evaluate six financial headline topics on MultiFin's official split."""
import argparse
import json
from pathlib import Path
import time
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,classification_report
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
from .benchmark import normalized_key,digest


def load(path):
    from pyarrow.parquet import read_table
    data={}
    conflicts=set()
    for row in read_table(path,columns=["text","label","lang"]).to_pylist():
        if row["lang"].casefold() not in ("english","en"):
            continue
        k=normalized_key(row["text"])
        if not k: continue
        if k in data and data[k][1]!=row["label"]:
            conflicts.add(k)
        data.setdefault(k,(row["text"],row["label"]))
    return {k:v for k,v in data.items() if k not in conflicts},len(conflicts)


def run(train_path,test_path,model_out=None):
    train,conf_train=load(train_path)
    test,conf_test=load(test_path)
    overlap=set(train)&set(test)
    x,y=map(list,zip(*train.values()))
    x_test,y_test=map(list,zip(*(v for k,v in test.items() if k not in overlap)))
    if set(y_test)-set(y):
        raise ValueError("Test category absent from training")
    results={"train_n":len(x),"test_n":len(x_test),"excluded_overlap":len(overlap),
             "conflicting_train":conf_train,"conflicting_test":conf_test,"topics":sorted(set(y)),
             "source_sha256":[digest(train_path),digest(test_path)]}
    classifiers={"majority":DummyClassifier(strategy="most_frequent"),
                 "tfidf_logistic":make_pipeline(TfidfVectorizer(ngram_range=(1,2),min_df=2),
                                                LogisticRegression(class_weight="balanced",max_iter=400))}
    with threadpool_limits(limits=2):
        for name,model in classifiers.items():
            start=time.perf_counter(); model.fit(x,y); fitted=time.perf_counter()
            pred=model.predict(x_test)
            duration=time.perf_counter()-fitted
            report=classification_report(y_test,pred,output_dict=True,zero_division=0)
            results[name]={"accuracy":accuracy_score(y_test,pred),"macro":report["macro avg"],"fit_seconds":fitted-start,
                           "inference_seconds":duration,"classification_report":report}
    if model_out:
        joblib.dump(classifiers["tfidf_logistic"],model_out)
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("train",type=Path);p.add_argument("test",type=Path)
    p.add_argument("--model-out",type=Path)
    a=p.parse_args()
    print(json.dumps(run(a.train,a.test,a.model_out),indent=2))


if __name__=="__main__":
    main()
