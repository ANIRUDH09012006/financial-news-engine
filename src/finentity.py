"""Target-aware financial sentiment and exact-span NER on public FinEntity."""
import argparse
from pathlib import Path
import json
import re
import time

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from .benchmark import classification, digest, normalized_key

TOKENS = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def parse(path):
    rows = json.loads(path.read_text(encoding="utf-8"))
    result = []
    for row in rows:
        content = row["content"]
        spans = sorted({(int(a["start"]), int(a["end"]), a["label"].lower())
                        for a in row["annotations"] if 0 <= a["start"] < a["end"] <= len(content)})
        result.append((content, spans))
    return result


def tokens(text):
    return list(TOKENS.finditer(text))


def features(toks, i):
    w = toks[i].group()
    f = {"word": w.casefold(), "suffix": w[-3:].casefold(), "initcap": w.istitle(),
         "allcaps": w.isupper(), "digit": w.isdigit(), "alpha": w.isalpha()}
    for j in (-2,-1,1,2):
        if 0 <= i+j < len(toks):
            n = toks[i+j].group()
            f[f"{j}:word"] = n.casefold()
            f[f"{j}:cap"] = n.istitle() or n.isupper()
    return f


def tag(text, spans):
    t = tokens(text)
    labels = []
    for token in t:
        relevant = [a for a,b,_ in spans if a <= token.start() < b]
        labels.append("O" if not relevant else "B" if token.start() in relevant else "I")
    return [features(t,i) for i in range(len(t))], labels


def spans_from_tags(t, labels):
    spans = []
    start = end = None
    for m, label in zip(t,labels):
        if label in ("O","B") and start is not None:
            spans.append((start,end))
            start = None
        if label in ("B","I"):
            if start is None:
                start = m.start()
            end = m.end()
    if start is not None:
        spans.append((start,end))
    return spans


def exact_metrics(gold, pred):
    tp = len(gold & pred)
    p, r = tp/max(1,len(pred)),tp/max(1,len(gold))
    return {"precision":p,"recall":r,"f1":2*p*r/(p+r) if p+r else 0.,
            "correct":tp,"gold":len(gold),"predicted":len(pred)}


def target_context(text, start, end):
    return text[start:end] + ": " + text[max(0, start - 160):end + 160]


def targets(rows):
    return [(target_context(text, a, b), label)
            for text, spans in rows for a,b,label in spans]


def compare_finbert(train, test, path, checkpoint, threads, max_train, epochs):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from sklearn.model_selection import train_test_split
    torch.manual_seed(42)
    torch.set_num_threads(threads)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True).cpu()
    if len(train) > max_train:
        train, _ = train_test_split(train,train_size=max_train,stratify=[y for _,y in train],random_state=42)
    idx = {v.lower():k for k,v in model.config.id2label.items()}
    def predict():
        model.eval()
        out=[]
        started=time.perf_counter()
        with torch.inference_mode():
            for i in range(0,len(test),24):
                x=tokenizer([t for t,_ in test[i:i+24]],padding=True,truncation=True,max_length=96,return_tensors="pt")
                out += [model.config.id2label[k].lower() for k in model(**x).logits.argmax(1).tolist()]
        return {**classification([y for _,y in test],out),"inference_seconds":time.perf_counter()-started}
    initial=predict()
    for p in model.parameters():
        p.requires_grad_(False)
    for layer in (model.bert.encoder.layer[-1], model.bert.pooler, model.classifier):
        for p in layer.parameters():
            p.requires_grad_(True)
    params=sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=2e-5)
    start=time.perf_counter()
    model.train()
    for _ in range(epochs):
        order=torch.randperm(len(train)).tolist()
        for i in range(0,len(order),12):
            pairs=[train[j] for j in order[i:i+12]]
            x=tokenizer([t for t,_ in pairs],padding=True,truncation=True,max_length=96,return_tensors="pt")
            loss=model(**x, labels=torch.tensor([idx[y] for _,y in pairs])).loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    elapsed=time.perf_counter()-start
    if checkpoint:
        checkpoint.mkdir(parents=True,exist_ok=False)
        model.save_pretrained(checkpoint)
        tokenizer.save_pretrained(checkpoint)
    return {"frozen_checkpoint_baseline":initial,"fine_tuned":predict(),"training_n":len(train),
            "trainable_parameters":params,"epochs":epochs,"training_seconds":elapsed}


def run(path, finbert=None, checkpoint=None, threads=2, max_train=320, epochs=1):
    rows = parse(path)
    train_i,test_i=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42)
                        .split(rows,groups=[normalized_key(t) for t,_ in rows]))
    train=[rows[i] for i in train_i]
    test=[rows[i] for i in test_i]
    with threadpool_limits(limits=threads):
        x,y=[],[]
        for t,sp in train:
            f,l=tag(t,sp)
            x.extend(f)
            y.extend(l)
        started=time.perf_counter()
        ner=make_pipeline(DictVectorizer(),LogisticRegression(max_iter=220,class_weight="balanced")).fit(x,y)
        train_seconds=time.perf_counter()-started
        gold,pred=set(),set()
        started=time.perf_counter()
        for i,(t,sp) in enumerate(test):
            f,_=tag(t,sp)
            if f:
                pred.update((i,a,b) for a,b in spans_from_tags(tokens(t),ner.predict(f)))
            gold.update((i,a,b) for a,b,_ in sp)
        ner_score={**exact_metrics(gold,pred),"fit_seconds":train_seconds,"inference_seconds":time.perf_counter()-started}
        tr,te=targets(train),targets(test)
        from sklearn.feature_extraction.text import TfidfVectorizer
        model=make_pipeline(TfidfVectorizer(ngram_range=(1,2),min_df=2),LogisticRegression(class_weight="balanced",max_iter=250))
        model.fit([t for t,_ in tr],[y for _,y in tr])
        predicted_spans = sorted(pred)
        contexts = [target_context(test[i][0], a, b) for i, a, b in predicted_spans]
        predicted_labels = model.predict(contexts) if contexts else []
        predicted_mentions = {(*span, str(label)) for span, label in zip(predicted_spans, predicted_labels)}
        labeled_gold = {(i, a, b, label) for i, (_, spans) in enumerate(test) for a, b, label in spans}
        pred=model.predict([t for t,_ in te])
        result={"source_sha256":digest(path),"seed":42,"train_paragraphs":len(train),"test_paragraphs":len(test),
                "exact_span_ner":ner_score,"target_tfidf_known_gold_span":classification([y for _,y in te],pred),
                "predicted_span_and_polarity":exact_metrics(labeled_gold, predicted_mentions)}
        if finbert:
            result["target_finbert_known_gold_span"]=compare_finbert(tr,te,finbert,checkpoint,threads,max_train,epochs)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("--finbert",type=Path)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--threads",type=int,choices=[1,2,3,4],default=2)
    p.add_argument("--max-train",type=int,default=320)
    p.add_argument("--epochs",type=int,default=1)
    args=p.parse_args()
    print(json.dumps(run(args.data,args.finbert,args.checkpoint,args.threads,args.max_train,args.epochs),indent=2))


if __name__=="__main__":
    main()
