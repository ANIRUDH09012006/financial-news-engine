"""CPU semantic search and BEIR FiQA judged retrieval benchmark."""
import argparse
import csv
import io
import json
import math
from pathlib import Path
import random
import time
from zipfile import ZipFile

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from threadpoolctl import threadpool_limits

from .benchmark import digest


class MiniLM:
    def __init__(self, path, threads=2):
        import torch
        from transformers import AutoModel, AutoTokenizer
        torch.set_num_threads(threads)
        self.torch = torch
        self.model = AutoModel.from_pretrained(path,local_files_only=True).eval().cpu()
        self.tokenizer = AutoTokenizer.from_pretrained(path,local_files_only=True)

    def encode(self,texts):
        outputs=[]
        with self.torch.inference_mode():
            for i in range(0,len(texts),32):
                batch=self.tokenizer(texts[i:i+32],padding=True,truncation=True,max_length=128,return_tensors="pt")
                dense=self.model(**batch).last_hidden_state
                mask=batch.attention_mask.unsqueeze(-1)
                vector=(dense*mask).sum(1)/mask.sum(1).clamp_min(1)
                outputs.append(self.torch.nn.functional.normalize(vector,dim=1).numpy())
        return np.ascontiguousarray(np.vstack(outputs),dtype=np.float32)


class SemanticSearch:
    def __init__(self,encoder,documents,threads=2):
        import faiss
        if not documents:
            raise ValueError("At least one document required")
        faiss.omp_set_num_threads(threads)
        self.encoder = encoder
        self.documents = documents
        self.ids = list(documents)
        embeddings = encoder.encode(list(documents.values()))
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)

    def search(self,queries,k=10):
        scores, matches = self.index.search(self.encoder.encode(queries),min(k,len(self.ids)))
        return [[{"id":self.ids[int(j)],"score":float(s),"text":self.documents[self.ids[int(j)]]}
                 for j,s in zip(positions,values)] for positions,values in zip(matches,scores)]


def metrics(ranked,gold,k=10):
    found = [j for j, item in enumerate(ranked[:k],1) if item in gold]
    ideal = sum(1/math.log2(i+1) for i in range(1,min(k,len(gold))+1))
    return {"recall":len(found)/max(1,len(gold)), "mrr":1/found[0] if found else 0.,
            "ndcg":sum(1/math.log2(i+1) for i in found)/ideal if ideal else 0.}


def evaluate(zip_path,model_path,threads,n_questions,n_distractors):
    with ZipFile(zip_path) as z:
        def member(suffix):
            return next(n for n in z.namelist() if n.endswith("/"+suffix))
        with z.open(member("qrels/test.tsv")) as f:
            gold={}
            for x in csv.DictReader(io.TextIOWrapper(f,encoding="utf-8"),delimiter="\t"):
                if int(x["score"])>0:
                    gold.setdefault(x["query-id"],set()).add(x["corpus-id"])
        rng=random.Random(42)
        selected=sorted(rng.sample(sorted(gold),min(n_questions,len(gold))))
        query={x["_id"]:x["text"] for x in map(json.loads,z.read(member("queries.jsonl")).splitlines()) if x["_id"] in selected}
        required=set().union(*(gold[k] for k in selected))
        corpus={x["_id"]:(x.get("title","")+" "+x["text"]).strip()
                for x in map(json.loads,z.read(member("corpus.jsonl")).splitlines())}
    distractors=rng.sample(sorted(set(corpus)-required),min(n_distractors,len(set(corpus)-required)))
    docs={d:corpus[d] for d in sorted(required|set(distractors))}
    ids=list(docs)
    started=time.perf_counter()
    encoder=MiniLM(model_path,threads)
    with threadpool_limits(limits=threads):
        index=SemanticSearch(encoder,docs,threads)
        built=time.perf_counter()
        sem=index.search([query[k] for k in selected])
        semantic_done=time.perf_counter()
        vectorizer=TfidfVectorizer(ngram_range=(1,2),min_df=2)
        x=vectorizer.fit_transform(docs.values())
        similarity=(vectorizer.transform([query[k] for k in selected]) @ x.T).toarray()
        lex=[[ids[j] for j in np.argsort(-row,kind="stable")[:10]] for row in similarity]
    def summarize(ranked):
        row=[metrics(r,gold[k]) for k,r in zip(selected,ranked)]
        return {k:float(np.mean([d[k] for d in row])) for k in row[0]}
    dense=[[h["id"] for h in row] for row in sem]
    return {"source_sha256":digest(zip_path),"seed":42,"queries":len(selected),"documents":len(docs),
            "judged_positive_documents":len(required),"random_distractors":len(distractors),"k":10,
            "tfidf_cosine":summarize(lex),"minilm_faiss":summarize(dense),
            "cpu_threads":threads,"index_load_and_build_seconds":built-started,
            "query_encoding_and_search_seconds":semantic_done-built,
            "top1_judged_evidence_rate":sum(r[0] in gold[k] for k,r in zip(selected,dense))/len(selected)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path);p.add_argument("model",type=Path)
    p.add_argument("--threads",type=int,choices=[1,2,3,4],default=2)
    p.add_argument("--questions",type=int,default=100)
    p.add_argument("--distractors",type=int,default=2500)
    a=p.parse_args()
    if a.questions<1 or a.distractors<0: p.error("Invalid sample size")
    print(json.dumps(evaluate(a.data,a.model,a.threads,a.questions,a.distractors),indent=2))


if __name__=="__main__":
    main()
