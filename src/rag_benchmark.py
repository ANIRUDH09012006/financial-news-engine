"""Cited local retrieval-generation and an open FinanceBench evidence-pool check."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
import time

from .benchmark import digest
from .retrieval import MiniLM,SemanticSearch


def normalized_answer(text):
    # Keep decimal/signed values and currency/percentage units; ignore prose punctuation.
    return re.findall(r"[-+]?\d+(?:\.\d+)?%?|[a-z]+|[$€£]",text.casefold().replace(",",""))


def answer_scores(expected,predicted):
    ref,obs=normalized_answer(expected),normalized_answer(predicted)
    common=sum((Counter(ref)&Counter(obs)).values())
    return float(bool(ref) and ref==obs),2*common/max(1,len(ref)+len(obs))


def chunks(text, size=110):
    words=text.split()
    for start in range(0,len(words),85):
        yield " ".join(words[start:start+size])
        if start+size>=len(words): break


def validate_citations(answer, hits):
    """Allow only retrieved, numbered evidence references in generated answers.

    This checks reference existence, not whether the passage supports a claim.
    """
    raw = answer.strip()
    if raw.casefold() == 'insufficient evidence':
        return {'answer': raw, 'cited_sources': [], 'citation_status': 'abstained'}
    references = re.findall(r'\[([^\]]+)\]', raw)
    if not references or any(not ref.isascii() or not ref.isdigit() or
                             int(ref) < 1 or int(ref) > len(hits) for ref in references):
        return {'answer': 'insufficient evidence', 'cited_sources': [],
                'citation_status': 'rejected_missing_or_invalid_reference'}
    cited = list(dict.fromkeys(hits[int(ref)-1]['id'] for ref in references))
    return {'answer': raw, 'cited_sources': cited, 'citation_status': 'referenced_retrieved_evidence'}


class LocalGenerator:
    def __init__(self,path):
        import torch
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        self.torch=torch
        self.tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
        self.model=AutoModelForSeq2SeqLM.from_pretrained(path,local_files_only=True).cpu().eval()

    def __call__(self,question,hits):
        context="\n".join(f"[{i+1}] {hit['text']}" for i,hit in enumerate(hits))
        prompt=f"Answer the financial question concisely. Keep reported currency, scale, and units. Cite each factual claim with its numbered evidence excerpt, such as [1].\nQuestion: {question}\n"
        if context:
            prompt+=f"Evidence excerpts:\n{context}\nUse only the evidence; say 'insufficient evidence' when missing.\n"
        x=self.tokenizer(prompt+"Answer:",return_tensors="pt",truncation=True,max_length=512)
        with self.torch.inference_mode():
            ids=self.model.generate(**x,max_new_tokens=48,do_sample=False)
        answer=self.tokenizer.decode(ids[0],skip_special_tokens=True)
        return {**validate_citations(answer,hits),
                "candidate_sources":[x["id"] for x in hits]}


def build_chain(search,generate):
    from langchain_core.runnables import RunnableLambda
    return (RunnableLambda(lambda q:{"question":q,"hits":search.search([q],k=2)[0]})
            | RunnableLambda(lambda d:generate(d["question"],d["hits"])))


def evaluate(source,embed_model,qa_model,n=30):
    rows=sorted((json.loads(l) for l in source.read_text().splitlines() if l.strip()),key=lambda x:x["financebench_id"])
    rng=random.Random(42)
    selected=rng.sample(rows,min(n,len(rows)))
    test_ids={r["financebench_id"] for r in selected}
    distractors=rng.sample([r for r in rows if r["financebench_id"] not in test_ids],min(40,len(rows)-len(selected)))
    docs={}
    relevance={}
    for row in selected+distractors:
        relevant=set()
        for i,e in enumerate(row["evidence"]):
            text=e.get("evidence_text","")
            for j,piece in enumerate(chunks(text)):
                ident=f"{row['financebench_id']}:{i}:{j}"
                docs[ident]=f"{e.get('doc_name',row['doc_name'])}, page {e.get('evidence_page_num','?')}: {piece}"
                relevant.add(ident)
        relevance[row["financebench_id"]]=relevant
    start=time.perf_counter()
    search=SemanticSearch(MiniLM(embed_model),docs)
    generator=LocalGenerator(qa_model)
    chain=build_chain(search,generator)
    scores={"no_context":[],"rag":[]}
    citation_status=Counter()
    hits=0
    for row in selected:
        q,ref=row["question"],row["answer"]
        result=chain.invoke(q)
        control=generator(q,[])
        citation_status[result['citation_status']]+=1
        hits+=bool(set(result["candidate_sources"])&relevance[row["financebench_id"]])
        scores["rag"].append(answer_scores(ref,result["answer"]))
        scores["no_context"].append(answer_scores(ref,control["answer"]))
    return {"source_sha256":digest(source),"seed":42,"questions":len(selected),"evidence_chunks":len(docs),
            "top2_annotated_evidence_hit_rate":hits/len(selected),"combined_seconds":time.perf_counter()-start,
            "citation_status_counts":dict(citation_status),
            "protocol":"reduced evidence-excerpt corpus; normalized exact answer match and token F1, existence-only citation checks, no human correctness claims",
            "scores":{k:dict(zip(("exact_match","token_f1"),[sum(s[i] for s in v)/len(v) for i in range(2)])) for k,v in scores.items()}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("dataset","embed","generator"):p.add_argument(name,type=Path)
    p.add_argument("--questions",type=int,default=30)
    a=p.parse_args()
    if a.questions<1: p.error("questions must be positive")
    print(json.dumps(evaluate(a.dataset,a.embed,a.generator,a.questions),indent=2))


if __name__=="__main__":
    main()
