from src.finentity import exact_metrics, tag, tokens, spans_from_tags
from src.incremental import ingest
from src.retrieval import metrics


def test_exact_entity_span_and_strict_boundaries():
    text="Apple and Tesla rose."
    _, labels=tag(text,[(0,5,"positive"),(10,15,"positive")])
    assert spans_from_tags(tokens(text),labels)==[(0,5),(10,15)]
    result=exact_metrics({(0,0,5)},{(0,0,4)})
    assert result["f1"]==0


def test_retrieval_topk_metrics():
    result=metrics(["b","a","c"],{"a","c"},2)
    assert result["recall"]==.5 and result["mrr"]==.5
    assert 0.38 < result["ndcg"] < 0.40


def test_idempotent_ingestion_returns_existing_totals(tmp_path):
    source=tmp_path/"example.csv"
    source.write_text("title,published_at,url\nFirst headline,2026-02-01 UTC,https://EXAMPLE.org/a#section\nAnother title,2026-02-01 UTC,https://example.org/a\nInvalid date,invalid,https://example.org/b\n")
    db=tmp_path/"items.sqlite"
    first=ingest(source,db)
    second=ingest(source,db)
    assert first["appended"]==1 and first["duplicates"]==1 and first["rejected"]==1
    assert second["appended"]==0 and second["duplicates"]==2 and second["stored"]==1


def test_faiss_index_returns_document_identity_and_order():
    import pytest
    pytest.importorskip("faiss")
    import numpy as np
    from src.retrieval import SemanticSearch

    class Encoder:
        def encode(self,texts):
            return np.array([[1,0] if x.startswith("bank") else [0,1] for x in texts],dtype=np.float32)

    index=SemanticSearch(Encoder(),{"first":"bank announcement","second":"industry report"})
    result=index.search(["bank query"],k=2)[0]
    assert [x["id"] for x in result]==["first","second"]
    assert result[0]["score"]==1.0


def test_rag_preserves_citations_and_numeric_units():
    import pytest
    pytest.importorskip("langchain_core")
    from src.rag_benchmark import answer_scores,build_chain
    class Search:
        def search(self,queries,k):
            assert queries==["Revenue?"] and k==2
            return [[{"id":"doc-1","text":"Revenue was $3 million."}]]
    def generate(q,hits):
        return {"answer":"$3 million","candidate_sources":[one["id"] for one in hits]}
    assert build_chain(Search(),generate).invoke("Revenue?")["candidate_sources"]==["doc-1"]
    assert answer_scores("$3.5 million","$3.5 million.")==(1.,1.)
    assert answer_scores("$3.5 million","$3.5 billion")[0]==0.
    assert answer_scores("-3.5%","3.5%")[0]==0.
