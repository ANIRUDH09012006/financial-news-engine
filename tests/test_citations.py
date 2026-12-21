from src.rag_benchmark import validate_citations


HITS = [{'id': 'filing:page2', 'text': 'Revenue was $2 million.'},
        {'id': 'filing:page3', 'text': 'Revenue was $3 million.'}]


def test_retrieved_reference_is_attributed_once():
    answer = 'Revenue was $2 million [1]. The note is on the same page [1].'
    result = validate_citations(answer, HITS)
    assert result == {'answer': answer, 'cited_sources': ['filing:page2'],
                      'citation_status': 'referenced_retrieved_evidence'}


def test_missing_nonexistent_and_malformed_references_abstain():
    for answer in ('Revenue was $2 million.', 'Revenue was $2 million [3].',
                   'Revenue was $2 million [0].', 'Revenue was $2 million [page2].'):
        result = validate_citations(answer, HITS)
        assert result['answer'] == 'insufficient evidence'
        assert result['cited_sources'] == []
        assert result['citation_status'] == 'rejected_missing_or_invalid_reference'
    assert validate_citations('insufficient evidence', [])['citation_status'] == 'abstained'
