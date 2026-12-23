from src.sentiment import evaluate_sentiment, local_lexicon_sentiment, train_sentiment
def test_sentiment_train_and_evaluate():
    x=['profit rises','strong revenue','losses deepen','weak outlook','profit grows','loss expands']
    y=['positive','positive','negative','negative','positive','negative']
    model=train_sentiment(x,y); result=evaluate_sentiment(model,x,y)
    assert result['support']==6 and result['macro_f1'] >= .5

def test_local_lexicon_sentiment():
    assert local_lexicon_sentiment('profit growth approved') == 'positive'
    assert local_lexicon_sentiment('loss warning') == 'negative'
    assert local_lexicon_sentiment('board meeting update') == 'neutral'
