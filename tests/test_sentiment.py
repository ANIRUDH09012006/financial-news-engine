from src.sentiment import evaluate_sentiment, train_sentiment
def test_sentiment_train_and_evaluate():
    x=['profit rises','strong revenue','losses deepen','weak outlook','profit grows','loss expands']
    y=['positive','positive','negative','negative','positive','negative']
    model=train_sentiment(x,y); result=evaluate_sentiment(model,x,y)
    assert result['support']==6 and result['macro_f1'] >= .5
