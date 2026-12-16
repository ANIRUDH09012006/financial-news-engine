from src.entities import match_entities
from src.topics import classify_topic
def test_entity_and_topic_rules():
    assert match_entities('Apple earnings rise', {'AAPL':['Apple']})[0]['ticker']=='AAPL'
    assert classify_topic('Company reports earnings and revenue')[0]=='earnings'
