from src.company_eval import Mention, exact_mention_metrics, make_mentions


def test_predicted_mentions_preserve_unicode_offsets_and_resolve_unique_alias():
    text = "Société Générale rose; SG fell."
    sg_start = text.index("SG")
    mentions = make_mentions("doc-1", text, [(0, 16), (sg_start, sg_start + 2)],
                            {"socgen": ["Société Générale"], "sg": ["SG"]},
                            "positive", "fixture-v1")
    assert mentions[0].text == "Société Générale"
    assert mentions[0].company_id == "socgen"
    assert mentions[1].company_id == "sg"


def test_ambiguous_alias_stays_unresolved_and_exact_score_counts_polarity():
    aliases = {"a": ["Acme"], "b": ["Acme"]}
    predicted = make_mentions("doc", "Acme rose", [(0, 4)], aliases, "positive", "v1")
    gold = [Mention("doc", 0, 4, "Acme", None, "negative", "gold")]
    result = exact_mention_metrics(gold, predicted)
    assert predicted[0].company_id is None
    assert result == {"precision": 0.0, "recall": 0.0, "f1": 0.0,
                      "correct": 0, "gold": 1, "predicted": 1,
                      "resolved_predicted": 0}
