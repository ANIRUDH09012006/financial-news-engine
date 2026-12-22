"""End-to-end company mention and polarity evaluation on predicted spans."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Iterable, Mapping


@dataclass(frozen=True)
class Mention:
    document_id: str
    start: int
    end: int
    text: str
    company_id: str | None
    polarity: str
    model_version: str


def resolve_company(surface: str, aliases: Mapping[str, Iterable[str]]) -> str | None:
    """Return a unique company ID for an exact normalized alias, else ``None``."""
    key = " ".join(surface.casefold().split())
    matches = [company for company, names in aliases.items()
               if any(key == " ".join(str(name).casefold().split()) for name in names)]
    return matches[0] if len(matches) == 1 else None


def make_mentions(document_id: str, text: str, spans: Iterable[tuple[int, int]],
                  aliases: Mapping[str, Iterable[str]], polarity: str,
                  model_version: str) -> list[Mention]:
    """Build offset-preserving mentions from predicted spans.

    Invalid or out-of-bounds spans raise instead of silently changing the model
    output; unknown and ambiguous aliases remain unresolved.
    """
    result = []
    for start, end in spans:
        if not (0 <= start < end <= len(text)):
            raise ValueError("mention span is outside document bounds")
        surface = text[start:end]
        result.append(Mention(document_id, start, end, surface,
                              resolve_company(surface, aliases), polarity,
                              model_version))
    return result


def exact_mention_metrics(gold: Iterable[Mention], predicted: Iterable[Mention]) -> dict:
    """Score exact ``(document, offsets, company, polarity)`` matches once."""
    gold_keys = {(m.document_id, m.start, m.end, m.company_id, m.polarity) for m in gold}
    pred_keys = {(m.document_id, m.start, m.end, m.company_id, m.polarity) for m in predicted}
    tp = len(gold_keys & pred_keys)
    precision = tp / len(pred_keys) if pred_keys else 0.0
    recall = tp / len(gold_keys) if gold_keys else 0.0
    return {"precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall)
            if precision + recall else 0.0,
            "correct": tp, "gold": len(gold_keys), "predicted": len(pred_keys),
            "resolved_predicted": sum(m.company_id is not None for m in predicted)}


def mention_records(mentions: Iterable[Mention]) -> list[dict]:
    """Return JSON-ready records without losing raw offsets or surface text."""
    return [asdict(mention) for mention in mentions]
