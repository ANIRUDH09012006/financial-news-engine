from __future__ import annotations
import re

def match_entities(text: str, aliases: dict[str, list[str]]) -> list[dict]:
    out=[]
    for ticker, names in aliases.items():
        for alias in names:
            if re.search(r"(?<![A-Za-z0-9])"+re.escape(alias)+r"(?![A-Za-z0-9])", text, re.I):
                out.append({"ticker": ticker, "evidence": alias, "method": "alias"}); break
    return out
