def classify_topic(text: str) -> tuple[str, str]:
    t=text.casefold()
    rules=[("earnings", ("earnings","revenue","profit")),("mergers", ("acquire","acquisition","merger")),("markets", ("shares","stock","market")),("macro", ("inflation","fed","interest rate"))]
    for topic, words in rules:
        if any(w in t for w in words): return topic, "rule"
    return "other", "fallback"
