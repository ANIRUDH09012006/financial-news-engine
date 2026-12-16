# Upgrade backlog

- Add a human-reviewed independent entity/topic set and a reviewed company alias universe. The scale benchmark ran with no company alias dictionary: only topic and sentiment predictions were scored for completeness, and no topic or entity precision is claimed.
- Add near-duplicate detection across labeled sources and a temporal or publisher-disjoint split; current cross-source leakage checks remove exact normalized duplicates only.
- Evaluate multi-entity and mixed-polarity headlines without collapsing their entity-level labels, and use separately labeled article bodies for full-text sentiment quality.
- Independently smoke-test the existing Streamlit UI and connect verified database-derived charts. The verification work prioritized CPU benchmark evidence.
- Add warm FinBERT latency repeats, per-model RSS, and uncertainty intervals. This run reports one wall-time and process peak memory, not production latency.
