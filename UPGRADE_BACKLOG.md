# Upgrade backlog

- [x] Add reusable exact-span company resolution and mention-level scoring on predicted spans (`src/company_eval.py`). Independent company-ID labeling at corpus scale remains open.
- Add temporal/publisher-disjoint splits, near-duplicate detection, full-article text labels, and uncertainty intervals.
- Evaluate open-corpus retrieval over entire filings, human-grade answer semantics, and validate citations for individual claims. The reduced FinanceBench experiment reports strict exact-match and token-F1 only.
- Add timestamp-aligned stock-return and news sentiment exploratory correlation with a licensed price source. No trading or predictive claim.
- Add provider-authorized remote update jobs and restart recovery. Local append/replay is already tested.
