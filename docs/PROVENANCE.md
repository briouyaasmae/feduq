# Reproducibility and source provenance

The manuscript claims were checked against distinct result-archive families and preserved in a separate private author-review evidence package. **This public-ready source archive intentionally excludes the original raw outcome ZIP files** because those may embed source text, hashed query identifiers, and research-specific private-statistic transcripts. They may instead be deposited separately after data-governance review.

For the privacy--utility sensitivity study, `results/aggregated/frozen_primary_tests.csv` is independently recomputed from source-level results. `results/aggregated/privacy_frontier.csv` and `matched_budget_means.csv` are exported aggregate summaries. The source notebook in `notebooks/current/04_privacy_utility_coldstart.ipynb` generates new data from original public sources; the recorded archive that was independently audited is not an execution-signed identical-code artifact. Reruns with secure Laplace randomness will differ samplewise.

Historical controller source snapshots and private experiment archives are intentionally excluded from this source-only release. Notebooks 15, 16, 17 and 19 require authorized numerical traces for full execution. The exact linkage between some older archival executions and code snapshots was not independently established.

Publisher’s official Springer LaTeX class is not bundled. PDF previews in the submission package are generic visual-QA artifacts, not publisher-class proofs.
