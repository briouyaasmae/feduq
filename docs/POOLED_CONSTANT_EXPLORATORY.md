# Retrospective DP pooled-residual constant check

This **post-hoc** F15 diagnostic uses the *same* already released DP noisy count and residual-sum histogram vectors. It does not query new private records, rerun retrieval, or incur a new release in that recorded experimental transcript. If run on fresh genuinely private datasets, every release would require its own privacy accounting.

At epsilon=4 per original release and one target label, eight previously explored MedQuAD source groups and five seeds gave source-equal MSE: local 0.172516, aligned three-bin DP correction 0.149139, pooled DP constant correction 0.143384, privileged non-private donor mean residual correction 0.138982. The pooled correction was better in 7/8 sources. Three original baseline MSE columns were reconstructed from individual public queries and original messages within floating-point tolerance before the new analysis.

**Interpretation:** Feature-conditioned donor residual corrections were **not necessary** to obtain the originally observed within-study MSE gain; simple bounded residual pooling is a plausible explanation. These outcomes are exploratory, use previously examined data and are not independent replication, causal attribution, a certified formal privacy deployment, or evidence of better routing than BM25-margin/local-ridge. The original full multi-budget transcript had an idealized cumulative epsilon <=77.5 per source; the post-hoc calculation adds no noise draw or further privacy message.

To reconstruct, extract the original F15 results ZIP and run:

```bash
python scripts/verification/explore_pooled_constant_from_existing_releases.py \
  --results-dir /path/to/extracted/F15_results \
  --notebook notebooks/current/04_privacy_utility_coldstart.ipynb \
  --out-dir /tmp/pooled_check
```

Check your notebook filename in `notebooks/current/` before running the command. If your source filename differs, substitute its exact path. The script checks its reconstruction against saved F15 source-level MSE columns before reporting new results.
