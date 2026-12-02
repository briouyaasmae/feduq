# Retrospective - retrospective original-style controller stress test

This is a reproducible **within-benchmark reanalysis**, not independent source-level confirmation or preregistration. It uses previously inspected numeric retrieval traces from seven collections, including source overlap with earlier studies. The notebook no longer embeds numeric retrieval traces. It validates an author-supplied private numerical archive against its SHA-256 digest and recomputes the analysis when the authorized data are attached; see `docs/PRIVATE_NUMERICAL_INPUTS.md`.

## Scope and differences

- Original historical gate used post-dense bootstrap mean-score interval width and blended threshold with `lambda=min(1,n/30)`.
- New stress test uses `lambda=n_local/(n_local+20)`, five local labels, fixed source-size profiles and RRF10/RRF60 outcomes. It therefore tests a related aggregation question, not an identical old implementation.
- RRF values are smoothing constants over already computed BM25 and dense results; no cost saving, verified-tier operation or answer-level safety follows.
- Original raw high-width-means-failure AUROC was 0.243759, whereas supervised fitted-width and simple score standard deviation both reached roughly 0.756-0.758. The failure label was no relevant dense hit, not an unsupported generated answer.
- Severe imbalance: weighted 0.530241, local 0.527490, median 0.526365, fixed RRF10 0.535586 nDCG@10; neither protocol-fixed Holm-corrected comparison supports a difference.
- Scalar threshold offsets cannot change actions at exact per-client selection quota. The DP claim covers one ideal clipped mean+percentile pair per donor; epsilon=4 is not the full experimental sweep (which includes non-private alternatives).
- Manipulated-largest-donor analyses measure movement in the prior, not attack-time retrieval gains or Byzantine security.

## Evidence and reproducibility

The `results/aggregated/reviewer2_*` tables are direct aggregate/subset copies of the uploaded experiment outputs. Protocol and action-hash records are under `results/protocols/reviewer2_*`. The journal evidence archive retains the full saved action traces and full report. The GitHub snapshot does not include raw question-level result archives, data provider texts, manuscript or reviewer response.

The protocol hash is an internal lock for the analysis, not external preregistration. A separate small audit of the uploaded results archive found its 25 listed checksums consistent. Please run the notebook to independently reproduce on a supported Kaggle environment; the journal package does not claim it reproduced the original retrieval provider downloads from scratch.

## Matched Table 5 attribution boundary — 2 December 2026

The executed local/global blending coefficient for the separate matched historical post-dense Table 5 comparison was not recovered from the supplied source/output record. Neither the written min(1,n/30) rule nor the later fixed 0.5 neural-replay rule can be attributed to that table. This limit is explicit in the manuscript and Supplementary Table S30.
