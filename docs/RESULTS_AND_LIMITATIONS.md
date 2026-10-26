# Independently checked results and claim boundaries

## Positive calibration findings

Five-label ArguAna/SciDocs pilot: private-peer MSE=0.006963 vs local-only 0.007257, relative reduction 4.05%, exact simulated-client test p=0.0274; not reproduced by a separate eight-subforum study.

One-label MedQuAD source-level sensitivity: private-peer MSE=0.149139 vs local-bin 0.172516 (13.55% lower), exact two-sided eight-source paired sign-flip p=0.0078125, Holm adjusted p=0.03125; shuffled-peer MSE=0.151320 vs private-peer 0.149139, exact p=0.015625, Holm adjusted p=0.046875. Eight sources, five reused splits, no independent institutional replication. These are in-study tests on a corpus used previously.

## Retrieval decision value

The development-selected anchored policy assigns peer weight alpha=0 and matches BM25-margin exactly at nDCG@10=0.695151 for five labels and 50% dense calls. Standalone private peers score 0.658978 and five-label local ridge 0.686606. A positive calibration MSE contrast does **not** establish operational routing superiority.

## Privacy

Each idealized per-source release uses separate epsilon allocations for count and clipped residual-sum vectors with public fixed bins; text, membership and evaluation exports are not protected. At five seeds and epsilons 0.5, 1, 2, 4, 8, the maximal basic sequential bound per source is epsilon=77.5, not epsilon=4 for the complete sweep. Finite-precision exact DP is not independently certified.

## Evidence limits

Public question--answer pairs give incomplete associated-answer relevance; sources are simulated clients. Different experiments have non-comparable causal estimands. No prospective health system deployment, cost-saving superiority, clinician-verified grounding, or independent execution-hash authentication is claimed.

## Held-out QASPER scientific-evidence follow-up

On QASPER's official paper-disjoint test split, the supervised pre-dense private-peer calibrator failed its two frozen primary replication tests. With one local label and epsilon 4 per message, the paper-equal MSE was 0.133789 for aligned DP, 0.133168 for local-only and 0.135038 for bin-permuted DP. The predeclared eight-group tests found an adverse DP-minus-local reduction of -0.001002 (Holm-adjusted p=0.09375) and a small alignment benefit of +0.000607 (p=0.367188). This does **not** establish cross-domain transfer. The public ridge predictor was trained on the QASPER training split, so the held-out experiment is not zero-shot. Simulated clients are not independent institutions and no new human validation was performed. See `docs/QASPER_FOLLOWUP.md` for the endpoints and assumptions.

## New exploratory mechanism control

The constant DP pooled-residual control gave MSE 0.143384 on already investigated one-label medical-FAQ sources, versus three-bin private 0.149139 and local-only 0.172516. The privileged non-private donor mean residual control scored 0.138982. This was constructed after seeing the F15 results, not in the prespecified statistical family. It limits claims of feature-specific calibration and does not imply retrieval or latency superiority. The alpha=0 fallback was selected using one public GHR source development cohort.


## Additional new-source direct-scalar test (21 October 2026)

The directly simulated scalar uses new, separately noise-calibrated releases, unlike the historical postprocessed pooled constant. In nine previously unused CQADupStack subforums, scalar MSE=0.123295 vs fresh private three-bin MSE=0.125197 (Holm p=0.011719), but versus local-only MSE=0.124844 the result was not significant (Holm p=0.085938); the full planned MSE family **failed**. Its fixed-50%-quota decisions tie local-only at nDCG@10=0.626234, and the symbolic threshold test likewise **failed** (0.583495 vs 0.587009 local-only). Each test subforum uses a gold-enriched 3,000-document pool built from public judged labels, not the full BEIR corpus. Results do not demonstrate incremental private-peer retrieval benefit. See `docs/DIRECT_SCALAR_CQADUPSTACK_OCT21.md`.


### Retrospective seven-source follow-up reanalysis

Bootstrap width is positively associated with dense retrieval effectiveness, invalidating the original raw width-as-failure direction (mean AUROC 0.244, while learned-reverse width 0.756 and simple score standard deviation 0.758). Weighted aggregation reaches 0.530241 nDCG versus local-only 0.527490 in severe constructed imbalance, but source-level Holm-corrected exact p=0.53125; median-vs-weighted p=0.28125. Fixed RRF10 exceeds the weighted controller in all seven source means. Different RRF60 usage fractions mean the threshold policies do not measure equal-cost superiority. Results are retrospective and not a new independent benchmark.


### Later exploratory conditional-routing controls

The six-source incremental private peer method underperformed its public-plus-local baseline. Three-source query-conditional federated learning improved the five-label personalized model slightly but remained below public-only and public-QPP baselines. A separately guarded three-source policy accepted no peer models and tied guarded local-only exactly after the per-source sampling error was repaired. These are **not** favorable federated deployment claims.
