# Independent follow-up retrospective percentile and donor-size analysis (24 October 2026)

This is a **post-review, exploratory reuse** of seven previously examined retrieval-outcome traces from the October 23 retrospective earlier seven-source stress experiment. It is **not** an independent external benchmark, a fresh execution of the original v6 neural pipeline, a new non-IID client-partition experiment, or five-label supervised action learning.

## Protocol

- Fixed source families: ArguAna, CounselChat, MentalChat16K and four further archived source collections (full names and split counts in `results/aggregated/r1_postreview_source_counts.csv`).
- Five re-used seeds: 17, 23, 41, 59, 83; one source is the inferential unit, not a seed/query.
- Source-wide width thresholds: 50th, 75th and 90th percentiles.
- Number of donor source summaries: 2, 4 and 6; donor collections are reused, not newly enrolled organizations.
- Simulated public donor-size weights: Dirichlet alpha of 0.1, 1.0 and 10.0. This does **not** generate new client label distributions.
- Policies: local-only, unweighted, size-weighted and median; widths estimated from five **score observations**, not five relevance labels.
- All 27 factorial conditions reuse the same retrieval judgments; the 27 contrasts are exploratory and dependent.

## Reported direction and controls

At percentile 75%, six donors and Dirichlet alpha 1.0, source-equal local-only, size-weighted and median nDCG@10 are approximately **0.5237**, **0.5287** and **0.5294**. The matched source-equal fixed-RRF10 result is approximately **0.5356**, above the sharing policy. The exploratory mean size-weighted improvement over local-only is about **0.0050**, without a confirmatory source-level significance claim (two-sided exact sign-flip p=0.297 in the archived review).

The different sources may route different fractions to the RRF60 option. RRF10 and RRF60 both use the dense retrieval result in the historical setting. Hence action-rate changes are **not measured compute savings** or equal-budget improvements. Under an exact 50% selected-query quota, a common scalar threshold shift cannot change selected query order (the saved source/seed invariance table supports this claim). The full sweep should not be reported as a single epsilon=4 deployment transcript: each simulated release represents an alternative condition requiring separate privacy accounting if actually published or combined.

## Source artifacts

Notebook: `notebooks/current/19_reviewer1_percentile_and_donor_size_retrospective.ipynb`.

All source/seed/policy means, mean-based summaries, split counts, exact quota checks and independent recomputations are stored as `results/aggregated/r1_postreview_*.csv`.

Run `python scripts/verification/verify_r1_sensitivity.py` from the repository root. This checks the 3,780 source/seed/policy numerical recomputations and cross-checks aggregate means using Python's standard library. It **does not** rerun neural retrieval or verify that the underlying benchmark provider licenses permit public redistribution of the privately held numerical judgment trace.

The private numeric input ZIP and raw execution ZIP are preserved in the **separate author-controlled evidence archive**, not silently added to this public repository.

**Public-source release adjustment:** the notebook no longer embeds query-level numerical outcomes. Supply an authorized external numeric ZIP; exact archive/member hashes are checked. See `docs/PRIVATE_NUMERICAL_INPUTS.md`.
