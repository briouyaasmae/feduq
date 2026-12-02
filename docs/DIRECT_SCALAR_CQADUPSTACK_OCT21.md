# 21 October 2026: direct scalar and protocol-fixed CQADupStack follow-up

**Source-only reproducibility supplement.** This note describes *separate* experiments extending the earlier revision. Full raw archives, build-stage judged-label subsets, generated tables and execution notebooks remain in the author evidence package and are **not** distributed by this proposed public code release.

## Mechanisms and privacy object

The retrospective pooled-constant comparison (MSE 0.143384) is a **post-hoc transformation of already released private noisy histograms** and should never be confused with a fresh direct release.

The fresh scalar release clips a donor's labeled residuals to [-1,1], takes their fixed-count mean and adds Laplace noise with scale 2 / (n*epsilon) under replacement adjacency and public n. Equivalently, if the donor message is defined as the residual sum, sensitivity and scale are 2 and 2/epsilon before dividing by n. The separate three-bin release uses noisy counts and clipped sums with nominal per-release epsilon divided between vector releases; same nominal epsilon does not mean equal noise variance or equal private statistic. Fixed public predictors/features, public participation, ideal real-valued Laplace noise, and no subsequent raw-label disclosures are the protection boundary. Repeated releases on overlapping records require composition, and software floating-point noise is **not certified exact pure-DP**. This is not institution-level or complete RAG privacy.

## Development-only MedQuAD sensitivity (B)

Eight previously used MedQuAD publisher source groups; epsilon=4 per simulated message: direct scalar MSE 0.139584, fresh three-bin private MSE 0.147434, local-only 0.172516. This is neither independent source replication nor an incremental routing-gain demonstration.

## Protocol-fixed CQADupStack follow-up

Stats subforum used for development; nine evaluation subforums, eight already used in earlier calibration analyses, used for evaluation: English, Gaming, GIS, Mathematica, Physics, Programmers, TeX, Unix, Webmasters. Each includes 400 queries and a 3,000-document candidate subset. **Construction forces all relevant judged documents for selected queries into each subset**, making the results conditional on gold-enriched retrieval pools, not unrestricted BEIR collection evaluation. Clients are simulated subforums, not independent institutions. Frozen controls: five seeds, one local calibration label, 20 donor labels, 100 simulated noise draws, source-level sign-flip tests with Holm family correction.

| Policy | Equal-source MSE (lower better) |
|---|---:|
| Local-only | 0.124844 |
| Fresh three-bin DP | 0.125197 |
| Fresh pooled-bin/no-gate | 0.124392 |
| Fresh direct scalar DP | 0.123295 |

Exact source-level corrected comparisons of direct scalar: against fresh three-bin DP p=0.011719, against pooled-bin/no-gate p=0.011719, against local-only p=0.085938. **The complete study-fixed MSE criterion failed.** Recorded rule hashes are not third-party preregistration.

At the same exactly matched 50% dense-use quota, local-only and scalar select identical query sets **within every subforum** and their equal-subforum mean nDCG@10 is **0.626234** (not the score in every subforum). Local-only scored above BM25 margin (**0.615515**) and random quota (**0.570508**), so that ranking advantage cannot be attributed to the scalar message. A query-independent additive calibration scalar cannot reorder query scores unless clipping/tie conditions intervene. Under the separate symbolic threshold utility with lambda=0.10, local-only = 0.587009, scalar = 0.583495 and fresh three-bin DP = 0.583822. Scalar is worse than local-only in eight of nine sources (Holm p=0.054688) and **the study-fixed threshold-confirmation family also failed**. Symbolic utility is not observed serving cost or latency.

The scalar has a lower *prediction error* than the three-bin private baseline, but the experiments do **not** establish an incremental federated retrieval-policy benefit over local-only. See the manuscript, supplement and `results/aggregated/C_primary_tests.csv` for precise estimands and test definitions.

## Usage and publication caveats

- `notebooks/current/06_direct_scalar_reviewer_proofing.ipynb`: new calibration protocol plus results analysis; requires outputs from earlier data construction in Kaggle.
- `notebooks/current/07_cqadupstack_source_builder.ipynb`: judged dataset/subset builder and freezer; depends on public dataset availability and Kaggle setup. Not claimed executable end-to-end offline.
- `results/protocols/`: primary protocol snapshots; `results/aggregated/`: aggregate outcome statistics.
- No raw patient posts, non-public medical data, secrets or large source archives are included. Public benchmark relevance judgments are pre-existing; there was **no new human adjudication**.
- Historical status, updated 2 December 2026: Apache-2.0 is authorized and the Table 6 full rerun is verified. A DOI is not asserted, and third-party model/dataset redistribution is not authorized by the software license.
