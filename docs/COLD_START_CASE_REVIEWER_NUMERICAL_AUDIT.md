# FedUQ-Router: Cold-start decision-level evidence and submission audit

**Audit date:** 24 October 2026. **Submission milestone:** 27 October 2026.  
**Question:** Is there a concrete, defensible situation in which privately released peer-calibration information improves *retrieval decisions* beyond local-only and nonfederated baselines?

## Executive finding

**Yes, within a restricted and retrospective technical-community simulation, but not as an independent proof of general or original-controller superiority.** In nine CQADupStack communities with only five local labels, the *later supervised pre-dense query-conditional extension* scored **0.622384 nDCG@10**, versus **0.595126 local-only**, **0.618891 three-feature BM25 ensemble**, **0.619390 BM25 NQC**, and **0.579736 permuted peer releases** at exactly 50% dense calls. The five-contrast within-dataset Holm-adjusted p-values are **0.023438** versus local, **0.031250** versus ensemble, **0.179688** versus NQC, and **0.019531** versus permuted peer labels. The positive technical-community evidence is real within this experimental construction.

Eight MedQuAD publisher collections also show **0.745433 versus 0.735501** for five-label local-only (**8/8** favorable; within-dataset Holm p=**0.039062**). However, private peers do **not** significantly exceed the MedQuAD BM25 ensemble (**0.744184**) or the label-permuted release (**0.743452**; both adjusted p=**0.656250**). The DP-noise lower-bound control **0.746479** is numerically better than the main private model on MedQuAD. These are not clinical outcomes.

## Independent numerical verification

All tests were recomputed from the original `FedUQ_From_Scratch_Results.zip` numerical output and the source notebook, rather than copied from the case-study presentation:

- 23 original SHA-256 file-manifest entries verified by byte hash.
- 3,570 policy-level records and **115,140** query-policy rows checked.
- **510** unique source/seed/policy nDCG means recomputed from per-query observations to within `1e-12`.
- **340** source/seed/opponent action-switch comparisons independently recalculated, including sign and net gain.
- All source/seed quota counts identical across the matched policies.
- Original exact two-sided source-level sign-flip p-values, source-bootstrap 95% intervals, and five-test-per-dataset Holm values reproduced to numerical precision.
- Five seeds are **17, 23, 41, 59, 83**. The number `44.6` in an older aggregated source table was the arithmetic mean of numeric seed identifiers, **not** a sixth seed; the corrected tables preserve the true seed labels and average the scores only.
- Source/seed query groups are reused; only source groups, not 115,140 query-policy rows or five seeds, serve as the within-study inferential units.

## Multiple-testing protocol: two transparent interpretations

| Dataset | Comparison | Raw exact p | Holm within 5 tests in dataset | Holm across all 10 source-family tests |
|---|---|---:|---:|---:|
| CQADupStack | Private vs five-label local | 0.0078125 | 0.0234375 | 0.0625000 |
| CQADupStack | Private vs BM25 margin | 0.00390625 | 0.01953125 | 0.0390625 |
| CQADupStack | Private vs permuted peers | 0.00390625 | 0.01953125 | 0.0390625 |
| CQADupStack | Private vs BM25 ensemble | 0.0156250 | 0.0312500 | 0.0937500 |
| CQADupStack | Private vs NQC | 0.1796875 | 0.1796875 | 0.7187500 |
| MedQuAD | Private vs five-label local | 0.0078125 | 0.0390625 | 0.0625000 |
| MedQuAD | Private vs BM25 margin | 0.0859375 | 0.3437500 | 0.4296875 |
| MedQuAD | Private vs permuted peers | 0.2656250 | 0.6562500 | 0.7187500 |
| MedQuAD | Private vs BM25 ensemble | 0.5312500 | 0.6562500 | 0.7187500 |
| MedQuAD | Private vs NQC | 0.2187500 | 0.6562500 | 0.7187500 |

The archived code defines a *five-comparison family within each dataset*, but that choice was not independently preregistered before the data families were explored. The ten-comparison Holm column is an explicit stricter sensitivity analysis, not a retroactive replacement of the saved code. A reviewer who treats both source families as one inferential family would not regard the BM25-ensemble or local-only improvement as corrected-significant, although the CQADupStack permuted-peer contrast remains so.

## Mechanism and meaningful operational effect

A receiver has five judged questions. Related simulated source clients each use the available 40% calibration split to form a seven-coordinate statistic based on bounded BM25 pre-dense features and clipped dense-minus-BM25 benefit labels. The private ideal release uses independently added Laplace noise of scale `2/epsilon = 0.5` per coordinate at epsilon=4 under the stated **replacement-of-one-label-only** adjacency model. Feature values, source/record identity, cohort membership and source texts are treated as public and are **not protected**. The ideal release is epsilon=4 for **one** specified donor-message transcript, not the many alternative runs and privacy sweeps. Non-cryptographic random-number generation is used for reproducibility, not certified production DP.

Within fixed 50% selection quotas, FedUQ differs from five-label local routing on **3,238** action bits across CQADupStack's source/seed records (1,619 selected additions, 1,619 removals) and **3,062** across MedQuAD (1,531 additions and 1,531 removals). CQADupStack has 959 beneficial and 155 harmful selected additions, plus 235 beneficial and 542 harmful removals. MedQuAD has 745 beneficial and 247 harmful selected additions, plus 279 beneficial and 619 harmful removals. The full nDCG endpoint, not switch counts alone, determines the numerical gain.

## Construction and generalization limits

1. **CQADupStack:** the nine technical-community source groups came from a previously examined benchmark family. The model ranks a 3,000-document *gold-enriched* subset per community: all judged-positive documents for the selected 400 queries were added before hash-selected distractors. This is not the unrestricted official BEIR full-corpus retrieval task, and the artificial candidate denominator can inflate apparent retrieval effectiveness.
2. **MedQuAD:** eight publisher-group source clients are simulated using public medical information Q&A pairs. Up to 850 linked-answer documents and 400 queries are used per source. Each query's designated associated answer is treated as a single positive label, not an independent clinical assessment. **255** rows with cross-publisher duplicate question text were removed (91 duplicated hashes). Receiver and donor clients are *not* actual clinical institutions.
3. **Privacy:** the model protects a hypothetical label summary under ideal stated assumptions, not entire queries, document corpora, public labels, client sizes or the full experimental release transcript. Five reused seeds or five epsilon variants cannot all inherit the one-message epsilon=4 guarantee.
4. **Controls:** MedQuAD's informative donor advantage is not distinguishable from its label permutation under the tested site inference. The technical setting does not establish NQC superiority. A noise-aware lower-confidence-bound private variant is numerically competitive, showing that the exact reported score is not unique to one fixed predictor.
5. **External evidence:** subsequent multilingual MIRACL and English LoTTE full-corpus studies did not confirm private-peer superiority; LoTTE shares StackExchange family provenance with CQADupStack. The distinct historical *post-dense width/RRF controller* also fails several stronger action comparisons. These negatives stay visible.
6. **Not new experiments:** this audit validates archived outputs and source paths; it does not independently rerun models, pre-register hypotheses, re-annotate relevance, or create a fresh out-of-family source confirmation.

## Scientific decision for the 27 October response

Use **"within-family five-label specialist technical Q&A onboarding"** as the concrete, measured application of the *later query-dependent private peer-calibration extension*. Present five-label local, BM25 ensemble, NQC and permuted-peer results together, with both Holm-family definitions, source/evaluation limitations and negative external replication. Do **not** rename this as a successful replication of the original RRF-width controller, do not claim production clinical or end-to-end privacy, and do not revise routing parameters from previously inspected test judgments.

No additional Kaggle *training* run is required to verify the archived positive comparisons. A self-contained notebook is included to independently recompute these figures and source decisions offline. A genuinely new external replication could address generalization in a future study, but completing a new selection/training/held-out validation within three days is not a prerequisite for publishing the above as bounded exploratory evidence.

## Outstanding editorial gates

Official publisher `sn-jnl.cls` build against the actual current journal template; author/coauthor signoff; bibliography-field validation; portal title/declarations/data-availability fields. This audit does not certify any of those checks as completed.
