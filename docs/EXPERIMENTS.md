# Experiment inventory and implementation identity

The studies are separate protocols. Naming them after notebook versions in a scholarly manuscript is discouraged; these filenames are purely code-location aids.

| Code notebook | Target setting | Key finding | Identity |
|---|---|---|---|
| `01_independent_calibration_transfer.ipynb` | Official ArguAna/SciDocs test; exploratory counseling transfer | Frozen pooled local-only test did not confirm private benefit | Later pre-dense supervised extension |
| `02_counseling_matched_budget.ipynb` | MentalChat16K, 50% dense budget, local and placebo controls | Some positive weaker controls; BM25-margin/local-ridge stronger | Later pre-dense supervised extension |
| `03_medical_faq_source_replay.ipynb` | MedQuAD publishing sources and localhost serving | Peer signal vs selected controls; no benefit over strong local baseline | Later pre-dense supervised extension |
| `04_privacy_utility_coldstart.ipynb` | MedQuAD one-label calibration, epsilons 0.5/1/2/4/8, 0-10 labels | Positive within-study calibration MSE; alpha=0 at decision endpoint | Later pre-dense supervised extension |
| `05_scientific_evidence_heldout_calibration.ipynb` | QASPER paper-disjoint within-paper evidence, one-label epsilon=4 | Frozen private-versus-local and alignment tests fail; no retrieval gain | Later supervised extension, not zero-shot or original width gate |
| Historical original-controller sources (not bundled) | Earlier prototype components | Research archives are retained privately and are not part of this source release | Reproduction requires separately authorized originals |

The original post-dense gate uses bootstrap dense-score width and reciprocal-rank-fusion smoothing. It has no pre-dense cost-saving property. New extensions predict the value of executing BM25-only versus dense retrieval using sparse-side features. They must **not** be pooled as one identical algorithm and have different privacy release mechanisms.

No human validation or annotation workflows are included as a required step.


## Retrospective post-dense stress analysis (retrospective)

The single new notebook in this release assesses bootstrap width direction and QPP alternatives, weighted and robust percentile priors, synthetic donor imbalance, one ideal DP mean-plus-percentile release, manipulated-client prior sensitivity and exact-quota ordering invariance. It is a reanalysis of existing numerical traces with a different local/global blend from the original controller. It does not provide new independent validation, nor does it validate claims of avoided dense calls. See `docs/REVIEWER2_POST_DENSE_RETROSPECTIVE.md`.


## Exploratory conditional extensions after the last manuscript snapshot

The three notebooks numbered 12-14 each implement a different conditional decision policy. They retain unfavorable outcomes and are not independent successful replications of the original post-dense controller. See `docs/LATE_OCTOBER_EXPLORATORY_STUDIES.md` and the small aggregate result tables. The reviewer-specific stress notebook is now numbered 15.

## Additional Oct 27 deadline audit sources

- `16_later_october_controller_attribution.ipynb`: source-overlapping original-style controller attribution on later neural-reranker traces, archived fixed-weight action replay exact, federation minus local negative.
- `17_shared_neural_budget_sensitivity.ipynb`: source-overlapping matched global rerank *count* sweeps; peer advantage unsupported; low-width-first diagnostic exploratory, not fresh validation.
- `18_physical_tiers_measured_latency_SCIFACT_SPLIT_FIXED.ipynb`: new and separately executed BM25/hybrid/reranker serving path. On T4, matched 25% reranking reduces query-path time but random selection slightly exceeds width selection in nDCG. See `docs/OPTIONAL_REAL_PHYSICAL_TIERS.md`.

## Post hoc percentile and donor sensitivity (24 October 2026)

Notebook `19_reviewer1_percentile_and_donor_size_retrospective.ipynb` is an exploratory width-percentile/donor-count/simulated-size analysis. It reuses prior seven-source outcomes. Executed aggregate tables and a source/seed comparison check are distributed under `results/aggregated/r1_postreview_*.csv`. See `docs/REVIEWER1_RETROSPECTIVE_SENSITIVITY_OCT24.md`. It is not a retriever-training run, original-v6 verification, independent new non-IID split, or positive primary matched-budget result.
