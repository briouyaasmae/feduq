[![DOI](https://zenodo.org/badge/github/1434567877.svg)](https://doi.org/10.5281/zenodo.24752234)

# FedUQ reproducibility repository

## Verified Table 6 reproduction — 2 December 2026

Run `notebooks/reproduction/table6_verified_kaggle.ipynb` in Kaggle with Internet and a GPU, then Run All. The successful recorded run used the original public CQADupStack and pinned MedQuAD archives plus the pinned MiniLM model. The CQADupStack archive is approximately 5.34 GB; model and package downloads are additional. A full rerun rebuilt neural and lexical retrieval and matched the archived Table 6 results.

Independent local checks confirmed 115,140 query-policy records, 510 source/seed/policy means and all ten primary comparisons under both Holm families. CQADupStack nDCG@10 is 0.6223835853388454, raw ensemble p=0.015625, within-dataset Holm p=0.03125 and across-dataset Holm p=0.09375. The largest source/policy difference is 2.220446049250313e-16. See `reproduction/verified_kaggle_run_2026-12-02/` for source-level results, receipts, actual environment and dependency freeze.

Offline aggregate check, from the repository root:

```sh
python reproduction/reproduce_table6.py
```

Full query/action verification after generating a fresh run:

```sh
python reproduction/verify_fresh.py PATH_TO_NEURAL_RESULTS results/aggregated/coldstart_source_means.csv CHECKS
```

The journal review package contains the complete fresh numerical archive. This GitHub package deliberately contains code, source-level aggregate results and verification receipts; it does not contain that query-level archive, raw datasets, qrels, corpus text, model weights, manuscript PDFs, response letters or editorial correspondence. Historical restricted trace inputs remain separately authorized. A reader can regenerate notebook 08's fresh results from its public source downloads. Historical audit receipts preserve the scope of the checks done at their original time; the new rerun receipts establish the subsequent full reproduction.

This is retrospective reduced-corpus reproduction, not a new independent dataset evaluation, full-corpus leaderboard result, measured latency study or privacy guarantee for public-seeded messages. No controlled bootstrap-count sensitivity experiment was added. No historical Git commit or environment lock is invented.

## License

Original project software and accompanying original documentation are licensed under
[Apache-2.0](LICENSE). See [NOTICE](NOTICE) and [licensing scope](docs/LICENSING.md).
The submitting author confirmed authorization from coauthors and relevant rights
holders on 2 December 2026. Third-party data, models and dependencies retain their
own terms; no raw corpus, model checkpoint or private query-level archive is bundled.

---

 Federated Calibration of Retrieval Decisions with Limited Local Supervision

FedUQ-Router research source and numerical reproduction materials.

Research code and aggregate numerical results for an associated manuscript. **This repository deliberately contains no manuscript, journal proofs, response letter, restricted source texts, standalone query-level output archives or archived result ZIPs. Four retrospective notebooks require author-supplied benchmark-derived numerical traces; the potentially restricted encoded payloads have been removed from this distribution candidate.** It is not evidence of a published paper or a production privacy guarantee.

## Research question and scope

A low-label client might use a bounded calibration summary from other clients rather than centralizing their judged questions. We separately test (1) calibration prediction error, (2) actual retrieval choices at a matched neural-action quota, and (3) generalization under source shift. The historical post-dense bootstrap-width controller is **not** the later supervised pre-dense policy or the separate federated answerability learner.

The main calibrated-uncertainty pilot reduced MSE with private messages under its own study-fixed protocol. Subsequent studies did **not** show general superiority over strong BM25/QPP or local-only routing. An out-of-family multilingual full-corpus study and an English full-corpus long-tail study both failed to confirm transfer; the latter shares StackExchange provenance with CQADupStack. A separate gradient-based verification experiment had a favorable numerical recall difference but failed its article-blocked primary tests. See [new experiment protocols](docs/NEW_STUDIES_AND_CLAIM_BOUNDARIES.md).

## Method and systems boundaries

Only the **privacy-scoped exchange of low-label peer-calibration information**, its explicit release assumptions, and its measured incremental effects are studied as the central contribution. Local retrieval-quality predictors, query selection heuristics and physical reranking serve as **comparators or separate feasibility tests**, not a newly proposed general-purpose retrieval-selection architecture. The historical prototype also accepted an external safety-sensitive priority flag: this code path is retained only as context and is **not** a new crisis classifier, symbolic/neural safety method, clinical triage assessment, model-compression study or mobile deployment result. The original single-node Flower exercise validates controlled message exchange, not networked or cross-institution deployment. The separate physical-serving replay does not validate the historical controller.

For the relation between these components and the supported scientific contribution, see [scope notes](docs/REVIEWER_STRENGTHS_PRESERVED_WITHOUT_CROSS_PROJECT_CLAIMS.md).

## Concrete within-family cold-start use case (24 October 2026 audit)

The later pre-dense query-conditional extension yields a positive **retrospective** specialist technical Q&A example under five local labels and an exact 50% dense-call budget: private-peer CQADupStack mean nDCG@10 0.622384, local-only 0.595126, three-feature BM25 ensemble 0.618891, permuted-peer 0.579736, and NQC 0.619390. The originally specified five contrasts **per source family** yield Holm-adjusted 0.03125 versus the ensemble; a stricter pooled ten-test sensitivity yields 0.09375. MedQuAD has a smaller local-only benefit, no established ensemble/label-permutation benefit. See `docs/COLD_START_CASE_REVIEWER_NUMERICAL_AUDIT.md`.

This study used previously examined source families, a 3,000-document/source gold-positive-enriched CQADupStack sample, linked-answer MedQuAD labels, idealized one-message label-only DP and reused partition seeds. It is **not** an independent full-corpus confirmation, deployment, clinical benefit or validation of the original post-dense controller. Unfavorable full-corpus transfer remains reported. Run the original source-only `08_query_conditional_retrieval.ipynb` to reconstruct retrieval; the new `scripts/verification/audit_coldstart_archive.py` verifies an *already generated* numerical archive supplied separately. The CQADupStack archive and query-level audit inputs are not redistributed here; the retrospective notebook requests authorized numerical input rather than embedding the traces and judgments.

## Reproducing studies

Each source-only notebook under `notebooks/current/` implements one distinct study. **Do not run all twenty notebooks as if they were successive versions of one method.** Set Internet ON in Kaggle and run the notebook for the scientific question being investigated. Recent transfer studies download public-source data automatically; retrospective notebooks 15, 16, 17 and 19 require separately authorized numerical input ZIPs, which are not included in this source-only repository. See `docs/PRIVATE_NUMERICAL_INPUTS.md` for the expected filenames and checksums. Prior notebooks retain their own documented dataset requirements. Notebook-generated result archives stay outside this repository.

The `results/aggregated/` directory contains derived numerical aggregate tables needed for independent numerical comparison. They are not official benchmark submissions or randomized institutional replications.

| Experiment | Notebook | Scientific purpose |
|---|---|---|
| Original calibration transfer | `01_independent_calibration_transfer.ipynb` | Test an existing low-label private calibration estimator |
| Matched counseling retrieval | `02_counseling_matched_budget.ipynb` | Compare actual decisions at equal dense-call quotas |
| Medical information retrieval | `03_medical_faq_source_replay.ipynb` | Test selected routes and observed local execution |
| One-label privacy sensitivity | `04_privacy_utility_coldstart.ipynb` | Isolate private summary messages with severe local-label scarcity |
| Scientific evidence transfer | `05_scientific_evidence_heldout_calibration.ipynb` | Test an independent paper-disjoint evidence cohort |
| Direct scalar message | `06_direct_scalar_reviewer_proofing.ipynb` | Compare multi-coordinate and direct single-coordinate release |
| Overlapping subforum source construction | `07_cqadupstack_source_builder.ipynb` | Construct the limited-candidate English source-family evaluation |
| Query-conditional action transfer | `08_query_conditional_retrieval.ipynb` | Test real benefit-dependent decisions on reconstructed English data |
| Multilingual full-corpus transfer | `09_multilingual_full_corpus_transfer.ipynb` | Evaluate domain shift on eight language-based collections |
| English-only donor compatibility | `10_english_compatibility_transfer.ipynb` | Test automatic donor weighting against strong lexical controls |
| Federated answerability verification | `11_federated_answerability_verification.ipynb` | Separate 32-round gradient-based no-public-label simulation |
| Private peer incremental retrieval | `12_private_peer_incremental_retrieval.ipynb` | Six-source fixed-quota conditional peer test; failed stronger public baseline |
| Query-conditional federated training | `13_query_conditional_federated_learning.ipynb` | Three-source 32-round private federated test; small gain over weakened local variant, not public/QPP |
| Guarded federated fallback | `14_guarded_federated_sampler_corrected.ipynb` | Corrected three-source sampler; guard selected no peer models |
| Retrospective controller stress | `15_reviewer2_postdense_aggregation_stress.ipynb` | Within-benchmark width-direction/QPP/aggregation/DP-release/imbalance tests; no new external validation |
| Later controller attribution | `16_later_october_controller_attribution.ipynb` | Reproduce archived fixed-weight reranker actions and test separate manuscript-rule counterfactual; negative outcomes |
| Global count-quota sensitivity | `17_shared_neural_budget_sensitivity.ipynb` | Retrospective 0/10/25/50/75/100% rerank-budget frontier; low-width directional result exploratory |
| Real serving-path latency (EXECUTED) | `18_physical_tiers_measured_latency_SCIFACT_SPLIT_FIXED.ipynb` | New local-only physical route, not private federation; independently executed previously; optional rerun |

Three late-October exploration studies are documented separately because they change the action learner and do not validate the original controller. None supports reliable incremental federated superiority; see [exploratory study boundaries](docs/LATE_OCTOBER_EXPLORATORY_STUDIES.md).

Earlier additions distinguish (i) later executed-controller attribution, (ii) exploratory count-budget sensitivity, and (iii) a separately executed physically distinct route demonstration. None retroactively establishes that the original post-dense RRF action tiers saved runtime. See [controller attribution and budget analysis](docs/FINAL_ATTRIBUTION_AND_BUDGET_LIMITS.md) and [optional systems demonstration](docs/OPTIONAL_REAL_PHYSICAL_TIERS.md).

The seven-source retrospective reanalysis reports raw high-width-as-failure AUROC 0.244, statistically unconfirmed weighted aggregation advantage, and stronger fixed RRF10 performance. Its different blending formula and repeated-release privacy caveats are documented in [the retrospective study notes](docs/REVIEWER2_POST_DENSE_RETROSPECTIVE.md).

## Interpreting results

1. A calibration MSE improvement is not a matched-budget retrieval benefit. A constant correction cannot change an exact top-quota ranking.
2. A one-release epsilon value cannot be used as the guarantee for an entire repeated experimental transcript; see `docs/DATA_AND_PRIVACY.md`.
3. Simulated sites and random seeds are not independent institutions. Some evidence pools are deliberately reduced and relevance-conditioned.
4. SQuAD given-context verification is **not** sparse/dense retrieval, generated-answer repair, or clinical safety assessment.

## Retrospective donor sensitivity (24 October 2026)

The nineteenth notebook (`notebooks/current/19_reviewer1_percentile_and_donor_size_retrospective.ipynb`) performs an optional, CPU-only retrospective percentile and simulated donor-size study. The executed Kaggle results were checked against previously archived source-outcome traces. Summary CSVs are in `results/aggregated/r1_postreview_*.csv`, and `python scripts/verification/verify_r1_sensitivity.py` recomputes 3,780 saved source/seed/policy comparisons and their descriptive aggregation. **No new real client partitions, new relevance labels, no compute savings, or source-independent replication is claimed.** The notebook has been sanitized: it loads previously derived numeric query-level outcomes from a private author-supplied archive and verifies its hash. No query-level trace is included in this repository. See `docs/PRIVATE_NUMERICAL_INPUTS.md`. Read [scope and result boundaries](docs/REVIEWER1_RETROSPECTIVE_SENSITIVITY_OCT24.md).

## Safety, availability and license

`python scripts/check_repo_safety.py` checks for nonempty notebook outputs and disallowed binary data artifacts. Review all code and dataset redistribution terms before a public push; CI is not a credential or source-license audit. Apache-2.0 was authorized and applied on 2 December 2026; see `LICENSE` and `docs/LICENSING.md`.

## Separate measured serving feasibility (executed 23 October 2026)

The separate eighteenth notebook was run with real SciFact/NFCorpus, Tesla T4, 120 test questions per source and a 25% cross-encoder call quota. Low-width first: 0.5107 nDCG@10 and 63.00 ms/query; always-rerank: 0.5260 and 134.45 ms/query; matched random 25%: 0.5127. Only aggregate source-derived tables are in `results/physical_tiers_20261023/`; query-level decisions, grades and timing records are withheld pending rights review. This measures a different, non-federated serving mechanism, **not** historical FedUQ cost savings. See `docs/OPTIONAL_REAL_PHYSICAL_TIERS.md`.

## Public-release gate: not yet approved

**Release scope:** Apache-2.0 applies to the original project software and original documentation. Third-party numeric benchmark payloads in notebooks 15, 16, 17, 19 and the measured-serving query-level files remain excluded. Analysis code, SHA-256 checks and aggregate tables are included. See `docs/PRIVATE_NUMERICAL_INPUTS.md`, `docs/LICENSING.md` and `docs/PUBLIC_RELEASE_CHECKLIST.md`.


## New from-scratch Reviewer 1 follow-up (26 October 2026)

Notebook 20 **does not require Kaggle input files**. It downloads five BEIR collections and the public pretrained models itself, runs independent full-corpus retrieval, simulates bounded donor-message changes, and measures separate MS MARCO reranker stages. It is an exploratory sensitivity test, not an original controller replication, security guarantee or five-*label* calibration success. The honest size-weighted policy trails fixed RRF10, while matched random reranking outperforms width-based selection. Publicly distributable aggregate tables are in `results/aggregated/r1_fresh_*.csv`; query-level results are excluded pending source-dataset licensing. See [protocol and findings](docs/REVIEWER1_FRESH_BEIR_ATTACK_AND_LATENCY_OCT26.md). Apache-2.0 was subsequently authorized and applied on 2 December 2026.

## Manuscript revision and marked changes (26 October 2026)

The **journal submission archive is separate** from this public-source candidate and contains a LaTeX/PDF redline against the supplied preceding revised manuscript. This repository deliberately does not contain the original paper, revised journal documents, exact raw diffs or private editorial correspondence. The research notebooks and aggregate results are unchanged by the editorial redline update; The current source release is authorized under Apache-2.0; withheld third-party inputs remain outside its scope.

For precise code/data availability and the four private-trace dependencies, see [availability notes](docs/AVAILABILITY_AND_RESTRICTED_REPRODUCTION.md).


## Reviewer 2 reproducibility revision (2 December 2026)

Run `python reproduction/reproduce_table6.py` from this repository root to verify the published source aggregates, the 0.6223835853 CQADupStack mean, and the 0.03125 / 0.09375 Holm corrections. This offline check uses the standard library. Its receipt is in `reproduction/verified_outputs/`. It does not replay the original query-level retrieval computation.

Run `python reproduction/run_table6_from_scratch.py --output-dir RUN` to execute the content-checked original notebook code with the same settings and a chosen output directory. Install notebook dependencies first and allow the pinned public dataset/model downloads. This also executes the original secondary studies. No historical environment lock was supplied; this is a source reconstruction route, not a guaranteed bit-identical hardware replay. The complete 2 December 2026 Kaggle neural/lexical rerun and independent verification are documented at the top of this README; this paragraph originally described the earlier source-reconstruction stage.

`reproduction/table6_provenance.json` records the exact original notebook/code hashes and configuration. The supplied ZIP contains no Git history, so no commit hash is asserted. The protected message is seven noisy feature--gain cross-products; the public feature Gram matrix is additional side information. The top-half decision requires all scores in the evaluation batch. The separately held query-level archive and other historical trace inputs are not bundled.
