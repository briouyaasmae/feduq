# Experiment index

Each notebook is a distinct study with its own configuration, input requirements and endpoint. The filenames retain their original identifiers for reproducibility.

| Notebook | Study | Endpoint or scope |
|---|---|---|
| [Notebook 01](../notebooks/current/01_independent_calibration_transfer.ipynb) | Low-label calibration transfer | Calibration error and source transfer |
| [Notebook 02](../notebooks/current/02_counseling_matched_budget.ipynb) | Matched counseling retrieval | Matched dense-call decisions |
| [Notebook 03](../notebooks/current/03_medical_faq_source_replay.ipynb) | Medical FAQ retrieval | Publisher-source routing and serving |
| [Notebook 04](../notebooks/current/04_privacy_utility_coldstart.ipynb) | Privacy and local-label sensitivity | Message privacy/utility trade-offs |
| [Notebook 05](../notebooks/current/05_scientific_evidence_heldout_calibration.ipynb) | Scientific evidence calibration | Paper-disjoint QASPER evaluation |
| [Notebook 06](../notebooks/current/06_direct_scalar_reviewer_proofing.ipynb) | Scalar message comparison | Direct scalar versus multi-coordinate summaries |
| [Notebook 07](../notebooks/current/07_cqadupstack_source_builder.ipynb) | CQADupStack source construction | Deterministic reduced candidate pools |
| [Notebook 08](../notebooks/current/08_query_conditional_retrieval.ipynb) | Query-conditional retrieval | Table 6 supervised pre-dense experiment |
| [Notebook 09](../notebooks/current/09_multilingual_full_corpus_transfer.ipynb) | Multilingual transfer | Full-corpus MIRACL evaluation |
| [Notebook 10](../notebooks/current/10_english_compatibility_transfer.ipynb) | English donor compatibility | Full-corpus LoTTE evaluation |
| [Notebook 11](../notebooks/current/11_federated_answerability_verification.ipynb) | Federated answerability verification | A separate gradient-based task |
| [Notebook 12](../notebooks/current/12_private_peer_incremental_retrieval.ipynb) | Private-peer incremental retrieval | Conditional fixed-quota decisions |
| [Notebook 13](../notebooks/current/13_query_conditional_federated_learning.ipynb) | Query-conditional federated learning | Multi-round decision learner |
| [Notebook 14](../notebooks/current/14_guarded_federated_sampler_corrected.ipynb) | Guarded federated fallback | Fallback and peer-model selection |
| [Notebook 15](../notebooks/current/15_reviewer2_postdense_aggregation_stress.ipynb) | Post-dense stress study | Width direction, aggregation and imbalance |
| [Notebook 16](../notebooks/current/16_later_october_controller_attribution.ipynb) | Controller attribution | Fixed-weight historical action replay |
| [Notebook 17](../notebooks/current/17_shared_neural_budget_sensitivity.ipynb) | Shared quota sensitivity | Global reranking-allocation budgets |
| [Notebook 18](../notebooks/current/18_physical_tiers_measured_latency_SCIFACT_SPLIT_FIXED.ipynb) | Physical serving paths | BM25, hybrid and neural reranking |
| [Notebook 19](../notebooks/current/19_reviewer1_percentile_and_donor_size_retrospective.ipynb) | Percentile and donor-size sensitivity | Retrospective threshold and public-size factors |
| [Notebook 20](../notebooks/current/20_reviewer1_from_scratch_five_beir_donor_attack.ipynb) | Donor-message and serving sensitivity | Full-corpus retrieval and measured stages |

Notebook 08 is the main source-to-retrieval Table 6 reconstruction. Its ready-to-run Kaggle wrapper is [here](../notebooks/reproduction/table6_verified_kaggle.ipynb). Notebooks 15, 16, 17 and 19 require the external numerical inputs described in [Data access](DATA_ACCESS.md). Other notebooks document their own acquisition and configuration requirements.

Aggregate source-level results are in [results/aggregated/](../results/aggregated/). Separate serving-path aggregates are in [results/physical_tiers_20261023/](../results/physical_tiers_20261023/).
