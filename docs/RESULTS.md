# Results

## Supervised pre-dense retrieval

The recorded CQADupStack result is an equal mean over nine evaluation communities after averaging five split seeds within each community. The analogous MedQuAD result uses eight evaluation sources.

| Dataset | Peer policy nDCG@10 | Local five labels | BM25 ensemble | NQC |
|---|---:|---:|---:|---:|
| CQADupStack | 0.6223835853 | 0.595126 | 0.618891 | 0.619390 |
| MedQuAD | 0.745433 | 0.735501 | 0.744184 | 0.741255 |

All policies use the same rounded integer dense-call count at the nominal 50% quota. The CQADupStack comparison with the ensemble gives raw exact paired source-level p=0.015625, Holm p=0.03125 within the five comparisons for that dataset and Holm p=0.09375 across the ten comparisons over both datasets. NQC superiority is not established; the stronger pooled correction changes the ensemble conclusion.

The recorded full retrieval reconstruction matches the reference means to numerical precision. Per-source values are in `results/aggregated/coldstart_source_means.csv`; source-level reconstruction results and the recorded environment are in `reproduction/verified_kaggle_run_2026-12-02/`.

## Other experiments

Low-label calibration improved MSE in selected settings without establishing a general retrieval advantage. Direct scalar sharing can change calibration error while leaving fixed-quota rankings identical. Paper-disjoint QASPER, multilingual MIRACL and English LoTTE studies did not establish consistent positive transfer. The post-dense width signal contradicted its original high-width-as-failure orientation, and fixed RRF alternatives remained important controls.

The physical-serving studies evaluate separate selective-reranking paths. Their matched random baselines and excluded overheads prevent attributing all timing differences to uncertainty quality or federation. Answerability experiments use a different task from sparse-versus-dense retrieval.

These results describe retrospective benchmark protocols. They do not establish universal peer-transfer superiority, independent institutional replication, patient-level privacy or clinical safety. Use the study-specific outputs and [experiment index](EXPERIMENTS.md) rather than pooling outcomes across different learners and endpoints.
