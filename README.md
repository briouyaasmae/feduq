# FedUQ

Research code for **Federated Calibration of Retrieval Decisions with Limited Local Supervision**.

FedUQ studies whether bounded peer-calibration statistics help retrieval services with few local relevance judgments. The experiments distinguish a historical post-dense uncertainty controller, a supervised pre-dense retrieval policy, and separate transfer and answerability studies.

**Archived software:** [v1.0.1](https://doi.org/10.5281/zenodo.24752596) · [All versions](https://doi.org/10.5281/zenodo.24752234) · [Apache-2.0](LICENSE).

## Reproduce Table 6

For the full neural/lexical retrieval experiment, open [the Kaggle notebook](notebooks/reproduction/table6_verified_kaggle.ipynb), enable Internet and a GPU, and run all cells. It downloads the original CQADupStack and pinned MedQuAD sources and the pinned MiniLM weights. CQADupStack's source archive is approximately 5.34 GB; model and dependency downloads are additional.

To check the included source-level results without downloading data or fitting models:

```sh
python reproduction/reproduce_table6.py
```

For command-line execution, input requirements and checks of newly generated outputs, see [Reproduction](docs/REPRODUCTION.md).

## Recorded results

Source-equal nDCG@10 at the nominal 50% dense-call quota, averaging five seeds within each source first:

| Dataset | Supervised peer policy | Local five-label policy | BM25 ensemble |
|---|---:|---:|---:|
| CQADupStack | 0.622384 | 0.595126 | 0.618891 |
| MedQuAD | 0.745433 | 0.735501 | 0.744184 |

For CQADupStack versus the BM25 ensemble, the raw source-level p-value is 0.015625, Holm adjustment within five dataset-specific comparisons is 0.03125, and adjustment across ten comparisons over both datasets is 0.09375. These are retrospective reduced-corpus results; they do not establish general transfer or full-corpus superiority. See [Results and limitations](docs/RESULTS.md).

## Repository layout

- [notebooks/current/](notebooks/current/) — 20 study notebooks, each implementing a distinct protocol.
- [notebooks/reproduction/](notebooks/reproduction/) — the full Table 6 Kaggle execution notebook.
- [reproduction/](reproduction/) — source provenance, runners and numerical checks.
- [results/aggregated/](results/aggregated/) — source-level aggregate tables.
- [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) — notebook-to-study index.
- [docs/DATA_ACCESS.md](docs/DATA_ACCESS.md) — public downloads and external numerical-input requirements.
- [docs/METHODS.md](docs/METHODS.md) — decision rules, privacy assumptions and interpretation.

Raw corpora, model checkpoints and query-level result archives are not distributed in this repository. Some retrospective notebooks require separate authorized numerical inputs; the Table 6 experiment can rebuild its inputs from public sources.

## Citation and license

Use [CITATION.cff](CITATION.cff) to cite the archived software version. The version-specific DOI is **10.5281/zenodo.24752596**.

Original project software and accompanying original documentation are licensed under [Apache-2.0](LICENSE). See [NOTICE](NOTICE) and [license scope](docs/LICENSING.md). External datasets, models and dependencies retain their own terms.
