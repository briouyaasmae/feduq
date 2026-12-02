# Data and input access

## Table 6 sources

The from-scratch CQADupStack/MedQuAD experiment downloads its source data and model weights rather than requiring a previous numerical-results upload.

| Resource | Source/version |
|---|---|
| CQADupStack | [BEIR archive](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/cqadupstack.zip), MD5 `4e41456d7df8ee7760a7f866133bda78` |
| MedQuAD | [Provider repository](https://github.com/abachaa/MedQuAD), commit `577bd37b96c02d1833b2c9eed2de9f96964e96cb` |
| Dense encoder | [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` |

The CQADupStack archive is approximately 5.34 GB. For each required source, queries are selected in deterministic hash order, all of their judged positive documents are retained, and distractors fill the candidate pool to 3,000 documents. These relevance-conditioned pools differ from full-corpus retrieval. MedQuAD uses selected source-specific FAQ answers and linked-answer relevance labels.

The configured source/model URLs, complete checksums and selection rules are recorded in `reproduction/table6_provenance.json` and the original experiment source.

## Retrospective numerical inputs

Notebooks 15, 16, 17 and 19 require exact external numerical archives. These are not included here.

| Notebooks | Input archive | SHA-256 |
|---|---|---|
| 15 and 19 | `POSTDENSE_7SOURCE_NUMERIC_TRACES.zip` | `18c1006288f4ecd3d1ab300b351a994709c1fd67f97ded6b0dfdd6b118c6e717` |
| 16 and 17 | `HISTORICAL_3SOURCE_5SEED_TRACES.zip` | `7a13041632cb0badff4ea0ac8cc6ead1fc5cf9d2a187a69fcee8cef85971acf9` |

Attach an authorized copy as a Kaggle input, or set `FEDUQ_POSTDENSE_TRACE_ZIP` / `FEDUQ_3SOURCE_TRACE_ZIP` to its absolute path. Loaders check the expected archive hash and stop if the file is absent or different. An arbitrary regenerated archive is not interchangeable with these exact recorded inputs.

Without these inputs, the notebook code can be inspected and aggregate arithmetic checked, but those historical trace calculations cannot be executed from this repository alone. Their source-level tables are in `results/aggregated/`. The source-only check is:

```sh
python scripts/verification/verify_r1_sensitivity.py
```

## Other studies

Other notebooks specify their own data sources, models and source-specific input conditions in their configuration cells. Providers may require authentication or acceptance of access conditions; the Amod counseling dataset, for example, has gated access. No corpus text, qrels, model checkpoint or query-level numerical archive is bundled here.

The software license does not replace dataset/model access or redistribution terms.
