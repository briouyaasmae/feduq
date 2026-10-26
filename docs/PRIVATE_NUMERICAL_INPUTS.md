# Reproducing trace-dependent notebooks without redistributing third-party data

**Notebooks 15, 16, 17 and 19 are source-only, and still use exact archived numerical
traces when the author supplies them privately. They do not contain compressed
benchmark-derived grades or query features in this public-source candidate.**

| Notebooks | Required filename | SHA-256 |
|---|---|---|
| 15 and 19 | `POSTDENSE_7SOURCE_NUMERIC_TRACES.zip` | `18c1006288f4ecd3d1ab300b351a994709c1fd67f97ded6b0dfdd6b118c6e717` |
| 16 and 17 | `HISTORICAL_3SOURCE_5SEED_TRACES.zip` | `7a13041632cb0badff4ea0ac8cc6ead1fc5cf9d2a187a69fcee8cef85971acf9` |

To run with your own lawfully obtained/recreated input:

1. On Kaggle, attach the appropriately authorized numeric ZIP as a dataset input
   (under `/kaggle/input/...`), or set `FEDUQ_POSTDENSE_TRACE_ZIP` /
   `FEDUQ_3SOURCE_TRACE_ZIP` to the absolute authorized path.
2. Execute the desired notebook, not all notebooks in sequence. The loader
   autodiscovers nested and duplicate-suffixed ZIP filenames, verifies the
   embedded-archive SHA-256, and stops if absent or altered.
3. If you cannot lawfully redistribute the numeric archive, the notebook source
   is still available to audit; recreate features and judgments from the original
   dataset holders subject to their terms. Aggregate tables are independently
   checked by `scripts/verification/verify_r1_sensitivity.py`.

The trace files are held in a **separate author-only evidence archive**, never
published in this repository. This is intentional and not a claim that external
readers can execute the notebooks from the repository alone.

The dataset holder's copyright or license may still restrict derived per-query
judgments and scores. A BEIR code license or public dataset download does not
automatically grant republication rights to every dataset in the benchmark.
