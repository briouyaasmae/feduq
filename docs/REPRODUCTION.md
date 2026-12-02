# Reproduction

## Full Table 6 run on Kaggle

Open `notebooks/reproduction/table6_verified_kaggle.ipynb`, enable Internet and a GPU, then run all cells. The notebook prepares its worker environment, downloads pinned sources/model weights, rebuilds BM25 and dense retrieval, executes all five seeds, compares generated outcomes with the aggregate reference and packages results or error logs.

The recorded execution used Python 3.13.16, PyTorch 2.11.0+cu130, CUDA build 13.0 and a Tesla T4. Runtime details and the actual package freeze are in `reproduction/verified_kaggle_run_2026-12-02/`. This records a successful reconstruction environment rather than the original historical environment.

## Command-line run

Use a Python environment with the scientific/model dependencies. The requirements used for the recorded reconstruction are in `reproduction/verified_kaggle_run_2026-12-02/requirements-reconstruction.txt`; install a compatible PyTorch build separately for your hardware. The Kaggle notebook handles its own worker setup. The root `requirements.txt` contains broader project minimums, not an exact historical lock.

From the repository root:

```sh
python reproduction/run_table6_from_scratch.py --check-only
python reproduction/run_table6_from_scratch.py --output-dir RUN
```

The first command checks the original notebook and extracted-code hashes without downloading models or corpora. The second executes the original experiment code with output paths redirected to the chosen directory. It includes the original additional policies and sensitivity settings. Public downloads and sufficient compute/storage are required; CPU execution can be slower and numerical details can vary by environment.

## Offline aggregate check

```sh
python reproduction/reproduce_table6.py
```

This standard-library check reads `results/aggregated/coldstart_source_means.csv`, averages five seeds within each source, computes exact paired source-level sign-flip tests and applies both Holm correction families. It does not recompute retrieval or per-query decisions.

## Check a newly generated run

Use the directory containing `ALL_SOURCE_SEED_POLICY_METRICS.csv`, `PUBLIC_BENCHMARK_QUERY_DECISIONS.csv.gz` and the other generated result files:

```sh
python reproduction/verify_fresh.py PATH_TO_NEURAL_RESULTS results/aggregated/coldstart_source_means.csv CHECKS
```

For deterministic replay from saved sparse features and BM25/dense outcomes:

```sh
python reproduction/replay_primary_from_saved_outcomes.py PATH_TO_NEURAL_RESULTS
```

The replay needs NumPy and pandas. It reconstructs calibration splits, donor summaries, receiver fits and decisions, and writes `PRIMARY_REPLAY_RECEIPT.json`. It does not rerun embeddings.

For a generated `FedUQ_From_Scratch_Results.zip`:

```sh
python scripts/verification/audit_coldstart_archive.py PATH_TO_RESULTS_ZIP
```

This checks saved files and numerical consistency. A successful numerical check is distinct from independent external validation.

## Frozen primary configuration

- Seeds: 17, 23, 41, 59 and 83.
- Receiver labels: five.
- Donor calibration: complete subject groups until at least 40% of source queries are included.
- Ridge penalty: 8, including the intercept.
- Ideal donor vector release: epsilon 4, joint L1 sensitivity 2 and Laplace scale 0.5 per coordinate.
- Dense-call allocation: `floor(0.5 * batch_size + 0.5)`, with stable descending-score ties.
- Development sources: `stats` for CQADupStack and `3_GHR_QA` for MedQuAD; their labels do not train the primary policy.

Full settings and original file hashes are in `reproduction/table6_provenance.json`. The original notebook SHA-256 begins `66151cd02dc5`; extracted-code SHA-256 begins `9217ab55b9df`.

Each notebook in `notebooks/current/` is a separate study. Select one using [the experiment index](EXPERIMENTS.md); they are not a sequential pipeline.
