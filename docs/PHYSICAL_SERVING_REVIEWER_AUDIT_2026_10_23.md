# FedUQ physical-tier and measured-latency experiment — audited results

**Date:** 23 October 2026  
**Input:** User-uploaded `FedUQ_REAL_PHYSICAL_TIERS_LATENCY_RESULTS.zip`  
**Status:** Real BEIR benchmark output (`fixture=false`) with verified internal hashes, policy budgets, locked action digest, and aggregation consistency. The original published controller has **not** been replicated.

## Evidence identity and coverage

- Two BEIR sources: **SciFact** (5,183 documents) and **NFCorpus** (3,633 documents), 120 deterministic capped official-test queries each.
- SciFact official train split and NFCorpus official dev split used solely to document disjointness and development provenance; no test relevance grades opened before freezing routing masks. Neither source is a new, untouched external benchmark in the broader FedUQ program.
- BM25; `sentence-transformers/all-MiniLM-L6-v2` dense embeddings; `cross-encoder/ms-marco-MiniLM-L6-v2` reranking 20 hybrid candidates.
- Reranking at **25% exact per-source budget** (30 of 120 queries). Hardware record shows Tesla T4 with CUDA available. One fixed seed and one machine/run, no hardware variance estimate.
- Setup time is **22.44 s** corpus indexing plus **45.91 s** model loading, excluded from reported query-serving timings.

## Measured results

Equal-source average (both sources have 120 test queries):

| Routing policy | nDCG@10 | Mean serving ms per query | Cross-encoder calls per source |
|---|---:|---:|---:|
| BM25 only | 0.478295 | 13.36 | 0 |
| Hybrid (no reranker) | 0.505625 | 37.45 | 0 |
| High-width-first, 25% | 0.506601 | 62.74 | 30 |
| Low-width-first, 25% | 0.510736 | 63.00 | 30 |
| Random selection, 25% | 0.512696 | 62.91 | 30 |
| Always rerank, 100% | 0.525982 | 134.45 | 120 |

Per-source observations:

| Collection | Low-width nDCG | Always-rerank nDCG | Random 25% nDCG | Low-width latency | Always-rerank latency | Low-width time saving |
|---|---:|---:|---:|---:|---:|---:|
| scifact | 0.672913 | 0.678524 | 0.678335 | 77.38 ms | 146.72 ms | 47.3% |
| nfcorpus | 0.348559 | 0.373441 | 0.347057 | 48.62 ms | 122.18 ms | 60.2% |

- Low-width 25% saves **53.14% of mean serving time** versus always-rerank (63.00 vs 134.45 ms), with **75% fewer actual selective-serving reranker invocations** (30 vs 120 per source).
- At equal-source weighting it retains **97.10% of always-rerank nDCG**, but absolute retrieval quality is **lower by 0.015246 nDCG**.
- Low-width outperforms high-width by **0.004135 nDCG** on average across the two sources, but is **numerically below random 25% by 0.001960**, without a confirmed statistical difference, and the per-source paired query-bootstrap CIs for low versus high include zero.
- NFCorpus low vs random: **+0.001502** nDCG. SciFact low vs random: **−0.005422** nDCG.
- Per-query correlation of width with reranker uplift (cross-encoder minus hybrid nDCG): SciFact Spearman **−0.076**, NFCorpus **−0.001**. These do not establish useful query-level ranking of reranker benefit.

## Internal validation

- Output manifest: all **10** listed files match their recorded byte sizes and SHA-256 digests; the manifest itself is the eleventh archive member and is not self-hashed.
- 1,440 unique source/query/policy decision rows; 1,440 per-query latency rows; 1,440 per-query outcome rows.
- Every 25% policy uses exactly 30 cross-encoder calls × 20 candidate pairs per source; every always-rerank policy uses 120 × 20; all BM25/hybrid-only policies use 0.
- Each mean nDCG, mean measured latency and model-call total recomputes from the individual per-query CSVs.
- Frozen action mask hash matches `EXECUTION_PROTOCOL.json`.
- The run specifies `fixture=false`; models and corpora were real and their identifiers/provenance were logged. This is consistency verification, not an independent rerun of model inference.

## Limitations that must accompany any journal claim

1. **Not the historical FedUQ v6 controller.** This notebook is a new demonstration with physically distinct BM25 / hybrid / cross-encoder paths, not a validation that the original RRF smoothing tiers saved physical runtime. There is no federation and no DP mechanism here.
2. **Budget selection occurs over a frozen batch.** Waiting or scheduling to collect the batch of widths and assign the global quota is not included in the per-query latency figures; no claim about live continuous-query online latency is justified.
3. **Potential outcomes are computed for all queries** once for offline quality evaluation. The independent physical-serving replays use selective reranker calls; consequently the *total notebook runtime* is not representative of production cost savings.
4. Model loading, corpus embedding/index build, network and storage overhead, and the preparation of full potential outcomes are excluded from per-query serving time. No throughput-under-concurrency, CPU/GPU utilization, energy, dollar cost, or deployment traffic measurement is reported.
5. 120 queries per collection, two sources, one random allocation seed, and one Kaggle machine. Per-source quality differences are small; this is not powered for source-generalizing significance.
6. SciFact and NFCorpus have been evaluated in earlier FedUQ research, so this experiment is not untouched independent confirmation of width priority.
7. The public reranker is a neural cross-encoder, not answer verification. No generated-answer correctness, clinical safety or hallucination metric was evaluated.

## Decision for the October 27 revision

**Appropriate, if a narrow systems-feasibility paragraph is needed:** Demonstrate that physically distinct retrieval tiers can measurably avoid inference work. Place in a clearly labeled supplemental exploratory/engineering section and cite in the point-by-point response.

**Not appropriate:** Claim that the *original* FedUQ pipeline obtained these measured savings, that the low-width policy reliably beats random allocation, or that federated uncertainty calibration improved retrieval.

### Copy-ready, carefully scoped response paragraph

> To address the concern that nominal tier labels did not correspond to distinct operations, we implemented a separate physical-serving feasibility experiment with BM25-only, hybrid lexical-plus-dense retrieval, and hybrid retrieval with conditional neural reranking. On capped official BEIR test subsets of SciFact and NFCorpus (120 queries each), a 25% reranking quota triggered 30 cross-encoder calls per source rather than 120 for an always-rerank policy. On the tested T4-enabled environment, equal-source mean measured per-query serving time was 63.00 ms for low-width-first selection and 134.45 ms for always reranking, with corresponding nDCG@10 of 0.5107 and 0.5260. Random 25% selection achieved 0.5127 nDCG, numerically exceeding low-width-first on average (the difference is not statistically established), so these results demonstrate executable cost control rather than superior uncertainty-based decisions. Model loading, indexing, and global-budget scheduling are excluded from the serving timings. This is a distinct feasibility implementation and is not represented as evidence that the historical FedUQ-Router RRF smoothing configurations skipped those computations or that federation provided the observed effect.

