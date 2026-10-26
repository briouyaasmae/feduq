# Interpretation boundary

- BM25-only skips dense encoding and cross-encoding. Hybrid uses lexical + sentence embedding for every query. Reranked hybrid invokes a cross encoder for only selected queries.
- The low- versus high-width orientation was suggested by already examined archival results. This implementation may be useful evidence for *physical route executability and conditional reranker latency*, not an independent confirmation of FedUQ v6 or a federated gain.
- Model/index setup time is excluded from query-path serving latency and reported separately. Serving includes query BM25, dense query embedding, fusion, optional reranker, and software overhead. Bootstrap width is timed only for policies that use it (low/high width); it is not added to the hybrid-only/random/always-rerank baselines. Global-budget batch scheduling/waiting is excluded. Hardware and query volume matter.
- Official qrels availability differs: SciFact uses train/test, NFCorpus train/dev/test. Development reference IDs are checked against the entire test set; no development-label scores are used for model training or policy tuning.
- Only official BEIR graded test IDs were used to freeze decisions. Judgments were opened after the action lock. The same datasets have been studied in other FedUQ experiments, so this is not a pristine external validation.
- Neural reranking is not factual answer verification, and none of these local actions provides differential privacy. No human/clinical validation was performed.
- `FEDUQ_SYNTHETIC_FIXTURE=1` produces synthetic QA output solely for code verification; never cite as scientific data.
