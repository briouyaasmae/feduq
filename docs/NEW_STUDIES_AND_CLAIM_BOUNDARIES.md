# Evidence update: source reconstruction, transfer and verification

**Do not conflate experiments.** The source reconstruction, data splits, cost endpoints and private release mechanisms differ, and none of the later studies retroactively verifies the original post-dense width gate.

## Query-conditional action prediction on retrospective English sources
A DP query-dependent prediction improved nDCG@10 on a nine-subforum controlled reconstruction (0.62238 versus 0.59513 for a five-label local model and 0.61889 for a BM25 ensemble), but it did not significantly outperform NQC after within-study Holm adjustment. Data construction and previous inspection make this exploratory. A separate medical-FAQ source reconstruction did not establish superiority over strong lexical selectors.

## Multilingual full-corpus retrieval stress
Eight MIRACL language-based simulated clients; complete passages, no relevant-document insertion. At 50% expensive-action quota private 0.27193 versus BM25 ensemble 0.27708 nDCG@10, adjusted p=0.78125 over five tests. Only two languages favored private transfer. The non-private pooled comparator also trailed local-only on average.

## English long-tail full-corpus stress
Five LoTTE topics; full collections with disclosed truncation. At a 50% reranking quota compatibility-aware private 0.62149 versus BM25 ensemble 0.63831 Success@5, adverse in all five topics. Compatibility features were calculated from unlabeled test-domain features: label-blind transductive evaluation, not development-only inductive adaptation. LoTTE and CQADupStack share a StackExchange family.

## Corrected federated evidence-verification stress
Twelve synthetic donor groups, eight query-intent populations, five local labels, 32 rounds, ideal aggregate gradient mechanism, and 25% review quota. SQuAD 2.0 public data. Corrected client assignment and article-blocked paired tests. Private federated recall 0.29364 versus strong local 0.26827 and TF-IDF missingness 0.28789. The primary Holm-adjusted article-blocked p values are 0.1814 and 0.3401: **neither succeeds**. Brier is worse for private than local-only. This is a different task and cannot validate retrieval routing.

## Privacy scope
One-message mathematical privacy bounds are conditional on fixed public features, fixed record count/membership and ideal randomness. Multiple releases using overlapping labels must compose. Gradient experiments do not implement cryptographic secure aggregation; they should not be described as private end-to-end clinical RAG.
