# Frozen QASPER held-out low-label calibration follow-up

**Status: not a positive replication.** The uploaded research result archive (not committed to GitHub) was independently checked for 21 SHA-256 hashes, 36,824 query-method lines and frozen eight-simulated-receiver primary tests.

- Dataset: [Dasigi et al. (2021), NAACL](https://aclanthology.org/2021.naacl-main.365/), official paper-disjoint train/test split. Public ridge fitted on QASPER training split. Evaluation consists of within-paper paragraph evidence selection, not open-corpus retrieval, not zero-shot, and no new annotation.
- Primary: 1 local label, epsilon 4 per release, eight pseudoclient partitions, five assignment seeds. Paper-equal MSE: public 0.132123; local 0.133168; aligned DP 0.133789; bin-permuted DP 0.135038.
- Frozen 8-group tests: aligned DP over local **-0.001002** MSE (Holm p **0.09375**); over bin-permuted **+0.000607** MSE (Holm p **0.367188**). Neither supports positive independent transport.
- Communication mechanism: idealized fixed-bin clipped-residual count/sum release; five overlapping epsilon-4 releases per donor record compose to epsilon <= 20 in this protocol.
- Retrieval matches: 50%-dense matched across policies, anchored alpha=0, hence no private-peer routing improvement.
- The original public upstream archives and retriever computations were not independently rerun from the delivered result ZIP. The notebook and verifier allow independent reruns with appropriately downloaded public sources.
- Do not confuse this analysis with the MedQuAD epsilon <= 77.5 sensitivity sweep or with the original bootstrap-width controller.
