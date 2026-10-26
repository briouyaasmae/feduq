# Exploratory extensions after the original controller revision

These three distinct designs were inspected during iterative mechanism development. The GitHub snapshot includes their **latest corrected notebook only**, not intermediate broken versions. The results below were not used to claim the historical post-dense controller succeeds.

1. **Incremental private conditional retrieval (six BEIR collections):** mean nDCG@10 of 0.430938 with private peers versus 0.431263 with the public model plus five local labels; no collection improved. Local adaptation was mostly order-invariant. The private method did not beat strong public/QPP controls.
2. **Query-conditional multi-round federated learning (NQ, FEVER, HotpotQA):** mean nDCG@10 private 0.563174, public plus local 0.561840, original public-only 0.567196 and public QPP 0.571377. The three-source exact two-sided p-value was 0.25; the new learner remained below strong non-federated policies. NQ uses a derived judged-query split, not an untouched official test set.
3. **Guarded federated policy with corrected per-source sampler (DBpedia Entity, Climate-FEVER, TREC-COVID):** 400, 768 and 33 held-out queries, respectively. Guarded private and guarded local both reached 0.382776 nDCG@10; the guard accepted private peers in zero of 15 source-seed settings. Public QPP 0.383600. Earlier accidental equal-33-query sampler outputs are superseded.

No experiment supports describing the latest guard as an effective federated transfer mechanism. Avoid post-hoc parameter selection against these already inspected held-out results.

Small source-level aggregate tables are under `results/aggregated/late_*.csv`. Do not merge results across these distinct action spaces or promote later protocols as reproductions of the historical post-dense RRF controller.
