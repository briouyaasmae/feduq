# Methods and interpretation

## Separate decision regimes

The historical controller computes a bootstrap interval width after dense retrieval and selects an RRF smoothing constant. Every such action has already used both lexical and dense rankings. Assigned tier prices therefore do not measure avoided neural calls or end-to-end latency.

The supervised pre-dense extension predicts dense-minus-BM25 retrieval gain from six sparse-side features: BM25 top score, top-two margin, top-ten score standard deviation, normalized dispersion, tokenized query length and top-three gap. Development-source means and standard deviations define a clipped transform. An intercept is added and all seven coordinates are divided by seven.

Each donor contributes a noisy seven-coordinate feature–gain sum and a public feature Gram matrix. The receiver combines these with five local judged examples through ridge regression with penalty 8. Test scores select a fixed integer quota of dense actions. Full-batch sparse-side scores are required, and ties retain the frozen test-array order.

The scalar, histogram, ridge and gradient-based studies implement distinct learners and privacy objects. Their endpoints and results should be interpreted separately.

## Privacy scope

For fixed public features and calibration membership, one clipped label replacement changes the seven-coordinate sum by at most L1 distance 2. Independent ideal Laplace coordinates with scale `2 / epsilon` yield one conditional label-value release; at epsilon 4 the coordinate scale is 0.5. Public features, membership, corpus text and source identity are outside this guarantee. Repeated overlapping releases compose.

The reproducible research simulation uses public hash-derived seeds. Its actual seeded messages are not themselves certified epsilon-DP outputs. The bound describes the ideal randomized mechanism with fresh unrevealed randomness; it is not a guarantee for the full research transcript or a deployed service.

## Scientific limits

- Calibration MSE and fixed-budget retrieval quality are separate endpoints. A constant offset can improve error without changing top-quota ordering.
- CQADupStack candidate pools are gold-enriched and reduced, rather than unrestricted full corpora.
- Sources and split seeds are reused; simulated clients are not independent data-owning institutions.
- A controlled experiment varying bootstrap count B and measuring routing/quality was not performed.
- The executed blend in the historical matched post-dense comparison is not fully recoverable. The written sample-size rule and later fixed-weight replay belong to distinct implementations.
- Serving-path measurements exclude specified upstream work and do not establish a general end-to-end speedup or clinical benefit.

Original implementation details, study-specific factors and output calculations remain in the corresponding notebook sources.
