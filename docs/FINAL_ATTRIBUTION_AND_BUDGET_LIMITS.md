# Final follow-up retrospective sensitivity studies

**Not an original-v6 reproduction, not independently held out.** The later October archived executed controller used a 0.5 local blend; the manuscript counterfactual uses `min(1,n/30)`. Neither method established a source-level advantage over local-only; equal-source nDCG differences were -0.020746 and -0.014442 respectively (3-source exact two-sided p=.25). In 42/50 Merged client-seed cases the latter prior has zero weight.

With a globally shared 25% reranker-call count quota, peer-excluding-self scored -0.001445 nDCG versus local (p=1.0). The retrospective low-width-first rather than high-width-first difference was +0.010396 (p=.5), with positive signs for CounselChat and Merged and negative for MentalChat16K. This was a post hoc direction observation on previously inspected labels, not new external confirmation.

The shared count quota is NOT measured serving cost, and the later reranker route is not the original RRF-only method. A common additive scalar prior cancels from a fixed-weight shared ranking; scalar offsets also cannot reorder fixed per-client quotas. Neither experiment establishes new differential privacy guarantees.
