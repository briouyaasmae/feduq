# FedUQ-Router reproducibility snapshot, 24 October 2026

This source-only GitHub snapshot accompanies the author-reviewed Discover Computing major-revision package. It is not a claim of acceptance or public deployment. The **19 distinct experiment notebooks are not successive versions of one technique**; the historical post-dense controller and later pre-dense benefit learner must not be conflated.

New versus the archived October 24 cold-start repository snapshot:
- Added R1 percentile/donor-size retrospective notebook 19 (no saved outputs; numeric input now supplied privately).
- Added verified aggregate results, 3,780 source/seed/policy numeric comparisons and a stdlib release verifier.
- Added R1 42-item issue crosswalk and an experiment-to-original-notebook source index.
- Updated the README and release caveats; no journal article and no original user text is redistributed.
- Avoids treating retrospective size mixes as new real-world clients or treating a full sweep as one DP release.

To verify run `python scripts/check_repo_safety.py` and `python scripts/verification/verify_r1_sensitivity.py`.

**Public-push blocker:** four-author code-license agreement, dataset-rights/privacy review, and DOI/repository URL selection remain pending. The source-only notebooks 15/16/17/19 have been sanitized to require authorized external numerical ZIP inputs, and query-level physical serving CSVs withheld. Do not announce this repository as publicly licensed until its LICENSE is set.
