# Third-party dataset redistribution — excluded inputs

The seven-source post-dense evidence reuses **ArguAna, CounselChat, MentalChat16K,
NFCorpus, SciDocs, SciFact and SQuAD** retrieval records.
**No blanket license verification for these data has been established**; the review is precautionary, not a legal determination that every numeric trace is restricted. The other numerical
archive reuses historical CounselChat, MentalChat16K and Merged experiments.

## Findings

- BEIR explicitly cautions that it repackages datasets but does not warrant their
  downstream licensing rights; the user must check the underlying dataset license.
  Source: https://github.com/beir-cellar/beir
- Data provenance and license representations vary across the source datasets and
  mirrors. A dataset being publicly downloadable, or BEIR's *code* being licensed,
  does not automatically grant authorization to redistribute derived query-level
  judgments or retrieval traces.
- Neither a suitable per-source rights ledger nor explicit redistribution grants
  have been confirmed for all underlying sources in this release.

## Continuing data boundary

Do NOT publish the privately held numeric ZIPs, per-query graded retrieval traces,
source-level hashed query tables, or reconstructed source text. Public-source
notebooks 15, 16, 17 and 19 preserve analytical source and SHA checks but require
an authorized externally supplied trace ZIP. Physical-serving query-level records
are likewise withheld. Aggregate tables are retained provisionally, pending the
final coauthor data review (the aggregation level should not expose source text).

## Next steps

For each source, document originating rights holder, official dataset/license
version, permitted modifications/redistribution, attribution and license notice
requirements, and whether any derived qrels/outputs are restricted. Obtain legal
or institutional review where uncertain. Do not infer permission from Hugging
Face badges where the upstream primary terms disagree.

## Software release update — 2 December 2026

The original project source and documentation are now author-authorized under Apache-2.0. The restrictions above concern excluded third-party datasets and query-level payloads, not a pending project code-license decision. No independent blanket dataset-rights clearance is asserted.
