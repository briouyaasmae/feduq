# What is and is not checked in this repository snapshot

The old 50-result-group/323-cell provenance audit belongs to the 19 October manuscript, not the revised paper. The current author evidence release contains a versioned claim-to-evidence index and specific source-table recomputations. Only aggregate CSVs necessary to reproduce those source-level arithmetic checks are distributed here; large archives and journal manuscripts are kept outside GitHub.

The SQuAD corrected federated verification mean 0.293637 belongs to the `dp_fed_private_local5` policy in the run outputs (not the separate `dp_fed_local5` public-anchored variant, which has a different numerical mean). This distinction is necessary to interpret the source table correctly.

Nine CQADupStack scalar-evaluation subforums do not constitute nine new data sources: eight overlap previously used subforums. Although constructed data tables reuse query IDs across versions, content hashes differ for many rows; query identifiers alone are insufficient to certify identical question text. The linked overlap audit avoids overstating exact cross-run sample independence.

Protocol hashes demonstrate reproducibility of the recorded rules, not third-party chronological preregistration. The release contains no production DP or clinical safety certificate.
