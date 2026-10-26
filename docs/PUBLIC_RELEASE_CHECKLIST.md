# Checklist before publishing to GitHub

- [ ] Obtain explicit approval from **all four authors** for a specific software license; add LICENSE and review ownership/affiliation rights. No open-source license is asserted here.
- [ ] Review all notebook code for provider URLs, tokens, API secrets and paths; **notebook outputs are cleared and large embedded numerical payloads have been removed**, but user review is still required.
- [ ] Confirm the code and paper match the final manuscript accepted for publication.
- [ ] Confirm source-specific rights for all benchmark-derived query-level features, qrels and numerical traces. Only aggregate public results are currently bundled; keep withheld inputs out of Git history. Do not upload raw crisis-language posts or clinic data.
- [ ] Add a permanent repository URL (and optional release/DOI) to Code Availability only after publishing.
- [ ] Re-run required notebooks in a pinned environment; audit seed, hash, model version, hardware and DP mechanisms.
- [ ] Ensure no notebook or result text claims a completed clinical deployment or established federated retrieval superiority.
- [ ] Build the LaTeX with publisher-supplied `sn-jnl.cls` and review final manuscript submission files.


**21 October supplemental evidence:** A fresh direct private scalar was subsequently evaluated in a nine-subforum gold-enriched CQADupStack follow-up; the frozen scalar-vs-local-only and threshold tests were not successful. See `docs/DIRECT_SCALAR_CQADUPSTACK_OCT21.md`. Earlier date-stamped interpretations are historical snapshots.


Additional follow-up release: verify that trace-dependent notebooks 15/16/17/19 require private author-supplied data (none are bundled), validate all 20 current notebook sources, and do not upload the journal source or full saved query-level results into this GitHub snapshot. The separate manuscript is intended only for the journal submission bundle.

- [x] **24 October R1 addition:** removed embedded numeric query-level traces from notebook 19 and notebooks 15/16/17; verify the summary evidence via `python scripts/verification/verify_r1_sensitivity.py`.
- [ ] Confirm rights from each dataset owner before redistributing any private query-level numerical archive.
- [ ] Confirm license and data approval before making the sanitized repository public.
