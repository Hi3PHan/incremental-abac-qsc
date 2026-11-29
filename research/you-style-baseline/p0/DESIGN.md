# Design lock: You-style baseline with the deployed-policy feature (ticket #28)

Written and committed before any run. Variant name: **p0**. The original results in `../output/` and `../matched/output/` stay untouched and reproducible; this variant writes only to `output_p0/` and `matched_output_p0/` (inside this folder).

## The new feature

One binary column, `p0_permits`: 1 if the deployed policy P0 already permits the request (subject, object, action), else 0. It approximates the direct-access relation (RESOURCE_LIST to HAS_P_ACCESS) in the knowledge graph of You et al. (2023).

- **Which policy:** `ref.initial_policy()` of the stream: the deployed policy P0 at the start of the stream, after the stream's held-out rules are removed. It is evaluated with the evaluator's own `permits()` semantics (the same one that labels the warm-up).
- **"Updated as in the existing protocol":** in the existing protocol the classifier is never given a revised policy. Its only view of P0 is the 120 warm-up labels, and it is then refitted on request labels. So P0 is **fixed for the whole stream**, in every batch (prediction and training alike). It is not updated with labels, not with the truth snapshots, and not with any policy that QSC produces (that would leak the compared method into the baseline).
- **Available at prediction time:** yes. P0 is the policy in force and is known to the system before any request; the feature uses nothing about the request's label.
- **Placement:** appended after the 7 graph statistics and the one-hot blocks; binary, not scaled. Total columns = old columns + 1.

## What stays unchanged

- The 7 graph statistics (subject/object PageRank and degree, common attribute-value neighbours, degree product, community equality), the graph, the encoding and the scaling.
- RF (200 trees, balanced weights, seed 0) and SGD (log loss, seed 0) settings, the refit/partial_fit rules, the 120-request P0 warm-up (seed + 70000), the batches of 120, scoring on batches 2-7.
- Arms: full (RF, SGD), and the supervision-matched arms RF-random, RF-uncertainty, SGD-random, SGD-uncertainty (budget = QSC's reviewer queries per batch, random seed + 80000 + t).
- The same 108 main streams: seeds 31138-31149 x {tail, diverse, random} x {university, workforce, edocument}. This is the main-seed exception of map #3 (27/11): a corrected baseline may be re-run on main seeds with the fix locked before the run and nothing tuned on outcomes.
- Aggregation: strategies within seed, then 12 seeds; paired bootstrap against QSC, 10,000 resamples, NumPy RNG 42, percentile 95% CI.
- **QSC, S0 and M0 are not re-run.** Their stored results are read by absolute path from `/home/hi3phan/Data/NCKH` (read-only), with the same hash and decision verification as before.

## Implementation

`run_p0.py` imports the existing `run.py` and `matched/run_matched.py` unchanged, replaces the `Features` class with a subclass that appends the column, and uses its own lock (own sources plus the old sources). Old files are not edited.

## Pass criteria (fixed now; nothing is tuned on outcomes)

1. Execution: all 108 stream hashes pass; 540 results in each of the full and matched outputs; the stored logged decisions are verified; the old output hashes are unchanged.
2. Sanity: on every stream, the feature equals a direct `permits(P0, ...)` call on 500 random grid points per stream (assertion in the run, so it also holds for every warm-up label by construction of the same function); the feature column count is old + 1.
3. Results are reported whatever they are. **No second run, no change of the feature or of any setting after seeing results.** One run only.
4. Reading rule for the manuscript (map decision #22, item 3): Workforce RF - QSC is called "comparable" if its paired-bootstrap CI includes 0. If any other conclusion changes direction (for example RF now ahead of QSC on eDocument, or QSC no longer ahead of the matched variants), the V5 layer is not written and the change is flagged on #28 for the supervisor (map decision 6).
5. Reference for plausibility: the upper bound in `research/fidelity-you-style/p0_bound.py` (RF - QSC macro-F1 at most +3.27 University, -0.28 Workforce, -1.49 eDocument if only the errors on P0-permitted requests are fixed). A new RF above that bound is reported as such, not treated as an error.

## Analysis plan

Table 6b levels for You-style RF and SGD (macro-F1, false grants, false denials, granted outside truth, supervision); RF - QSC and SGD - QSC macro-F1 with paired bootstrap CIs per domain; old vs new; new vs the bound; the matched arms against QSC. Output: `summary_p0.json` and `REPORT.md`.

## Amendment A1 (before the matched run; the full run is untouched)

The matched run's first start failed at its own lock check, before any stream work and with no output: the worktree reads the stored index files (sha256 identical to the main checkout) under a different absolute path prefix, so the original lock's path keys differed. `run_p0.py` now re-keys these paths to the original prefix so that the original lock check compares the hashes, and reads the stored base results from the main checkout (read-only, where the old index paths point). Plumbing only; no feature, setting or seed changed. `run_p0.py` was edited, so the full run's lock hash (taken at its start) is for the earlier file; the full run code path is identical.
