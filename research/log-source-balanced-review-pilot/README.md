# Source-balanced review pilot

M0 = historical generator/native AHP. U = frozen M0+Q/native global AHP. B = same pool and AHP as U, choose source in fixed M0,Q alternating feedback slots. Primary B−U; M0 is the recovery/regression reference. Canonical/NewAllow aliases retain M0. Borrow only when requested lane is empty after native gates. Native redundant/risk skips do not consume a slot. After approval, native reranking applies to the full remaining pool. No source-specific calibrator, tuning, or rejection memory.

Run from project root:

```sh
.research-venv/bin/python -B experiments/run_log_source_balanced_review_pilot.py --phase all
```

Phases: preflight, dev, freeze, pilot, timing, report; no confirmation. Dev: 162 cells on 31001–31006; exact M0/U replay required. Gate: positive mean eDocument permission gain versus M0 in >=2/6 seeds, Workforce permission delta >=−1pp, University full/permission remain100%, correctness. Only after dev passes scan and reserve six unused/unreserved seeds from31029. Pilot:162 cells, same guards except eDocument gain>=1pp in>=4/6 seeds. No seed/profile/ratio reselection.

Preflight:162 unit tests,54 logical baseline cells,27local/global pairs,72shared-input U/B snapshots. Required safety/P0/compaction/K10 checks are always retained. Algorithm/evaluation/reviewer truth caches are separate. Timing if pilot passes:216 serial runs, RNG42; exact per-batch policy and feedback sequence must match quality. Diagnostic exports off, unchanged Q intrinsic trace construction included. Quality timing is instrumented/concurrent and is not a benchmark. Selector time is already inside review; do not add twice.

Output: reviews/log-source-balanced-review-pilot-20261031. Stop at report; do not change workflow/default/Word/draw.io.
