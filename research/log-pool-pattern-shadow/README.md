# Direct attribute-pattern shadow trial

This isolated prototype follows the completed capability diagnosis. It decomposes
R-U_M0, then generates a bounded direct attribute-pattern pool D on the 432 stored
M0 snapshots. It compares D and M0+D with M0 under the same pre-review policy.
No logs, seeds, reviewer feedback or end-to-end policy trajectory are generated.

D is an adaptation of frequent-itemset ideas, not a faithful reproduction of
Sanders–Yue or FP-growth. It uses only public catalogue, promoted unique permission
transactions and current outstanding demand. It has no biclique/M0 parents and
never receives target, truth, activation or reviewer labels. Current AHP is not
replaced or evaluated in this shadow trial.

Fixed parameters live in patterns.py. Candidate trials include rejections and
semantic duplicates. Generation exports are label-free, written before reference
labels are loaded, and use a different cache from evaluation. All search cutoffs
and evaluation/optimizer costs are retained. Oracle T is capability, not recovery.

Run from the project directory:

```sh
.research-venv/bin/python -B research/log-pool-pattern-shadow/run_shadow.py --phase preflight
.research-venv/bin/python -B research/log-pool-pattern-shadow/run_shadow.py --phase run
.research-venv/bin/python -B research/log-pool-pattern-shadow/run_shadow.py --phase report
```

Preflight freezes code, inputs and parameters before any shadow quality
evaluation. The study stops at its report. A positive result may justify proposing
a separate pipeline pilot; it never authorizes reviewer calls or default changes.
