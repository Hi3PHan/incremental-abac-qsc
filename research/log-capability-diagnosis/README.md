# Historical pool and review-capability diagnosis

This is an evaluation-only tool. It reads the completed evidence-core pilot's
432 snapshots / 864 M0/E pools and recorded M0 feedback. It cannot run mining,
generate logs or request feedback. It does not implement a replacement workflow.

For each snapshot, R is the residual of activated targets, U the eligible correct
pool union, T maximum coverage with at most 10 correct candidates, and C actual
M0 approval coverage. Candidate validity checks the entire NewAllow. Identical
NewAllow sets share one candidate choice; all rule aliases remain traceable.

Maximum coverage uses an exact coverage-signature-compressed SciPy MILP, with
30-second and 180-second attempts. A feasible witness matching the complete union
also certifies optimality without a solver call. Timeouts retain bounds and rows.
The oracle witness is an ideal diagnostic, never a deployable review strategy.

The decomposition applies only to M0. E compares U/T on the same M0 pre-review
policy, with no attributed E feedback. Eligibility is frozen at snapshot start;
the diagnosis is not an adaptive-gate or end-to-end recovery experiment.

From the project directory:

```sh
.research-venv/bin/python -B research/log-capability-diagnosis/diagnose.py --phase preflight
.research-venv/bin/python -B research/log-capability-diagnosis/diagnose.py --phase diagnose
.research-venv/bin/python -B research/log-capability-diagnosis/diagnose.py --phase report
.research-venv/bin/python -B research/log-capability-diagnosis/verify.py --output ../reviews/log-capability-diagnosis-20261029
```

Preflight freezes helper code, library versions and input hashes. The independent
verifier reconstructs Sem/NewAllow, validity, actual feedback, witnesses and
aggregation; exact optima below U are checked again with an uncompressed model.
All costs belong to the evaluator. Empty residuals remain NA; missing or failed
cells cannot be silently removed. The tool stops at its report, using no new seed.
