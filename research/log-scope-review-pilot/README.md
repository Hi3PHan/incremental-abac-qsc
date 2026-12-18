# Dynamic Q-review pipeline pilot

Isolated M0/U/V, primary V−U, recovery reference M0. U and V use the exact frozen M0+Q-search generator. V ranks native eligible candidates by frozen exact Q, then post-gate native AHP, canonical and ID at every feedback. Native refresh/gates/AHP/compaction/K10 retained. No formula tuning or source quotas.

Run from project root:

```sh
.research-venv/bin/python -B experiments/run_log_scope_review_pilot.py --phase all
```

Preflight: unit tests,54 baseline cells,27 local/global pairs,72 common-input snapshots, frozen Q-review shadow replay. Dev:162 cells on31001–31006. Gate: positive eDocument permission V−U and V−M0, V−M0 positive in>=2/6 seeds, Workforce V−M0>=−1pp, University full/permission100%, correctness.

Only if dev passes, scan all registries and reserve first6 unused/unreserved seeds from31029 before generating logs. Pilot162 cells: same guards, V−M0 eDocument>=1pp in>=4/6 positive seeds, V−U positive. Conditional serial timing216 runs. Stop at report; no default/workflow/Word/draw.io changes.

Trace includes every feedback Q ranking and integer counts. Independent readback recomputes eligibility/counts/Q from policies and public observations, and verifies oracle labels posthoc. Three separate semantic cache lanes. Six-seed bootstrap intervals are exploratory.

## Audit-only amendment

The first completed dev panel passed all162 per-cell checks but audit aggregation failed: a local Q-score dictionary shadowed the integer score counter. `run_audited_qreview.py` and `audit_tools/scope_verify_fixed.py` rename this local mapping. The frozen `source` remains byte-identical. The launcher uses this driver; complete raw quality cells are validated and re-audited rather than regenerated. The amendment files/hashes and original failed attempt remain in the output. No Q formula, pool, feedback, metrics or decision gate changes.
