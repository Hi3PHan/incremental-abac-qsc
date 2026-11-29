# Isolated specialization pilot

This experimental copy leaves the existing log workflow and the completed A/B/C
study unchanged. `BASELINE.json` hashes every file of the original implementation.
Specialization is opt-in and off by default.

The pilot compares M0, the existing partition-all configuration, and direct
one-predicate specialization S. Native and generalized M0 parents are retained;
S adds no recursive children or new policy-language constructs. S uses only
promoted observations and catalogue attributes, with at least two observed
subjects, a proper semantic subset, and a shared cap of8 proposals/source and128
per batch. Every proposal consumes the cap even when rejected or deduplicated.
Original event IDs are deduplicated for S evidence. AHP and the feedback cap10
remain fixed. Actual semantic/cache requests and runtime are accounted separately.

From the project directory:

```sh
.research-venv/bin/python experiments/run_log_specialization_pilot.py --phase all --workers 4
.research-venv/bin/python research/log-specialization-pilot/verify_pilot.py --output ../reviews/log-specialization-pilot-20261028
```

Phases are `preflight`, `snapshot`, `pilot`, `timing`, and `report`. There is no
validation/confirmation phase. Source/config/protocol hashes are locked before
snapshot evaluation. Changing source after the lock is rejected; preserve the
attempt and use a new output if a documented repair is necessary.

Preflight runs isolated unit tests,54 archived logical baseline comparisons
(42 physical runs) and36 local/global comparisons. Historical snapshot analysis
uses36 existing M0 streams (two domains×six seeds×three strategies),288 batch
snapshots and864 generator cells. Historical feedback is replayed rather than
queried anew; operational candidates and all batch policies must match the archive.

The gate requires S-only valid residual rights on eDocument in at least two
historical seeds and mean correct-pool coverage S>P-all. Only then are the six
reserved fresh seeds generated:108 quality cells for Workforce/eDocument plus18
University M0 controls, with864 further common-input generator cells. Timing is
conditional on a qualifying quality result:18 warm-ups and126 measurements in a
separate serial panel. Reused configurations/inputs are not independent replicas.

Snapshots contain only discovery inputs; reference labels and activated target
deltas are joined by the post-run evaluator. Each pool is assessed against truth
at its own batch. Empty residual snapshots do not contribute to coverage means.
Aggregation averages nonempty-residual batches per stream, strategies per seed,
then seeds. Novel rights are outside the union of valid, eligible M0/P-all pools.

Results and stopping reasons are written to
`reviews/log-specialization-pilot-20261028/BAO_CAO_PILOT.md` relative to the workspace.
Native snapshot inputs, pools, generation counters, new-rights witnesses, replay
audits and hashes are retained. A stopped stage is reported as unmeasured, not0.
All conclusions remain conditional on fixed finite catalogues, synthetic replay
and a perfect simulated reviewer. The workflow/default is never changed by this pilot.

## Completed pilot —28 October2026

The historical gate did not pass. Across288 snapshots/864 generator cells, S
discovered two valid residual rights beyond both controls in only one eDocument
seed (31002), below the required two seeds. Mean correct-pool coverage was
50.362834% for S versus52.740389% for partition-all. Workforce had no S-exclusive
residual rights. These are pool-coverage measurements, not recovery results.

Per the locked stopping rule, no fresh pilot streams or timing panel were run;
reserved seeds31017–31022 remain unconsumed.121 unit tests passed,54 logical
baseline comparisons matched, and36 local/global pairs matched all batch policies.
The independent delivery audit also checks observable-only snapshots, proper
semantic specialization and all proposal caps.

The first preflight attempt is retained separately. A synthetic boundary case
required allowing generalized parents to restore a missing side while keeping
the child two-sided. Subsequent controller-only native/JSON comparison repairs
are recorded with proof that engine/evaluator/tests/config hashes stayed fixed
before scientific S-pool evaluation. Neither gates nor parameters were tuned.

See the [Vietnamese evaluation report](../../../reviews/log-specialization-pilot-20261028/BAO_CAO_PILOT.md)
and its linked native evidence. This pilot provides a local capability witness,
but no sufficient basis to modify the existing workflow.
