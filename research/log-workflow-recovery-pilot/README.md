# Recovery pilot inside the existing M0 workflow

The original engine under `research/log-completion` is copied unchanged. No
specialization code is imported. Only existing candidate configuration fields
are varied: `recalibration_interval=1` (N), `partition_seed_mode=all` (P-all),
and their combination. Triage, AHP matrix/score formula, graph mode, grammar,
search/review budgets and compaction are unchanged. M0 remains the default.

N retains the three-batch warmup. After warmup, normalization bounds update at
the initial ranking of each batch and remain fixed during review reranking.
Before warmup the inherited per-call normalization remains unchanged for all
profiles; this is explicitly tested and disclosed in the protocol.

From the project directory:

```sh
.research-venv/bin/python experiments/run_log_workflow_recovery_pilot.py --phase all --workers 4
.research-venv/bin/python research/log-workflow-recovery-pilot/finalize_report.py --output ../reviews/log-workflow-recovery-pilot-20261028
.research-venv/bin/python research/log-workflow-recovery-pilot/verify_pilot.py --output ../reviews/log-workflow-recovery-pilot-20261028 --workers 4
```

The controller provides preflight/freeze/pilot/analyze/timing/report phases.
There is no validation or confirmation phase. Preflight replays54 logical
baseline cells,36 local/global pairs and144 paired common-input Sem checks.
The protocol locks source/config/seed hashes before fresh log generation;
changed sources are rejected after freeze. Canonical serialization is used for
all configuration and policy comparisons. Incomplete checkpoints are archived
before rerunning the same input and never become extra independent samples.

The seed registry first checks whether31017–31022, previously reserved but not
used by the stopped specialization pilot, can be transferred. The transfer
ledger references the old immutable registry/completion hashes and scans for
foreign reservations or observations. Otherwise it chooses six unreserved,
unseen seed IDs from31023 upward. Seeds are not replaced based on outcomes.

Quality uses6 seeds×3 domains×3 strategies×4 profiles=216 logical cells,960
requests,batch120,K10,two requested holdouts. All four profiles share each
request tape, activation schedule and catalogue. Ranking telemetry records raw
features, actual bounds, normalized values, scores and review ordinals without
oracle/target labels; evaluation labels are joined only after mining.

The primary endpoint is mean permission recovery in eDocument. Eligibility
requires at least1pp gain and4/6 positive seed differences, nondecreasing full,
permission and RP means in every domain and nonincreasing RMST in every domain.
Any selection follows the frozen permission/full/RP/preset tie-break. Only an
eligible profile receives a separate serial timing panel:18 warm-ups and126
measurements on three first seeds/tail. Concurrent instrumented quality time
is not comparative runtime evidence.

Results, every regression, paired seed CIs, clipping metrics, rank/review/target
and permission-change ledgers are saved under
`reviews/log-workflow-recovery-pilot-20261028` in the workspace. Six-seed CIs are
exploratory; finite catalogues, simulated replay and perfect reviewer limit
all conclusions. The pilot stops at its report and never changes the workflow,
Word/draw.io, shared defaults or the historical studies.

## Completed pilot

All 216 quality cells on seeds 31017–31022 completed. No profile passed every
locked eligibility condition, so the serial timing panel was skipped and M0
remains the default. Permission recovery in eDocument (strategy within seed,
then mean seed) was 71.974% for M0, 69.572% for N, 73.896% for P-all and
69.859% for N+P-all. P-all gained 1.922 percentage points but only 3/6 seed
differences were positive; the required count was 4/6. Its exploratory paired
95% interval was [-0.367, +4.365] percentage points. It preserved every domain
mean guard, but no independent confirmation is proposed under this protocol.

N eliminated coverage clipping in initial warmed batch rankings, while its
recovery and review precision fell. Removing clipping alone did not resolve
the observed recovery limitation. Every adverse case remains in the ledgers.
The final report provides matched ranking/review examples, concrete gained
and missed target rights, target outcomes and instrumented phase/cache costs.
Native cache counters include reference evaluation and simulated reviewer
work sharing that cache; they are not generator-only semantic call counts.

The frozen experimental source, configuration and scientific results were not
changed during editorial finalization or independent native-artifact audit.
The finalizer and verifier live outside the frozen source tree; their hashes
are recorded separately in the output. The finalizer is idempotent. Its
examples and summaries are post-run diagnostics, not additional quality cells.
