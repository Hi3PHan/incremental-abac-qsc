# Log-completion ablation on the frozen static-mining engine

This implementation starts from source snapshot `42886812144e55a20d6e4cf5c72bbf254095456fcf119271c570013dfaef9a4c` at commit `0ff54e5`. It is deliberately isolated from the shared JSON/ReBAC implementation. `BASELINE.json` records the archive and lineage. Existing shared defaults, manuscript and draw.io are untouched.

## New opt-in configuration

`source/src/incremental/candidates.py` adds `new_allow_evidence` (A) and `retain_representations` (B), both false by default. `PipelineConfig.review_queue` enables C; `completion_trace` saves operational evidence separately from hidden evaluation references. No target labels are mining/ranking features.

- A refreshes support/stability/diversity from unique promoted event IDs in the current NewAllow, including dynamic review reranking.
- B searches reduced and original equivalent representations under a shared limit of 8 semantic generalization attempts per source and 128 per batch. Child semantic deduplication does not collapse the two roots before search.
- C carries only unreviewed candidates, rechecks scope/evidence, and reserves one of the existing ten review calls for the oldest eligible waiting candidate. It is activated per domain only after development traces show a valid missed review opportunity.

All three mechanisms are optional; the graph/biclique algorithm and AHP formula remain in place. Runtime source `run_revision.py` tolerates absent optional pandas metadata; pandas is not needed by this study.

## Run

From `policy-mining-ewm-ahp`, use the environment containing NumPy, NetworkX, PyYAML and the frozen engine's dependencies:

```sh
PYTHONHASHSEED=0 .research-venv/bin/python experiments/run_log_completion.py --phase all --workers 4 --output ../reviews/log-completion-20261027
```

Run tests with `research/log-completion/source` as working directory to resolve its `src` package:

```sh
cd research/log-completion/source
PYTHONHASHSEED=0 ../../../.research-venv/bin/python -m unittest discover -s tests -v
```

The wrapper accepts individual phases: `preflight`, `regression`, `dev`, `queue`, `freeze`, `verify`, `confirmation`, `timing`, `report`, `figures`. Completed scientific runs are checkpointed by source/config/tape/artifact hashes. Preserve prior attempts and phase plans if changing code before freeze; after freeze, the confirmation phase rejects changed source or pipeline configuration.

The seed registry reserves six development and ten confirmation seeds before new data generation. Development and confirmation use the same budget: 960 events, batch 120, review cap 10, two requested holdouts, and tail/diverse/random strategies. Seed changes create new request streams on fixed domains, not new policy domains. Configuration reuse is explicit and is not independent replication.

Quality runs may execute concurrently; their wall times are not speedup evidence. Formal timing is a separate serial panel on the first three development seeds, tail, one warm-up and seven repetitions, with operational trace disabled. Verification/export costs are reported separately.

## Evidence

Study outputs are in `reviews/log-completion-20261027` relative to the NCKH workspace: immutable source snapshots, per-run configurations/policies/targets, gzipped operational traces and evaluation references, seed registry, development/confirmation indices, frozen protocol, regression and safety audits, paired seed differences, all regressions, phase costs and three Vietnamese Markdown reports.

The offline reference reader restores `Constraint` dataclasses and multivalued attributes from JSON before checking relational policy semantics. This evaluation-only fix was made before configuration freeze; the frozen protocol verifies the mining-code digest against development. Full-source digests may differ across development and confirmation because of that documented evaluator fix; mining/configuration code must be identical.

The baseline archive is retained in the historical study; no historical results are overwritten. Source modifications can be reviewed against that snapshot. The compact `fixtures/regression.json.gz` pack is about46KB and contains42 archived cases for54 logical comparisons. It is expected-output data only, never mining input. The wrapper materializes it in an isolated baseline workspace, so regression verification does not need the historical multi-gigabyte raw study. Tested direct dependencies are pinned in `requirements-research.txt`.

When `--phase all` resumes an existing frozen output, it validates frozen source and skips development/selection phases, then verifies/reuses the fixed confirmation and timing checkpoints. For a new study, choose a new output directory. Historical stage plans are preserved rather than overwritten by a changed source.

All result claims remain conditional on finite catalogues, generated logs and a perfect simulated reviewer.

## Completed study

See [comparison/ablation](../../../reviews/log-completion-20261027/SO_SANH_CAI_TIEN_ABLATION.md), [bottleneck diagnosis](../../../reviews/log-completion-20261027/CHAN_DOAN_DIEM_NGHEN.md) and [review precision/recovery/survival](../../../reviews/log-completion-20261027/REVIEW_PRECISION_RECOVERY_SURVIVAL.md). No default was changed: improvements on confirmation are trade-offs. Final artifact checks are in `delivery_audit.json` under the study output.

The inherited engine calculates reference-based evaluation metrics inside its batch evaluator; A/B/C and review scheduling do not consume those labels. Operational traces omit oracle labels, and residual/pool diagnosis is joined after mining. The ten-review cap counts feedback decisions returned to the algorithm, not the evaluator's exhaustive semantic checks. Independent verification costs are separate from mining; semantic checks required by simplification/search remain algorithm costs.

Validated research runtime: Python 3.12.14. The outer pytest collection ignores the frozen source tree to avoid colliding `src`/`tests` namespaces; use the isolated unittest command above.
