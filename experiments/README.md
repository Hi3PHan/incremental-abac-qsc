# Incremental ABAC MVP experiments

## Relational-constraint branch

Run one bounded exact experiment:

```powershell
python experiments/run_incremental.py --config experiments/relational_exact.yaml
```

Run the static/recompute/incremental/budgeted comparison or dense join
benchmark:

```powershell
python experiments/run_relational_evaluation.py
python experiments/benchmark_relational_join.py --sizes 100 250 500
```

The semantics, exactness argument, budgets, and cost stages are documented in
`docs/RELATIONAL_MINING.md`.

Run the end-to-end experiment from `ABAC/policy-mining`:

```powershell
& '..\.venv\Scripts\python.exe' experiments\run_incremental.py
```

Run triage ablations and seed repetitions:

```powershell
& '..\.venv\Scripts\python.exe' experiments\run_sweep.py
```

Run the graph-size scalability benchmark:

```powershell
& '..\.venv\Scripts\python.exe' experiments\run_scalability.py
```

Compare legacy, entropy and hybrid weighting on identical seeds:

```powershell
& '..\.venv\Scripts\python.exe' experiments\run_weighting_comparison.py
```

The comparison writes per-run results, aggregate mean/standard deviation and
the learned triage weights under `ABAC/outputs/incremental/weighting_comparison/`.

Run the checkpointed RQ4 comparison over the three static-rule datasets, four
weighting modes and five seeds with D6 enabled:

```bash
PYTHONHASHSEED=0 python experiments/run_rq4_multiseed.py --workers 3
```

The runner writes every configuration to a distinct directory and checkpoints
`runs.csv` after each completion. Re-running the same command resumes completed
runs; pass `--force` only when all configurations must be recomputed. Aggregate
mean and sample standard deviation are written to
`outputs/rq4_multiseed_d6/rq4_summary.csv`. Recovery latency excludes
right-censored hold-outs and is always reported with the censored count.

The default experiment uses `university.abac`, stages two ground-truth policy
changes, produces authorization decision records in eight micro-batches, and
compares local maximal-biclique maintenance with global graph recomputation.

Outputs are written under `ABAC/outputs/incremental/` as CSV and JSON files.
