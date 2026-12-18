# Behavior-preserving Q-search/Q-review optimization

This is an isolated implementation optimization of the frozen U/V pilot. The historical pilot and default workflow remain intact. Exact scope bitsets/grouped rows, within-batch scope/key caching, sparse graph evidence traversal, and min-selection when full ranking trace is disabled retain the same Q/AHP/canonical/ID total order.

From project root:

```sh
PYTHONHASHSEED=0 .research-venv/bin/python -B research/log-scope-review-optimization/run_optimization.py --phase all
```

Protocol: 216 exact replays of U/V across six development and six historical pilot seeds, three domains/strategies. Compare complete candidate/proposal/features, AHP/Q decisions, targets and batch policies; physical cache/timing counters may differ. Full search trace differential replay on 48 real snapshots, plus randomized constraints/multivalue/caps fixtures.

Only after equivalence passes: paired serial reference V vs optimized V, first three pilot seeds, tail, three domains, one warm-up and three measurements per group =72 runs. Each measured sequence/policy must equal quality. No new seed reservation or independent accuracy replication. Output: reviews/log-scope-review-optimization-20261101.
