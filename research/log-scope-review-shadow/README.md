# Q-review shadow on frozen candidate pools

Primary: 432 U snapshots from source-balanced review dev. Secondary: 432 B snapshots, kept separate. Six historical seeds31001–31006, three domains, three strategies, eight batches each. No candidate generation, reviewer, policy updates, fresh logs/seeds, or pipeline runs.

Q = demand_count² / [NewAllow_count × (1+native WSC)]. Exact rational descending; native post-gate AHP score descending; repr(native canonical key); candidate ID. The ranker DTO has only public counts, WSC/AHP/canonical/ID, no truth, target, activation, feedback, or origin. Native eligibility is unchanged: nonempty NewAllow and original risk gate; d=0 is not an additional filter. Keep semantic duplicates already present in the frozen pool.

AHP baseline means the first native review rerank after gates, before feedback. Warm-up may recompute bounds after filtering; reusing pre-gate initial scores would be an incorrect comparator. Preparation replays native AHP from the public matrix/bounds and requires exact stored order on every snapshot.

From project root:

```sh
.research-venv/bin/python -B experiments/run_log_scope_review_shadow.py --phase all
```

Phases: preflight, freeze, shadow, report. 21 tests; full864 AHP/count replays. Freeze source, native dependencies, inputs, public preparation and decision criteria before Q ranking/quality evaluation. All108 public ranking files (864 snapshots ×2rankers) are sealed before evaluator joins labels. Existing mixed reference containers are sanitized to users/objects/P0 at the public boundary; Q never receives that container. Labels are used only in the posthoc evaluator.

Primary metric: union residual covered by whole-NewAllow-valid candidates in static initial top10. Mean residual-bearing batches → strategies within seed → mean6seeds; R=0 NA retained, R>0/empty eligible=0. Pooled counts separate, bootstrap paired seed10000 RNG42. Correct candidate fraction is not review precision; coverage is not pipeline recovery. No feedback/reranking/trajectory simulation.

Gate on U only: eDocument mean coverage gain>=1pp, positive>=4/6 seeds; Workforce/University means nondecreasing; correctness. B cannot replace U as primary. Two previously inspected examples are hypotheses, not required successes. No tuning formula, caps, tie rules, seed/domain selection.

Stop at report under reviews/log-scope-review-shadow-20261031. A positive result proposes a later pipeline experiment, not adoption. Preserve all regressions and Word/draw.io/defaults. Native fixed semantics/AHP dependencies are imported read-only from the protected source-balanced pilot; source/native/input hashes and source zip are exported.
