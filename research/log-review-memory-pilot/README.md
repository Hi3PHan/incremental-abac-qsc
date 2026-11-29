# Rejection-memory pilot in the M0 log workflow

This isolated source starts from `research/log-completion/source`. M0 keeps its
domain baseline: seed partition at University and efficient simplified
generalization/compaction at Workforce/eDocument. R changes only the opt-in
`PipelineConfig.review_rejection_memory` flag. Generation, AHP matrix,
normalization, triage, grammar, caps and compaction use the same settings.

An actual nonempty rejected NewAllow set is remembered through the next batch.
Only exact equal sets can be deferred. A new unique promoted-demand permission
inside the proposed set reopens review; duplicate events do not. Different
NewAllow sets and changed public catalogues are reconsidered immediately.
Expired entries are removed at batch b+2, skips never renew expiry, and state
belongs to one experiment stream. No hidden activation/truth/target data enters
the memory. Approval can change a pending proposal's NewAllow during review.

The ranked pool and AHP calculations are preserved. Memory is checked lazily
after ranking; deferred proposals consume no feedback and remain available for
reconsideration after approval. The batch can end below K=10 when none remains
eligible. Rejection of a proposal never labels its individual rights negative.

From the project directory:

```sh
.research-venv/bin/python experiments/run_log_review_memory_pilot.py --phase all --workers 4
.research-venv/bin/python research/log-review-memory-pilot/verify_pilot.py --output ../reviews/log-review-memory-pilot-20261028 --workers 4
```

The runner exposes preflight/dev/freeze/pilot/timing/report, with no validation
or confirmation phase. Preflight checks 54 baseline cells, 18 local/global
pairs and 72 common-input snapshots for generator Sem, raw feature and initial
AHP ranking equality. The source/mechanism/design are locked before dev.

Dev uses 31001–31006, three domains, three strategies and M0/R: 108 cells.
Historical M0 policy/review/order/outcomes/features must match before comparison.
The gate requires fewer exact repeated reviews in at least two eDocument seeds,
positive mean permission gain in eDocument, nondecreasing full/permission/RP and
nonincreasing H=3 RMST means in every domain. A failed gate stops the study before
fresh-seed reservation or log generation.

Only a passing dev gate allocates the first six unused/unreserved IDs from
31023 after scanning registries and run artifacts. Source/config/seeds freeze
before the fresh 108-cell pilot. It retains 960 events, batch120, K10 and two
requested holdouts; paired profiles share tape, activation and catalogue.
Pilot eligibility requires eDocument permission gain >=1pp, positive differences
at >=4/6 seeds and the same per-domain guards. Timing runs only after eligibility:
M0/R, first three fresh seeds, tail, all domains, 18 warm-ups and 126 serial
measurements. Timing is a separate panel.

All quality endpoints average strategy within seed then average seed; pooled
counts/ratios remain separate. Six-seed paired bootstrap CIs are exploratory.
Every regression and valid deferred proposal remains in the diagnostic ledgers.
Reduced rejection repetition alone is review efficiency, not greater mining
capability. Concurrent instrumented phase costs do not establish runtime gains.

The output is `reviews/log-review-memory-pilot-20261028`. Complete checkpoints
are hash-verified. Incomplete cells restart from the same tape with empty memory,
and never count as extra independent samples. The study stops at its report;
shared defaults, historical sources/results, Word and draw.io are protected.

## Completed dev result — 29 October 2026

All 108 dev cells completed and M0 matched all 54 historical traces. R reduced
exact repeated-rejection reviews in all six eDocument seeds (55 pooled reviews
in M0 versus zero in R), but mean eDocument permission recovery fell from
71.883% to 71.646% (-0.237 percentage points). One seed improved, one declined
and four tied. The exploratory paired 95% interval was [-0.833,+0.122] percentage
points. The locked dev gate failed, so no fresh seeds were reserved, no new
pilot logs were generated and no serial timing or confirmation was run.

eDocument approvals increased from 165 to 169 at the same 1231 feedback count;
RP increased from 13.400% to 13.735%, while full recovery and H=3 RMST stayed
unchanged. Pooled target-right changes were +70/-242. Workforce gained four
target-right occurrences; University retained full and permission recovery100%.
No actually valid proposal was deferred in this cohort. Reduced repeated
feedback did not establish greater recovery.

The report and ledgers are in `reviews/log-review-memory-pilot-20261028`.
The case study traces how earlier approvals can change later observed demand,
the generated pool and subsequent selections. It is a case explanation, not a
claim that one path explains every cohort or future dataset.

Before dev freeze, repeated full scans used only to estimate retained payload
were replaced with cached insertion estimates and running totals. The TTL,
evidence rules, selection, defined payload estimate and decision events stayed
the same. All 78 old/new preflight runs, including18 R runs, matched on policies,
targets, configuration and decompressed operational/ranking traces. This
measurement-only amendment and the old source snapshot/native artifacts are
retained. The final source hash is
`b1ab25df8205cc342d4257b33884a20662371f8766c098b4ec5e7425cebe0a89`.
