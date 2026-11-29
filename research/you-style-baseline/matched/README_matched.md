
## Supervision-matched variant

Files live in `matched/`. `run_matched.py` uses `design_matched.json` and writes to `matched/output/`;
`analyze_matched.py` analyzes that output with the existing RF-full as reference.
Use the same interpreter, environment and Python flags shown above. Phase A
only prepares code; execution is deferred until the pinned environment exists.
There is no `--relock`: any lock mismatch fails hard.

Each classifier receives only m_t true request labels after predicting batch t,
where m_t is QSC's actual reviewer-query count in that batch. Thus the matched
arms and QSC have the same post-warm-up supervision count. The 120 automatic P0
warm-up labels remain in place and are explicitly reported in classifier totals;
QSC reviewer queries are reported separately. Matching counts does not imply
equal human effort. Selection is either random without replacement or uncertainty
(permit probability closest to 0.5, with stable request-order ties). SGD uses
random selection while only one cumulative class has been seen. This follows
the rationale of budgeted stream selection in the style of Žliobaitė et al.,
IEEE TNNLS 2014, on active learning in data streams under a labelling budget.
