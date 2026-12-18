# QSC v1: feedback robustness and serial cost study

Shipped QSC v1 native/runtime/profile/API files are unchanged and hash-verified. An experiment-only reviewer adapter copies the native dynamic review loop, adds a fixed feedback schedule and delayed certificate delivery, and is checked against six exact native clean replays. All seven adapter tests and198 native tests pass before fresh inputs.

The locked stress panel uses6 unused seeds31131–31136 ×3domains ×3log strategies ×2profiles ×5conditions=540 new cells. Conditions: clean,5% false rejections,5% symmetric outcome flips, negative-certificate availability delayed2 nominal positions, and decisions based on previous-batch truth. Noise uses SHA256 keyed by seed/domain/batch/canonical rule, not actual call count. Both profiles share the schedule. Late negative information is a limited availability model; stale truth is a separate version-lag model. Neither is a complete asynchronous human review service.

False approval/rejection, wrongly inferred valid proposals, unsafe policy/invalid rights, Full/Permission, actual feedback and policy equality are outputs. A wrong answer that causes unsafe access is retained, not treated as an execution failure. The strict preservation claim is assessed condition by condition. No noise-rate/model/threshold tuning or extra seed block after results.

After all stress subprocesses finish, timing executes strictly serially on historical diverse seeds31119/31124/31130. Three domain warmup pairs (6 cells), then3repetitions ×3seeds ×3domains ×2profiles=54 measured executions. Each uses an unmodified native engine with tracing/observer disabled, no export/audit inside the clock. Wall/process CPU time for engine.run measured separately from input generation/init. The native evaluation and simulated oracle remain in engine.run, so this is not a production miner-only speed measurement. Repetitions are not independent seed replicates.

Sequential modeled cost = measured engine wall + actual feedback count × assumed reviewer seconds/call, for0/1/5/30/60 seconds. Assumptions are not measured human minutes or money. Report paired medians, raw runs, deterministic fingerprint equality, break-even per-call time and outside-load limitations. Do not use parallel quality wall time as speedup evidence.

A separate read-only diagnostic categorizes missing target rights in clean QSC: absent log exposure, no promoted evidence, no generated candidate, only unsafe candidates, native risk gate, or safe eligible candidate beyond nominal budget. Targets/truth are evaluation-only. No Full-improving rule search or route tuning is performed here.

```sh
PYTHONHASHSEED=0 .research-venv/bin/python -P -s -B research/qsc-feedback-stress/run_study.py --phase all --workers 4
```

Study design and frozen study hashes are authoritative. Results and adverse cases are retained under reviews/qsc-feedback-stress-20261102. Default QSC release remains fixed. This is a robustness/cost characterization of three fixed synthetic catalogues, not a new production safety or noisy-human validation claim.
