# QSC v1 pinned runtime

39 Python files copied byte-for-byte from the validated QSC snapshot. `src/` is the native engine; `qsc_observation.py` is its read-only ranking observer. The full-study native hash is recorded separately from this runtime subset's own hash in `manifest.json`.

Do not edit this bundle in place. The public launcher verifies its file set, every source checksum and the fixed profile registry before importing it in an isolated subprocess. It is not imported into the main process's `src` namespace.

Use `experiments/run_qsc.py` or `python -m src.qsc`, documented in `docs/QSC_V1.md`. This is a synthetic benchmark with perfect simulated feedback, not a production authorization service.
