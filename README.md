# incremental-abac-qsc

Source code, configuration, benchmark policies and request streams for the paper

> **Incremental Attribute-Based Access Control Policy Mining from Access Logs via Local Biclique Updates and Multi-Criteria Candidate Triage**
> Duc-Hieu Nguyen, Van Phuc Nguyen, Phuong Nhung Vo and Van Hiep Phan

The paper mines ABAC policy updates batch by batch from access logs. Its final flow, QSC, combines local biclique updates, multi-criteria (EWM-AHP) triage of candidate rules, demand-guided candidate search (Q-search), Q-review and compression of a simulated reviewer's rejections. It is compared with the original flow M0, the static Top-K review rule S0, and reimplementations of K-LOG (Karimi et al.) and a You-style decision-level classifier.

This is a **snapshot** of the authors' research code as it was used for the paper, copied without refactoring. A one-command reproduction of every table, with a cell-by-cell comparison against the published values, is planned for **v1.1**. The supplementary tables and figures are in [`The supplementary materials/`](The%20supplementary%20materials/README.md).

Scope: synthetic request logs on three fixed catalogues, a simulated reviewer that is exact unless noise is injected, insertion-only ground truth (no revocation). This is a benchmark, not a production authorization service.

## How the workflow runs

![One batch of the QSC workflow](docs/workflow.svg)

Each request stream has 960 requests in 8 batches of 120. In every batch t the deployed policy P<sub>t</sub> goes through the seven steps above and becomes P<sub>t+1</sub>. The coordinating function is `process_batch` in `vendor/qsc_v1/src/incremental/pipeline.py`.

| Step | Paper | Code (`vendor/qsc_v1/src/incremental/`) | In → out |
|---|---|---|---|
| 1. Evaluate policy | §4.1 | `scenario.generate_batch`, `split_decisions` (`pipeline.py`) | B<sub>t</sub>, P<sub>t</sub> → permitted and denied requests |
| 2. Triage denials | §3.2, Eq. (2) | `DeniedDecisionTriage.process` (`triage.py`) | denied requests → records promoted to Π |
| 3. Local bicliques | §4.2 | `graphs.upsert` (`demand_graph.py`), `bicliques.update` (`local_biclique.py`) | new edges of Π → biclique index updated in place |
| 4. Outstanding demand | §3.1, Eq. (1) | `_active_demand_records` (`pipeline.py`) | Π, P<sub>t</sub> → D, the promoted requests P<sub>t</sub> still denies |
| 5. Generate candidates | §4.3–4.4 | `generate_pool` (`scope_pool.py`) = `generate_candidates` (`candidates.py`) + Q-search `scope_search.generate` (`scope_search.py`) + deduplication, then `rank_candidates` | D → candidate pool C |
| 6. Review | §4.5, Algorithm 1 | `oracle_review` (`review.py`), `choose_q` (`qreview_selection.py`), skip test in `rejection_memory.py` | C → approved rules ΔR<sub>t</sub>, at most K = 10 slots |
| 7. Update and compact | §4.6 | `compact_semantically_subsumed` and `compact_extended` (`pipeline.py`, `compaction.py`) | P<sub>t</sub> ∪ ΔR<sub>t</sub> → P<sub>t+1</sub> |

The three flows share steps 1–4 and 7 and differ only by configuration in steps 5 and 6:

- **QSC**: Q-search adds candidates; each review slot recomputes n and d, chooses the candidate with the largest Q, and skips a query when an earlier rejection in the same batch already proves the candidate wrong. A skipped slot counts toward K but costs no query.
- **M0** (`research/flow-noise-stress/worker.py`, method `M0`): no Q-search; each slot re-ranks by AHP and takes the first candidate; no skipping.
- **S0** (`research/static-topk-baseline/worker.py`): as M0, but it reviews the AHP top 10 of the start of the batch in a fixed order without recomputation.

### Which code produced the paper's numbers

Every number in the paper comes from the pinned engine in `vendor/qsc_v1/`. The workers of S0, M0, QSC and K-LOG put `vendor/qsc_v1` first on the import path (`research/flow-noise-stress/worker.py`, which the S0 and K-LOG workers load), and `src/qsc` imports only that copy and checks it by hash. The older package in `src/incremental/` (used by `main.py` and `experiments/`) is the lab's earlier code: 13 of the 15 modules it shares with the engine differ, so it does not reproduce the paper.

## Folder map

| Path | Contents |
|---|---|
| `vendor/qsc_v1/` | Pinned QSC v1 engine, byte-for-byte; every file is listed with its SHA-256 in `manifest.json`. Do not edit. |
| `src/qsc/` | Launcher, API and CLI for QSC v1 (`python -m src.qsc`). It checks the engine, the profile registry and the catalogues by hash before importing the engine. |
| `experiments/qsc_profiles_v1.json` | Fixed configuration of every flow per domain (Table S2 parameters, catalogue hashes, routing: QSW on Workforce, V elsewhere). |
| `experiments/qsc_profile_overrides_v1.json` | The two launcher profiles: `qsc` (rejection-implied query skipping on) and `baseline` (off), applied on top of the per-domain configuration; pinned by hash in `src/qsc/contract.py`. |
| `research/flow-noise-stress/` | Per-cell worker for M0 and QSC, clean and with injected reviewer errors (5% false reject, 5% symmetric flip, stale truth). Main seeds 31138–31149. |
| `research/static-topk-baseline/` | Per-cell worker for S0 (static AHP Top-K review). |
| `research/qsc-feedback-stress/`, `research/flow-end-to-end/` | Reviewer-noise adapter, independent semantics checker, and the M0/V/QSW/QSC end-to-end comparison. |
| `research/karimi-baseline/` | K-LOG reimplementation; `fix/` is the whole-log version used in the paper (KLOG-S, KLOG-Q). |
| `research/you-style-baseline/` | You-style RF/SGD classifiers; `p0/` is the version with the P0 feature used in the paper (full and supervision-matched). |
| `research/weight-sensitivity*/`, `followup-grid/`, `saaty-group/`, `k-sensitivity/` | Weight-sensitivity, Saaty-group and review-budget (K) studies. |
| `research/external-comparison/`, `research/external-baseline-university/` | Other external comparisons (Xu–Stoller ACL miner bridge; Kumar et al. 2026 miner, MIT, vendored in `third_party/` with its licence). |
| `research/log-*`, `research/qsc-followup/` | Upstream pilot studies that led to QSC (Q-search, Q-review, scope review, compression); each `source/` is a frozen copy of the code it ran. |
| `src/incremental/`, `src/research/`, `src/*.py`, `main.py`, `config.yaml`, `experiments/`, `tests/` | The lab's own incremental package and earlier experiments, kept as they are. |
| `datasets/abac-datasets/` | The three benchmark policies (see [Datasets](#datasets)). |
| `datasets/request_streams/` | The 108 main request streams and their hash index. |

## Setup

Python 3.12 (the proof run below used 3.12.14).

```sh
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

All commands run from the repository root. The study code expects a fixed hash seed and single-threaded BLAS. `src/qsc` sets both for its worker and the worker refuses to start without them; the per-cell workers under `research/` read them from the shell:

```sh
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=.venv/bin/python
```

## Running the flows and baselines

QSC v1 through its public launcher (one domain, seed and hold-out strategy per run; the output directory must be new):

```sh
$PY -m src.qsc describe
$PY -m src.qsc run --dataset university --seed 31138 --strategy tail --profile qsc --output runs/qsc_u_31138_tail
$PY -m src.qsc verify runs/qsc_u_31138_tail
```

`experiments/run_qsc.py` is the same CLI. `--dataset` is `university`, `workforce` or `edocument`; `--strategy` is `tail`, `diverse` or `random`.

One cell of each flow, as the paper's studies run it (spec in JSON, new output directory):

```sh
W="$PY -P -s -B"
# QSC and M0 (scenario: clean, false_reject_5pct, symmetric_flip_5pct or stale_truth_lag1batch)
$W research/flow-noise-stress/worker.py --output runs/QSC \
   --spec '{"kind":"stress","dataset":"university","seed":31138,"strategy":"tail","method":"QSC","scenario":"clean"}'
$W research/flow-noise-stress/worker.py --output runs/M0 \
   --spec '{"kind":"stress","dataset":"university","seed":31138,"strategy":"tail","method":"M0","scenario":"clean"}'
# S0 (scenario: clean or symmetric_flip_5pct)
$W research/static-topk-baseline/worker.py --output runs/S0 \
   --spec '{"kind":"baseline","dataset":"university","seed":31138,"strategy":"tail","method":"S0","scenario":"clean"}'
# K-LOG: arm KLOG-Q with method QSC, or arm KLOG-S with method M0; the worker checks its lock
LOCK=$(sha256sum research/karimi-baseline/fix/study_lock.json | cut -d' ' -f1)
$W research/karimi-baseline/fix/worker.py --output runs/KLOG-Q \
   --spec "{\"kind\":\"full\",\"dataset\":\"university\",\"seed\":31138,\"strategy\":\"tail\",\"method\":\"QSC\",\"scenario\":\"clean\",\"arm\":\"KLOG-Q\",\"design_version\":\"3.0.0\",\"study_lock_sha256\":\"$LOCK\"}"
```

Each cell writes its final policy, per-batch policies, review sequence, feedback trace, targets, safety record and a `summary.json` with CTR (`full_recovery`), PR (`permission_recovery`), reviewer queries (`actual_feedback`) and the request-stream hash.

Known limits of this snapshot (to be fixed in v1.1):

- The study drivers (`research/*/run_study.py`, `karimi-baseline/fix/run_fix.py`, `you-style-baseline/run.py` and `p0/run_p0.py`) lock their inputs against the authors' stored result folders and write to `../reviews/<study>-<date>/`, outside this repository. Those folders are not part of the release, so the drivers do not start here as they are; the per-cell workers above do.
- The You-style baseline scores the decisions of stored M0, QSC and S0 runs, so it needs those runs first.
- The Yin et al. comparison is not included (see below).

## Datasets

`datasets/abac-datasets/` holds the three policies the paper uses, from ABAC Lab (manuscript reference [63]), with their provenance and licence notice in [`datasets/abac-datasets/README.md`](datasets/abac-datasets/README.md). The code refuses to run unless each file matches its SHA-256:

| File | SHA-256 |
|---|---|
| `university.abac` | `b4ecf2a1285f892153f6464e96b302b93027e90e12bc9522a59641d048671736` |
| `workforce.abac` | `d033ca2c8a4046abf6d04669b22bfc88dc1592ab1c1d340fda199261477a0bfe` |
| `edocument.abac` | `075e2a6709099ee935a60e7d8329c485e2bdaff605e08903725fbc60378a73fd` |

### Request streams

Every flow replays the same 960-request stream for a given domain, seed and hold-out strategy. The code builds it at run time with `build_tape` in `vendor/qsc_v1/src/incremental/replay.py`. The 108 main streams (3 domains × seeds 31138–31149 × tail/diverse/random) are also shipped as files:

- `datasets/request_streams/<domain>/<domain>_<seed>_<strategy>.json.gz` is the tape exactly as `build_tape` returns it: a list of 960 requests with `index`, `subject`, `object`, `action` and `truth_permit`, serialised with sorted keys and no spaces.
- Request `i` belongs to batch `i // 120` (8 batches of 120). The reference generator stamps it with timestamp `batch × 1,000,000 + (i mod 120)`; the replay that every flow uses stamps it with timestamp `i`.
- The hold-out rules are chosen with seed `seed + 50000` and enter the ground truth at batches 2 and 4 (`holdout_changes` in the index).
- `datasets/request_streams/index.json` lists, per stream, the domain, seed, strategy, file, `request_sha256` and the SHA-256 of the `.gz` file. `request_sha256` is the code's `tape_hash`; it equals the SHA-256 of the decompressed file, and it is the value every run records in its `summary.json`.

All 108 `request_sha256` values equal the ones recorded by the paper's stored runs (QSC/M0 noise-stress, S0, K-LOG and You-style outputs). To regenerate the streams and check them byte for byte:

```sh
$PY -P -s -B datasets/request_streams/build_streams.py --check
```

### Data licences

The ABAC policies come from ABAC Lab and, for University, from the Xu & Stoller case studies; they keep their own licences (the Xu & Stoller notice is GPL-3.0). The vendored Kumar et al. miner keeps its MIT notice. Everything else in this repository is under the MIT licence in `LICENSE`.

## Proof run

The release was checked by running one cell, University × seed 31138 × tail × clean feedback, from this working tree and comparing it with the stored result of the same cell:

```sh
$W research/flow-noise-stress/worker.py ...      # QSC and M0, specs as above
$W research/static-topk-baseline/worker.py ...   # S0
$W research/karimi-baseline/fix/worker.py ...    # KLOG-Q and KLOG-S
$PY -m src.qsc run --dataset university --seed 31138 --strategy tail --profile qsc --output ... && $PY -m src.qsc verify ...
```

| Flow | CTR | PR | Reviewer queries | Approved | Inferred rejections | Final rules | vs stored run |
|---|---|---|---|---|---|---|---|
| QSC | 1.0 | 1.0 | 55 | 3 | 15 | 10 | identical |
| M0 | 1.0 | 1.0 | 70 | 3 | 0 | 10 | identical |
| S0 | 1.0 | 1.0 | 62 | 3 | 0 | 10 | identical |
| KLOG-Q | 1.0 | 1.0 | 49 | 3 | 0 | 11 | identical |
| KLOG-S | 1.0 | 1.0 | 47 | 3 | 0 | 11 | identical |

"Identical" means the request-stream hash, every metric, the final policy, the per-batch policies, the review sequence, the targets, the safety record and the feedback trace all equal the stored run. The only differences are wall-clock timings (the `*_seconds` fields in the QSC operational trace and the run times in `summary.json`). The QSC run through the public CLI gives the same final policy, per-batch policies and review sequence, and `verify` passes. All 39 files of `vendor/qsc_v1` match their SHA-256 in `manifest.json`.

## Yin et al. baseline

The paper also compares against Yin et al. using the authors' own code, ACHG-SSLF: https://github.com/happyResearcher/ACHG-SSLF at commit `d3543b407801a82ce6562e2a8b11415aea89556a` (GPL-3.0). This release does not include the authors' code or our adaptation of it.

## Licence

MIT (see `LICENSE`), except the third-party files named under [Data licences](#data-licences).
