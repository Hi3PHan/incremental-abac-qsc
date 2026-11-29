# You-style online decision baseline

This is a simplified, classifier-agnostic graph-feature batch-learning baseline
in the spirit of [You et al., World Wide Web 26, 827–848 (2023)](https://doi.org/10.1007/s11280-022-01076-5),
not the authors' implementation. The supplied brief defines the experiment;
`design.json` fixes every modeling choice before running any study stream.

## Run and lock

Use the existing interpreter; no dependency installation is needed:

```sh
env -u PYTHONPATH -u PYTHONHOME PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .research-venv/bin/python -P -s -B research/you-style-baseline/run.py --workers 12
env -u PYTHONPATH -u PYTHONHOME PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .research-venv/bin/python -P -s -B research/you-style-baseline/analyze.py
```

The default output is `/home/hi3phan/Data/NCKH/reviews/you-style-baseline-20261118`;
both commands accept `--output PATH`. Only use an explicitly authorized writable
destination. In the current execution session the requested reviews directory
is outside the sandbox's writable roots and approval escalation is unavailable.
The study therefore stages its output at `research/you-style-baseline/output/`,
inside the brief's authorized file scope, using `--output` on both commands.
The requested external output directory cannot be created in this session;
this is an execution-path deviation, not a change to the experiment.
`run.py --lock-only` writes the initial lock without generating a
stream. A normal run also creates the initial lock before any stream work. The
lock includes `run.py`, `analyze.py`, `design.json`, this README, reused engine
sources, datasets, and both stored-result indexes. Every worker checks the lock;
analysis checks it again. Source mismatches hard-fail. `--relock` is an explicit
amendment mechanism and archives the previous lock. It is not needed for an
unchanged final run. Existing results are never silently reused or overwritten.
Failures retain JSON tracebacks and partial files; a corrected run requires a
documented source amendment, relock, and fresh output destination. `runtime.json`
records study wall time and separate analysis/combined time. Process concurrency
is capped at 12; BLAS/OpenMP threads must each be 1.

## Streams, labels and feature construction

The generator and imports mirror `flow-noise-stress/worker.py`: eight batches of
120, two held-out rules, seeds 31138–31149, tail/diverse/random, and holdout seed
offset 50000. All 108 tapes must match the clean M0/QSC hashes and the paired S0
hashes. Stored artifact checksums are verified. For all 324 stored cells,
`decisions.load`, `permits` and `table` verify catalog, P0, every truth snapshot,
request IDs, batch, permission, and every logged decision. Batch zero uses P0;
batch t uses snapshot t−1. Any mismatch aborts the study.

Each stream builds one undirected NetworkX graph from the fixed catalog alone.
User and resource nodes connect to atomic attribute-value nodes keyed by
`(attribute name, typed JSON value)`, shared across sides when both match exactly.
`uid`, `rid`, `id` are excluded both from encoded attributes and graph edges.
Other attributes whose values refer to entities (e.g. supervisor) remain catalog
attributes. No decision, label, request frequency, future truth, or target delta
enters the graph or feature encoder. Catalog availability is a transductive
assumption; no new entities or values arrive in these streams.

Subject and resource attributes use separate one/multi-hot blocks; operation
uses a one-hot block. Set members become independent binary indicators, while
missing or empty attributes contribute none. All scalar attributes are treated
as categorical; no artificial numeric order is imposed. Seven graph features
are subject/object PageRank and degree, common attribute-value neighbours,
degree product, and community equality. Louvain uses seed 0; greedy modularity
is used only if Louvain is unavailable and the selected algorithm is recorded.
The observed library supports Louvain. Feature columns are scaled by their
catalog-wide maxima (zero maximum becomes 1), without using labels. Sparse CSR
is a storage optimization. Full-grid predictions are chunked, without sampling.

## Online protocol and costs

A NumPy generator at stream seed +70000 draws 120 independent uniform Cartesian
indices **with replacement**, in sorted subject/object/action order. P0 supplies
these warm-up labels; no ground truth does. For each batch, both models predict
all 120 requests, then receive the batch's true labels. RF (200 trees, balanced
class weights, random seed 0) is fit afresh on all labels so far, including the
update after batch 7. SGD logistic regression (seed 0) receives one `partial_fit`
per warm-up/batch; observed-class balancing weights are n/(K times class count)
for that update, with K the number of classes present. There are no repeated
epochs, cross-validation, hyperparameter selection, calibration, or threshold
tuning. All sklearn defaults are expanded explicitly in `design.json`, and
library versions are pinned there and checked at runtime.

RF natively handles a single training class. SGD always declares classes [0,1]
and still updates on a single-class batch, but predictions return the sole class
while the cumulative training labels contain only that class. Once both have
appeared it uses normal `predict`. No future-class information beyond the known
binary label vocabulary is used.

Each classifier consumes 120 P0 labels plus 960 true request labels: 1080 per
stream, even though warm-up labels can be obtained automatically from P0. The
stored flows use `summary.json` actual_feedback (or NA if absent), recorded as
reviewer queries; their request-label counts are NA. A rule review and a request
label are different supervision units and reveal different amounts of
information. The printed Labels/Q column and cost differences are bookkeeping,
not a claim of equal human effort or equivalent supervision budgets.

## Evaluation and interpretation

Permit is positive; both classes have precision, recall and F1. Zero denominators
produce 0. Accuracy, macro-F1, false grants and false denials are also retained.
The primary request aggregation pools batches 2–7 (720 requests); all eight
batch results and all 960 predictions remain auditable in each stream JSON.
`per_batch.csv` has 4320 flow/batch rows. All five flows use identical evaluator
truth and request IDs. Models never evaluate batch t using labels of batch t.

For the final updated models and final stored policies, enumerate every member
of S×O×Ops. The operation vocabulary is the fixed generator/catalog vocabulary,
not operations inferred from observed labels. Stored-policy and final-truth
predictions call the evaluator's `permits`/`evaluate_policy` semantics at every
grid point; equivalent repeated policy grids can be cached within a worker.
`final_policy.json` must agree semantically with snapshot 7. Delta recall is
the number of predicted permits in the **union** of the two QSC reference target
delta sets divided by that union's size (overlaps count once), including for
S0/M0/QSC. Over-grant counts predicted permits outside truth[7]. These are
permission-space quantities, separate from sampled-request F1 and error counts.
Evaluation-reference targets and final truth are used for scoring only.

Each metric is computed per stream, then averaged across the three strategies
within a seed and the 12 seeds within a domain. Classifier minus QSC differences
use paired seed bootstrap: 10000 resamples, NumPy seed 42, percentile 95% CIs,
matching `followup-grid/analyze.py::interval`. All decision, final-space and cost
metrics have intervals in `you_summary.json`; the printed table shows the eight
requested headline metrics. Batch decision summaries also have paired intervals.
Intervals are descriptive and unadjusted for multiple metrics, flows or domains.

## Simplifications and limits relative to You et al.

The paper uses a richer typed graph, attribute-dependent construction and
projections, and multiple graph statistics. Here one undirected catalog graph
replaces those constructions; there is no cardinality threshold, projected
user/user or resource/resource graph, or direct access relationship. Seven
specified statistics replace its feature collection. NetworkX replaces Neo4j;
one/multi-hot encoding and catalog-max scaling replace its preprocessing. We
omit outlier replacement. Cumulative RF refits and single-pass SGD replace any
original adaptation/window procedure; we do not implement Boosting Window.
The P0 warm-up, balancing rules, action feature and cold-start handling are
explicit experimental choices. No topology-versus-attributes ablation, alternate
imbalance experiment or other original classifier is reproduced.

The present synthetic evolving ABAC streams replace the paper's Amazon log;
its original numerical results, dataset sizes, imbalance conditions, throughput
and batch schedule are not directly comparable. Our final delta/over-grant
metrics and supervision-cost comparison are additions. Stored flow engine
runtimes are not compared with this baseline's inclusive study runtime. The
comparison supports conclusions only for these fixed catalogs, streams,
supervision assumptions and simplified feature/classifier choices, and must be
named **You-style RF/SGD**, not a reproduction of the paper's reported results.
