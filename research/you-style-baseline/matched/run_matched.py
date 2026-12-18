"""Lock and evaluate four supervision-matched arms and stored QSC; no relock."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
import argparse
import csv
import hashlib
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE))
from run import (read, write, sha, utc, verify_stream, stored, input_rows,
                 Features, policy_grid, CATALOG, metrics, runtime, spec_key,
                 DECISION_KEYS, sources, permits)
import numpy as np
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.utils.class_weight import compute_sample_weight

OUT = HERE / 'output'
BASE_OUT = BASE / 'output'
IDENTITY = ['dataset', 'seed', 'strategy', 'flow']
ARMS = ['RF-random', 'RF-uncertainty', 'SGD-random', 'SGD-uncertainty']


def verify_base(design):
    """Validate the historical lock, allowing only the documented README append."""
    current = sources()
    locked = read(BASE_OUT / 'study_lock.json')['source']
    for group in ['reused', 'indexes', 'datasets']:
        assert current[group] == locked[group], ('Base source differs', group)
    for name, digest in locked['own'].items():
        assert current['own'][name] == digest, ('Base source differs', name)
    assert set(current['own']) == set(locked['own']), 'Base folder gained or lost a source file'
    assert read(BASE_OUT / 'design.json') == read(BASE / 'design.json')
    check = read(BASE_OUT / 'hash_check.json')
    assert check['passed'] == design['streams'] and check['all_passed']
    timing = read(BASE_OUT / 'runtime.json')
    assert timing['status'] == 'completed' and timing['completed_streams'] == design['streams']
    index = read(BASE_OUT / 'you_index.json')['rows']
    assert len(index) == design['streams'] * 5
    expected = set(product(design['domains'], design['seeds'], design['strategies'],
                           read(BASE / 'design.json')['flows']))
    assert {tuple(r[k] for k in IDENTITY) for r in index} == expected
    for item in index:
        path = Path(item['file'])
        assert path.resolve() == (BASE_OUT / 'streams' / f"{spec_key(item)}_{item['flow']}.json").resolve()
        assert sha(path) == item['sha256'], ('Base result differs', path)
    return current


def matched_sources(design):
    current = verify_base(design)
    # The old lock, index and every old stream result are immutable inputs too.
    paths = [BASE_OUT / name for name in
             ['study_lock.json', 'design.json', 'you_index.json', 'hash_check.json', 'runtime.json']]
    paths += [Path(r['file']) for r in read(BASE_OUT / 'you_index.json')['rows']]
    return dict(base_sources=current, base_artifacts={str(p): sha(p) for p in paths})


def lock(out):
    design = read(HERE / 'design_matched.json')
    base_design = read(BASE / 'design.json')
    assert {k: v for k, v in design.items() if k != 'matched'} == base_design
    assert design['matched']['flows'] == ARMS + ['QSC']
    versions = runtime(design)
    current = matched_sources(design)
    path = out / 'study_lock.json'
    if path.exists():
        previous = read(path)
        assert previous['source'] == current, 'Locked source differs; no relock permitted'
        assert previous['versions'] == versions
        assert read(out / 'design_matched.json') == design
    else:
        assert not out.exists() or not any(out.iterdir()), 'Use an empty output folder'
        write(path, dict(source=current, locked_at_utc=utc(), versions=versions,
                         inputs_generated=False))
        write(out / 'design_matched.json', design)
    return design


def budget(row):
    cell = Path(row['folder'])
    summary = read(cell / 'summary.json')
    trace_path = cell / 'operational_trace.json.gz'
    assert sha(trace_path) == summary['artifact_hashes'][trace_path.name]
    trace = read(trace_path)
    assert isinstance(trace, list) and len(trace) == 8
    assert [b['batch_id'] for b in trace] == list(range(8)), 'QSC batch_ids must be 0..7 in order'
    assert all(isinstance(b['review_order'], list) for b in trace)
    counts = [len(b['review_order']) for b in trace]
    assert all(0 <= n <= 120 for n in counts)
    assert sum(counts) == summary['metrics']['actual_feedback'], 'QSC budget mismatch'
    return counts, dict(source=str(trace_path), sha256=sha(trace_path),
                        per_batch=counts, actual_feedback=sum(counts))


def predict(model, x, classes, is_rf):
    if is_rf or len(classes) == 2:
        return model.predict(x)
    return np.full(x.shape[0], next(iter(classes)))


def online_matched(features, permissions, p0, users, objects, truth, seed, design, counts):
    warm = np.random.default_rng(seed + 70000).choice(features.size(), 120, replace=True)
    wy = np.asarray([permits(p0, users, objects, p) for p in features.permissions(warm)], dtype=np.int64)
    wx = features.matrix(warm)
    predictions, models, seen, training = {}, {}, {}, {}
    for arm in ARMS:
        is_rf = arm.startswith('RF-')
        model = RandomForestClassifier(**design['RF']) if is_rf else SGDClassifier(**design['SGD'])
        if is_rf:
            model.fit(wx, wy)
        else:
            model.partial_fit(wx, wy, classes=np.array([0, 1]),
                              sample_weight=compute_sample_weight('balanced', wy))
        xs, ys, classes = [wx], [wy], set(wy.tolist())
        pred, updates, labels, one_class_batches = [], [], 120, 0
        for t, m_t in enumerate(counts):
            bx = features.matrix(features.indices(permissions[t * 120:(t + 1) * 120]))
            pred.extend(predict(model, bx, classes, is_rf).astype(bool).tolist())
            rf_one_class = is_rf and len(model.classes_) == 1
            one_class_batches += int(rf_one_class)
            fallback = arm == 'SGD-uncertainty' and len(classes) == 1
            if arm.endswith('-random') or fallback:
                selected = np.random.default_rng(seed + 80000 + t).choice(120, size=m_t, replace=False)
            else:
                if rf_one_class:
                    probability = np.full(120, float(model.classes_[0] == 1))
                else:
                    column = np.flatnonzero(model.classes_ == 1)
                    assert len(column) == 1
                    probability = model.predict_proba(bx)[:, column[0]]
                selected = np.argsort(np.abs(probability - 0.5), kind='stable')[:m_t]
            assert len(selected) == len(set(selected.tolist())) == m_t
            # Fetch only the selected truth labels; all other labels are scoring-only.
            by = np.asarray([truth[t * 120 + int(i)] for i in selected], dtype=np.int64)
            selected_x = bx[selected]
            predicted_with_labels = labels
            labels += m_t
            classes.update(by.tolist())
            if is_rf:
                if m_t:
                    xs.append(selected_x)
                    ys.append(by)
                model = RandomForestClassifier(**design['RF'])
                model.fit(sparse.vstack(xs, format='csr'), np.concatenate(ys))
            elif m_t:
                model.partial_fit(selected_x, by, classes=np.array([0, 1]),
                                  sample_weight=compute_sample_weight('balanced', by))
            updates.append(dict(batch=t, m_t=m_t, selected_indices=selected.tolist(),
                                fallback=fallback, rf_one_class=rf_one_class,
                                sgd_partial_fit_skipped=not is_rf and m_t == 0,
                                predicted_with_labels=predicted_with_labels, labels_after=labels,
                                permit_labels=int(by.sum()), deny_labels=int((by == 0).sum())))
        assert labels == 120 + sum(counts) and len(pred) == 960
        predictions[arm], models[arm], seen[arm] = pred, model, classes
        training[arm] = dict(warmup_indices=warm.tolist(), warmup_labels=120,
                             warmup_permit_labels=int(wy.sum()), warmup_deny_labels=int((wy == 0).sum()),
                             rf_one_class_batches=one_class_batches,
                             fallback_batches=sum(int(u['fallback']) for u in updates), updates=updates)
    return predictions, models, seen, training


def execute(spec, rows, out, design, expected_sources):
    started = time.perf_counter()
    key = spec_key(spec)
    try:
        assert read(out / 'study_lock.json')['source'] == matched_sources(design) == expected_sources
        ref, tape, check = verify_stream(spec, rows, design)
        users, objects, ops = ref.users, ref.objects, sorted(ref.actions)
        if spec['dataset'] in CATALOG:
            assert CATALOG[spec['dataset']] == (users, objects, ops)
        else:
            CATALOG[spec['dataset']] = (users, objects, ops)
        stored_flows, reference = stored(spec, rows, tape, ref)
        counts, budget_info = budget(rows['QSC'])
        assert sum(counts) == stored_flows['QSC']['cost']['reviewer_queries']
        features = Features(users, objects, ops, design)
        permissions = [(x['subject'], x['object'], x['action']) for x in tape]
        truth = stored_flows['QSC']['truth']
        predictions, models, classes, training = online_matched(
            features, permissions, ref.initial_policy(), users, objects, truth, spec['seed'], design, counts)
        delta = set().union(*(set(map(tuple, t['delta'])) for t in reference['targets'] if t['delta']))
        assert 1 <= len(reference['targets']) <= design['stream']['holdout_count'] and delta
        delta_indices = features.indices(sorted(delta))
        truth_final = policy_grid(spec['dataset'], tuple(ref.ground_truth_rules(7)))
        assert truth_final[delta_indices].all()
        final_counts = {m: dict(delta_hits=0, over_grant=0, final_permits=0) for m in ARMS}
        chunk = design['execution']['grid_chunk_size']
        for start in range(0, features.size(), chunk):
            ids = np.arange(start, min(start + chunk, features.size()))
            x, dmask = features.matrix(ids), np.isin(ids, delta_indices)
            for arm, model in models.items():
                p = predict(model, x, classes[arm], arm.startswith('RF-')).astype(bool)
                final_counts[arm]['delta_hits'] += int((p & dmask).sum())
                final_counts[arm]['over_grant'] += int((p & ~truth_final[ids]).sum())
                final_counts[arm]['final_permits'] += int(p.sum())
        result_rows = []
        for arm in design['matched']['flows']:
            if arm in models:
                pred = predictions[arm]
                cost = dict(labels_used=120 + sum(counts), warmup_labels=120,
                            revealed_labels=sum(counts), reviewer_queries=None,
                            supervision_used=120 + sum(counts), unit='request labels (120 P0 + revealed truth)',
                            source='locked supervision-matched protocol')
                final = final_counts[arm]
            else:
                flow = stored_flows['QSC']
                pred, cost, p = flow['predictions'], flow['cost'], flow['final']
                final = dict(delta_hits=int(p[delta_indices].sum()), over_grant=int((p & ~truth_final).sum()),
                             final_permits=int(p.sum()))
            batches = [dict(batch=t, **metrics(truth[t * 120:(t + 1) * 120], pred[t * 120:(t + 1) * 120])) for t in range(8)]
            aggregate = metrics(truth[240:], pred[240:])
            aggregate.update(delta_recall=final['delta_hits'] / len(delta), over_grant=final['over_grant'],
                             supervision_used=cost['supervision_used'])
            assert all(k in aggregate for k in DECISION_KEYS)
            result = dict(**spec, flow=arm, request_sha256=check['actual'], metrics=aggregate,
                          batches=batches, cost=cost, budget=budget_info,
                          final=dict(**final, delta_size=len(delta), stored_nonempty_targets=len(reference['targets']),
                                     configured_holdout_count=design['stream']['holdout_count'],
                                     grid_size=features.size(), truth_permits=int(truth_final.sum())),
                          requests=[dict(id=f'tape-{i:08d}', batch=i // 120, truth=bool(y), prediction=bool(p))
                                    for i, (y, p) in enumerate(zip(truth, pred))],
                          verification=dict(hash_passed=True, identical_request_ids=True,
                                            logged_decisions_checked=960 if arm == 'QSC' else 0))
            if arm in models:
                result.update(features=features.metadata, training=training[arm])
            else:
                result['source_cell'] = stored_flows['QSC']['source_cell']
            path = out / 'streams' / f'{key}_{arm}.json'
            assert not path.exists(), f'Existing results retained: {path}'
            write(path, result)
            result_rows.append(dict(**spec, flow=arm, file=str(path), sha256=sha(path)))
        return dict(hash_check=check, rows=result_rows, wall_seconds=time.perf_counter() - started)
    except Exception as e:
        write(out / 'failures' / f'{key}_{time.time_ns()}.json',
              dict(**spec, type=type(e).__name__, reason=str(e), traceback=traceback.format_exc()))
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--lock-only', action='store_true')
    args = parser.parse_args()
    assert 1 <= args.workers <= 12
    out = args.output.resolve()
    assert not out.is_relative_to(BASE_OUT.resolve()), 'Existing baseline output is read-only'
    design = lock(out)
    if args.lock_only:
        print('LOCKED', out / 'study_lock.json')
        return
    assert not (out / 'runtime.json').exists(), 'Existing execution retained; use a fresh output folder'
    started, status, results = time.perf_counter(), 'failed', []
    locked = read(out / 'study_lock.json')['source']
    rows = input_rows(design)
    specs = [dict(dataset=d, seed=s, strategy=t) for d, s, t in
             product(design['domains'], design['seeds'], design['strategies'])]
    assert len(specs) == design['streams'] == 108
    with (out / 'run.log').open('x') as log:
        def note(message):
            print(message, flush=True)
            log.write(message + '\n')
            log.flush()
        note(f'START {utc()} streams=108 flows=5 workers={args.workers}')
        try:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                tasks = {pool.submit(execute, s, {m: rows[s['dataset'], s['seed'], s['strategy'], m]
                                                 for m in ['S0', 'M0', 'QSC']}, out, design, locked): s for s in specs}
                for i, future in enumerate(as_completed(tasks), 1):
                    result = future.result()
                    results.append(result)
                    note(f"streams {i}/108 {spec_key(tasks[future])} wall={result['wall_seconds']:.2f}s")
                    checks = sorted((r['hash_check'] for r in results), key=lambda r: (r['dataset'], r['seed'], r['strategy']))
                    write(out / 'hash_check.json', dict(passed=len(checks), expected=108, all_passed=len(checks) == 108, checks=checks))
            assert matched_sources(design) == locked
            all_rows = sorted([r for x in results for r in x['rows']], key=lambda r: tuple(r[k] for k in IDENTITY))
            assert len(all_rows) == 540
            write(out / 'you_index.json', dict(rows=all_rows))
            batches = [dict(**{k: r[k] for k in IDENTITY}, **b)
                       for r in all_rows for b in read(Path(r['file']))['batches']]
            with (out / 'per_batch.csv').open('x', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(batches[0]))
                writer.writeheader()
                writer.writerows(batches)
            status = 'completed'
            note('EXECUTION COMPLETE 108 hashes, 540 flow results, 4320 batch rows')
        except Exception as e:
            note(f'FAILED {type(e).__name__}: {e}')
            raise
        finally:
            write(out / 'runtime.json', dict(status=status, wall_seconds=time.perf_counter() - started,
                                            workers=args.workers, completed_streams=len(results), finished_at_utc=utc(),
                                            scope='verification, training and full-grid evaluation; analysis separate'))


if __name__ == '__main__':
    main()
