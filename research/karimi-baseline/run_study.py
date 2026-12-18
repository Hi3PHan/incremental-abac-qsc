"""Lock the design and source before executing either K-LOG phase."""
import argparse
import hashlib
import json
import os
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parent
PROJECT = BASE.parents[1]
REVIEWS = PROJECT.parent / 'reviews'
OUT = BASE / 'output'
PYTHON = PROJECT / '.research-venv/bin/python'
STRESS = REVIEWS / 'flow-noise-stress-20261102'
S0 = REVIEWS / 'static-topk-baseline-20261103'
RELEASE = REVIEWS / 'qsc-integration-20261102/release_files.json'
LOCK = BASE / 'study_lock_v2.json'
ARMS = {'KLOG-S': 'M0', 'KLOG-Q': 'QSC'}


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def environment():
    env = {k: v for k, v in os.environ.items() if not k.startswith('PYTHON')}
    env.update(PYTHONHASHSEED='0', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    return env


def sources():
    own = {p.relative_to(BASE).as_posix(): sha(p) for p in sorted(BASE.rglob('*.py')) if 'output' not in p.parts}
    own['design.json'] = sha(BASE / 'design.json')
    reused = [PROJECT / 'research/flow-noise-stress/worker.py', PROJECT / 'research/flow-end-to-end/semantics.py',
              *(PROJECT / f'research/qsc-feedback-stress/{name}.py'
                for name in ('feedback', 'stress_review', 'stress_audit'))]
    stored = [RELEASE, STRESS / 'study_lock.json', STRESS / 'stress_index.json', S0 / 'baseline_index.json']
    return dict(own=own, reused={str(p.relative_to(PROJECT)): sha(p) for p in reused},
                stored={str(p): sha(p) for p in stored})


def pinned():
    for name, digest in read(RELEASE)['files'].items():
        assert sha(PROJECT / name) == digest, f'Pinned file changed: {name}'


def lock(create):
    pinned()
    design = read(BASE / 'design.json')
    manifest = sources()
    if LOCK.exists():
        record = read(LOCK)
        assert record['source'] == manifest, 'Locked source changed'
        assert record['design_version'] == design['version'] and record['phases'] == design['phases']
        print(f'LOCK VERIFIED {sha(LOCK)}', flush=True)
    elif create:
        assert all(not (OUT / phase).exists() for phase in design['phases']), 'Study output exists without its lock'
        prior_attempt = OUT / 'pilot-v2-attempt-01/study_lock_v2.json'
        write(LOCK, dict(source=manifest, design_version=design['version'], phases=design['phases'],
                         locked_at_utc=datetime.now(timezone.utc).isoformat(), locked_revision_outcomes_seen=False,
                         previous_study_lock_sha256=sha(BASE / 'study_lock.json'),
                         previous_attempt_lock_sha256=sha(prior_attempt) if prior_attempt.is_file() else None))
        print(f'LOCK CREATED {sha(LOCK)}', flush=True)
    else:
        raise ValueError('Create the design lock with --phase lock before running the study')
    return design


def tape_key(row):
    return row['dataset'], row['seed'], row['strategy']


def paired_cells(design, specs):
    keys = {tape_key(spec) for spec in specs}
    pairs = {key: {} for key in keys}
    for path in (S0 / 'baseline_index.json', STRESS / 'stress_index.json'):
        for row in read(path)['rows']:
            key = tape_key(row)
            if key not in keys or row['scenario'] != design['scenario']:
                continue
            method = row['method']
            assert method in design['paired_arms'] and method not in pairs[key] and row['status'] == 'completed'
            pairs[key][method] = row
    for key, refs in pairs.items():
        assert refs.keys() == set(design['paired_arms']), key
        assert len({r['request_sha256'] for r in refs.values()}) == 1, key
    return pairs


def execute(out, spec, references):
    folder = out / '_'.join(str(spec[k]) for k in ('dataset', 'seed', 'strategy', 'arm'))
    summary = folder / 'summary.json'
    if not summary.exists():
        assert not folder.exists(), f'Incomplete cell retained: {folder}'
        with folder.with_suffix('.log').open('w') as log:
            completed = subprocess.run([str(PYTHON), '-P', '-s', '-B', str(BASE / 'worker.py'), '--spec',
                                        json.dumps(spec), '--output', str(folder)], cwd=PROJECT,
                                       env=environment(), stdout=log, stderr=subprocess.STDOUT, check=False)
        if completed.returncode:
            failure = folder / 'failure.json'
            return dict(**spec, status='failed', folder=str(folder), returncode=completed.returncode,
                        failure=read(failure) if failure.exists() else
                        dict(reason=f'Worker exited with code {completed.returncode}; see {folder.name}.log'))
    row = read(summary)
    assert all(row.get(k) == v for k, v in spec.items()), folder
    assert row['status'] in ('completed', 'timeout'), folder
    observed = row['request_sha256']
    hashes = {method: ref['request_sha256'] for method, ref in references.items()}
    if observed is not None:
        assert all(observed == h for h in hashes.values()), f'Request tape mismatch: {folder}'
    if row['status'] == 'completed':
        assert observed is not None, folder
        assert all(sha(folder / n) == h for n, h in row['artifact_hashes'].items()), folder
        reference = references['S0' if spec['arm'] == 'KLOG-S' else 'QSC']
        config = Path(reference['folder']) / 'config.json'
        assert sha(config) == reference['artifact_hashes']['config.json'], config
        assert read(folder / 'config.json') == read(config), f'Unexpected profile change: {folder}'
        assert read(folder / 'leakage_audit.json')['status'] == 'passed', folder
        native = read(folder / 'native_semantics_audit.json')
        assert native['status'] == 'passed' and native['approved_rules_checked'] == row['metrics']['actual_approved']
        assert row['metrics']['final_false'] == row['metrics']['max_false'] == 0, folder
    return row | {'folder': str(folder), 'paired_request_sha256': hashes,
                  'request_hash_checked': observed is not None}


def generation_counts(rows):
    totals = {}
    for row in rows:
        if row['status'] not in ('completed', 'timeout'):
            continue
        counter = totals.setdefault((row['dataset'], row['arm']), Counter())
        for batch in read(Path(row['folder']) / 'external_generation.json'):
            keys = ('raw', 'native_evaluated', 'conversion_dropped', 'empty_new_allow', 'demand_rejected',
                    'cardinality_rejected', 'graph_rejected', 'cap_dropped', 'pool')
            counts = {key: batch[key] for key in keys}
            assert counts['raw'] == counts['native_evaluated'] == sum(counts[k] for k in keys[2:])
            counter.update(counts)
    return [dict(dataset=ds, arm=arm, **counts) for (ds, arm), counts in sorted(totals.items())]


def run(design, phase, workers):
    lock_hash = sha(LOCK)
    if phase == 'full':
        pilot = read(OUT / 'pilot-v2/execution_complete.json')
        assert pilot['passed'] and pilot['completed'] == design['phases']['pilot-v2']['cells']
        assert pilot['study_lock_sha256'] == lock_hash and pilot['conversion_dropped'] == 0
    out = OUT / phase
    phase_design = design['phases'][phase]
    specs = [dict(kind=phase, dataset=ds, seed=s, strategy=t, method=m, scenario=design['scenario'], arm=a,
                  design_version=design['version'], study_lock_sha256=lock_hash)
             for ds in design['datasets'] for s in phase_design['seeds']
             for t in design['strategies'] for a, m in ARMS.items()]
    assert len(specs) == phase_design['cells']
    references = paired_cells(design, specs)
    print(f'PAIRED REFERENCES {len(references)} distinct tapes, 3 stored arms per tape', flush=True)
    write(out / 'study_design.json', design)
    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(execute, out, spec, references[tape_key(spec)]): spec for spec in specs}
        for i, future in enumerate(as_completed(jobs), 1):
            spec = jobs[future]
            try:
                row = future.result()
            except (AssertionError, ValueError, OSError, KeyError) as exc:
                row = dict(**spec, status='failed', failure=dict(type=type(exc).__name__,
                           reason=str(exc) or 'Cell validation failed; see the worker artifacts'))
            rows.append(row)
            print(f"CELL {i:02d}/{len(specs)} {spec['dataset']}/{spec['seed']}/{spec['strategy']}/{spec['arm']} "
                  f"{row['status']} wall={row.get('wall_seconds', 0):.2f}s", flush=True)
            if row['status'] == 'failed':
                print('CELL FAILURE', row['failure'], flush=True)
    assert sha(LOCK) == lock_hash and read(LOCK)['source'] == sources()
    pinned()
    rows.sort(key=lambda r: (*tape_key(r), r['arm']))
    write(out / 'external_index.json', dict(rows=rows))
    write(out / 'paired_baselines.json', dict(rows=[row for key in sorted(references)
                                                for row in references[key].values()]))
    counts = {status: sum(r['status'] == status for r in rows) for status in ('completed', 'timeout', 'failed')}
    checked = sum(r.get('request_hash_checked', False) for r in rows)
    generation = generation_counts(rows)
    drops = sum(row.get('conversion_dropped', 0) for row in generation)
    passed = counts['failed'] == 0 and drops == 0
    write(out / 'execution_complete.json', dict(passed=passed, cells=len(rows), **counts,
          study_lock_sha256=lock_hash, request_hashes_checked=checked, conversion_dropped=drops,
          generation=generation, default_changed=False))
    print(f"{phase.upper()} {'COMPLETE' if passed else 'FAILED'} {counts}, paired cell hashes={checked}, "
          f"conversion drops={drops}", flush=True)
    assert passed, 'See the execution index and cell logs for failures'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=('lock', 'pilot-v2', 'full'), required=True)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    design = lock(create=args.phase == 'lock')
    if args.phase != 'lock':
        run(design, args.phase, args.workers)


if __name__ == '__main__':
    main()
