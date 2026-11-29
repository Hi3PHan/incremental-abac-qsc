"""Read-only-to-the-engine diagnosis of historical pool and K10 review limits."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
from time import perf_counter
import traceback

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[2]
SOURCE = ROOT.parent / 'log-evidence-core-pilot' / 'source'
PRIOR = WORKSPACE / 'reviews/log-evidence-core-pilot-20261029'
DEFAULT_OUTPUT = WORKSPACE / 'reviews/log-capability-diagnosis-20261029'
sys.path[:0] = [str(ROOT), str(SOURCE)]
import numpy as np
import scipy
from src.abac_parser import Constraint
from src.incremental.policy import PolicyRule, SemanticCache
from solver import maximum_coverage, union

DOMAINS = ['university', 'workforce', 'edocument']
STRATEGIES = ['tail', 'diverse', 'random']
SEEDS = list(range(31001, 31007))
PROFILES = ['M0', 'E']
BUDGET = 10
LIMITS = (30., 180.)
CALLS = dict(generator=0, reviewer=0, pipeline=0)


def forbid_execution():
    from src.incremental import candidates, review, pipeline
    def guard(kind):
        def blocked(*args, **kwargs):
            CALLS[kind] += 1
            raise RuntimeError(f'{kind} execution forbidden in historical diagnosis')
        return blocked
    candidates.generate_candidates = guard('generator')
    review.oracle_review = guard('reviewer')
    pipeline.IncrementalExperiment.run = guard('pipeline')


def now():
    return datetime.now(timezone.utc).isoformat()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def read(path):
    path = Path(path)
    return json.loads(gzip.decompress(path.read_bytes()) if path.suffix == '.gz' else path.read_bytes())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + '\n').encode()
    if path.suffix == '.gz':
        data = gzip.compress(data, mtime=0)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_bytes(data)
    temporary.replace(path)


def csv_write(path, rows):
    path = Path(path)
    if not rows:
        raise ValueError('do not silently export an empty result table')
    fields = sorted(set().union(*(r.keys() for r in rows)))
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_rule(value):
    return PolicyRule(value['rule_id'],
        tuple((k, frozenset(v)) for k, v in value['subject_conditions']),
        tuple((k, frozenset(v)) for k, v in value['object_conditions']),
        frozenset(value['actions']), tuple(Constraint(**v) for v in value.get('constraints', [])),
        value.get('source', 'existing'))


def catalogue(ref):
    def restore(population):
        return {identity: {k: frozenset(v) if isinstance(v, list) else v for k, v in attrs.items()}
                for identity, attrs in population.items()}
    return restore(ref['users']), restore(ref['objects'])


def candidate_status(new, truth, requested, risk_limit):
    risk = len(new - requested) / len(new) if new else 1.
    gate = bool(new and new & requested and risk <= risk_limit)
    valid = bool(new and new <= truth)
    return gate, valid, risk


def own_sources():
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(ROOT.iterdir())
            if p.is_file() and p.suffix in {'.py', '.md'}}


def groups():
    result = read(PRIOR / 'historical_snapshot_index.json')['groups']
    expected = {(d, s, st) for d in DOMAINS for s in SEEDS for st in STRATEGIES}
    assert len(result) == 54 and {(g['dataset'], g['seed'], g['strategy']) for g in result} == expected
    return sorted(result, key=lambda g: (g['dataset'], g['seed'], g['strategy']))


def assert_unchanged(out):
    protocol = read(out / 'protocol.json')
    assert own_sources() == protocol['diagnostic_source_files'], 'Diagnostic source changed after freeze'
    files = read(out / 'input_hashes.json')['files']
    for name, expected in files.items():
        assert sha(name) == expected, f'Protected input changed: {name}'
    assert sha(out / 'input_hashes.json') == protocol['input_hashes_sha256']
    return protocol


def preflight(out):
    if (out / 'protocol.json').exists():
        assert_unchanged(out)
        print('PREFLIGHT already frozen and hashes still match', flush=True)
        return
    started = perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    completed = subprocess.run([sys.executable, '-B', '-m', 'unittest', 'discover', '-s', str(ROOT), '-v'],
                               cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (out / 'unit_tests.log').write_text(completed.stdout)
    if completed.returncode:
        raise RuntimeError('Diagnostic tests failed; see unit_tests.log')
    files = {}
    def protect(path, expected=None):
        path = Path(path).resolve()
        actual = sha(path)
        if expected is not None:
            assert actual == expected, f'Input hash mismatch: {path}'
        if str(path) in files:
            assert files[str(path)] == actual
        files[str(path)] = actual
    inventory = read(PRIOR / 'artifact_inventory.json')
    protect(PRIOR / 'artifact_inventory.json')
    for name, expected in inventory['files'].items():
        protect(PRIOR / name, expected)
    frozen = read(PRIOR / 'snapshot_protocol.json')
    for name, expected in frozen['source_files'].items():
        protect(SOURCE / name, expected)
    for name, expected in read(PRIOR / 'protected_inputs.json')['files'].items():
        protect(name, expected)
    for name in ['independent_delivery_audit.json', 'final_delivery_audit.json', 'historical_snapshot_audit.json']:
        assert read(PRIOR / name)['status'] == 'passed'
    ids_checked = 0
    for group in groups():
        folder = PRIOR / group['folder']
        for name, expected in group['artifacts'].items():
            protect(folder / name, expected)
        replay = read(folder / 'replay_audit.json')
        assert replay['status'] == 'passed' and replay['new_feedback_queries'] == 0
        old = Path(replay['historical_folder'])
        protect(old / 'operational_trace.json.gz', replay['historical_trace_sha256'])
        protect(old / 'summary.json', replay['historical_summary_sha256'])
        protect(old / 'batch_policies.json')
        protect(replay['tape_path'])
        trace = read(folder / 'replay_operational_trace.json.gz')
        policies = read(folder / 'replay_batch_policies.json')
        inputs = read(folder / 'snapshot_input.json.gz')
        pools = read(folder / 'snapshot_pools.json.gz')
        assert trace == read(old / 'operational_trace.json.gz') and policies == read(old / 'batch_policies.json')
        assert len(trace) == len(policies) == len(inputs['frames']) == len(pools) == 8
        for b in range(8):
            assert b == trace[b]['batch_id'] == pools[b]['batch'] == inputs['frames'][b]['batch']
            actual = {c['candidate_id']: parse_rule(c['rule']).canonical_key for c in trace[b]['candidates']}
            exported = {c['candidate_id']: parse_rule(c['rule']).canonical_key for c in pools[b]['profiles']['M0']['candidates']}
            assert actual == exported, 'M0 pool differs from historical trace'
            assert len(trace[b]['review_order']) == len(set(trace[b]['review_order'])) <= BUDGET
            assert set(trace[b]['review_order']) <= actual.keys()
            ids_checked += 1
    write(out / 'input_hashes.json', dict(recorded_at_utc=now(), files=files))
    source_files = own_sources()
    write(out / 'protocol.json', dict(recorded_at_utc=now(), protocol='historical-capability-diagnosis-v1',
        prior_root=str(PRIOR), prior_source_sha256=frozen['source_sha256'], diagnostic_source_files=source_files,
        diagnostic_source_sha256=digest(source_files), input_hashes_sha256=sha(out / 'input_hashes.json'),
        domains=DOMAINS, seeds=SEEDS, strategies=STRATEGIES, batches=8, profiles=PROFILES,
        snapshots=432, pool_cells=864, budget=BUDGET, solver_limits_seconds=LIMITS,
        solver='scipy.optimize.milp / HiGHS', scipy_version=scipy.__version__, numpy_version=np.__version__,
        python_version=platform.python_version(), serial=True, mip_rel_gap=0.,
        eligibility='Frozen pool and observable risk/demand gate at beginning of snapshot',
        truth_scope='Evaluation only; candidate entire NewAllow must be a subset of truth effective at batch',
        C_scope='Actual M0 batch approval union only; no C or review-gap attribution for E',
        aggregation='Nonempty-residual batch mean within stream; strategy mean within seed; mean six seeds; NA explicitly counted',
        bootstrap=dict(draws=10000, seed=42, unit='paired seed', exploratory=True),
        no_new_log=True, no_new_reviewer=True, no_new_seed=True, no_pipeline_rerun=True,
        stop='Report only; no new generator/ranking or default change'))
    write(out / 'preflight_audit.json', dict(status='passed', recorded_at_utc=now(),
        previous_artifacts_verified=len(inventory['files']), protected_files=len(files),
        frozen_engine_files=len(frozen['source_files']), M0_pool_trace_pairs=ids_checked,
        semantic_approval_checks='Performed before optimization at every snapshot during diagnose',
        seconds=perf_counter()-started, execution_calls=CALLS))
    print(f'PREFLIGHT passed: {ids_checked} M0 pool/trace pairs, {len(files)} protected files', flush=True)


def evaluate_group(out, group):
    started = perf_counter()
    folder = PRIOR / group['folder']
    data = read(folder / 'snapshot_input.json.gz')
    pools = read(folder / 'snapshot_pools.json.gz')
    ref = read(folder / 'evaluation_reference.json.gz')
    trace = read(folder / 'replay_operational_trace.json.gz')
    policies = read(folder / 'replay_batch_policies.json')
    configurations = read(PRIOR / 'snapshot_protocol.json')['configurations'][group['dataset']]
    users, objects = catalogue(ref)
    cache = SemanticCache()
    sem = lambda rules: cache.policy([parse_rule(r) for r in rules], users, objects)
    initial = sem(ref['initial_policy'])
    results, details = [], []
    for b, snapshot in enumerate(data['frames']):
        before = sem(snapshot['current_policy'])
        assert before == sem(ref['initial_policy'] if b == 0 else policies[b-1])
        truth, after = sem(ref['ground_truth'][b]), sem(policies[b])
        assert initial <= before <= after <= truth
        active_targets = [t for t in ref['targets'] if t['activation'] <= b]
        residual = union([set(map(tuple, t['delta'])) for t in active_targets]) - before
        actual_gain = after - before
        actual_rights = actual_gain & residual
        actual = trace[b]
        actual_candidates = {c['candidate_id']: c for c in actual['candidates']}
        current = set(before)
        approved = []
        feedback = []
        for ordinal, identity in enumerate(actual['review_order'], 1):
            new = cache.rule(parse_rule(actual_candidates[identity]['rule']), users, objects) - current
            expected = 'approved' if new and new <= truth else 'over_granting' if new else 'redundant_rejected'
            assert expected == actual['outcomes'][identity]
            feedback.append(dict(candidate_id=identity, slot=ordinal, outcome=expected))
            if expected == 'approved':
                current |= new
                approved.append(identity)
        assert current == after and len(feedback) <= BUDGET
        by_profile = {}
        for profile in PROFILES:
            item = pools[b]['profiles'][profile]
            requested = {tuple(r['request'][k] for k in ['subject_id', 'object_id', 'action'])
                         for r in snapshot['profiles'][profile]['outstanding_records']}
            assert not requested & before
            entries, unique, candidates, id_to_index = [], {}, [], {}
            raw = sorted(item['candidates'], key=lambda c: c['candidate_id'])
            for candidate in raw:
                new = frozenset(cache.rule(parse_rule(candidate['rule']), users, objects) - before)
                gate, valid, risk = candidate_status(new, truth, requested, configurations[profile]['max_expansion_risk'])
                entries.append(dict(candidate_id=candidate['candidate_id'], rule=candidate['rule'],
                    new_allow_count=len(new), new_allow_sha256=digest(sorted(new)),
                    invalid_new_allow_count=len(new-truth), gate_passed=gate, valid=valid,
                    expansion_risk=risk, residual_covered=len(new & residual),
                    exported_score=candidate['score'], score_scope='Snapshot generator score; not native final AHP review rank'))
                if not (gate and valid):
                    continue
                if new not in unique:
                    unique[new] = len(candidates)
                    candidates.append(dict(representative_id=candidate['candidate_id'], candidate_ids=[],
                        new_allow_sha256=digest(sorted(new)), new_allow_count=len(new),
                        residual_rights=sorted(new & residual)))
                i = unique[new]
                candidates[i]['candidate_ids'].append(candidate['candidate_id'])
                id_to_index[candidate['candidate_id']] = i
            covers = [frozenset(map(tuple, c['residual_rights'])) for c in candidates]
            pool_union = union(covers)
            previous = next(r for r in group['rows'] if r['batch'] == b and r['profile'] == profile)
            assert previous['residual_permissions'] == len(residual)
            assert previous['correct_pool_rights'] == len(pool_union)
            assert previous['valid_candidates'] == sum(e['gate_passed'] and e['valid'] for e in entries)
            incumbent = []
            if profile == 'M0':
                assert actual_rights <= pool_union, 'Actual M0 approval lies outside eligible correct pool'
                for identity in approved:
                    assert identity in id_to_index, 'Approved M0 candidate was ineligible at frozen snapshot'
                    incumbent.append(id_to_index[identity])
                incumbent = sorted(set(incumbent))
                assert union([covers[i] for i in incumbent]) == actual_rights
            answer = maximum_coverage(covers, BUDGET, incumbent, limits=LIMITS)
            witness = [candidates[i] for i in answer['selected_indices']]
            covered = union([covers[i] for i in answer['selected_indices']])
            assert len(witness) <= BUDGET and len(covered) == answer['lower']
            assert covered <= pool_union <= residual
            if profile == 'M0':
                assert len(actual_rights) <= answer['lower'] <= answer['upper'] <= len(pool_union) <= len(residual)
            row = dict(dataset=group['dataset'], seed=group['seed'], strategy=group['strategy'], batch=b,
                profile=profile, residual_count=len(residual), U_count=len(pool_union),
                T_lower=answer['lower'], T_upper=answer['upper'], T_exact=answer['lower'] if answer['exact'] else None,
                optimal_proven=answer['exact'], solver_method=answer['method'],
                solver_attempts=len(answer['attempts']), solver_seconds=answer['solver_seconds'],
                model_seconds=answer['model_seconds'], coverage_patterns=answer['coverage_patterns'],
                raw_candidates=len(raw), valid_raw_candidates=sum(e['valid'] for e in entries),
                eligible_valid_raw_candidates=sum(e['valid'] and e['gate_passed'] for e in entries),
                distinct_valid_new_allow=len(candidates), residual_state='nonempty' if residual else 'empty_NA')
            n = len(residual)
            row.update(U_coverage=len(pool_union)/n if n else None,
                T_lower_coverage=answer['lower']/n if n else None,
                T_upper_coverage=answer['upper']/n if n else None,
                pool_gap_count=n-len(pool_union), pool_gap=(n-len(pool_union))/n if n else None)
            if profile == 'M0':
                row.update(C_count=len(actual_rights), C_coverage=len(actual_rights)/n if n else None,
                    budget_gap_lower_count=len(pool_union)-answer['upper'],
                    budget_gap_upper_count=len(pool_union)-answer['lower'],
                    review_gap_lower_count=answer['lower']-len(actual_rights),
                    review_gap_upper_count=answer['upper']-len(actual_rights),
                    budget_gap_lower=(len(pool_union)-answer['upper'])/n if n else None,
                    budget_gap_upper=(len(pool_union)-answer['lower'])/n if n else None,
                    review_gap_lower=(answer['lower']-len(actual_rights))/n if n else None,
                    review_gap_upper=(answer['upper']-len(actual_rights))/n if n else None,
                    actual_reviewed=len(feedback), actual_approved=len(approved))
                if answer['exact']:
                    assert row['pool_gap_count']+row['budget_gap_lower_count']+row['review_gap_lower_count'] == n-len(actual_rights)
            results.append(row)
            by_profile[profile] = dict(row=row, candidates=entries, distinct_valid_candidates=candidates,
                solver=answer, witness=witness, witness_residual_rights=sorted(covered))
        details.append(dict(batch=b, R=sorted(residual), activated_target_ids=[t['target_id'] for t in active_targets],
            actual_M0_rights=sorted(actual_rights), actual_M0_approved=approved, actual_M0_feedback=feedback,
            profiles=by_profile))
    target = out / 'groups' / f"{group['dataset']}_{group['seed']}_{group['strategy']}.json.gz"
    write(target, dict(dataset=group['dataset'], seed=group['seed'], strategy=group['strategy'],
        input_folder=str(folder), snapshots=details, rows=results, semantic_cache=cache.info(),
        elapsed_seconds=perf_counter()-started,
        cost_scope='Offline diagnostic semantics/model/solver only, not mining algorithm cost'))
    return dict(dataset=group['dataset'], seed=group['seed'], strategy=group['strategy'],
                file=str(target.relative_to(out)), sha256=sha(target), rows=results,
                elapsed_seconds=perf_counter()-started)


def diagnose(out):
    protocol = assert_unchanged(out)
    started = perf_counter()
    index = []
    for number, group in enumerate(groups(), 1):
        key = f"{group['dataset']}_{group['seed']}_{group['strategy']}"
        try:
            result = evaluate_group(out, group)
        except Exception:
            write(out / 'failure.json', dict(status='failed', group=key, error=traceback.format_exc(),
                completed_groups=index, failing_group_retained=True, no_silent_exclusion=True))
            raise
        index.append(result)
        write(out / 'progress.json', dict(completed_groups=len(index), expected_groups=54, groups=index))
        print(f"DIAGNOSE {number}/54 {key}: {sum(r['optimal_proven'] for r in result['rows'])}/16 exact; {result['elapsed_seconds']:.2f}s", flush=True)
    rows = [row for group in index for row in group['rows']]
    assert len(rows) == 864
    csv_write(out / 'snapshot_results.csv', rows)
    write(out / 'diagnosis_index.json', dict(status='completed', groups=index, rows=rows,
        diagnostic_source_sha256=protocol['diagnostic_source_sha256'], protocol_sha256=sha(out/'protocol.json')))
    comparisons = []
    for group in index:
        for b in range(8):
            a = {r['profile']:r for r in group['rows'] if r['batch'] == b}
            m, e = a['M0'], a['E']; n = m['residual_count']; assert n == e['residual_count']
            comparisons.append(dict(dataset=group['dataset'], seed=group['seed'], strategy=group['strategy'], batch=b,
                residual_count=n, U_difference=e['U_count']-m['U_count'],
                T_difference_lower=e['T_lower']-m['T_upper'], T_difference_upper=e['T_upper']-m['T_lower'],
                U_coverage_difference=(e['U_count']-m['U_count'])/n if n else None,
                T_coverage_difference_lower=(e['T_lower']-m['T_upper'])/n if n else None,
                T_coverage_difference_upper=(e['T_upper']-m['T_lower'])/n if n else None))
    csv_write(out / 'paired_pool_comparison.csv', comparisons)
    write(out / 'diagnostic_costs.json', dict(scope='Posthoc diagnosis only; not algorithm timing',
        serial=True, elapsed_seconds=perf_counter()-started, solver_seconds=sum(r['solver_seconds'] for r in rows),
        model_seconds=sum(r['model_seconds'] for r in rows),
        peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        peak_memory_scope='Entire serial diagnostic Python process on Linux; not M0/E mining memory',
        solver_attempts=sum(r['solver_attempts'] for r in rows),
        exact=sum(r['optimal_proven'] for r in rows), unresolved=sum(not r['optimal_proven'] for r in rows),
        execution_calls=CALLS, groups=[{k:g[k] for k in ['dataset','seed','strategy','elapsed_seconds']} for g in index]))
    assert CALLS == dict(generator=0, reviewer=0, pipeline=0)
    assert_unchanged(out)
    print('DIAGNOSE COMPLETE: 432 snapshots / 864 pools; no generator, reviewer or pipeline calls', flush=True)


def mean(values):
    items = [v for v in values if v is not None]
    return statistics.mean(items) if items else None


METRICS = ['U_coverage', 'T_lower_coverage', 'T_upper_coverage', 'pool_gap',
           'C_coverage', 'budget_gap_lower', 'budget_gap_upper', 'review_gap_lower', 'review_gap_upper']


def aggregate(rows):
    by = defaultdict(list)
    for row in rows:
        by[row['dataset'], row['seed'], row['strategy'], row['profile']].append(row)
    streams = []
    for (ds, seed, strategy, profile), rs in sorted(by.items()):
        streams.append(dict(dataset=ds, seed=seed, strategy=strategy, profile=profile, snapshots=len(rs),
            nonempty_snapshots=sum(r['residual_count'] > 0 for r in rs),
            **{k:mean([r.get(k) for r in rs]) for k in METRICS}))
    seeds = []
    for ds in DOMAINS:
        for seed in SEEDS:
            for profile in PROFILES:
                rs = [r for r in streams if (r['dataset'],r['seed'],r['profile']) == (ds,seed,profile)]
                seeds.append(dict(dataset=ds, seed=seed, profile=profile, strategies_present=len(rs),
                    strategies_with_residual=sum(r['nonempty_snapshots'] > 0 for r in rs),
                    **{k:mean([r[k] for r in rs]) for k in METRICS}))
    summaries = []
    for ds in DOMAINS:
        for profile in PROFILES:
            rs = [r for r in seeds if r['dataset']==ds and r['profile']==profile]
            raw = [r for r in rows if r['dataset']==ds and r['profile']==profile]
            n = sum(r['residual_count'] for r in raw)
            summary = dict(dataset=ds, profile=profile, seeds=len(rs), seeds_with_residual=sum(r['U_coverage'] is not None for r in rs),
                snapshots=len(raw), nonempty_snapshots=sum(r['residual_count']>0 for r in raw),
                unresolved=sum(not r['optimal_proven'] for r in raw),
                **{k:mean([r[k] for r in rs]) for k in METRICS})
            for key in ['residual_count','U_count','T_lower','T_upper','C_count','pool_gap_count',
                        'budget_gap_lower_count','budget_gap_upper_count','review_gap_lower_count','review_gap_upper_count']:
                if profile=='E' and key in ['C_count','budget_gap_lower_count','budget_gap_upper_count','review_gap_lower_count','review_gap_upper_count']:
                    continue
                summary['pooled_'+key] = sum(r.get(key,0) for r in raw)
            summary['pooled_U_coverage'] = summary['pooled_U_count']/n if n else None
            summaries.append(summary)
    return streams, seeds, summaries


def bootstrap(values):
    if any(v is None for v in values):
        return dict(mean=None, ci_low=None, ci_high=None, status='NA seed retained; no silent omission')
    rng = np.random.default_rng(42)
    a = np.asarray(values, dtype=float)
    draws = a[rng.integers(0,len(a),size=(10000,len(a)))].mean(axis=1)
    return dict(mean=float(a.mean()), ci_low=float(np.quantile(draws,.025)), ci_high=float(np.quantile(draws,.975)),
        positive=sum(v>1e-12 for v in values), negative=sum(v < -1e-12 for v in values),
        ties=sum(abs(v)<=1e-12 for v in values), status='Exploratory paired seed percentile bootstrap;10000;RNG42')


def report(out):
    protocol = assert_unchanged(out)
    index = read(out / 'diagnosis_index.json')
    for group in index['groups']:
        assert sha(out / group['file']) == group['sha256']
    rows = index['rows']
    assert len(rows)==864 and len(index['groups'])==54
    streams, seeds, summaries = aggregate(rows)
    csv_write(out/'stream_metrics.csv',streams);csv_write(out/'seed_metrics.csv',seeds)
    csv_write(out/'summary.csv',summaries)
    by = {(r['dataset'],r['seed'],r['profile']):r for r in seeds}
    intervals = []
    for ds in DOMAINS:
        for first, second in [('review_gap_lower','pool_gap'),('budget_gap_lower','pool_gap'),('review_gap_lower','budget_gap_lower')]:
            values = [by[ds,s,'M0'][first]-by[ds,s,'M0'][second]
                      if by[ds,s,'M0'][first] is not None and by[ds,s,'M0'][second] is not None else None for s in SEEDS]
            intervals.append(dict(dataset=ds, comparison=f'{first} minus {second}', **bootstrap(values)))
        for key in ['U_coverage','T_lower_coverage']:
            values = [by[ds,s,'E'][key]-by[ds,s,'M0'][key]
                      if by[ds,s,'E'][key] is not None and by[ds,s,'M0'][key] is not None else None for s in SEEDS]
            intervals.append(dict(dataset=ds, comparison=f'E minus M0 {key}', **bootstrap(values)))
    csv_write(out/'paired_confidence_intervals.csv',intervals)
    cases = sorted([r for r in rows if r['profile']=='M0' and r['residual_count'] and r['optimal_proven']],
                   key=lambda r:(-r['review_gap_lower_count'],r['dataset'],r['seed'],r['strategy'],r['batch']))[:6]
    regressions = []
    for group in index['groups']:
        for b in range(8):
            pair={r['profile']:r for r in group['rows'] if r['batch']==b}
            if pair['E']['U_count'] < pair['M0']['U_count'] or pair['E']['T_lower'] < pair['M0']['T_upper']:
                regressions.append(dict(dataset=group['dataset'],seed=group['seed'],strategy=group['strategy'],batch=b,
                    M0_U=pair['M0']['U_count'],E_U=pair['E']['U_count'],M0_T_lower=pair['M0']['T_lower'],
                    M0_T_upper=pair['M0']['T_upper'],E_T_lower=pair['E']['T_lower'],E_T_upper=pair['E']['T_upper'],
                    exact_comparison=pair['M0']['optimal_proven'] and pair['E']['optimal_proven']))
    write(out/'all_pool_regressions.json',dict(rows=regressions,none_dropped=True))
    write(out/'case_index.json',dict(selection='Six largest exact M0 review-gap permission counts; diagnostic examples only',cases=cases))
    exact=all(r['optimal_proven'] for r in rows)
    main=next(r for r in summaries if r['dataset']=='edocument' and r['profile']=='M0')
    gaps={name:main[key] for name,key in [('pool','pool_gap'),('budget','budget_gap_lower'),('review','review_gap_lower')]}
    ranking=sorted(gaps,key=lambda k:-(gaps[k] if gaps[k] is not None else -1))
    winner=ranking[0]
    mapping=dict(pool='pool_gap',budget='budget_gap_lower',review='review_gap_lower')
    evidence=[]
    for other in ranking[1:]:
        vals=[by['edocument',s,'M0'][mapping[winner]]-by['edocument',s,'M0'][mapping[other]]
              if by['edocument',s,'M0'][mapping[winner]] is not None and by['edocument',s,'M0'][mapping[other]] is not None else None for s in SEEDS]
        evidence.append(dict(against=other,**bootstrap(vals)))
    distinguished=exact and all(x['ci_low'] is not None and x['ci_low']>0 for x in evidence)
    decision=dict(status='completed',all_optimal_proven=exact,edocument_gaps=gaps,
        largest_mean_gap=winner if exact else None,
        distinguished_from_other_gaps=distinguished,comparisons=evidence,
        recommendation='Prioritize inspecting '+winner+'; other gaps remain' if distinguished else 'Multiple or unresolved bottlenecks; no unique priority established',
        C_is_actual_M0_only=True,oracle_is_evaluation_only=True,not_end_to_end_recovery=True,
        no_new_method_implemented=True,default_changed=False,workflow_adopted=False)
    write(out/'decision.json',decision)
    pct=lambda value:'NA' if value is None else f'{100*value:.3f}%'
    text=['# Chẩn đoán giới hạn pool và lựa chọn review', '',
        'Đây là hậu kiểm trên snapshot lịch sử, không phải kết quả của thuật toán khai phá mới. M0 là đối chứng lịch sử; E chỉ so năng lực pool trên cùng policy M0 trước review.', '',
        f'Đã giữ đủ **432 snapshot / 864 pool**; nghiệm chính xác: **{sum(r["optimal_proven"] for r in rows)}/864**. Không sinh log, gọi reviewer, dành seed hoặc chạy lại pipeline.', '',
        '## Phân rã M0', '',
        '| Domain | C thực tế | U: pool đúng | T: tối ưu K10 (cận dưới–trên) | Thiếu pool | Giới hạn K10 (cận dưới–trên) | Chọn review (cận dưới–trên) |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for ds in DOMAINS:
        r=next(r for r in summaries if r['dataset']==ds and r['profile']=='M0')
        text.append(f'| {ds} | {pct(r["C_coverage"])} | {pct(r["U_coverage"])} | {pct(r["T_lower_coverage"])}–{pct(r["T_upper_coverage"])} | {pct(r["pool_gap"])} | {pct(r["budget_gap_lower"])}–{pct(r["budget_gap_upper"])} | {pct(r["review_gap_lower"])}–{pct(r["review_gap_upper"])} |')
    names=dict(pool='pool đúng qua gate',budget='giới hạn K10',review='lựa chọn review')
    text += ['', 'Các cột khoảng trống là phần trăm của residual trước review, không phải phần trăm recovery cuối stream. Ba khoảng trống cộng với C bằng100% ở snapshot có residual và nghiệm chính xác. Đây là phân rã số lượng, không phải ba tập quyền rời nhau được suy ra từ một nghiệm tối ưu tùy ý.', '',
        f'eDocument có khoảng trống mean lớn nhất ở **{names[winner]}**. '+('Chênh lệch với cả hai nhóm còn lại có CI thăm dò nằm trên0.' if distinguished else 'Chưa phân biệt chắc chắn với mọi nhóm còn lại; không quy một nguyên nhân duy nhất.'), '',
        'Độ lớn khoảng trống chỉ gợi ý khối nên khảo sát tiếp; thiếu pool còn gồm tác động của gate/grammar/search và dữ liệu chưa đủ, không chứng minh một thuật toán sinh rule thay thế sẽ tạo được quyền đó.', '',
        '## Đối chiếu E trên cùng policy', '', '| Domain | U M0 | U E | T M0 (cận dưới) | T E (cận dưới) |', '|---|---:|---:|---:|---:|']
    for ds in DOMAINS:
        a={r['profile']:r for r in summaries if r['dataset']==ds}
        text.append(f'| {ds} | {pct(a["M0"]["U_coverage"])} | {pct(a["E"]["U_coverage"])} | {pct(a["M0"]["T_lower_coverage"])} | {pct(a["E"]["T_lower_coverage"])} |')
    text += ['', 'Không có C_E hoặc khoảng trống lựa chọn review E trong phân tích này. Không ghép approval M0 với pool E để giả lập kết quả E. Mọi case pool E giảm được giữ trong [ledger regression](all_pool_regressions.json).', '',
        '## Tổng hợp và bất định', '',
        'Lấy mean batch có residual trong stream, mean strategy trong seed, rồi mean sáu seed. Snapshot R rỗng là NA và vẫn giữ; R khác rỗng mà U rỗng là0. Stream/seed thiếu residual có số đếm riêng, không được điền0 hoặc âm thầm bỏ mẫu.', '',
        '[Từng snapshot](snapshot_results.csv), [từng stream](stream_metrics.csv), [từng seed](seed_metrics.csv), [summary và pooled counts riêng](summary.csv), [CI ghép cặp](paired_confidence_intervals.csv). CI percentile bootstrap10.000 lần, RNG42, đơn vị seed; dữ liệu lịch sử sáu seed chỉ mang tính thăm dò.', '',
        'Các tổng pooled là quyền×snapshot, có thể đếm cùng quyền nhiều lần. Không dùng chúng thay mean đã khóa. Witness tối ưu không nhất thiết duy nhất; quyền có trong một witness không đồng nghĩa mọi nghiệm tối ưu phải chọn quyền đó.', '',
        '## Các case khoảng trống review lớn', '', '| Domain / seed / strategy / batch | R | C | U | T | Quyền chênh T−C | Artifact |', '|---|---:|---:|---:|---:|---:|---|']
    for r in cases:
        key=f"{r['dataset']}_{r['seed']}_{r['strategy']}"
        text.append(f'| {r["dataset"]}/{r["seed"]}/{r["strategy"]}/{r["batch"]} | {r["residual_count"]} | {r["C_count"]} | {r["U_count"]} | {r["T_exact"]} | {r["review_gap_lower_count"]} | [Witness và feedback](groups/{key}.json.gz) |')
    cost=read(out/'diagnostic_costs.json')
    text += ['', 'Mỗi artifact giữ toàn bộ R, quyền thực tế M0 bổ sung, candidate đồng nghĩa theo NewAllow, witness và kết quả từng feedback. Slot thực nhận được ghi riêng; score snapshot là score ở generator, không gán thành hạng AHP cuối cùng trong trace vận hành. Batch đánh số0–7.', '',
        '## Kiểm chứng, chi phí và giới hạn', '',
        '[Protocol đã khóa](protocol.json), [input hashes](input_hashes.json), [preflight](preflight_audit.json), [kiểm thử](unit_tests.log), [audit độc lập](independent_audit.json), [chi phí hậu kiểm](diagnostic_costs.json).', '',
        f'Chạy serial; {cost["solver_attempts"]} lượt gọi MILP, thời gian solver {cost["solver_seconds"]:.3f}s; toàn chặng chẩn đoán {cost["elapsed_seconds"]:.3f}s. Peak RSS của process hậu kiểm là {cost["peak_process_rss_kib"]/1024:.3f}MiB. Các chi phí này thuộc bộ đánh giá, không phải chi phí mining hoặc speedup của M0/E.', '',
        'T là tối ưu lý tưởng của pool/gate đóng băng tại snapshot, dùng nhãn đúng để chọn. Nó không phải phương pháp triển khai, không cộng thành recovery cuối stream và không mô phỏng các trajectory mới hoặc gate thay đổi sau từng approval. C được kiểm chứng nằm trong bài toán khả thi này.', '',
        'Nếu có timeout, giữ cả hai bounds và mọi ô; chưa khẳng định trần chính xác hay chọn một khối duy nhất khi kết luận phụ thuộc các ô đó. Ba catalogue cố định và simulated reviewer vẫn là giới hạn của dữ liệu nguồn.', '',
        '**Dừng ở báo cáo chẩn đoán. Chưa triển khai itemset mining/ranking mới, chưa đổi mặc định hoặc nhận M0/E làm flow chính.**', '']
    (out/'BAO_CAO_CHAN_DOAN.md').write_text('\n'.join(text))
    write(out/'completion.json',dict(status='diagnosis_complete',completed_at_utc=now(),snapshots=432,pool_cells=864,
        exact=sum(r['optimal_proven'] for r in rows),unresolved=sum(not r['optimal_proven'] for r in rows),
        report_sha256=sha(out/'BAO_CAO_CHAN_DOAN.md'),diagnostic_source_sha256=protocol['diagnostic_source_sha256'],
        execution_calls=CALLS,new_quality_cells=0,default_changed=False,workflow_adopted=False))
    assert_unchanged(out)
    print('REPORT COMPLETE',canonical(decision),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=['preflight','diagnose','report'],required=True)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    args=parser.parse_args();out=args.output.resolve()
    assert out != PRIOR and PRIOR not in out.parents
    forbid_execution()
    {'preflight':preflight,'diagnose':diagnose,'report':report}[args.phase](out)


if __name__=='__main__':
    main()
