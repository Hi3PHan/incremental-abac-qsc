"""Independent native replay, rejection-memory, scoring and decision verification.

This evaluator lives outside the frozen experimental source. It never calls the
runtime memory implementation or changes a policy, preset, threshold or result.
"""
from collections import Counter, defaultdict
import argparse
import concurrent.futures
import csv
import gzip
import hashlib
import json
import multiprocessing
from pathlib import Path
import re
import statistics
import sys

SOURCE = Path(__file__).resolve().parent / 'source'
sys.path[:0] = [str(SOURCE), str(SOURCE / 'experiments')]
from completion_analysis import rule, evaluation_catalog
from run_revision import sha_file, write_json
from run_recovery_study import stable_hash
from src.incremental.policy import SemanticCache
from src.incremental.replay import tape_hash

FEATURES = ['coverage', 'reliability', 'support', 'stability', 'diversity']
DOMAINS = ['university', 'workforce', 'edocument']
STRATEGIES = ['tail', 'diverse', 'random']
PROFILES = ['M0', 'R']


def gz(path):
    with gzip.open(path, 'rt') as handle:
        return json.load(handle)


def read_csv(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def permission_set(items):
    return frozenset(tuple(item) for item in items)


def forbidden_keys(value):
    if isinstance(value, dict):
        for key, child in value.items():
            yield key
            yield from forbidden_keys(child)
    elif isinstance(value, list):
        for child in value:
            yield from forbidden_keys(child)


def public_value(value):
    if isinstance(value, dict):
        return {str(k): public_value(v) for k, v in sorted(value.items(), key=lambda item: str(item[0]))}
    if isinstance(value, (set, frozenset)):
        return sorted((public_value(v) for v in value), key=repr)
    if isinstance(value, (list, tuple)):
        return [public_value(v) for v in value]
    return value


def scope_digest(scope):
    return hashlib.sha256(json.dumps(sorted(scope), separators=(',', ':')).encode()).hexdigest()


def mean_present(values):
    present = [value for value in values if value is not None]
    return statistics.mean(present) if present else None


def same_number(actual, expected, context):
    if expected is None:
        assert actual in ('', None), context
    else:
        assert abs(float(actual) - expected) < 1e-12, (context, actual, expected)


def check_run(task):
    root, row = task
    out = Path(root)
    folder = out / row['folder']
    for name, digest in row['artifact_hashes'].items():
        assert sha_file(folder / name) == digest, ('artifact changed', folder, name)
    frames = gz(folder / 'operational_trace.json.gz')
    rankings = gz(folder / 'ranking_trace.json.gz')
    history = gz(folder / 'review_memory_trace.json.gz')
    stats = json.loads((folder / 'memory_stats.json').read_text())
    reference = gz(folder / 'evaluation_reference.json.gz')
    users, objects = evaluation_catalog(reference)
    cfg = json.loads((folder / 'config.json').read_text())
    enabled = cfg['review_rejection_memory']
    assert enabled == (row['method'] == 'R')
    forbidden = {'ground_truth', 'ground_truth_label', 'target_id', 'activation', 'truth_permit'}
    assert not forbidden.intersection(forbidden_keys(rankings))
    assert not forbidden.intersection(forbidden_keys(history))
    policies = json.loads((folder / 'batch_policies.json').read_text())
    cache = SemanticCache()
    semantics = lambda source: cache.policy([rule(r) for r in source], users, objects)
    initial = semantics(reference['initial_policy'])
    before = set(initial)
    records = {}
    previous_rejections = {}
    rejected_ids = set()
    memory = {}
    revisions = defaultdict(int)
    after_batches = []
    reviewed = approved = duplicate_reviews = same_id_reviews = deferred = 0
    rejected_feedback = expired_count = 0
    distinct = set()
    valid_distinct = set()
    valid_deferred_rights = set()
    ranking_reviews = defaultdict(list)
    for event in rankings:
        if event['stage'] == 'review' and event['candidates']:
            ranking_reviews[event['batch']].append(event)
    by_batch = {int(item['batch']): item for item in history}
    if enabled:
        assert set(by_batch) == set(range(8))
    else:
        assert not any(item.get('events') for item in history)
    catalogues = set()
    catalogue = hashlib.sha256(json.dumps(public_value(dict(users=users, objects=objects)), sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    memory_peak = 0
    recorded_rejections = 0
    for batch, frame in enumerate(frames):
        truth = semantics(reference['ground_truth'][batch])
        current = set(before)
        records.update({r['id']: tuple(r['permission']) for r in frame['records']})
        demand = frozenset(records[identity] for identity in frame['active'])
        candidates = {c['candidate_id']: c for c in frame['candidates']}
        order = frame['review_order']
        assert len(order) <= 10 and len(order) == len(set(order))
        assert frame['generation'].get('generalizations_attempted', 0) <= 128
        assert frame['generation'].get('partition_seed_proposals', 0) <= 128
        events = by_batch.get(batch, {}).get('events', [])
        if 'memory_events' in frame:
            assert frame['memory_events'] == events
        old_memory = dict(memory)
        memory = {scope: value for scope, value in memory.items() if batch <= value[0] + 1}
        actual_feedback = []
        scanned = defaultdict(list)
        pending = None
        if not enabled:
            # No runtime-memory events exist for M0; actual feedback is still
            # replayed below for the independent duplicate-opportunity metric.
            events = [dict(decision='eligible', candidate_id=identity,
                           review_ordinal=index + 1) for index, identity in enumerate(order)]
        for event in events:
            decision = event['decision']
            if enabled:
                assert event['batch'] == batch
                if event.get('catalogue_version') is not None:
                    catalogues.add(event['catalogue_version'])
                    assert event['catalogue_version'] == catalogue
                assert event['new_allow_sha256'] == scope_digest(permission_set(event['new_allow']))
            if decision in {'expire', 'reset'}:
                assert not actual_feedback and pending is None
                assert event['candidate_id'] is None and event['review_ordinal'] == 0
                if decision == 'expire':
                    scope = permission_set(event['new_allow'])
                    assert scope in old_memory and batch > old_memory[scope][0] + 1
                    assert event['rejection_batch'] == old_memory[scope][0]
                    expired_count += 1
                # Native cohorts have a fixed catalogue, so reset may only be
                # initialization, never a hidden truth/activation reset.
                if decision == 'reset':
                    assert not old_memory, ('unexpected reset on fixed catalogue', row, batch)
                continue
            identity = event['candidate_id']
            assert identity in candidates
            new = frozenset(cache.rule(rule(candidates[identity]['rule']), users, objects) - current)
            evidence = frozenset(new & demand)
            if decision == 'record_rejection':
                assert pending is not None and pending[0] == identity
                assert frame['outcomes'][identity] == 'over_granting'
                rejected_new, rejected_evidence = pending[1:]
                assert new == rejected_new and evidence == rejected_evidence and new
                assert permission_set(event['new_allow']) == new
                assert permission_set(event['evidence']) == evidence
                assert event['rejection_batch'] == batch and event['expires_after_batch'] == batch + 1
                assert event['review_ordinal'] == len(actual_feedback)
                assert event['policy_revision'] == revisions[batch]
                memory[new] = (batch, evidence)
                recorded_rejections += 1
                memory_peak = max(memory_peak, len(memory))
                assert event['memory_entries'] == len(memory)
                pending = None
                continue
            assert pending is None, ('Real rejection was not recorded immediately', row, batch)
            assert decision in {'eligible', 'deferred'}, decision
            ordinal = len(actual_feedback) + 1
            assert event['review_ordinal'] == ordinal
            if enabled:
                assert event['policy_revision'] == revisions[batch]
                assert permission_set(event['new_allow']) == new
                assert permission_set(event['evidence']) == evidence
                assert event['new_allow_count'] == len(new)
                scanned[ordinal].append((identity, decision))
                old = memory.get(new)
                blocked = bool(new and old is not None and batch <= old[0] + 1 and not (evidence - old[1]))
                if old is not None and evidence - old[1]:
                    del memory[new]
                assert event['memory_entries'] == len(memory)
                assert (decision == 'deferred') == blocked, ('memory decision mismatch', row['dataset'], row['seed'], row['strategy'], batch, identity)
                if blocked:
                    assert event['rejection_batch'] == old[0]
                    assert event['expires_after_batch'] == old[0] + 1
                    deferred += 1
                    token = (batch, identity, new)
                    distinct.add(token)
                    if new <= truth:
                        valid_distinct.add(token)
                        valid_deferred_rights.update(new)
                    continue
            assert ordinal <= len(order) and order[ordinal - 1] == identity
            actual_feedback.append(identity)
            reviewed += 1
            if identity in rejected_ids:
                same_id_reviews += 1
            previous = previous_rejections.get(new)
            if new and previous is not None and batch <= previous[0] + 1 and not (evidence - previous[1]):
                duplicate_reviews += 1
            expected = 'approved' if new and new <= truth else 'over_granting' if new else 'redundant_rejected'
            assert frame['outcomes'][identity] == expected, ('feedback mismatch', row['dataset'], row['seed'], batch, identity)
            pending = None
            if expected == 'approved':
                current.update(new)
                revisions[batch] += 1
                approved += 1
            elif expected == 'over_granting':
                rejected_feedback += 1
                previous_rejections[new] = (batch, evidence)
                rejected_ids.add(identity)
                if enabled:
                    pending = (identity, new, evidence)
        assert pending is None, ('unrecorded real rejection', row, batch)
        assert actual_feedback == order
        if enabled:
            expired_scopes = [permission_set(e['new_allow']) for e in events if e['decision'] == 'expire']
            expected_expired = {scope for scope, value in old_memory.items() if batch > value[0] + 1}
            assert len(expired_scopes) == len(set(expired_scopes)) and set(expired_scopes) == expected_expired
        ranked = ranking_reviews[batch]
        if enabled:
            assert len(ranked) in {len(order), len(order) + 1}
            for index, ranking in enumerate(ranked):
                ordinal = index + 1
                checks = scanned[ordinal]
                prefix = [c['candidate_id'] for c in ranking['candidates'][:len(checks)]]
                assert [identity for identity, _ in checks] == prefix
                eligible = [identity for identity, action in checks if action == 'eligible']
                if ordinal <= len(order):
                    assert eligible == [order[ordinal - 1]]
                    assert checks[-1][1] == 'eligible'
                else:
                    assert not eligible and len(checks) == len(ranking['candidates'])
        else:
            assert len(ranked) == len(order)
            assert [r['candidates'][0]['candidate_id'] for r in ranked] == order
        after = semantics(policies[batch])
        assert current == after and initial <= after <= truth
        after_batches.append(after)
        before = after
    assert len(catalogues) <= 1, 'Fixed catalogue run changed public fingerprint'
    if enabled:
        assert stats.get('recorded_rejections', 0) == recorded_rejections == rejected_feedback
        assert stats.get('expired_entries', 0) == expired_count
        assert duplicate_reviews == 0
        assert stats.get('deferral_checks', 0) == deferred
        assert stats.get('distinct_deferrals', 0) == len(distinct)
        assert stats['entries'] == len(memory) and stats['peak_entries'] == memory_peak <= 20
        assert stats.get('checks', 0) == stats.get('semantic_lookups', 0) == reviewed + deferred
        assert stats.get('catalogue_resets', 0) == 0
        assert stats['peak_payload_bytes_estimate'] >= stats['retained_payload_bytes_estimate'] >= 0
    else:
        assert not stats
    assert reviewed == row['total_reviewed'] and approved == row['total_approved']
    assert len(frames) == 8 and row['total_records'] == 960 and row['batch_size'] == 120
    targets = read_csv(folder / 'targets.csv')
    by_target = {int(t['target_id']): t for t in targets}
    deltas = set()
    full = 0
    for target in reference['targets']:
        delta = permission_set(target['delta'])
        deltas.update(delta)
        first = next((b for b in range(target['activation'], 8) if delta <= after_batches[b]), None)
        t = by_target[int(target['target_id'])]
        assert int(t['event']) == int(first is not None)
        assert int(t['followup']) == 7 - target['activation'] and int(t['followup']) >= 3
        assert int(t['duration']) == (first if first is not None else 7) - target['activation']
        assert abs(float(t['partial_recovery']) - len(delta & before) / len(delta)) < 1e-12
        full += first is not None
    if deltas:
        assert abs(row['target_coverage_micro'] - len(deltas & before) / len(deltas)) < 1e-12
    if targets:
        assert abs(row['heldout_recovery_rate'] - full / len(targets)) < 1e-12
    bounds_by_batch = {}
    weights = None
    scored = 0
    for event in rankings:
        if not event['candidates']:
            continue
        bounds = event['normalization']['normalization_bounds']
        for candidate in event['candidates']:
            current_weights = [candidate['weights'][k] for k in FEATURES]
            if weights is None:
                weights = current_weights
            assert all(abs(a - b) < 1e-12 for a, b in zip(weights, current_weights))
            benefit = 0.
            for name, (low, high), weight in zip(FEATURES, bounds, current_weights):
                raw = candidate['raw'][name]
                expected = .5 if high == low else min(1., max(0., (raw - low) / (high - low)))
                assert abs(expected - candidate['normalized'][name]) < 1e-9
                benefit += expected * weight
            assert abs(benefit - candidate['benefit']) < 1e-9
            assert abs(benefit / (1 + candidate['wsc']) - candidate['score']) < 1e-9
            scored += 1
        if event['stage'] == 'initial' and event['batch'] >= 2:
            bounds_by_batch[event['batch']] = bounds
        if event['stage'] == 'review' and event['batch'] >= 2:
            assert bounds == bounds_by_batch[event['batch']]
    rmst = mean_present([min(int(t['duration']), 3) for t in targets])
    return dict(row_key=(row['dataset'], row['seed'], row['strategy'], row['method']),
                reviewed=reviewed, approved=approved, score_records=scored, weights=weights,
                target_count=len(targets), full_target_count=full,
                permission_total=len(deltas), permission_recovered=len(deltas & before), rmst_h3=rmst,
                repeated_rejection_reviews=duplicate_reviews, repeat_same_id_reviews=same_id_reviews,
                deferral_inspections=deferred, distinct_deferred_proposals=len(distinct),
                valid_distinct_deferred_proposals=len(valid_distinct),
                valid_deferred_target_rights=len(valid_deferred_rights & deltas))


def check_aggregates(out, rows, checks, stage):
    metrics = ['heldout_recovery_rate', 'target_coverage_micro', 'review_precision', 'rmst_h3', 'final_policy_wsc']
    native = {tuple(r['row_key']): r for r in checks}
    groups = defaultdict(list)
    for row in rows:
        checked = native[row['dataset'], row['seed'], row['strategy'], row['method']]
        vals = dict(heldout_recovery_rate=checked['full_target_count'] / checked['target_count'] if checked['target_count'] else None,
                    target_coverage_micro=checked['permission_recovered'] / checked['permission_total'] if checked['permission_total'] else None,
                    review_precision=checked['approved'] / checked['reviewed'] if checked['reviewed'] else None,
                    rmst_h3=checked['rmst_h3'], final_policy_wsc=row['final_policy_wsc'],
                    repeated_rejection_reviews=checked['repeated_rejection_reviews'])
        groups[row['dataset'], row['seed'], row['method']].append(vals)
    seedvals = {key: {m: mean_present(r[m] for r in rs) for m in metrics + ['repeated_rejection_reviews']} for key, rs in groups.items()}
    published = read_csv(out / f'{stage}_seed_metrics.csv')
    assert len(published) == 36
    for row in published:
        expected = seedvals[row['dataset'], int(row['seed']), row['profile']]
        for metric in metrics:
            same_number(row[metric], expected[metric], (stage, row['dataset'], row['seed'], row['profile'], metric))
    summary = {(ds, profile): {metric: mean_present(value[metric] for (d, seed, p), value in seedvals.items() if d == ds and p == profile) for metric in metrics}
               for ds, _, profile in seedvals}
    for row in read_csv(out / f'{stage}_summary.csv'):
        expected = summary[row['dataset'], row['profile']]
        for metric in metrics:
            same_number(row[metric], expected[metric], (stage, row['dataset'], row['profile'], metric))
        physical = [c for c in checks if c['row_key'][0] == row['dataset'] and c['row_key'][3] == row['profile']]
        for key, column in [('reviewed', 'pooled_reviewed'), ('approved', 'pooled_approved'), ('target_count', 'pooled_targets'),
                            ('full_target_count', 'pooled_full_targets'), ('permission_total', 'pooled_permission_total'), ('permission_recovered', 'pooled_permission_recovered')]:
            assert sum(c[key] for c in physical) == int(row[column])
    streams = read_csv(out / f'{stage}_memory_stream_metrics.csv')
    assert len(streams) == 108
    for row in streams:
        checked = native[row['dataset'], int(row['seed']), row['strategy'], row['profile']]
        for metric in ['reviewed', 'approved', 'repeated_rejection_reviews', 'repeat_same_id_reviews', 'deferral_inspections', 'distinct_deferred_proposals', 'valid_distinct_deferred_proposals']:
            assert int(row[metric]) == checked[metric], (stage, metric, row, checked[metric])
    decision = json.loads((out / f'{stage}_decision.json').read_text())
    gain = summary['edocument', 'R']['target_coverage_micro'] - summary['edocument', 'M0']['target_coverage_micro']
    positive = sum(value['target_coverage_micro'] > seedvals[ds, seed, 'M0']['target_coverage_micro'] + 1e-12
                   for (ds, seed, profile), value in seedvals.items() if ds == 'edocument' and profile == 'R')
    reduction = sum(value['repeated_rejection_reviews'] < seedvals[ds, seed, 'M0']['repeated_rejection_reviews'] - 1e-12
                    for (ds, seed, profile), value in seedvals.items() if ds == 'edocument' and profile == 'R')
    same_number(decision['edocument_permission_gain_pp'], gain * 100, (stage, 'gain'))
    assert decision['positive_edocument_seeds'] == positive
    assert decision['duplicate_reduction_seeds'] == reduction
    guards = {ds: {name: (summary[ds, 'M0'][metric] >= summary[ds, 'R'][metric] - 1e-12 if name == 'RMST' else summary[ds, 'R'][metric] >= summary[ds, 'M0'][metric] - 1e-12)
                   for name, metric in [('full', 'heldout_recovery_rate'), ('permission', 'target_coverage_micro'), ('RP', 'review_precision'), ('RMST', 'rmst_h3')]}
              for ds in DOMAINS}
    assert decision['guards'] == guards
    guards_pass = all(all(values.values()) for values in guards.values())
    expected = (reduction >= 2 and gain > 1e-12 and guards_pass) if stage == 'dev' else (gain >= .01 - 1e-12 and positive >= 4 and guards_pass)
    assert decision['proceed' if stage == 'dev' else 'eligible'] == expected
    assert decision['selected_for_timing'] == ('R' if stage == 'pilot' and expected else None)
    return dict(seed_aggregates=36, domain_aggregates=6, pooled_counts_verified=True, decision_verified=True)


def verify_matrix(out, stage, protocol, manifest, workers):
    raw = json.loads((out / f'raw_{stage}_index.json').read_text())
    rows = raw['rows']
    assert raw['source_sha256'] == manifest['source_sha256'] and len(rows) == 108
    seeds = list(range(31001, 31007)) if stage == 'dev' else protocol['pilot_seeds']
    expected = {(ds, seed, strategy, profile) for ds in DOMAINS for seed in seeds for strategy in STRATEGIES for profile in PROFILES}
    assert {(r['dataset'], r['seed'], r['strategy'], r['method']) for r in rows} == expected
    configurations = protocol['configurations']
    inputs = {}
    for row in rows:
        assert row['source_sha256'] == manifest['source_sha256']
        assert row['measurement_started_utc'] > protocol['recorded_at_utc']
        config = json.loads((out / row['folder'] / 'config.json').read_text())
        assert config == configurations[row['dataset']][row['method']]
        assert row['pipeline_sha256'] == stable_hash(config)
        assert tape_hash(json.loads((out / row['tape_path']).read_text())) == row['request_sha256']
        key = row['dataset'], row['seed'], row['strategy']
        fingerprint = row['request_sha256'], row['dataset_sha256'], stable_hash(row['changes'])
        assert key not in inputs or inputs[key] == fingerprint
        inputs[key] = fingerprint
    assert len(inputs) == 54
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('fork')) as pool:
        checks = list(pool.map(check_run, [(str(out), row) for row in rows]))
    aggregates = check_aggregates(out, rows, checks, stage)
    return rows, checks, aggregates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    out = args.output.resolve()
    manifest = json.loads((out / 'manifest.json').read_text())
    dev_protocol = json.loads((out / 'dev_protocol.json').read_text())
    inputs = json.loads((out / 'input_hashes.json').read_text())
    assert inputs['recorded_at_utc'] < dev_protocol['recorded_at_utc']
    assert all(sha_file(SOURCE / 'datasets' / 'abac-datasets' / f'{ds}.abac') == digest
               for ds, digest in inputs['dataset_sha256'].items())
    assert sha_file(SOURCE.parent / 'fixtures' / 'regression.json.gz') == inputs['baseline_fixture_sha256']
    assert dev_protocol['source_sha256'] == manifest['source_sha256']
    assert all(sha_file(SOURCE / name) == digest for name, digest in dev_protocol['source_files'].items())
    assert sha_file(out / 'study_design.json') == dev_protocol['design_sha256']
    for domain in DOMAINS:
        m0 = dict(dev_protocol['configurations'][domain]['M0'])
        r = dict(dev_protocol['configurations'][domain]['R'])
        assert m0.pop('review_rejection_memory') is False and r.pop('review_rejection_memory') is True
        assert m0 == r, 'R changed an unregistered configuration'
    for name, count in [('regression_audit.json', 54), ('local_global_verification.json', 18)]:
        audit = json.loads((out / name).read_text())
        assert audit['status'] == 'passed' and audit.get('logical_pairs', audit.get('pairs')) == count
        assert audit['source_sha256'] == manifest['source_sha256']
    common = json.loads((out / 'common_input_verification.json').read_text())
    assert common['status'] == 'passed' and common['snapshots'] == 72 and common['pair_checks'] == 72
    historical = json.loads((out / 'historical_m0_audit.json').read_text())
    assert historical['status'] == 'passed' and len(historical['checks']) == 54
    for item in historical['checks']:
        current = out / item['current_folder']
        prior = Path(item['historical_folder'])
        assert sha_file(prior / 'operational_trace.json.gz') == item['historical_trace_sha256']
        assert json.loads((current / 'batch_policies.json').read_text()) == json.loads((prior / 'batch_policies.json').read_text())
        actual_frames = gz(current / 'operational_trace.json.gz')
        prior_frames = gz(prior / 'operational_trace.json.gz')
        assert len(actual_frames) == len(prior_frames) == 8
        for actual, expected in zip(actual_frames, prior_frames):
            for field in ['review_order', 'outcomes', 'promoted', 'active', 'candidates', 'graph_permissions']:
                assert actual[field] == expected[field], ('historical mismatch', item, actual['batch_id'], field)
    assert all(check['generator_sem_exact'] and check['raw_features_exact'] and check['initial_AHP_ranking_exact']
               for case in common['cases'] for check in case['checks'])
    log = (out / 'unit_tests.log').read_text()
    assert log.rstrip().endswith('OK')
    tests = int(re.search(r'Ran (\d+) tests', log).group(1))
    dev_rows, checks, aggregation = verify_matrix(out, 'dev', dev_protocol, manifest, args.workers)
    assert all(row['dataset_sha256'] == inputs['dataset_sha256'][row['dataset']] for row in dev_rows)
    stage_aggregates = {'dev': aggregation}
    dev_decision = json.loads((out / 'dev_decision.json').read_text())
    new_cells = 0
    if dev_decision['proceed']:
        protocol = json.loads((out / 'pilot_protocol.json').read_text())
        assert protocol['source_sha256'] == manifest['source_sha256']
        assert sha_file(out / 'seed_registry.json') == protocol['seed_registry_sha256']
        pilot_rows, pilot_checks, aggregation = verify_matrix(out, 'pilot', protocol, manifest, args.workers)
        assert all(row['dataset_sha256'] == inputs['dataset_sha256'][row['dataset']] for row in pilot_rows)
        checks.extend(pilot_checks)
        stage_aggregates['pilot'] = aggregation
        new_cells = 108
    else:
        assert (out / 'pilot_skipped.json').exists()
        assert not (out / 'seed_registry.json').exists()
        assert not (out / 'pilot_protocol.json').exists()
        assert not (out / 'raw_pilot_index.json').exists()
        assert not (out / 'runs' / 'pilot').exists()
    active_weights = [check['weights'] for check in checks if check['weights'] is not None]
    assert all(all(abs(a - b) < 1e-12 for a, b in zip(active_weights[0], weights)) for weights in active_weights)
    protected = json.loads((out / 'protected_inputs.json').read_text())
    assert all(sha_file(Path(name)) == digest for name, digest in protected['files'].items())
    baseline = json.loads((SOURCE.parent / 'BASELINE.json').read_text())
    allowed = {'source/src/incremental/pipeline.py', 'source/src/incremental/review.py'}
    unchanged = [name for name in baseline['files'] if name.startswith('source/src/') and name not in allowed]
    assert all(sha_file(SOURCE / name.removeprefix('source/')) == baseline['files'][name] for name in unchanged)
    old_engine_files = {name.removeprefix('source/') for name in baseline['files'] if name.startswith('source/src/')}
    current_engine_files = {str(path.relative_to(SOURCE)) for path in (SOURCE / 'src').rglob('*') if path.is_file() and '__pycache__' not in path.parts and path.suffix != '.pyc'}
    assert current_engine_files - old_engine_files == {'src/incremental/rejection_memory.py'}
    completion = json.loads((out / 'completion.json').read_text())
    assert sha_file(out / 'BAO_CAO_PILOT.md') == completion['report_sha256']
    assert not completion['default_changed'] and not completion['workflow_changed']
    for target in re.findall(r'\[[^\]]*\]\(([^)]+)\)', (out / 'BAO_CAO_PILOT.md').read_text()):
        if not target.startswith(('https:', 'http:')) and target not in {'independent_delivery_audit.json', 'artifact_inventory.json'}:
            assert (out / target).exists(), target
    if (out / 'timing_index.json').exists():
        timing = json.loads((out / 'timing_index.json').read_text())
        assert len(timing['rows']) == 126 and len(timing['warmups']) == 18
        groups = Counter((r['dataset'], r['seed'], r['method']) for r in timing['rows'])
        assert len(groups) == 18 and set(groups.values()) == {7}
        assert json.loads((out / 'pilot_decision.json').read_text())['eligible']
    else:
        assert (out / 'timing_skipped.json').exists()
    result = dict(status='passed', unit_tests=tests, baseline_pairs=54,
                  local_global_pairs=18, common_input_pairs=72, historical_m0_streams=54,
                  dev_cells=108, new_quality_cells=new_cells,
                  feedback_decisions_verified=sum(c['reviewed'] for c in checks),
                  approvals_verified=sum(c['approved'] for c in checks),
                  score_records_verified=sum(c['score_records'] for c in checks),
                  deferral_inspections_verified=sum(c['deferral_inspections'] for c in checks),
                  AHP_weights_unchanged=True, warmed_bounds_constant_within_batch=True,
                  generator_and_other_engine_files_unchanged=True, protected_inputs_unchanged=True,
                  aggregation=stage_aggregates, source_sha256=manifest['source_sha256'],
                  verifier_sha256=sha_file(Path(__file__)))
    write_json(out / 'independent_delivery_audit.json', result)
    print(json.dumps(result, indent=2), flush=True)
    inventory = {str(path.relative_to(out)): sha_file(path) for path in out.rglob('*') if path.is_file() and path.name != 'artifact_inventory.json'}
    write_json(out / 'artifact_inventory.json', dict(files=inventory, verifier_sha256=sha_file(Path(__file__))))


if __name__ == '__main__':
    main()
