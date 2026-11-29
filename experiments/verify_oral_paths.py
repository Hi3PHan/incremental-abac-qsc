"""Audit saved graph-path inputs, review accounting and final permissions."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.abac_parser import Constraint
from src.incremental.object_graph import ObjectGraph
from src.incremental.policy import PolicyRule


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_csv(path):
    if not path.exists():
        return []
    with path.open(newline='', encoding='utf-8') as file:
        return list(csv.DictReader(file))


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2).encode()).hexdigest()


def rule(raw):
    return PolicyRule(raw['rule_id'],
        tuple((name, frozenset(values)) for name, values in raw['subject_conditions']),
        tuple((name, frozenset(values)) for name, values in raw['object_conditions']),
        frozenset(raw['actions']), tuple(Constraint(**c) for c in raw['constraints']), raw['source'])


def permissions(graph, rules):
    return set().union(*(graph.semantics(r, 'User', 'Document') for r in rules))


def trajectory(events):
    return [(e['batch_id'], e['canonical_signature'], e['rank'], e['review_decision']) for e in events]


def verify(directory):
    manifest, completion = read_json(directory/'manifest.json'), read_json(directory/'completion.json')
    source_changes = [name for name, expected in manifest['source_sha256'].items()
                      if not (ROOT/name).exists() or hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != expected]
    assert not source_changes, f'Source differs from run manifest: {source_changes}'
    if 'protocol_sha256' in manifest:
        assert hashlib.sha256((ROOT/manifest['protocol']).read_bytes()).hexdigest() == manifest['protocol_sha256']
    assert not completion['failures'], completion['failures']
    rows = read_csv(directory/'summary.csv')
    arguments = manifest['arguments']
    if 'arguments_sha256' in manifest:
        assert digest(arguments) == manifest['arguments_sha256']
    expected = {(d, str(s), m) for d in arguments['domains'] for s in arguments['seeds'] for m in arguments['methods']}
    keys = [(r['domain'], r['seed'], r['method']) for r in rows]
    assert len(keys) == len(set(keys)) == len(expected)
    assert set(keys) == expected and all(r['status'] == 'ok' for r in rows)
    assert completion['online_rows'] == completion['expected_online_runs'] == len(rows)
    graph_checks, ledger_checks, exact_checks, offline_checks = 0, 0, 0, 0
    for domain in arguments['domains']:
        for seed in arguments['seeds']:
            folder = directory/domain/str(seed)
            graph_raw, tape = read_json(folder/'graph.json'), read_json(folder/'request_tape.json')
            graph = ObjectGraph.from_dict(graph_raw)
            scenario = read_json(folder/'scenario.json')
            targets = [rule(r) for r in read_json(folder/'targets.json')]
            base = permissions(graph, [rule(r) for r in scenario['base_rules']])
            target_sets = [permissions(graph, [r]) - base for r in targets]
            acl = base | set().union(*target_sets)
            assert len(tape) == 8 and all(len(batch) == arguments['requests'] for batch in tape)
            assert scenario['graph_sha256'] == digest(graph_raw) and scenario['tape_sha256'] == digest(tape)
            for method in arguments['methods']:
                run = folder/method
                summary = read_json(run/'summary.json')
                row = next(r for r in rows if (r['domain'], r['seed'], r['method']) == (domain, str(seed), method))
                assert summary['graph_sha256'] == row['graph_sha256'] == digest(graph_raw)
                assert summary['tape_sha256'] == row['tape_sha256'] == digest(tape)
                assert row['schema_sha256'] == digest(graph_raw['schema'])
                config = read_json(run/'config.json')
                if 'config_sha256' in row:
                    assert row['config_sha256'] == digest(config)
                learned_rules = [rule(r) for r in read_json(run/'learned_rules.json')]
                learned = permissions(graph, learned_rules)
                assert not learned - acl and int(row['excess_permissions']) == 0
                assert len(learned_rules) == int(row['final_policy_rules'])
                assert sum(r.complexity for r in learned_rules) == int(row['final_policy_wsc'])
                all_targets = set().union(*target_sets)
                assert len(learned & all_targets) == int(row['recovered_target_permissions'])
                assert len(all_targets) == int(row['target_permissions'])
                allowed = {tuple(c) for c in config['relational']['allowed_relations']}
                assert all((c.u_attr, c.op, c.r_attr) in allowed for r in learned_rules for c in r.constraints)
                assert all(not name.startswith('path:') for r in learned_rules
                           for name, _ in (*r.subject_conditions, *r.object_conditions))
                if arguments['no_change']:
                    assert learned == base and int(row['total_approved']) == 0
                else:
                    assert abs(float(row['permission_recovery_rate']) - len(learned & all_targets)/len(all_targets)) < 1e-12
                    assert abs(float(row['heldout_recovery_rate']) - sum(t <= learned for t in target_sets)/len(target_sets)) < 1e-12
                graph_checks += 1
                events, batches = read_csv(run/'candidates.csv'), read_csv(run/'batches.csv')
                assert len(events) == int(row['candidate_events']) and len(batches) == 8
                for batch in batches:
                    selected = [e for e in events if e['batch_id'] == batch['batch_id']]
                    assert sum(e['review_decision'] in ('approved', 'rejected') for e in selected) == int(batch['reviewed'])
                    assert sum(e['review_decision'] == 'approved' for e in selected) == int(batch['approved'])
                    assert sum(e['review_decision'].startswith('skipped_') for e in selected) == int(batch['review_skipped'])
                    assert int(batch['reviewed']) + int(batch['review_skipped']) <= arguments['top_k']
                    assert int(batch['records']) == arguments['requests']
                    ledger_checks += 1
                for total, field in [('total_reviewed', 'reviewed'), ('total_approved', 'approved'),
                                     ('total_review_skipped', 'review_skipped'), ('total_review_repeats', 'review_repeats')]:
                    assert sum(int(b[field]) for b in batches) == int(row[total])
            if {'path_l3', 'path_recompute'} <= set(arguments['methods']):
                assert trajectory(read_csv(folder/'path_l3/candidates.csv')) == trajectory(read_csv(folder/'path_recompute/candidates.csv'))
                exact_checks += 1
            if arguments['greedy']:
                assert permissions(graph, [rule(r) for r in read_json(folder/'greedy_acl_rules.json')]) == acl
                offline_checks += 1
    offline_rows = read_csv(directory/'offline_acl.csv')
    assert completion['offline_rows'] == len(offline_rows) == offline_checks
    result = {'status': 'ok', 'source_hash_mismatches': 0, 'graph_semantics_checks': graph_checks,
              'batch_ledger_checks': ledger_checks, 'exact_trajectory_checks': exact_checks,
              'offline_acl_checks': offline_checks, 'no_change': arguments['no_change']}
    (directory/'verification.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directories', type=Path, nargs='+')
    for directory in parser.parse_args().directories:
        print(directory, verify(directory))
