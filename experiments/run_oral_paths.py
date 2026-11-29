"""Paired ORAL-inspired graph-path experiments; explicit replay, fixed catalog.

Main pipeline reuses incremental ABAC + EWM/AHP + oracle review. The offline
greedy arm sees a complete ACL and is an information-rich reference, not a
budget-equivalent reviewer baseline or a full reproduction of SACMAT 2017.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import random
import subprocess
import sys
from time import perf_counter
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.incremental.object_graph import PathConfig, restricted_acl_greedy
from src.incremental.path_scenarios import DOMAINS, prepare_scenario, pipeline_config
from src.incremental.pipeline import IncrementalExperiment
from src.incremental.policy import policy_semantics

METHODS = ('static', 'direct', 'path_l2', 'path_l3', 'path_no_feedback', 'path_recompute')


def normalize(value):
    if isinstance(value, dict):
        return {str(k): normalize(v) for k, v in sorted(value.items(), key=lambda p: str(p[0]))}
    if isinstance(value, (set, frozenset)):
        return [normalize(v) for v in sorted(value, key=repr)]
    if isinstance(value, (list, tuple)):
        return [normalize(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def encoded(data):
    return json.dumps(normalize(data), ensure_ascii=False, sort_keys=True, indent=2)


def digest(data):
    return hashlib.sha256(encoded(data).encode()).hexdigest()


def dump(path, data):
    path.write_text(encoded(data) + '\n', encoding='utf-8')


def csv_dump(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=sorted({key for row in rows for key in row}))
        writer.writeheader()
        writer.writerows(rows)


def trajectory(result):
    return [(e['batch_id'], e['canonical_signature'], e['rank'], e['review_decision']) for e in result.candidate_events]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--domains', nargs='+', choices=DOMAINS, default=list(DOMAINS))
    parser.add_argument('--seeds', nargs='+', type=int, default=[101, 307, 809, 2027, 4093])
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    parser.add_argument('--scale', type=int, default=1)
    parser.add_argument('--requests', type=int, default=120)
    parser.add_argument('--top-k', type=int, default=10)
    parser.add_argument('--no-change', action='store_true')
    parser.add_argument('--greedy', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.scale < 1 or args.requests < 1 or args.top_k < 1:
        parser.error('Scale, requests per batch and Top-K must be positive')
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.methods)) != len(args.methods):
        parser.error('Duplicate seeds or methods')
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Use an empty output directory; historical results are never overwritten')
    args.output.mkdir(parents=True, exist_ok=True)
    source_paths = sorted((ROOT/'src').rglob('*.py')) + [Path(__file__).resolve(), ROOT/'experiments/analyze_oral_paths.py']
    manifest = dict(arguments=vars(args), arguments_sha256=digest(vars(args)), python=platform.python_version(),
                    started_at_utc=datetime.now(timezone.utc).isoformat(),
                    git_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                    git_status=subprocess.check_output(['git', 'status', '--short'], cwd=ROOT, text=True),
                    source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},
                    protocol='docs/ORAL_PATH_IMPLEMENTATION_PLAN.md',
                    protocol_sha256=hashlib.sha256((ROOT/'docs/ORAL_PATH_IMPLEMENTATION_PLAN.md').read_bytes()).hexdigest(),
                    order_seed=700001,
                    caveats=['Synthetic graphs, fixed catalog, oracle reviewer',
                             'Root scalar guards and <=2 constraints; no inheritance or full ORAL merge',
                             'Projected graph paths are schema-derived caches, not target features',
                             'Timing includes evaluation and instrumentation; graph preparation separate',
                             'Ground-truth-label-dependent legacy metrics are excluded for unlabeled replay records'])
    dump(args.output/'manifest.json', manifest)
    rows, offline, failures = [], [], []
    for domain in args.domains:
        for seed in args.seeds:
            folder = args.output/domain/str(seed)
            folder.mkdir(parents=True)
            start = perf_counter()
            graph, targets, scenario = prepare_scenario(domain, seed, scale=args.scale, requests=args.requests, no_change=args.no_change)
            preparation_seconds = perf_counter() - start
            graph_data = graph.to_dict()
            graph_hash, tape_hash = digest(graph_data), digest(scenario.tape)
            schema_hash = digest(graph_data['schema'])
            dump(folder/'graph.json', graph_data)
            dump(folder/'request_tape.json', scenario.tape)
            dump(folder/'targets.json', [asdict(r) for r in targets] if not args.no_change else [])
            dump(folder/'scenario.json', {'evolution': asdict(scenario.config), 'base_rules': [asdict(r) for r in scenario.base_rules],
                 'changes': [asdict(c) for c in scenario.changes], 'graph_sha256': graph_hash, 'tape_sha256': tape_hash,
                 'schema_sha256': schema_hash, 'graph_and_tape_preparation_seconds': preparation_seconds})
            # Validate truth separately on the graph, including the base policy.
            base_permissions = set().union(*(graph.semantics(r, 'User', 'Document') for r in scenario.base_rules))
            target_sets = [graph.semantics(r, 'User', 'Document') - base_permissions for r in targets]
            if not all(target_sets):
                raise AssertionError(f'Empty target: {domain}/{seed}')
            assert not target_sets[0] & target_sets[1]
            full_acl = base_permissions | (set().union(*target_sets) if not args.no_change else set())
            assert full_acl == policy_semantics(scenario.ground_truth_rules(7), scenario.users, scenario.objects)
            order = list(args.methods)
            random.Random(700001 + seed + DOMAINS.index(domain)*10000).shuffle(order)
            dump(folder/'method_order.json', order)
            signatures = {}
            for method in order:
                run_folder = folder/method
                run_folder.mkdir()
                config = pipeline_config(graph, method, top_k=args.top_k)
                config_data = asdict(config)
                dump(run_folder/'config.json', config_data)
                try:
                    start = perf_counter()
                    experiment = IncrementalExperiment(scenario, config)
                    result = experiment.run()
                    seconds = perf_counter() - start
                    summary = result.summary
                    learned = policy_semantics(result.current_rules, scenario.users, scenario.objects)
                    independent = set().union(*(graph.semantics(r, 'User', 'Document') for r in result.current_rules))
                    assert learned == independent, 'Graph/projected evaluator mismatch'
                    assert not learned - full_acl, 'Oracle accepted unsafe permission'
                    signatures[method] = trajectory(result)
                    for batch in result.batches:
                        ev = [e for e in result.candidate_events if e['batch_id'] == batch.batch_id]
                        assert sum(e['review_decision'] in ('approved', 'rejected') for e in ev) == batch.reviewed
                        assert sum(e['review_decision'].startswith('skipped_') for e in ev) == batch.review_skipped
                        assert batch.reviewed + batch.review_skipped <= args.top_k
                    # Explicit boundary: deeper path values exist for truth evaluation,
                    # but neither relational grammar nor static discovery may use them.
                    if method in {'direct', 'static'}:
                        allowed = set(config.relational.allowed_relations or ())
                        for state in (experiment.relational.states.values() if experiment.relational else []):
                            assert all((r.u_attr, r.op, r.r_attr) in allowed for r in state.pattern.relations)
                    keys = ['heldout_recovery_rate', 'permission_recovery_rate', 'total_reviewed', 'total_approved',
                            'total_review_skipped', 'total_review_repeats', 'final_policy_wsc', 'final_policy_rules',
                            'batch_total_seconds', 'feedback_received', 'feedback_filtered', 'subsumed_rules_removed',
                            'effective_holdouts', 'target_permissions', 'recovered_target_permissions', 'relational_peak_bytes']
                    row = dict(domain=domain, seed=seed, method=method, status='ok', graph_sha256=graph_hash,
                               tape_sha256=tape_hash, schema_sha256=schema_hash, wall_seconds=seconds,
                               config_sha256=digest(config_data),
                               graph_preparation_seconds=preparation_seconds, entity_count=len(graph.nodes),
                               predicate_count=len(experiment.relational.relation_universe) if experiment.relational else 0,
                               candidate_events=len(result.candidate_events), excess_permissions=len(learned-full_acl),
                               **{k: summary[k] for k in keys})
                    for name, permissions in zip(['direct', 'multihop'], target_sets):
                        row[f'{name}_permission_recovery'] = None if args.no_change else len(learned & permissions)/len(permissions)
                        row[f'{name}_full_recovery'] = None if args.no_change else int(permissions <= learned)
                    rows.append(row)
                    dump(run_folder/'summary.json', row)
                    dump(run_folder/'learned_rules.json', [asdict(r) for r in result.current_rules])
                    csv_dump(run_folder/'candidates.csv', result.candidate_events)
                    csv_dump(run_folder/'batches.csv', [b.to_dict() for b in result.batches])
                    csv_dump(run_folder/'holdouts.csv', result.holdout_trace)
                    print(f'{domain} seed={seed} {method}: target={row["heldout_recovery_rate"]} multi={row["multihop_permission_recovery"]} reviews={row["total_reviewed"]} seconds={seconds:.2f}', flush=True)
                except Exception as exc:
                    error = dict(domain=domain, seed=seed, method=method, status='failed', error=str(exc))
                    rows.append(error)
                    failures.append(error)
                    (run_folder/'error.txt').write_text(traceback.format_exc())
                    print(f'FAILED {error}', flush=True)
                csv_dump(args.output/'summary.csv', rows)
            if 'path_l3' in signatures and 'path_recompute' in signatures:
                same = signatures['path_l3'] == signatures['path_recompute']
                dump(folder/'exact_equivalence.json', {'same_candidate_rank_review_trajectory': same})
                if not same:
                    failures.append(dict(domain=domain, seed=seed, error='Exact trajectories differ'))
            if args.greedy:
                start = perf_counter()
                rules, stats = restricted_acl_greedy(graph, 'User', 'Document', full_acl, scenario.actions)
                seconds = perf_counter() - start
                learned = set().union(*(graph.semantics(r, 'User', 'Document') for r in rules))
                assert learned == full_acl, 'Greedy reference is inconsistent with ACL'
                dump(folder/'greedy_acl_rules.json', [asdict(r) for r in rules])
                offline.append(dict(domain=domain, seed=seed, method='restricted_acl_greedy',
                                    input='complete_final_acl', graph_sha256=graph_hash, acl_permissions=len(full_acl),
                                    wall_seconds=seconds, wsc=sum(r.complexity for r in rules), rules=len(rules), **stats))
                csv_dump(args.output/'offline_acl.csv', offline)
                print(f'{domain} seed={seed} greedy ACL: rules={len(rules)} seconds={seconds:.2f}', flush=True)
    dump(args.output/'completion.json', {'expected_online_runs': len(args.domains)*len(args.seeds)*len(args.methods),
                                       'online_rows': len(rows), 'offline_rows': len(offline), 'failures': failures})
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
