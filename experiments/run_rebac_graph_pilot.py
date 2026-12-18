"""Frozen ORAL2 pilot, isolated jobs, finite shared-witness fragment and gates."""
import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import sys
from time import perf_counter
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.validate_research_graphs import reconstruct
from experiments.validate_research_sources import semantic_fingerprint
from src.research.baselines import run_process
from src.research.dtrm import DTRMMiner
from src.research.evaluate import Evaluator, metrics, positions
from src.research.graph import system_edges
from src.research.graph_path_pilot import GraphPathMiner
from src.research.io import rule_json
from src.research.model import Label, Observation
from src.research.parser import parse
from src.research.protocol import graph_edit, sample_bits

DEFAULT_PLAN = ROOT / 'experiments/rebac_graph_pilot_2026-10-05.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def graph_roundtrip(catalogue):
    """Reference graph plus explicit null-field sidecar, not null=empty coercion."""
    null_fields = sorted((identity, field) for identity, node in catalogue.nodes.items()
                         for field in catalogue.fields(node['__type__']) if node.get(field) is None)
    restored = reconstruct(catalogue, system_edges(catalogue))
    for identity, field in null_fields:
        restored.nodes[identity][field] = None
    return restored, null_fields


def fingerprint():
    files = sorted((ROOT / 'src/research').glob('*.py')) + [Path(__file__),
             ROOT / 'experiments/validate_research_graphs.py',
             ROOT / 'experiments/validate_research_sources.py']
    return hashlib.sha256(b''.join(str(f.relative_to(ROOT)).encode() + f.read_bytes()
                                  for f in files)).hexdigest()


def freeze(plan, folder, validation):
    entries = json.loads((ROOT / 'datasets/benchmark_sources/research_registry.json').read_text())['datasets']
    primary = [e for e in entries if e['group'] == plan['primary_group'] and e['family'] in plan['families']]
    if {e['family'] for e in primary} != set(plan['families']):
        raise ValueError('one or more required ORAL2 domains are missing')
    pilot = []
    for family in plan['families']:
        group = sorted((e for e in primary if e['family'] == family),
                       key=lambda e: (e['size_parameter'], e['source_replica']))
        selected = dict(group[0])
        gate_file = validation / selected['id'] / 'validation.json'
        gate = json.loads(gate_file.read_text())
        if (gate.get('status') != 'validated' or gate['semantic_sha256'] != semantic_fingerprint()
                or gate['sha256'] != selected['sha256']):
            raise ValueError(f'stale native semantics gate: {selected["id"]}')
        selected.update(native_gate=str(gate_file), native_gate_sha256=sha(gate_file))
        pilot.append(selected)
    for e in primary:
        if sha(ROOT / e['path']) != e['sha256']:
            raise ValueError('source hash mismatch: ' + e['id'])
    jobs = []
    for e in pilot:
        for seed in plan['seeds']:
            for backend in plan['backends']:
                for track in plan['tracks']:
                    jobs.append(dict(dataset=e, seed=seed, backend=backend, track=track))
                for arm in plan['dynamic_arms']:
                    jobs.append(dict(dataset=e, seed=seed, backend=backend, track='edge_update', arm=arm))
    code = fingerprint()
    for j in jobs:
        j.update(plan=plan, code_sha256=code)
        j['job_id'] = hashlib.sha256(json.dumps(j, sort_keys=True).encode()).hexdigest()[:20]
    manifest = dict(primary_sources=primary, pilot_sources=pilot, primary_count=len(primary),
                    excluded_other_oral_domains=True, regression_only=plan['regression_only'],
                    cohort=plan['cohort'], plan=plan, code_sha256=code, jobs=jobs,
                    hardware=dict(platform=platform.platform(), cpu=platform.processor(),
                                  python=platform.python_version(), logical_cpus=os.cpu_count()),
                    regression_gate=json.loads((folder / 'regression_gate.json').read_text()),
                    prior_usage='population0 used in development where available; not confirmation')
    existing = folder / 'manifest.json'
    if existing.exists() and json.loads(existing.read_text()) != manifest:
        raise ValueError('output manifest already exists with different code/config; use a new output folder')
    save(existing, manifest)
    return manifest


def hide_entities(catalogue, seed, fraction, side):
    """Remove held-out roots AND incident references, consistently across roles."""
    c = deepcopy(catalogue)
    rng = random.Random(seed)
    def take(ids):
        ids = sorted(ids)
        return set(rng.sample(ids, min(len(ids) - 1, max(1, round(len(ids) * fraction))))) if len(ids) > 1 else set()
    hs = take(c.users) if side in {'new_subject', 'both_new'} else set()
    hr = take(c.resources) if side in {'new_resource', 'both_new'} else set()
    hidden = hs | hr
    # If an object has both roles, neither role may expose its hidden identity.
    hs = hidden & set(c.users)
    hr = hidden & set(c.resources)
    c.nodes = {i: n for i, n in c.nodes.items() if i not in hidden}
    for node in c.nodes.values():
        for field, (target, _) in c.fields(node['__type__']).items():
            if target in c.schema:
                value = node.get(field)
                if isinstance(value, frozenset):
                    node[field] = value - hidden
                elif value in hidden:
                    node[field] = None
    c.users = {i: c.nodes[i] for i in catalogue.users if i not in hidden}
    c.resources = {i: c.nodes[i] for i in catalogue.resources if i not in hidden}
    return c, hs, hr


def labels(e, positive, negative, now=0):
    return [Observation(e.permission(i), label, label, now, e.catalogue.graph_version,
                        'benchmark_confirmed_label') for bits, label in
            [(positive, Label.PERMIT), (negative, Label.DENY)] for i in positions(bits)]


def make_miner(c, spec, complete):
    p = spec['plan']
    if spec['backend'] == 'dtrm':
        return DTRMMiner(c, complete_acl=complete, path_limit=p['max_path_length'],
                         constraint_limit=6, max_features=p['max_candidates'])
    return GraphPathMiner(c, shared=spec['backend'] == 'path_shared3',
                          max_length=p['max_path_length'], max_candidates=p['max_candidates'],
                          max_conjuncts=p['max_conjuncts'])


def predict(miner, c):
    if isinstance(miner, GraphPathMiner):
        return miner.predict(c)
    return Evaluator(c).policy(miner.rules)


def policy_json(miner):
    return [asdict(r) for r in miner.rules] if isinstance(miner, GraphPathMiner) else [rule_json(r) for r in miner.rules]


def coverage_fingerprint(miner):
    if not isinstance(miner, GraphPathMiner):
        return None
    items = sorted((repr(k), hex(v)) for k, v in miner.index.coverage.items())
    return hashlib.sha256(json.dumps(items).encode()).hexdigest()


def summarize(miner):
    stats = dict(miner.stats)
    # Execution status belongs to the harness, not the mining supervision state.
    if 'status' in stats:
        stats['miner_status'] = stats.pop('status')
    return dict(stats, candidate_count=miner.stats.get('candidate_count'),
                candidate_counter_status='measured' if isinstance(miner, GraphPathMiner) else 'not_exposed_feature_count_reported_separately',
                rule_count=len(miner.rules), wsc=sum(r.wsc for r in miner.rules),
                wsc_language='PATH_SHARED3' if isinstance(miner, GraphPathMiner) else 'ORAL2',
                coverage_fingerprint=coverage_fingerprint(miner))


def static_job(ds, spec, folder):
    c = ds.catalogue
    e = Evaluator(c)
    truth = e.policy(ds.reference_rules)
    train = c
    domain = e.all_bits
    split = {}
    train_snapshot_truth = None
    track = spec['track']
    if track in {'new_subject', 'new_resource', 'both_new'}:
        train, hs, hr = hide_entities(c, spec['seed'], spec['plan']['entity_fraction'], track)
        chosen = [i for i in range(e.n) if
                  ((e.permission(i)[0] in hs and e.permission(i)[1] in hr) if track == 'both_new' else
                   (e.permission(i)[0] in hs if track == 'new_subject' else e.permission(i)[1] in hr))]
        domain = sum(1 << i for i in chosen)
        split = dict(hidden_subjects=sorted(hs), hidden_resources=sorted(hr), train_nodes=len(train.nodes),
                     evaluation='inductive roots; other intermediate context retained; frozen rules',
                     references_to_hidden_roots='removed; this is a derived train snapshot')
    elif track == 'edge_unseen':
        train, _, edit = graph_edit(c, random.Random(spec['seed']), spec['plan']['edge_fraction'], 'remove')
        train.graph_version = 'train_edges_withheld'
        split = dict(edit=edit, evaluation='edges restored only at frozen evaluation; labels recomputed per snapshot')
    te = Evaluator(train)
    training_truth = te.policy(ds.reference_rules)  # evaluator-only; never pass rules to a miner
    if track == 'edge_unseen':
        train_snapshot_truth = training_truth
    positive = training_truth
    negative = te.all_bits & ~training_truth
    # Entity/edge tracks have a complete ACL *inside their training snapshot*.
    # Held-out roots are not in that catalogue, so this does not label them DENY.
    complete = not track.startswith('log_')
    if track.startswith('log_'):
        fraction = .6 if track == 'log_60_positive' else .8
        positive = sample_bits(training_truth, fraction, spec['seed'])
        negative = sample_bits(te.all_bits & ~training_truth, .01, spec['seed'] + 1) if track.endswith('negative_01') else 0
        split = dict(completeness=fraction, negative_fraction=.01 if negative else 0,
                     unseen_label='UNKNOWN', graph_availability='transductive', review_oracle=False)
        known = positive | negative
        domain = e.all_bits & ~known
    observations = labels(te, positive, negative)
    start = perf_counter()
    miner = make_miner(train, spec, complete)
    preparation = perf_counter() - start
    start = perf_counter()
    miner.fit(observations)
    fit_seconds = perf_counter() - start
    frozen = json.dumps(policy_json(miner), sort_keys=True)
    start = perf_counter()
    pred = predict(miner, c)
    evaluation_seconds = perf_counter() - start
    if json.dumps(policy_json(miner), sort_keys=True) != frozen:
        raise ValueError('frozen policy changed during held-out prediction')
    save(folder / 'rules.json', policy_json(miner))
    save(folder / 'split.json', split)
    edge_delta = truth ^ train_snapshot_truth if train_snapshot_truth is not None else None
    return dict(status='completed', **metrics(pred, truth, domain=domain),
                whole_domain=metrics(pred, truth), test_domain_size=domain.bit_count(),
                edge_delta=metrics(pred, truth, domain=edge_delta) if edge_delta is not None else None,
                edge_delta_positive_support=(truth & edge_delta).bit_count() if edge_delta is not None else None,
                edge_delta_domain_size=edge_delta.bit_count() if edge_delta is not None else None,
                train_nodes=len(train.nodes), train_users=len(train.users), train_resources=len(train.resources),
                train_graph_edges=len(system_edges(train)),
                positive_test_support=(truth & domain).bit_count(),
                training_positive=positive.bit_count(), training_negative=negative.bit_count(),
                training_unknown=te.n - (positive | negative).bit_count(),
                miner_preparation_seconds=preparation, fit_seconds=fit_seconds,
                evaluation_seconds=evaluation_seconds, frozen_rule_sha256=hashlib.sha256(frozen.encode()).hexdigest(),
                split=split, **summarize(miner))


def dynamic_job(ds, spec, folder):
    c = deepcopy(ds.catalogue)
    rng = random.Random(spec['seed'])
    snapshots = [(c, [], dict(operation='initial', changed_edges=0))]
    for version, mode in enumerate(['add', 'remove'], 1):
        c, fields, edit = graph_edit(c, rng, spec['plan']['edge_fraction'], mode)
        c.graph_version = str(version)
        snapshots.append((c, fields, dict(operation=mode, **edit)))
    rows = []
    miner = None
    for now, (c, fields, edit) in enumerate(snapshots):
        e = Evaluator(c)
        truth = e.policy(ds.reference_rules)
        obs = labels(e, truth, e.all_bits & ~truth, now=now)
        start = perf_counter()
        if miner is None or spec['arm'] == 'recompute':
            miner = make_miner(c, spec, True)
            miner.fit(obs if now == 0 else labels(e, truth, e.all_bits & ~truth))
        else:
            if isinstance(miner, GraphPathMiner):
                miner.update(obs, c, now=now)
            else:
                miner.update(obs, catalogue=c, now=now, changed_fields=fields)
        update_seconds = perf_counter() - start
        pred = predict(miner, c)
        row = dict(snapshot=now, graph_version=c.graph_version, edit=edit,
                   update_seconds=update_seconds, **metrics(pred, truth),
                   prediction_sha256=hashlib.sha256(hex(pred).encode()).hexdigest(),
                   graph_sha256=hashlib.sha256(repr(sorted(system_edges(c))).encode()).hexdigest(),
                   **summarize(miner))
        rows.append(row)
        save(folder / f'rules_{now}.json', policy_json(miner))
        save(folder / 'snapshots.json', rows)
    return dict(status='completed', snapshots=rows,
                total_update_seconds=sum(r['update_seconds'] for r in rows[1:]),
                cumulative_cost_seconds=sum(r['update_seconds'] for r in rows),
                all_edits_nonempty=all(r['edit']['changed_edges'] > 0 for r in rows[1:]))


def worker(spec_file):
    spec = json.loads(Path(spec_file).read_text())
    folder = Path(spec_file).parent
    started = perf_counter()
    try:
        if fingerprint() != spec['code_sha256']:
            raise ValueError('code changed after freeze')
        raw = ROOT / spec['dataset']['path']
        if sha(raw) != spec['dataset']['sha256']:
            raise ValueError('source changed after freeze')
        ds = parse(raw, allow_source_repairs=True)
        rebuilt, null_fields = graph_roundtrip(ds.catalogue)
        if rebuilt.nodes != ds.catalogue.nodes or Evaluator(rebuilt).policy(ds.reference_rules) != Evaluator(ds.catalogue).policy(ds.reference_rules):
            raise ValueError('graph conversion is not lossless')
        save(folder / 'graph_conversion.json', dict(status='lossless_nodes_and_permissions',
             null_fields=null_fields, encoding='schema_edges_with_explicit_null_field_sidecar',
             absence_sidecar_used_to_verify_roundtrip=True,
             absence_features_in_path_miner=False))
        row = dynamic_job(ds, spec, folder) if spec['track'] == 'edge_update' else static_job(ds, spec, folder)
    except Exception as exc:
        row = dict(status='budget_exceeded' if 'budget' in str(exc).lower() else 'failed',
                   error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
    row.update(job_id=spec['job_id'], dataset=spec['dataset']['id'], family=spec['dataset']['family'],
               backend=spec['backend'], track=spec['track'], seed=spec['seed'], arm=spec.get('arm'),
               source_sha256=spec['dataset']['sha256'], code_sha256=spec['code_sha256'],
               worker_seconds=perf_counter() - started)
    save(folder / 'result.json', row)


def gates(manifest, rows):
    p = manifest['plan']['acceptance']
    chosen = [r for r in rows if r['backend'] == p['primary_candidate_backend']]
    issues = []
    planned = [j for j in manifest['jobs'] if j['backend'] == p['primary_candidate_backend']]
    if len(chosen) != len(planned):
        issues.append(dict(gate='coverage', reason='pending jobs', completed=len(chosen), planned=len(planned)))
    for r in chosen:
        ident = dict(dataset=r['dataset'], track=r['track'], arm=r.get('arm'), job_id=r['job_id'])
        if r['status'] != 'completed':
            issues.append(dict(ident, gate='execution', reason=r['status']))
            continue
        if r['track'] == 'full_acl' and (r['fp'] or r['fn']):
            issues.append(dict(ident, gate='complete_acl', fp=r['fp'], fn=r['fn']))
        elif r['track'] in {'new_subject', 'new_resource', 'both_new', 'edge_unseen'}:
            if (r['positive_test_support'] == 0 or r['f1'] < p['generalization_f1_min']
                    or r['jaccard'] < p['generalization_jaccard_min']
                    or r['precision'] < p['generalization_precision_min']):
                issues.append(dict(ident, gate='generalization', f1=r['f1'], jaccard=r['jaccard'],
                                   precision=r['precision'], positives=r['positive_test_support']))
            if r['track'] == 'edge_unseen' and r['split']['edit']['changed_edges'] == 0:
                issues.append(dict(ident, gate='edge_holdout', reason='no eligible withheld edges'))
            if r['track'] == 'edge_unseen' and (
                    r['edge_delta_positive_support'] == 0 or
                    r['edge_delta']['f1'] < p['generalization_f1_min'] or
                    r['edge_delta']['jaccard'] < p['generalization_jaccard_min'] or
                    r['edge_delta']['precision'] < p['generalization_precision_min']):
                issues.append(dict(ident, gate='edge_delta', metrics=r['edge_delta'],
                                   positive_support=r['edge_delta_positive_support']))
        elif r['track'].startswith('log_'):
            if (r['positive_test_support'] == 0 or r['f1'] < p['incomplete_log_f1_min']
                    or r['precision'] < p['incomplete_log_precision_min']):
                issues.append(dict(ident, gate='incomplete_logs', f1=r['f1'], precision=r['precision']))
        if r['process']['wall_seconds'] > p['worker_cost_seconds_max'] or r['process']['peak_rss_bytes'] > p['memory_gib_max'] * 1024**3:
            issues.append(dict(ident, gate='cost', reason='predeclared limit exceeded'))
        if r['track'] != 'edge_update' and r.get('candidate_count', 0) > p['candidate_budget']:
            issues.append(dict(ident, gate='candidate_budget'))
    pairs = {}
    for r in chosen:
        if r['track'] == 'edge_update':
            pairs.setdefault((r['dataset'], r['seed']), {})[r['arm']] = r
    paired = []
    for key, arms in pairs.items():
        if set(arms) != {'incremental', 'recompute'} or any(r['status'] != 'completed' for r in arms.values()):
            issues.append(dict(dataset=key[0], gate='incremental', reason='missing/failed pair'))
            continue
        inc, full = arms['incremental'], arms['recompute']
        agree = (len(inc['snapshots']) == len(full['snapshots']) == 3 and all(
            a['prediction_sha256'] == b['prediction_sha256'] and
            a['coverage_fingerprint'] == b['coverage_fingerprint'] and
            a['graph_sha256'] == b['graph_sha256']
            for a, b in zip(inc['snapshots'], full['snapshots'])))
        nonempty = inc['all_edits_nonempty'] and full['all_edits_nonempty']
        if not agree or not nonempty:
            issues.append(dict(dataset=key[0], gate='incremental', agreement=agree, edits_nonempty=nonempty))
        for arm, result in arms.items():
            if any(s['fp'] or s['fn'] for s in result['snapshots']):
                issues.append(dict(dataset=key[0], gate='dynamic_quality', arm=arm,
                                   reason='FP/FN after labelled graph update'))
        paired.append(dict(dataset=key[0], agreement=agree, edits_nonempty=nonempty,
                           incremental_seconds=inc['total_update_seconds'], full_seconds=full['total_update_seconds'],
                           cumulative_incremental_seconds=inc['cumulative_cost_seconds'],
                           cumulative_full_seconds=full['cumulative_cost_seconds']))
    if manifest['regression_gate'].get('status') != 'passed':
        issues.append(dict(gate='regression', reason='semantic/regression suite not passed'))
    return dict(decision='do_not_expand' if issues else 'eligible_for_confirmation',
                thresholds=p, issues=issues, dynamic_pairs=paired,
                primary_completed=len(chosen), primary_planned=len(planned),
                limitation='one development population/seed per domain; no confirmation CI or optimality claim')


def run(manifest, folder):
    rows = []
    for n, spec in enumerate(manifest['jobs'], 1):
        if fingerprint() != manifest['code_sha256']:
            raise ValueError('code changed; stopping before next timed job')
        job = folder / 'jobs' / spec['job_id']
        result = job / 'result.json'
        process_file = job / 'process.json'
        if result.exists() and process_file.exists():
            row = json.loads(result.read_text())
            process = json.loads(process_file.read_text())
        else:
            save(job / 'spec.json', spec)
            resource = spec['plan']['resources']
            process = run_process([sys.executable, Path(__file__), '--worker', job / 'spec.json'], job,
                                  cwd=ROOT, timeout=resource['timeout_seconds_per_job'],
                                  memory_gib=resource['memory_gib'])
            row = json.loads(result.read_text()) if result.exists() else dict(
                dataset=spec['dataset']['id'], family=spec['dataset']['family'], backend=spec['backend'],
                seed=spec['seed'], track=spec['track'], arm=spec.get('arm'), job_id=spec['job_id'],
                status=process['status'], error='isolated worker produced no result')
        if process['status'] != 'completed':
            row['status'] = process['status']
        row['process'] = process
        save(result, row)
        rows.append(row)
        save(folder / 'results.json', rows)
        save(folder / 'progress.json', dict(planned=len(manifest['jobs']), recorded=len(rows),
                                           counts=dict(Counter(r['status'] for r in rows))))
        print(f'{n}/{len(manifest["jobs"])}', row['family'], row['backend'], row['track'], row['status'], row.get('f1'), flush=True)
    decision = gates(manifest, rows)
    save(folder / 'decision.json', decision)
    return decision


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--plan', type=Path, default=DEFAULT_PLAN)
    ap.add_argument('--output', type=Path, default=ROOT / 'outputs/research/rebac_graph_pilot_20261005_v3')
    ap.add_argument('--validation', type=Path, default=ROOT / 'outputs/research/graph_pilot_source_validation')
    ap.add_argument('--worker', type=Path)
    ap.add_argument('--freeze-only', action='store_true')
    args = ap.parse_args()
    if args.worker:
        return worker(args.worker)
    plan = json.loads(args.plan.read_text())
    manifest = freeze(plan, args.output, args.validation)
    print('Frozen', manifest['primary_count'], 'ORAL2 primary sources;', len(manifest['jobs']), 'pilot jobs', flush=True)
    if not args.freeze_only:
        print(json.dumps(run(manifest, args.output), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
