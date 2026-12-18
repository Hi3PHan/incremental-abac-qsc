"""Isolated three-arm DTRM pilot, same splits/tapes as graph V4, no log/ranker."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import run_rebac_graph_pilot as harness
from experiments.validate_research_sources import semantic_fingerprint
from src.research.baselines import run_process
from src.research.dtrm import DTRMMiner
from src.research.dtrm_shared import DTRMSharedMiner, audit_schema_preservation
from src.research.evaluate import Evaluator
from src.research.parser import parse

DEFAULT_OUTPUT = ROOT / 'outputs/research/dtrm_shared_pilot_20261005'
PLAN = ROOT / 'experiments/dtrm_shared_pilot_2026-10-05.json'
PREVIOUS = ROOT / 'outputs/research/rebac_graph_pilot_20261005_v4/manifest.json'
VALIDATION = ROOT / 'outputs/research/dtrm_shared_source_validation_20261005'


def fingerprint():
    files = sorted((ROOT / 'src/research').glob('*.py')) + [Path(__file__),
        ROOT / 'experiments/run_rebac_graph_pilot.py', ROOT / 'experiments/validate_research_graphs.py',
        ROOT / 'experiments/validate_research_sources.py']
    return hashlib.sha256(b''.join(str(f.relative_to(ROOT)).encode() + f.read_bytes() for f in files)).hexdigest()


def freeze(folder):
    plan = json.loads(PLAN.read_text())
    previous = json.loads(PREVIOUS.read_text())
    sources = []
    for old in previous['pilot_sources']:
        entry = dict(old)
        gate_file = VALIDATION / entry['id'] / 'validation.json'
        gate = json.loads(gate_file.read_text())
        if (gate['status'] != 'validated' or gate['semantic_sha256'] != semantic_fingerprint()
                or gate['sha256'] != harness.sha(ROOT / entry['path'])):
            raise ValueError('stale native gate: ' + entry['id'])
        entry.update(native_gate=str(gate_file), native_gate_sha256=harness.sha(gate_file))
        sources.append(entry)
    audits = json.loads((folder / 'schema_preservation.json').read_text())
    if (len(audits) != len(sources) or any(a['status'] != 'passed' or a['code_sha256'] != fingerprint() for a in audits)
            or {a['dataset'] for a in audits} != {s['id'] for s in sources}):
        raise ValueError('missing schema feature preservation audit')
    regression = json.loads((folder / 'regression_gate.json').read_text())
    if regression['status'] != 'passed' or regression['code_sha256'] != fingerprint():
        raise ValueError('missing/stale regression gate')
    jobs = []
    for source in sources:
        for seed in plan['seeds']:
            for backend in plan['backends']:
                for track in plan['tracks']:
                    jobs.append(dict(dataset=source, seed=seed, backend=backend, track=track))
                for arm in plan['dynamic_arms']:
                    jobs.append(dict(dataset=source, seed=seed, backend=backend, track='edge_update', arm=arm))
    code = fingerprint()
    for j in jobs:
        j.update(plan=plan, code_sha256=code)
        j['job_id'] = hashlib.sha256(json.dumps(j, sort_keys=True).encode()).hexdigest()[:20]
    m = dict(cohort=plan['cohort'], plan=plan, jobs=jobs, pilot_sources=sources,
             code_sha256=code, previous_manifest_sha256=harness.sha(PREVIOUS),
             schema_preservation=audits, regression_gate=regression,
             hardware=dict(platform=platform.platform(), python=platform.python_version()),
             source_selection='same five ORAL2 author populations as graph V4; synthetic regression excluded')
    file = folder / 'manifest.json'
    if file.exists() and json.loads(file.read_text()) != m:
        raise ValueError('manifest changed: use a new cohort folder')
    harness.save(file, m)
    return m


def configure_harness(folder):
    def make(c, spec, complete):
        p = spec['plan']
        kwargs = dict(complete_acl=complete, path_limit=p['max_path_length'],
                      constraint_limit=p['constraint_total_length'], max_features=p['max_candidates'],
                      criterion=p['criterion'], tie_tolerance=p['tie_tolerance'],
                      search_budget=p['postprocessing_search_budget'])
        miner = (DTRMMiner(c, **kwargs) if spec['backend'] == 'dtrm' else
                 DTRMSharedMiner(c, schema=spec['backend'] == 'dtrm_shared3_schema', **kwargs))
        configure_harness.last_miner = miner
        return miner
    def summarize(miner):
        stats = dict(miner.stats)
        if 'status' in stats:
            stats['miner_status'] = stats.pop('status')
        index = getattr(miner, 'shared_index', None)
        coverage = (hashlib.sha256(json.dumps(sorted((repr(k), hex(v)) for k, v in index.coverage.items())).encode()).hexdigest()
                    if index is not None else None)
        return dict(stats, coverage_fingerprint=coverage, rule_count=len(miner.rules),
                    wsc=sum(r.wsc for r in miner.rules), wsc_language=miner._rule_language(),
                    unique_partition_feature_count=sum(len(v) for v in miner.feature_partitions.values()),
                    id_dependent_rules=sum(r.uses_identity for r in miner.rules),
                    shared_rule_count=sum(any(a.op=='shared3' for a in r.atoms) for r in miner.rules))
    harness.make_miner = make
    harness.summarize = summarize
    configure_harness.last_miner = None


def worker(file):
    spec = json.loads(file.read_text()); folder = file.parent
    start = perf_counter()
    try:
        if fingerprint() != spec['code_sha256']:
            raise ValueError('code changed after freeze')
        if harness.sha(ROOT / spec['dataset']['path']) != spec['dataset']['sha256']:
            raise ValueError('source changed after freeze')
        ds = parse(ROOT / spec['dataset']['path'], allow_source_repairs=True)
        rebuilt, nulls = harness.graph_roundtrip(ds.catalogue)
        if rebuilt.nodes != ds.catalogue.nodes or Evaluator(rebuilt).policy(ds.reference_rules) != Evaluator(ds.catalogue).policy(ds.reference_rules):
            raise ValueError('lossy graph conversion')
        harness.save(folder / 'graph_conversion.json', dict(status='lossless_nodes_and_permissions', null_fields=nulls))
        configure_harness(folder)
        row = (harness.dynamic_job(ds, spec, folder) if spec['track'] == 'edge_update'
               else harness.static_job(ds, spec, folder))
    except Exception as exc:
        row = dict(status='budget_exceeded' if 'budget' in str(exc).lower() else 'failed',
                   error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
    miner = getattr(configure_harness, 'last_miner', None)
    if miner is not None and miner.artifacts:
        harness.save(folder / 'last_successful_trees.json', miner.artifacts)
    row.update(job_id=spec['job_id'], dataset=spec['dataset']['id'], family=spec['dataset']['family'],
               backend=spec['backend'], track=spec['track'], seed=spec['seed'], arm=spec.get('arm'),
               code_sha256=spec['code_sha256'], worker_seconds=perf_counter() - start)
    harness.save(folder / 'result.json', row)


def audit(folder):
    old = json.loads(PREVIOUS.read_text())
    audits = []
    for entry in old['pilot_sources']:
        ds = parse(ROOT / entry['path'], allow_source_repairs=True)
        row = dict(dataset=entry['id'], family=entry['family'], code_sha256=fingerprint(),
                   **audit_schema_preservation(ds.catalogue))
        audits.append(row)
        print(entry['family'], row['status'], row['full_shared_candidates'], row['reference_shared_candidates'], flush=True)
    harness.save(folder / 'schema_preservation.json', audits)


def run(m, folder):
    rows = []
    for n, spec in enumerate(m['jobs'], 1):
        if fingerprint() != m['code_sha256']:
            raise ValueError('code changed; stopped before next timed job')
        job = folder / 'jobs' / spec['job_id']
        file = job / 'result.json'; process_file = job / 'process.json'
        if file.exists() and process_file.exists():
            row = json.loads(file.read_text()); process = json.loads(process_file.read_text())
        else:
            harness.save(job / 'spec.json', spec)
            p = spec['plan']['resources']
            process = run_process([sys.executable, Path(__file__), '--worker', job / 'spec.json'], job,
                                  cwd=ROOT, timeout=p['timeout_seconds_per_job'], memory_gib=p['memory_gib'])
            row = json.loads(file.read_text()) if file.exists() else dict(status=process['status'],
                error='worker produced no result', **{k: spec.get(k) for k in ['backend','track','arm','job_id','seed']},
                family=spec['dataset']['family'], dataset=spec['dataset']['id'])
        if process['status'] != 'completed':
            row['status'] = process['status']
        row['process'] = process
        harness.save(file, row)
        rows.append(row)
        harness.save(folder / 'results.json', rows)
        harness.save(folder / 'progress.json', dict(planned=len(m['jobs']), recorded=len(rows), counts=dict(Counter(r['status'] for r in rows))))
        print(f'{n}/{len(m["jobs"])}', row['family'], row['backend'], row['track'], row['status'], row.get('f1'), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument('--worker', type=Path)
    ap.add_argument('--audit-only', action='store_true')
    ap.add_argument('--freeze-only', action='store_true')
    args = ap.parse_args()
    if args.worker:
        worker(args.worker)
    elif args.audit_only:
        audit(args.output)
    else:
        m = freeze(args.output)
        print('Frozen', len(m['pilot_sources']), 'sources;', len(m['jobs']), 'jobs', flush=True)
        if not args.freeze_only:
            run(m, args.output)
