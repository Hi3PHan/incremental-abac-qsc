"""Isolated, gated specialization pilot. No validation/confirmation phase exists."""
from __future__ import annotations
import argparse
from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict, replace
from datetime import datetime, timezone
import concurrent.futures
import csv
import gzip
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'experiments')]
import run_recovery_study as legacy
from run_revision import Runner, serial, write_json, write_csv, sha_file
from src.incremental import pipeline as pipeline_module
from src.incremental.candidates import generate_candidates
from src.incremental.completion import operational_candidate
from src.incremental.pipeline import IncrementalExperiment
from src.incremental.policy import PolicyRule, SemanticCache
from src.incremental.review import ReviewResult
from src.incremental.replay import ReplayScenario, tape_hash
from src.incremental.survival import restricted_mean
from completion_analysis import audit_operational, aggregate

RC = 'efficient_simplified_generalize_compact'
M0 = {'university': 'seed_partition', 'workforce': RC, 'edocument': RC}
DOMAINS = ['workforce', 'edocument']
STRATEGIES = ['tail', 'diverse', 'random']
PROFILES = ['M0', 'P-all', 'S']
LEGACY_CONFIG = legacy.study_config
TRACE = True
LAST = None
CAPTURE = None
ORIGINAL_RUN = IncrementalExperiment.run


def config(dataset, profile, diagnostics=False):
    method = M0[dataset] if profile in PROFILES else profile
    c = LEGACY_CONFIG(dataset, method, diagnostics)
    candidate = c.candidate
    if profile == 'P-all': candidate = replace(candidate, partition_seed_mode='all')
    if profile == 'S': candidate = replace(candidate, direct_specialization=True)
    return replace(c, candidate=candidate, completion_trace=TRACE)


legacy.study_config = config


def run_and_remember(self):
    global LAST
    LAST = self
    return ORIGINAL_RUN(self)


IncrementalExperiment.run = run_and_remember


def now(): return datetime.now(timezone.utc).isoformat()
def stable(x): return legacy.stable_hash(x)


def write_gz(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, sort_keys=True, default=serial).encode()
    temporary = path.with_suffix(path.suffix+'.tmp')
    with gzip.GzipFile(filename=str(temporary), mode='wb', mtime=0) as stream:
        stream.write(payload)
    temporary.replace(path)


def read_gz(path):
    with gzip.open(path, 'rt') as stream: return json.load(stream)


def capture_generator(*args, **kwargs):
    pool = generate_candidates(*args, **kwargs)
    started = time.perf_counter()
    # No truth fields or evaluation objects enter a discovery snapshot.
    idx, store, users, objects, policy, records = args[:6]
    safe_records = [replace(r, ground_truth_label=None) for r in records]
    CAPTURE.append(dict(batch=kwargs['current_batch'], index=deepcopy(idx),
        graph=deepcopy(store), users=users, objects=objects, policy=deepcopy(policy),
        records=deepcopy(safe_records), candidate_config=kwargs['config'],
        baseline_pool=deepcopy(pool), baseline_diagnostics=deepcopy(kwargs.get('diagnostics') or {}),
        capture_seconds=time.perf_counter()-started))
    return pool


def observable_snapshot(s):
    return dict(batch=s['batch'], policy=[asdict(r) for r in s['policy']],
        records=[{k:v for k,v in asdict(r).items() if k!='ground_truth_label'} for r in s['records']],
        bicliques={a:[dict(users=sorted(b.users), resources=sorted(b.resources))
                      for b in sorted(bs, key=lambda b: (tuple(sorted(b.users)),tuple(sorted(b.resources))))]
                    for a,bs in sorted(s['index'].items())},
        graphs={a:dict(nodes=[(n,dict(d)) for n,d in sorted(g.nodes(data=True))],
                       edges=[(u,v,dict(d)) for u,v,d in sorted(g.edges(data=True))])
                for a,g in sorted(s['graph'].graphs.items())})


def reference(experiment):
    return dict(users=experiment.scenario.users, objects=experiment.scenario.objects,
        initial_policy=[asdict(r) for r in experiment.scenario.initial_policy()],
        ground_truth=[[asdict(r) for r in experiment.scenario.ground_truth_rules(b)]
                      for b in range(experiment.scenario.config.total_batches)],
        targets=[dict(target_id=t['target_id'], activation=t['injection_batch'], delta=sorted(t['semantics']))
                 for t in experiment.holdout_targets])


def replay_review(frames):
    def recorded(candidates, current_rules, *_evaluation_unused, **_options):
        b = CAPTURE[-1]['batch']
        frame = frames[b]
        by_id = {c.candidate_id:c for c in candidates}
        assert set(frame['review_order']) <= by_id.keys(), ('historical candidate missing', b)
        approved = []; rejected = []
        for identity in frame['review_order']:
            c = by_id[identity]; outcome = frame['outcomes'][identity]
            if outcome == 'approved':
                current_rules.append(replace(c.rule, rule_id='accepted:'+identity, source='accepted'))
                approved.append(c)
            else:
                assert outcome in {'over_granting','redundant_rejected'}
                rejected.append(c)
        return ReviewResult(len(frame['review_order']), tuple(approved), tuple(rejected),
                            dict(frame['outcomes']), tuple(frame['review_order']))
    return recorded


def evaluate_snapshots(snapshots, experiment, folder, dataset, seed, strategy):
    """Post-run evaluator. Only this function joins hidden target/truth labels."""
    inputs = dict(users=experiment.scenario.users, objects=experiment.scenario.objects,
                  frames=[observable_snapshot(s) for s in snapshots])
    write_gz(folder/'snapshot_input.json.gz', inputs)
    reference_path = folder/'evaluation_reference.json.gz'
    write_gz(reference_path, reference(experiment))
    rows = []; ledgers = []; pool_export = []
    for s in snapshots:
        cache = SemanticCache(); b = s['batch']
        before = cache.policy(s['policy'], s['users'], s['objects'])
        truth = cache.policy(experiment.scenario.ground_truth_rules(b), s['users'], s['objects'])
        target_delta = set().union(*(t['semantics'] for t in experiment.holdout_targets
                                     if t['injection_batch'] <= b)) if experiment.holdout_targets else set()
        residual = target_delta-before
        pools = {}; diags = {}; costs = {}
        for profile in PROFILES:
            if profile == 'M0':
                pools[profile] = s['baseline_pool']; diags[profile] = s['baseline_diagnostics']
                costs[profile] = dict(note='Actual baseline discovery reused; not an independent evaluation')
                continue
            cfg = s['candidate_config']
            cfg = replace(cfg, partition_seed_mode='all') if profile=='P-all' else replace(cfg, direct_specialization=True)
            pcache = SemanticCache(); diag = {}; started = time.perf_counter()
            pools[profile] = generate_candidates(s['index'], s['graph'], s['users'], s['objects'],
                s['policy'], s['records'], current_batch=b, config=cfg, semantic_cache=pcache, diagnostics=diag)
            costs[profile] = dict(diagnostic_generator_seconds=time.perf_counter()-started,
                                  semantic_cache=pcache.info())
            diags[profile] = diag
        covers = {}; valid_rules = {}
        for profile, pool in pools.items():
            covered = set(); valid = []; semantic_keys = set()
            for c in pool:
                sem = cache.rule(c.rule, s['users'], s['objects']); new = sem-before
                signature = stable(sorted(sem)); semantic_keys.add(signature)
                risk = len(new-{r.request.permission for r in s['records']})/len(new) if new else 1.
                if new and new <= truth and risk <= config(dataset, 'M0').max_expansion_risk:
                    covered |= new & residual
                    valid.append((c, signature, new))
            covers[profile] = covered; valid_rules[profile] = valid
            rows.append(dict(dataset=dataset, seed=seed, strategy=strategy, batch=b, profile=profile,
                residual_permissions=len(residual), correct_pool_rights=len(covered),
                correct_pool_coverage=len(covered)/len(residual) if residual else None,
                candidate_count=len(pool), unique_semantics=len(semantic_keys), valid_candidates=len(valid),
                generation_semantic_requests=diags[profile].get('specialization_semantic_requests',0),
                specialization_proposals=diags[profile].get('specialization_proposals',0),
                specialization_retained=diags[profile].get('specialization_retained',0),
                partition_proposals=diags[profile].get('partition_seed_proposals',0)))
            assert diags[profile].get('specialization_proposals',0) <= 128
            assert diags[profile].get('partition_seed_proposals',0) <= 128
        extra = covers['S']-(covers['M0']|covers['P-all'])
        witnesses = []
        for c, signature, new in valid_rules['S']:
            added = extra & new
            if added:
                witnesses.append(dict(candidate_id=c.candidate_id, semantics_sha256=signature,
                    rule=asdict(c.rule), extra_residual_permissions=sorted(added),
                    ancestry=diags['S'].get('ancestry',{}).get(c.candidate_id)))
        ledgers.append(dict(dataset=dataset,seed=seed,strategy=strategy,batch=b,
            extra_residual_permissions=sorted(extra),witnesses=witnesses))
        for row in rows[-3:]: row['S_exclusive_rights']=len(extra)
        pool_export.append(dict(batch=b, profiles={p:dict(candidates=[operational_candidate(c) for c in pools[p]],
                            generation=diags[p], diagnostic_cost=costs[p]) for p in PROFILES}))
    write_csv(folder/'snapshot_comparison.csv', rows)
    write_gz(folder/'snapshot_pools.json.gz', pool_export)
    write_gz(folder/'new_rights_ledger.json.gz', ledgers)
    return dict(dataset=dataset,seed=seed,strategy=strategy,folder=str(folder),rows=rows,
                snapshots=len(snapshots),generator_cells=3*len(snapshots),
                extra_right_occurrences=sum(len(x['extra_residual_permissions']) for x in ledgers),
                artifacts={p.name:sha_file(p) for p in folder.iterdir() if p.is_file()})


def historical_group(task):
    output, manifest, oldroot, oldrow = task
    global CAPTURE
    output=Path(output);oldroot=Path(oldroot)
    ds, seed, strategy = oldrow['dataset'],oldrow['seed'],oldrow['strategy']
    folder=output/'snapshots'/'historical'/f'{ds}_{seed}_{strategy}'
    result_path=folder/'summary.json'
    if result_path.exists():
        saved=json.loads(result_path.read_text())
        assert saved['source_sha256']==manifest['source_sha256']
        assert all(sha_file(folder/name)==digest for name,digest in saved['artifacts'].items())
        return saved
    runner=Runner(output,manifest);source,tape,_=runner.source(ds,seed,960,2,strategy)
    assert tape_hash(tape)==oldrow['request_sha256']
    historical_folder=oldroot/oldrow['folder']
    frames=read_gz(historical_folder/'operational_trace.json.gz')
    cfg=config(ds,'M0');experiment=IncrementalExperiment(ReplayScenario(source,tape,120),cfg)
    CAPTURE=[]; prior_generate=pipeline_module.generate_candidates;prior_review=pipeline_module.oracle_review
    pipeline_module.generate_candidates=capture_generator
    pipeline_module.oracle_review=replay_review(frames)
    try: result=experiment.run()
    finally:
        pipeline_module.generate_candidates=prior_generate;pipeline_module.oracle_review=prior_review
    policies=[[asdict(r) for r in policy] for policy in result.policy_snapshots]
    assert stable(policies)==stable(json.loads((historical_folder/'batch_policies.json').read_text())), ('policy replay mismatch',ds,seed,strategy)
    for b,(actual,expected) in enumerate(zip(experiment.completion_frames,frames)):
        for key in ['active','promoted','graph_permissions','candidates','review_order','outcomes']:
            assert stable(actual[key])==stable(expected[key]), ('trace replay mismatch',ds,seed,strategy,b,key)
    for key in ['heldout_recovery_rate','target_coverage_micro','total_reviewed','total_approved','final_policy_wsc']:
        assert result.summary[key]==oldrow[key], ('metric replay mismatch',key)
    write_json(folder/'replay_audit.json',dict(status='passed',batch_policies_exact=True,
        operational_candidates_and_review_exact=True,feedback_replayed=sum(len(f['review_order']) for f in frames),
        new_feedback_queries=0,historical_summary_sha256=sha_file(historical_folder/'summary.json')))
    evaluated=evaluate_snapshots(CAPTURE,experiment,folder,ds,seed,strategy)
    evaluated.update(source_sha256=manifest['source_sha256'],replayed_feedback_only=True)
    write_json(result_path,evaluated)
    print('SNAPSHOT',ds,seed,strategy,'extra rights',evaluated['extra_right_occurrences'],flush=True)
    return evaluated


def parallel(function,tasks,workers):
    results=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('fork')) as pool:
        remaining=iter(tasks)
        jobs=set()
        for _ in range(workers):
            task=next(remaining,None)
            if task is not None:jobs.add(pool.submit(function,task))
        while jobs:
            done,_=concurrent.futures.wait(jobs,return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done:
                jobs.remove(future)
                results.append(future.result())
                task=next(remaining,None)
                if task is not None:jobs.add(pool.submit(function,task))
    return results


def snapshot_summary(groups):
    rows=[r for g in groups for r in g['rows']]
    streams=defaultdict(list)
    for r in rows:
        if r['correct_pool_coverage'] is not None:
            streams[r['dataset'],r['seed'],r['strategy'],r['profile']].append(r['correct_pool_coverage'])
    seeds=defaultdict(list)
    for (ds,seed,st,p),values in streams.items(): seeds[ds,seed,p].append(statistics.mean(values))
    seed_rows=[dict(dataset=ds,seed=seed,profile=p,correct_pool_coverage=statistics.mean(values))
               for (ds,seed,p),values in sorted(seeds.items())]
    summary=[]
    for ds in DOMAINS:
        by={p:[r['correct_pool_coverage'] for r in seed_rows if r['dataset']==ds and r['profile']==p] for p in PROFILES}
        exclusive_seeds=sorted({g['seed'] for g in groups if g['dataset']==ds and g['extra_right_occurrences']>0})
        means={p:statistics.mean(v) if v else None for p,v in by.items()}
        summary.append(dict(dataset=ds,exclusive_seeds=exclusive_seeds,means=means,
            delta_S_Pall=(means['S']-means['P-all']) if means['S'] is not None else None,
            extra_right_occurrences=sum(g['extra_right_occurrences'] for g in groups if g['dataset']==ds)))
    ed=next(x for x in summary if x['dataset']=='edocument')
    passed=len(ed['exclusive_seeds'])>=2 and ed['delta_S_Pall'] is not None and ed['delta_S_Pall']>1e-12
    return dict(status='passed' if passed else 'stopped_at_gate',gate_passed=passed,
        criterion='eDocument exclusive useful rights in >=2 historical seeds AND mean correct-pool coverage S>P-all',
        datasets=summary,snapshots=sum(g['snapshots'] for g in groups),generator_cells=sum(g['generator_cells'] for g in groups),
        aggregation='Mean nonempty-residual batches within stream, mean strategies within seed, mean seeds; exclusive counts remain permission×snapshot occurrences',
        seed_metrics=seed_rows)


def preflight_case(task):
    output,m,case=task
    ds,seed,st,method=case['summary']['dataset'],case['summary']['seed'],case['summary']['strategy'],case['summary']['method']
    study=legacy.Study(Path(output),m)
    row=study.run('baseline_regression',ds,seed,method,strategy=st,timeout=300)
    assert row['status']=='completed',row
    keys=['heldout_recovery_rate','target_coverage_macro','target_coverage_micro','final_policy_wsc','total_reviewed','total_approved']
    assert all(row[k]==case['summary'][k] for k in keys),(ds,seed,st,method)
    assert json.loads((Path(output)/row['folder']/'batch_policies.json').read_text())==case['batch_policies']
    return dict(dataset=ds,seed=seed,strategy=st,method=method,status='passed',folder=row['folder'])


def global_group(task):
    output,m,ds,strategy=task;study=legacy.Study(Path(output),m);checks=[]
    for profile in ['M0','P-all','S','selected']:
        a=study.run('local_verification',ds,31001,profile,strategy=strategy,maintenance='local',timeout=300)
        b=study.run('global_verification',ds,31001,profile,strategy=strategy,maintenance='global_recompute',timeout=300)
        assert a['status']==b['status']=='completed'
        policies=lambda row:json.loads((Path(output)/row['folder']/'batch_policies.json').read_text())
        assert policies(a)==policies(b),(ds,strategy,profile)
        for key in ['heldout_recovery_rate','target_coverage_micro','total_reviewed','total_approved']:
            assert a[key]==b[key]
        checks.append(dict(dataset=ds,strategy=strategy,profile=profile,all_batch_policies_exact=True))
    return checks


def preflight(output,m,workers):
    with (output/'unit_tests.log').open('w') as log:
        test=subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-v'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    assert test.returncode==0, 'Unit tests failed; read unit_tests.log'
    fixture=read_gz(ROOT.parent/'fixtures/regression.json.gz')
    checks=parallel(preflight_case,[(str(output),m,c) for c in fixture['cases']],workers)
    logical={(ds,seed,st,p) for ds in M0 for seed in [601,602] for st in STRATEGIES for p in ['M0','selected',RC]}
    physical_keys={(x['dataset'],x['seed'],x['strategy'],x['method']) for x in checks}
    for ds,seed,st,p in logical:
        assert (ds,seed,st,M0[ds] if p=='M0' else p) in physical_keys
    write_json(output/'regression_audit.json',dict(status='passed',logical_pairs=len(logical),physical_runs=len(checks),checks=checks))
    global_checks=sum(parallel(global_group,[(str(output),m,ds,st) for ds in M0 for st in STRATEGIES],workers),[])
    assert len(global_checks)==36
    write_json(output/'local_global_verification.json',dict(status='passed',pairs=36,checks=global_checks,
        scope='Seen seed31001; M0/P-all/S/selected, three domains×three strategies; not fresh pilot observations'))
    print('PREFLIGHT PASSED',len(logical),'baseline pairs and',len(global_checks),'local/global pairs',flush=True)


def reserve_seeds(workspace,output):
    path=output/'seed_registry.json'
    if path.exists(): return json.loads(path.read_text())
    used=set();scanned=[];errors=[]
    def extract(value,key=''):
        if isinstance(value,dict):
            for k,v in value.items():extract(v,str(k))
        elif isinstance(value,list):
            for item in value:extract(item,key)
        elif 'seed' in key.lower() and isinstance(value,int) and not isinstance(value,bool):used.add(value)
    import re
    for root in [workspace/'reviews',workspace/'policy-mining-ewm-ahp/outputs',workspace/'policy-mining-ewm-ahp/docs']:
        for here,dirs,files in os.walk(root):
            dirs[:]=[d for d in dirs if d not in {'.git','node_modules','__pycache__','source_snapshots','source','datasets','.research-venv','.venv'}]
            if Path(here)==output or output in Path(here).parents:dirs[:]=[];continue
            for name in files:
                used.update(map(int,re.findall(r'(?:_s|seed[_-])(\d+)',name)))
                p=Path(here)/name
                try:
                    if name=='run_inventory.csv':
                        for row in csv.DictReader(p.open()):
                            if row.get('seed'):used.add(int(row['seed']))
                        scanned.append(str(p.relative_to(workspace)))
                    elif name.endswith('.json') and (name=='summary.json' or any(k in name.lower() for k in ['manifest','protocol','registry','selection','split','plan','completion'])) and p.stat().st_size<=8_000_000:
                        extract(json.loads(p.read_text()));scanned.append(str(p.relative_to(workspace)))
                except (ValueError,OSError,csv.Error) as error:errors.append((str(p),str(error)))
    assert not errors,errors[:5]
    chosen=[];candidate=31017
    while len(chosen)<6:
        if candidate not in used:chosen.append(candidate)
        candidate+=1
    result=dict(created_at_utc=now(),pilot_seeds=chosen,used_seeds=sorted(used),scanned_files=scanned,
                registry_hash=stable(dict(used=sorted(used),files=sorted(scanned))),new_logs_generated=False)
    write_json(path,result);return result


def quality_group(task):
    output,m,ds,seed,strategy=task
    global CAPTURE, LAST
    output=Path(output);study=legacy.Study(output,m);results=[];snapshots=None
    for profile in (PROFILES if ds in DOMAINS else ['M0']):
        LAST=None
        CAPTURE=[];original=pipeline_module.generate_candidates
        if profile=='M0' and ds in DOMAINS:pipeline_module.generate_candidates=capture_generator
        try:row=study.run('pilot',ds,seed,profile,strategy=strategy,timeout=300)
        finally:pipeline_module.generate_candidates=original
        assert row['status']=='completed',row
        folder=output/row['folder']
        if LAST is not None and CAPTURE:
            snapshots=evaluate_snapshots(CAPTURE,LAST,folder/'common_snapshot',ds,seed,strategy)
        elif profile=='M0' and ds in DOMAINS:
            saved=folder/'common_snapshot'/'summary.json'
            if saved.exists():snapshots=json.loads(saved.read_text())
            else:raise RuntimeError('Incomplete checkpoint: M0 snapshot sidecar missing')
        if snapshots is not None and profile=='M0':write_json(folder/'common_snapshot'/'summary.json',snapshots)
        if not (folder/'evaluation_reference.json.gz').exists():
            assert LAST is not None
            write_gz(folder/'evaluation_reference.json.gz',reference(LAST))
        row['artifact_hashes']={p.name:sha_file(p) for p in folder.iterdir() if p.is_file() and p.name not in {'summary.json','failure.json'}}
        write_json(folder/'summary.json',row)
        audit=audit_operational(output,row)
        targets=list(csv.DictReader((folder/'targets.csv').open()))
        row.update(profile=profile,_output=str(output),rmst_h3=restricted_mean([dict(duration=int(t['duration']),event=int(t['event'])) for t in targets],3) if targets else None,
                   review_precision=row['total_approved']/row['total_reviewed'] if row['total_reviewed'] else None)
        results.append(row)
    return dict(rows=results,snapshots=snapshots)


def paired(seed_rows):
    import numpy as np
    result=[]
    for ds in DOMAINS:
        for against in ['M0','P-all']:
            for metric in ['heldout_recovery_rate','target_coverage_micro','review_precision','rmst_h3','final_policy_wsc']:
                a={r['seed']:r[metric] for r in seed_rows if r['dataset']==ds and r['profile']=='S'}
                b={r['seed']:r[metric] for r in seed_rows if r['dataset']==ds and r['profile']==against}
                delta=[a[s]-b[s] for s in sorted(a) if a[s] is not None and b[s] is not None]
                if not delta:continue
                rng=np.random.default_rng(42);arr=np.array(delta)
                samples=arr[rng.integers(0,len(arr),size=(10000,len(arr)))].mean(axis=1)
                result.append(dict(dataset=ds,profile='S',against=against,metric=metric,delta=float(arr.mean()),
                    ci_low=float(np.quantile(samples,.025)),ci_high=float(np.quantile(samples,.975)),
                    positive=sum(x>1e-12 for x in delta),negative=sum(x<-1e-12 for x in delta),ties=sum(abs(x)<=1e-12 for x in delta),
                    seeds=len(delta),interpretation='Exploratory paired seed bootstrap; not confirmation'))
    return result


def pilot(output,m,registry,workers):
    gate=json.loads((output/'historical_snapshot_audit.json').read_text())
    if not gate['gate_passed']:
        write_json(output/'pilot_skipped.json',dict(reason='Historical capability gate not passed',new_seed_streams_generated=0,quality_cells=0));return
    plan=[(str(output),m,ds,seed,st) for ds in M0 for seed in registry['pilot_seeds'] for st in STRATEGIES]
    write_json(output/'plans/pilot.json',dict(created_at_utc=now(),source_sha256=m['source_sha256'],
        configurations=[dict(dataset=ds,seed=seed,strategy=st,profiles=PROFILES if ds in DOMAINS else ['M0']) for _,_,ds,seed,st in plan],
        logical_cells=126,events=960,batch=120,K=10,holdouts_requested=2))
    groups=parallel(quality_group,plan,workers)
    rows=[r for g in groups for r in g['rows']];assert len(rows)==126
    snapshots=[g['snapshots'] for g in groups if g['snapshots'] is not None]
    snapshot_audit=snapshot_summary(snapshots);write_json(output/'fresh_snapshot_audit.json',snapshot_audit)
    seed_rows,summary=aggregate(rows)
    write_csv(output/'pilot_seed_metrics.csv',seed_rows);write_csv(output/'pilot_summary.csv',summary)
    write_csv(output/'paired_confidence_intervals.csv',paired(seed_rows))
    all_losses=[]
    for ds in DOMAINS:
        lookup={(r['seed'],r['strategy'],r['profile']):r for r in rows if r['dataset']==ds}
        for seed in registry['pilot_seeds']:
            for st in STRATEGIES:
                for against in ['M0','P-all']:
                    for metric in ['heldout_recovery_rate','target_coverage_micro','review_precision','rmst_h3','final_policy_wsc']:
                        a,b=lookup[seed,st,'S'][metric],lookup[seed,st,against][metric]
                        if a is None or b is None:continue
                        all_losses.append(dict(dataset=ds,seed=seed,strategy=st,against=against,metric=metric,delta=a-b,
                            adverse=(a>b+1e-12 if metric in {'rmst_h3','final_policy_wsc'} else a<b-1e-12)))
    write_csv(output/'all_regressions.csv',all_losses)
    by={(r['dataset'],r['profile']):r for r in summary};ed=by['edocument','S']
    recovery_win=any(ed[k] is not None and all(by['edocument',p][k] is not None and ed[k]>by['edocument',p][k]+1e-12 for p in ['M0','P-all'])
                     for k in ['heldout_recovery_rate','target_coverage_micro'])
    no_mean_loss=all(by[ds,'S'][k] is not None and by[ds,'M0'][k] is not None and by[ds,'S'][k]>=by[ds,'M0'][k]-1e-12 for ds in DOMAINS
                     for k in ['review_precision','heldout_recovery_rate','target_coverage_micro'])
    exclusive=next(x for x in snapshot_audit['datasets'] if x['dataset']=='edocument')['exclusive_seeds']
    positive=len(exclusive)>=4 and recovery_win and no_mean_loss
    write_json(output/'pilot_audit.json',dict(status='completed',logical_quality_cells=126,source_sha256=m['source_sha256'],
        capability_in_at_least_four_fresh_seeds=len(exclusive)>=4,recovery_beats_both=recovery_win,no_primary_mean_loss=no_mean_loss,
        quality_positive=positive,default_changed=False,workflow_changed=False))
    write_json(output/'pilot_index.json',dict(rows=rows,source_sha256=m['source_sha256']))


def timing(output,m,registry):
    audit_path=output/'pilot_audit.json'
    if not audit_path.exists() or not json.loads(audit_path.read_text())['quality_positive']:
        write_json(output/'timing_skipped.json',dict(reason='No qualifying pilot quality gain',measurements=0));return
    global TRACE
    TRACE=False;study=legacy.Study(output,m);measurements=[]
    schedule=[(ds,seed) for ds in DOMAINS for seed in registry['pilot_seeds'][:3]]
    rng=random.Random(42)
    for ds,seed in schedule:
        methods=PROFILES[:];rng.shuffle(methods)
        for method in methods:
            row=study.run('timing_warmup',ds,seed,method,strategy='tail',timeout=300)
            assert row['status']=='completed'
        for repetition in range(7):
            methods=PROFILES[:];rng.shuffle(methods)
            for method in methods:
                row=study.run('timing',ds,seed,method,strategy='tail',repetition=repetition,timeout=300)
                assert row['status']=='completed'
                reference_row=next(r for r in json.loads((output/'pilot_index.json').read_text())['rows']
                                   if (r['dataset'],r['seed'],r['strategy'],r['profile'])==(ds,seed,'tail',method))
                assert json.loads((output/row['folder']/'batch_policies.json').read_text())==json.loads((output/reference_row['folder']/'batch_policies.json').read_text())
                measurements.append(row)
    assert len(measurements)==126
    write_json(output/'timing_index.json',dict(rows=measurements,warmups=18,repeats=7,serial=True,trace=False,
        note='Independent serial tail panel on three pilot seeds; no joint quality/runtime Pareto'))
    TRACE=True


def protect_inputs(workspace, output):
    path=output/'protected_inputs.json'
    if path.exists():return
    project=workspace/'policy-mining-ewm-ahp'
    files=[p for part in ['src','tests','experiments'] for p in (project/part).rglob('*')
           if p.is_file() and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts
           and p.name!='run_log_specialization_pilot.py']
    oldroot=workspace/'reviews/log-completion-20261027'
    files += [p for p in oldroot.iterdir() if p.is_file()]
    files += [Path('/home/hi3phan/Downloads/Incremental Attribute-Based Access Control Policy.docx'),
              project/'docs/figures/log-workflow-publication-20261026/ABAC_Log_Workflow_Publication.drawio']
    write_json(path,dict(recorded_at_utc=now(),files={str(p):sha_file(p) for p in files if p.exists()},
        unavailable=[str(p) for p in files if not p.exists()]))


def report(output,m,registry,workspace):
    gate=json.loads((output/'historical_snapshot_audit.json').read_text())
    lines=['# Đánh giá pilot specialization — log completion','',
        '**Trạng thái:** pilot đã kết thúc; workflow và mặc định M0 giữ nguyên. Không chạy validation/confirmation.','',
        '## Khả năng sinh candidate trên cùng snapshot','',
        '| Domain | M0 correct-pool | P-all | S | Δ S−P-all | Seed có quyền mới ngoài cả hai |',
        '|---|---:|---:|---:|---:|---|']
    for row in gate['datasets']:
        v=row['means'];fmt=lambda x:'NA' if x is None else f'{100*x:.3f}%'
        lines.append(f"| {row['dataset']} | {fmt(v['M0'])} | {fmt(v['P-all'])} | {fmt(v['S'])} | {100*row['delta_S_Pall']:.3f} pp | {row['exclusive_seeds']} |")
    lines += ['',f"Đã đối chiếu {gate['snapshots']} snapshot / {gate['generator_cells']} ô generator. Mean batch có residual trong stream → strategy trong seed → seed. Không coi batch là mẫu độc lập.",
        '', 'Validity dùng chuẩn tại batch sinh candidate; nhãn chỉ ghép sau mining. Quyền mới phải nằm ngoài union correct-pool M0/P-all, không chỉ khác biểu thức.',
        '', 'M0 phát lại phản hồi lịch sử, không hỏi reviewer mới. Audit yêu cầu khớp policy từng batch, candidate features, review order và outcomes.', '']
    pilot_path=output/'pilot_audit.json'
    if not gate['gate_passed']:
        extra=sum(x['extra_right_occurrences'] for x in gate['datasets'])
        verdict='Không mở rộng khả năng trên panel đã thử' if extra==0 else 'Có mở rộng cục bộ nhưng chưa qua cửa đi tiếp'
        lines += ['## Kết luận', '', '**'+verdict+'**.', '',
            'Chặng A không đạt tiêu chí khóa trước: eDocument có quyền đúng mới ở ít nhất hai seed và mean correct-pool S vượt P-all. Dừng tại đây theo protocol.',
            '', '**Chặng B và C không chạy.** Recovery, precision và runtime của S trên seed mới chưa được đo; không điền0 hoặc suy ra rằng chúng không thay đổi.',
            '',f"Sáu seed đã dành trước: {registry['pilot_seeds']}; chưa sinh log của chúng. Không đổi seed/domain/tham số để cứu kết quả."]
        status='stopped_at_historical_capability_gate'
    else:
        audit=json.loads(pilot_path.read_text());status='pilot_complete'
        lines+=['## Chất lượng trên seed mới','',
            '| Domain | Profile | Full | Permission | RP | Approved/reviewed | RMST H=3 | WSC |',
            '|---|---|---:|---:|---:|---:|---:|---:|']
        for r in csv.DictReader((output/'pilot_summary.csv').open()):
            fmt=lambda k:'NA' if r[k] in ('',None) else f'{100*float(r[k]):.3f}%'
            lines.append(f"| {r['dataset']} | {r['profile']} | {fmt('heldout_recovery_rate')} | {fmt('target_coverage_micro')} | {fmt('review_precision')} | {r['pooled_approved']}/{r['pooled_reviewed']} | {float(r['rmst_h3']):.3f} | {float(r['final_policy_wsc']):.2f} |")
        lines += ['', 'Tỷ lệ là mean strategy→seed, approved/reviewed là counts gộp. CI ghép cặp theo6 seed chỉ mang tính thăm dò; tất cả loss ở all_regressions.csv.', '',
            '## Kết luận','', '**'+('Đáng xem xét xác nhận độc lập' if audit['quality_positive'] else 'Mở rộng pool nhưng chưa đạt điều kiện cải thiện thực tế')+'**.',
            '', 'Không tự đổi workflow. RMST, chi phí và regressions phải đọc cùng gain; pilot không chứng minh dominance thống kê.', '',
            'Timing serial có panel riêng nếu quality gate đạt; không ghép dev-tail timing với quality toàn cohort.']
    ledgers=[]
    for path in sorted((output/'snapshots/historical').glob('*/new_rights_ledger.json.gz')):
        ledgers.extend(x for x in read_gz(path) if x['extra_residual_permissions'])
    write_gz(output/'new_rights_evidence.json.gz',ledgers)
    lines += ['', '## Quyền mới và cơ chế cụ thể', '']
    if not ledgers:
        lines += ['Không có quyền residual nào được candidate đúng của S phủ thêm ngoài cả M0 và P-all trên panel snapshot lịch sử.']
    else:
        lines += ['Các ví dụ dưới đây là quyền mới có thể được khám phá trong pool, chưa phải quyền đã được reviewer phê duyệt thêm:','']
        for item in ledgers[:5]:
            witnesses=item['witnesses'];witness=witnesses[0];ancestry=witness.get('ancestry') or {}
            lines.append(f"- {item['dataset']}, seed{item['seed']}, {item['strategy']}, batch{item['batch']}: "
                f"{len(item['extra_residual_permissions'])} quyền mới; ví dụ {item['extra_residual_permissions'][:3]}. "
                f"Child {witness['candidate_id']} thêm {ancestry.get('side')}:{ancestry.get('attribute')}={ancestry.get('value')} "
                f"vào parent {ancestry.get('parent')}; full ledger lưu mọi witness và Sem fingerprint.")
    lines += ['', '## Bằng chứng và giới hạn','',
        '- [Protocol](pilot_protocol.json), [seed registry](seed_registry.json), [audit snapshot](historical_snapshot_audit.json).',
        '- [Quyền mới và ancestry](new_rights_evidence.json.gz), [index snapshot](historical_snapshot_index.json).',
        '- [Baseline54 ô](regression_audit.json), [local/global36 cặp](local_global_verification.json), [unit tests](unit_tests.log).',
        '', 'Catalogue/domain cố định, log mô phỏng và perfect reviewer; kết quả không chứng minh cho production logs, entity mới hoặc reviewer người.',
        '', 'S thêm một predicate, không mở ngôn ngữ rule mới. Khác biệt là các Sem tìm được dưới bounded search. Chi phí pool bổ sung phải được hạch toán, không gọi là gain miễn phí cùng compute.']
    (output/'BAO_CAO_PILOT.md').write_text('\n'.join(lines)+'\n')
    baseline=json.loads((ROOT.parent/'BASELINE.json').read_text())
    origin=workspace/baseline['origin']
    assert all(sha_file(origin/name)==digest for name,digest in baseline['files'].items()), 'Historical implementation changed'
    protected=json.loads((output/'protected_inputs.json').read_text())
    assert all(sha_file(Path(name))==digest for name,digest in protected['files'].items()),'Protected shared/historical artifact changed'
    artifact_files=[p for p in output.rglob('*') if p.is_file() and p.name not in {'artifact_inventory.json','completion.json'}
                    and '.baseline_workspace' not in p.parts]
    write_json(output/'artifact_inventory.json',dict(files={str(p.relative_to(output)):sha_file(p) for p in artifact_files}))
    write_json(output/'delivery_audit.json',dict(status='passed',protected_files=len(protected['files']),
        historical_source_files=len(baseline['files']),scientific_source_matches_lock=True,
        historical_artifacts_unchanged=True,shared_code_and_workflow_unchanged=True,
        artifacts_in_inventory=len(artifact_files),quality_stage_executed=pilot_path.exists(),
        new_quality_cells=126 if pilot_path.exists() else 0))
    write_json(output/'completion.json',dict(status=status,completed_at_utc=now(),source_sha256=m['source_sha256'],
        historical_gate_passed=gate['gate_passed'],new_quality_cells=126 if pilot_path.exists() else 0,
        defaults_changed=False,workflow_changed=False,historical_source_unchanged=True,
        validation_run=False,confirmation_run=False,report_sha256=sha_file(output/'BAO_CAO_PILOT.md')))
    print('PILOT COMPLETE:',status,flush=True)


def protocol(output,m,registry,workspace):
    path=output/'pilot_protocol.json'
    payload=dict(recorded_at_utc=now(),status='locked_before_snapshot_evaluation',source_sha256=m['source_sha256'],
        seed_registry_hash=registry['registry_hash'],pilot_seeds=registry['pilot_seeds'],historical_seeds=list(range(31001,31007)),
        domains=DOMAINS,strategies=STRATEGIES,profiles=PROFILES,university='M0 regression only',
        events=960,batch=120,K=10,holdouts_requested=2,weighting='ahp',
        specialization=dict(max_per_source=8,max_per_batch=128,min_distinct_subjects=2,one_absent_attribute=True,
            recursive=False,order='Canonical source, parent complexity then canonical; round robin sources and parents; options lexical side/name/value',
            evidence='Unique original promoted events in child NewAllow; no parent evidence inheritance'),
        snapshot_gate='eDocument useful S-only rights in >=2 seeds AND mean correct-pool coverage S>P-all',
        fresh_gate='S-only rights in >=4 seeds; eDocument full OR permission mean beats both; RP/full/permission mean nondecreasing vs M0 for each tested domain',
        aggregation='Mean nonempty-residual batches per stream then equal strategies per seed then equal seeds',
        budgets=dict(historical_snapshots=288,historical_generator_cells=864,fresh_quality_cells=126,fresh_generator_cells=864,
                     serial_timing_warmups=18,serial_timing_measurements=126),
        defaults_changed=False,workflow_changed=False,confirmation=False,
        configurations={ds:{p:asdict(config(ds,p)) for p in (PROFILES if ds in DOMAINS else ['M0'])} for ds in M0})
    if path.exists():
        old=json.loads(path.read_text());assert old['source_sha256']==m['source_sha256'],'Source changed after pilot lock'
        for key in payload:
            if key not in {'recorded_at_utc'}:assert stable(old[key])==stable(payload[key]),('Pilot protocol changed',key)
    else:write_json(path,payload)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=['all','preflight','snapshot','pilot','timing','report'],default='all')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workspace',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args();output=args.output.resolve();workspace=args.workspace.resolve()
    assert os.environ.get('PYTHONHASHSEED')=='0','Set PYTHONHASHSEED=0'
    output.mkdir(parents=True,exist_ok=True)
    protect_inputs(workspace,output)
    registry=reserve_seeds(workspace,output)
    m=legacy.manifest(output)
    m.update(protocol='log-specialization-pilot-v1',dev_seeds=registry['pilot_seeds'],
             confirmation_seeds=[],test_seeds=[],historical_snapshot_seeds=list(range(31001,31007)),
             cohort_note='Pilot only; University M0 controls. No validation or confirmation.')
    write_json(output/'manifest.json',m)
    write_json(output/'manifests'/(m['source_sha256']+'.json'),m)
    protocol(output,m,registry,workspace)
    phases=['preflight','snapshot','pilot','timing','report'] if args.phase=='all' else [args.phase]
    for phase in phases:
        if phase=='preflight':preflight(output,m,args.workers)
        elif phase=='snapshot':
            assert json.loads((output/'regression_audit.json').read_text())['status']=='passed'
            assert json.loads((output/'local_global_verification.json').read_text())['status']=='passed'
            oldroot=workspace/'reviews/log-completion-20261027'
            old=json.loads((oldroot/'dev_index.json').read_text())
            selected=[r for r in old['rows'] if r['method']=='M0' and r['dataset'] in DOMAINS]
            assert len(selected)==36
            groups=parallel(historical_group,[(str(output),m,str(oldroot),r) for r in selected],args.workers)
            write_json(output/'historical_snapshot_index.json',dict(source_sha256=m['source_sha256'],groups=groups))
            audit=snapshot_summary(groups);assert audit['snapshots']==288 and audit['generator_cells']==864
            write_json(output/'historical_snapshot_audit.json',audit)
            write_csv(output/'historical_snapshot_comparison.csv',[r for g in groups for r in g['rows']])
            print('CAPABILITY GATE',audit['status'],flush=True)
        elif phase=='pilot':pilot(output,m,registry,args.workers)
        elif phase=='timing':timing(output,m,registry)
        elif phase=='report':report(output,m,registry,workspace)


if __name__=='__main__':main()
