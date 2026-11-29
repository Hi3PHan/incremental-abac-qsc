"""Resumable, sequential, single-threaded ABAC/ReBAC experiment scheduler."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import shutil
import sys
import yaml
from time import perf_counter
from time import time_ns

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.validate_research_sources import entries
from experiments.validate_research_sources import semantic_fingerprint
from src.research.baselines import run_process,JAVA
from src.research.protocol import SEEDS,SCENARIOS,ARMS

PILOT=['legacy_ownership-membership-tenant','legacy_university','legacy_healthcare',
       'abac_lab_project-management','abac_lab_workforce',
       'abac_lab_edocument',
       'rebac_oral_full_university_5_0','rebac_oral_full_healthcare_5_0',
       'rebac_oral_full_project-management_5_0','rebac_oral_full_eWorkforce_5_0',
       'rebac_iyer_comparison_eWorkforce_10_0']


def fingerprint():
    files=sorted((ROOT/'src/research').glob('*.py'))+sorted((ROOT/'experiments/java').glob('*.java'))
    files += [Path(__file__),ROOT/'experiments/research_worker.py']
    files += [ROOT/'src/incremental/weighting.py',ROOT/'src/incremental/candidates.py']
    files += [ROOT/'src/abac_parser.py']
    h=hashlib.sha256()
    for p in files:h.update(str(p.relative_to(ROOT)).encode());h.update(p.read_bytes())
    return h.hexdigest()


def algorithm_fingerprint():
    # Controller/checkpoint changes do not change a miner, evaluator or worker.
    files=sorted((ROOT/'src/research').glob('*.py'))+sorted((ROOT/'experiments/java').glob('*.java'))
    files += [ROOT/'experiments/research_worker.py',ROOT/'src/incremental/weighting.py',
              ROOT/'src/incremental/candidates.py',ROOT/'src/abac_parser.py']
    h=hashlib.sha256()
    for p in files:h.update(str(p.relative_to(ROOT)).encode());h.update(p.read_bytes())
    return h.hexdigest()


def input_key(spec):
    return hashlib.sha256(json.dumps({k:v for k,v in spec.items() if k not in
        {'code_sha256','job_id','algorithm_sha256'}},sort_keys=True).encode()).hexdigest()


def compatible_runs(roots,algorithm):
    candidates={}
    for root in roots:
        root=root.resolve();proof_path=root/'algorithm_equivalence.json'
        proof=json.loads(proof_path.read_text()) if proof_path.exists() else {}
        manifests=set(root.glob('*/manifests/*.json'))|set(root.glob('manifests/*.json'))
        for path in sorted(manifests):
            manifest=json.loads(path.read_text());algo=manifest.get('algorithm_sha256')
            if algo is None and manifest['code_sha256']==proof.get('execution_code_sha256'):
                algo=proof.get('algorithm_sha256')
            if algo!=algorithm:continue
            for spec in manifest['jobs']:
                folder=path.parent.parent/'jobs'/spec['job_id']
                candidates.setdefault(input_key(spec),[]).append(folder)
    return candidates


def atomic_json(path,data):
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(data,indent=2)+'\n');temp.replace(path)


def matrix(args):
    protocol=yaml.safe_load(args.protocol.read_text());evaluation=protocol['evaluation'];limits=protocol['resource_limits']
    if evaluation['abac_constraint_cap'] is not None or evaluation['abac_static_cap'] is not None:
        raise ValueError('main flow has no ABAC 2+2 cap; use legacy2 ablation explicitly')
    corpus=entries()
    if args.phase=='pilot':corpus=[e for e in corpus if e['id'] in PILOT]
    if args.ids:corpus=[e for e in corpus if e['id'] in args.ids]
    records=[]
    for entry in corpus:
        validation=ROOT/'outputs/research/source_validation'/entry['id']/'validation.json'
        if not validation.exists() or json.loads(validation.read_text())['status']!='validated':
            raise ValueError(f"source gate not passed: {entry['id']}")
        if json.loads(validation.read_text()).get('semantic_sha256')!=semantic_fingerprint():
            raise ValueError(f"source semantics changed: revalidate {entry['id']}")
        lang=json.loads(validation.read_text())['language']
        main=entry['group'] not in {'xu_stoller_scale','rebac_oral_full'} or entry.get('source_replica',0)==0
        methods=args.methods or (['bottomup','legacy2_quality','author_xu'] if lang=='ABAC' else ['bottomup','iyer','author_dtrm','author_greedy','author_fssea'])
        for track in args.tracks:
            seeds=args.seeds or (protocol['seeds'][:1] if args.phase=='pilot' else protocol['seeds'])
            if track=='full_acl':
                for method in methods:
                    if method=='iyer' and lang!='ORAL2':continue
                    if method=='author_xu' and lang!='ABAC':continue
                    if method in {'author_dtrm','author_greedy','author_fssea'} and lang!='ORAL2':continue
                    # Deterministic miners need one run per source population.
                    repeats=seeds[:3] if method.startswith('author_') and method!='author_xu' else seeds[:1]
                    for seed in repeats:records.append(dict(method=method,track=track,seed=seed))
            elif track in {'incomplete_logs','robustness'}:
                log_methods=[m for m in methods if not m.startswith('author_')]
                if track=='incomplete_logs' and lang=='ABAC' and (not args.methods or 'author_xu_logs' in args.methods):
                    log_methods.append('author_xu_logs')
                for method in log_methods:
                    if method=='iyer' and lang!='ORAL2':continue
                    for seed in seeds:
                        for fraction in (evaluation['completeness'] if track=='incomplete_logs' else [.8]):
                            if track=='incomplete_logs':
                                records.append(dict(method=method,track=track,seed=seed,completeness=fraction))
                            else:
                                for negatives,noise in [(0,0),(.01,0),(.05,0),(.01,.01),(.01,.05)]:
                                    records.append(dict(method=method,track=track,seed=seed,completeness=fraction,
                                                        negative_fraction=negatives,label_noise=noise))
                                if method=='iyer':
                                    for length in [2,3,5]:records.append(dict(method=method,track=track,seed=seed,
                                        completeness=.8,path_length=length,negative_fraction=.01))
            else:
                if not main and not args.dynamic_scaling:continue
                for arm in args.arms or ARMS:
                    for language in (['ABAC'] if lang=='ABAC' else ['ORAL2','PATH']):
                        if arm=='legacy2' and language=='PATH':continue
                        for seed in seeds:
                            for scenario in args.scenarios or evaluation['scenario_pool']:
                                if lang=='ABAC' and scenario.startswith('edge_'):continue
                                if lang=='ABAC' and scenario=='mixed':continue
                                params=[{}]
                                if track=='dynamic_robustness':
                                    params=[dict(edge_fraction=f) for f in [.01,.1]] if scenario.startswith('edge') else [
                                        dict(top_k=k,ttl=t) for k,t in [(5,2),(20,2),(10,1),(10,4)]]
                                for p in params:records.append(dict(dict(method=arm,track='dynamic_review' if track=='dynamic_robustness' else track,
                                    sensitivity=track=='dynamic_robustness',language=language,seed=seed,scenario=scenario,
                                    requests=evaluation['requests_per_batch'],top_k=evaluation['top_k'],ttl=evaluation['ttl_batches'],
                                    edge_fraction=evaluation['graph_change_fraction']),**p))
        for r in records:
            if 'dataset' not in r:
                r.setdefault('language','PATH' if r['method']=='iyer' else lang)
                r.setdefault('path_length',evaluation['iyer_walk_length'] if r['language']=='PATH' else evaluation['oral_condition_path_length'])
                r.update(max_patterns=evaluation['pattern_budget'],constraint_limit=evaluation['oral_constraint_path_total_length_including_id'],
                         batches=evaluation['batches'],change_batches=evaluation['change_batches'],ranking=evaluation['ewm_ahp'],
                         protocol_sha256=hashlib.sha256(args.protocol.read_bytes()).hexdigest())
                r.update(dataset=entry['id'],path=entry['path'],source_sha256=entry['sha256'],family=entry['family'],
                         group=entry['group'],source_replica=entry.get('source_replica',entry.get('source_population')),
                         size_parameter=entry.get('size_parameter'),timeout_seconds=limits['scaling_timeout_seconds'] if entry['group'] in {'xu_stoller_scale','rebac_oral_full','rebac_iyer_comparison'} else limits['small_timeout_seconds'],
                         memory_limit_gib=limits['memory_gib'])
    return records


def summary_record(row,folder):
    """Keep the campaign index small; the full result remains in its job folder."""
    result={k:v for k,v in row.items() if k not in {'per_rule_wsc','ranking_details','review_trace'}}
    result['artifact_folder']=str(folder)
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--phase',choices=['pilot','full'],default='pilot')
    ap.add_argument('--protocol',type=Path,default=ROOT/'experiments/research_protocol_v2.yaml')
    ap.add_argument('--tracks',nargs='+',default=['full_acl'])
    ap.add_argument('--methods',nargs='+');ap.add_argument('--arms',nargs='+');ap.add_argument('--ids',nargs='+')
    ap.add_argument('--seeds',nargs='+',type=int);ap.add_argument('--scenarios',nargs='+')
    ap.add_argument('--output',type=Path,default=ROOT/'outputs/research/pilot')
    ap.add_argument('--resume',action='store_true');ap.add_argument('--retry-failed',action='store_true')
    ap.add_argument('--plan-only',action='store_true');ap.add_argument('--dynamic-scaling',action='store_true')
    ap.add_argument('--max-jobs',type=int)
    ap.add_argument('--reuse-dir',type=Path,nargs='+',default=[])
    args=ap.parse_args();args.output=args.output.resolve();args.output.mkdir(parents=True,exist_ok=True)
    code=fingerprint();algorithm=algorithm_fingerprint();specs=matrix(args)
    compatible=compatible_runs([args.output,*args.reuse_dir],algorithm) if args.resume else {}
    for spec in specs:
        spec['code_sha256']=code
        spec['algorithm_sha256']=algorithm
        spec['job_id']=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:20]
    manifest=dict(schema_version=2,code_sha256=code,algorithm_sha256=algorithm,phase=args.phase,total_jobs=len(specs),
                  seed_unit='source_population_then_sampling_seed',python=sys.version,platform=platform.platform(),
                  machine=platform.machine(),logical_cpus=__import__('os').cpu_count(),threads=1,jobs=specs)
    (args.output/'manifests').mkdir(exist_ok=True)
    (args.output/'manifests'/f'{code}.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    if args.plan_only:print(f'Manifest contains {len(specs)} isolated jobs');return 0
    rows=[];executed=adopted=0;start=perf_counter();counts=Counter()
    journals=args.output/'journals';journals.mkdir(exist_ok=True)
    journal=(journals/f'{time_ns()}.jsonl').open('w')
    def record(row):
        row=summary_record(row,args.output/'jobs'/row['job_id'])
        rows.append(row);counts[row['status']]+=1
        journal.write(json.dumps(row,sort_keys=True)+'\n');journal.flush()
        atomic_json(args.output/'progress.json',dict(complete=len(rows)==len(specs),planned=len(specs),recorded=len(rows),
            completed=counts['completed'],failures=len(rows)-counts['completed'],executed_this_run=executed,
            adopted_this_run=adopted,status_counts=dict(counts),elapsed_seconds=perf_counter()-start))
    for n,spec in enumerate(specs):
        if fingerprint()!=code:
            print('Code changed during run; checkpoint saved before starting another job.',flush=True)
            break
        folder=args.output/'jobs'/spec['job_id'];report=folder/'result.json'
        if args.resume and report.exists():
            previous=json.loads(report.read_text())
            if previous.get('code_sha256')==code and (previous.get('status')=='completed' or not args.retry_failed):
                record(previous);continue
        if args.resume:
            reused=None
            for source in compatible.get(input_key(spec),[]):
                old_report=source/'result.json'
                if not old_report.exists():continue
                previous=json.loads(old_report.read_text())
                if args.retry_failed and previous.get('status')!='completed':continue
                reused=(source,previous);break
            if reused:
                source,previous=reused;shutil.copytree(source,folder,dirs_exist_ok=True)
                row=dict(previous,**spec)
                row.update(execution_code_sha256=previous.get('execution_code_sha256',previous['code_sha256']),
                           execution_job_id=previous.get('execution_job_id',previous['job_id']),reused_from=str(source))
                atomic_json(folder/'spec.json',spec);atomic_json(report,row);adopted+=1;record(row)
                print(f"{n+1}/{len(specs)} {spec['dataset']} {spec['track']} {spec['method']} reused {row['status']}",flush=True)
                continue
        if args.max_jobs is not None and executed>=args.max_jobs:break
        folder.mkdir(parents=True,exist_ok=True);sp=folder/'spec.json';sp.write_text(json.dumps(spec,indent=2)+'\n')
        process=run_process([sys.executable,ROOT/'experiments/research_worker.py',sp],folder,
                            cwd=ROOT,timeout=spec['timeout_seconds'],memory_gib=spec['memory_limit_gib'])
        result=json.loads(report.read_text()) if report.exists() else dict(spec,status=process['status'],error='worker produced no result')
        result['process']=process
        if process['status'] in {'timeout','memory_limit'}:result['status']=process['status']
        atomic_json(report,result);executed+=1;record(result)
        print(f"{n+1}/{len(specs)} {spec['dataset']} {spec['track']} {spec['method']} {result['status']} "
              f"F1={result.get('f1')} {process['wall_seconds']:.2f}s",flush=True)
    complete=len(rows)==len(specs)
    progress=dict(complete=complete,planned=len(specs),recorded=len(rows),
                  completed=sum(r.get('status')=='completed' for r in rows),elapsed_seconds=perf_counter()-start,
                  failures=sum(r.get('status')!='completed' for r in rows),status_counts=dict(counts),
                  executed_this_run=executed,adopted_this_run=adopted)
    journal.close();atomic_json(args.output/'progress.json',progress)
    atomic_json(args.output/'results.json',rows)
    print(json.dumps(progress),flush=True)
    return 0 if progress['failures']==0 else 1

if __name__=='__main__':raise SystemExit(main())
