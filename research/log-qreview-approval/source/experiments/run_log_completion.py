"""Checkpointed log-completion ablation; never tune on the confirmation cohort."""
from __future__ import annotations
import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
import concurrent.futures
import csv
import gzip
import hashlib
import json
import multiprocessing
import os
import random
import statistics
import sys
import time
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'experiments')]
if __name__ == '__main__': sys.modules['run_log_completion'] = sys.modules[__name__]
import run_recovery_study as legacy
from run_revision import write_json,write_csv,serial,sha_file
from src.incremental.pipeline import IncrementalExperiment
from src.incremental.replay import ReplayScenario

DATASETS=['university','workforce','edocument']
STRATEGIES=['tail','diverse','random']
RC='efficient_simplified_generalize_compact'
M0={'university':'seed_partition','workforce':RC,'edocument':RC}
ORIGINAL_CONFIG=legacy.study_config
C_DOMAINS=set()
TRACE=True


def config(dataset,method,diagnostics=False):
    base=ORIGINAL_CONFIG(dataset,method if method in {'selected',RC} else M0[dataset],diagnostics)
    if method=='P0': base=replace(base,review_mode='none')
    if method not in {'M0','selected',RC,'P0','A','B','AB','C','AC','BC','ABC'}: raise ValueError(method)
    if method in {'A','B','AB','C','AC','BC','ABC'}:
        base=replace(base,candidate=replace(base.candidate,
             new_allow_evidence='A' in method,retain_representations='B' in method),
             review_queue='C' in method and dataset in C_DOMAINS)
    return replace(base,completion_trace=TRACE)


legacy.study_config=config


def engine_manifest(output):
    m=legacy.manifest(output)
    m.update(protocol='log-completion-v1',baseline_commit='0ff54e5972a165156c4f8a567e42215f725f7625',
       baseline_source_sha256='42886812144e55a20d6e4cf5c72bbf254095456fcf119271c570013dfaef9a4c',
       isolation='Frozen log source restored independently of shared JSON/ReBAC checkout')
    write_json(output/'manifest.json',m)
    return m


def reserve_seeds(workspace,output):
    path=output/'seed_registry.json'
    if path.exists():return json.loads(path.read_text())
    used=set();scanned=[];unreadable=[]
    def extract(x,key=''):
        if isinstance(x,dict):
            for k,v in x.items(): extract(v,str(k))
        elif isinstance(x,list):
            for v in x: extract(v,key)
        elif 'seed' in key.lower() and isinstance(x,int) and not isinstance(x,bool):used.add(x)
    roots=[workspace/'reviews',workspace/'policy-mining-ewm-ahp/outputs',workspace/'policy-mining-ewm-ahp/docs']
    import re
    for root in roots:
        for here,dirs,files in os.walk(root):
            dirs[:]=[d for d in dirs if d not in {'.git','node_modules','__pycache__','source_snapshots','source','datasets','.venv','.research-venv'}]
            if output==Path(here) or output in Path(here).parents:
                dirs[:]=[];continue
            for name in files:
                for match in re.findall(r'(?:_s|seed[_-])(\d+)',name):used.add(int(match))
                p=Path(here)/name
                if name=='run_inventory.csv':
                    try:
                        for r in csv.DictReader(p.open()):
                            if r.get('seed'):used.add(int(r['seed']))
                        scanned.append(str(p.relative_to(workspace)))
                    except (ValueError,OSError,csv.Error) as e: unreadable.append([str(p),str(e)])
                if not name.endswith('.json') or not (name=='summary.json' or any(w in name.lower() for w in ['manifest','protocol','registry','selection','split','plan','completion'])):continue
                if p.stat().st_size>8_000_000:continue
                try: extract(json.loads(p.read_text()));scanned.append(str(p.relative_to(workspace)))
                except (ValueError,OSError) as e:unreadable.append([str(p),str(e)])
    if unreadable: raise RuntimeError(('unreadable seed registry evidence',unreadable[:5]))
    chosen=[];i=31001
    while len(chosen)<16:
        if i not in used:chosen.append(i)
        i+=1
    data=dict(created_at_utc=datetime.now(timezone.utc).isoformat(),used_seeds=sorted(used),
        dev_seeds=chosen[:6],confirmation_seeds=chosen[6:],scanned_files=scanned,
        registry_hash=legacy.stable_hash({'used':sorted(used),'files':sorted(scanned)}),
        scope='Parsed seed fields in protocols/manifests/summaries/inventories and tape filenames; proposed prose numbers are not observed data')
    write_json(path,data);return data


def save_reference(experiment,folder):
    ref=dict(users=experiment.scenario.users,objects=experiment.scenario.objects,
       initial_policy=[asdict(r) for r in experiment.scenario.initial_policy()],
       ground_truth=[[asdict(r) for r in experiment.scenario.ground_truth_rules(b)]
                    for b in range(experiment.scenario.config.total_batches)],
       targets=[dict(target_id=t['target_id'],activation=t['injection_batch'],
                     delta=sorted(t['semantics']),source_rule_id=t['rule'].rule_id) for t in experiment.holdout_targets])
    with gzip.GzipFile(filename=str(folder/'evaluation_reference.json.gz'),mode='wb',mtime=0) as stream:
        stream.write(json.dumps(ref,default=serial,sort_keys=True).encode())


# Study's normal export remains unchanged, apart from an evaluation-only reference.
_original_run=IncrementalExperiment.run

def run_and_reference(self):
    result=_original_run(self)
    global LAST_EXPERIMENT
    LAST_EXPERIMENT=self
    return result

IncrementalExperiment.run=run_and_reference
LAST_EXPERIMENT=None
WORKER=None


def init_worker(output,manifest,c_domains,trace):
    global WORKER,C_DOMAINS,TRACE
    C_DOMAINS=set(c_domains);TRACE=trace
    WORKER=legacy.Study(Path(output),manifest)


def run_group(task):
    stage,dataset,seed,strategy,physical=task
    out=[]
    global LAST_EXPERIMENT
    for method in physical:
        LAST_EXPERIMENT=None
        row=WORKER.run(stage,dataset,seed,method,strategy=strategy,diagnostics=False,timeout=240)
        if row.get('status')!='completed':raise RuntimeError(row)
        folder=WORKER.output/row['folder']
        if not (folder/'evaluation_reference.json.gz').exists():
            if LAST_EXPERIMENT is None:
                source,tape,_=WORKER.base.source(dataset,seed,960,2,strategy)
                experiment=IncrementalExperiment(ReplayScenario(source,tape,120),config(dataset,method))
                result=experiment.run()
                assert [[asdict(r) for r in p] for p in result.policy_snapshots]
                LAST_EXPERIMENT=experiment
            save_reference(LAST_EXPERIMENT,folder)
            row['artifact_hashes']['evaluation_reference.json.gz']=sha_file(folder/'evaluation_reference.json.gz')
            write_json(folder/'summary.json',row)
        out.append(row)
    return out


def physical_methods(dataset,methods):
    seen={};physical=[];aliases={}
    for method in methods:
        key=legacy.stable_hash(asdict(config(dataset,method)))
        if key not in seen:seen[key]=method;physical.append(method)
        aliases[method]=seen[key]
    return physical,aliases


def execute(output,m,stage,seeds,methods,workers,c_domains=(),strategies=STRATEGIES):
    global C_DOMAINS
    C_DOMAINS=set(c_domains)
    physical={};aliases={}
    for ds in DATASETS:physical[ds],aliases[ds]=physical_methods(ds,methods)
    tasks=[(stage,ds,s,strategy,physical[ds]) for ds in DATASETS for s in seeds for strategy in strategies]
    plan=dict(created_at_utc=datetime.now(timezone.utc).isoformat(),source_sha256=m['source_sha256'],
        stage=stage,seeds=seeds,methods=methods,c_domains=sorted(C_DOMAINS),aliases=aliases,
        configurations=[dict(dataset=ds,seed=s,strategy=st,method=method) for _,ds,s,st,ms in tasks for method in ms],
        protocol=dict(events=960,batch=120,review_cap=10,holdouts_requested=2,weighting='ahp'),
        parallel_quality_workers=workers,timing_claims='Concurrent quality runs are not a comparative timing benchmark')
    plan_path=output/'plans'/f'{stage}.json'
    if plan_path.exists():
        old=json.loads(plan_path.read_text())
        assert all(old[k]==plan[k] for k in ['source_sha256','seeds','methods','c_domains','aliases'])
    else:write_json(plan_path,plan)
    rows=[]
    ctx=multiprocessing.get_context('fork')
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers,mp_context=ctx,
            initializer=init_worker,initargs=(str(output),m,sorted(C_DOMAINS),True)) as pool:
        jobs={pool.submit(run_group,t):t for t in tasks}
        for future in concurrent.futures.as_completed(jobs):
            rs=future.result();rows.extend(rs)
            print('GROUP',stage,jobs[future][1:4],f'{len(rows)}/{len(plan["configurations"])}',flush=True)
    write_json(output/f'{stage}_index.json',dict(source_sha256=m['source_sha256'],aliases=aliases,rows=rows))
    legacy.report(output)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=['preflight','regression','dev','queue','freeze','confirmation','timing','report'],required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--workspace',type=Path,required=True)
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args();a.output=a.output.resolve();a.workspace=a.workspace.resolve()
    if os.environ.get('PYTHONHASHSEED')!='0':p.error('launch with PYTHONHASHSEED=0')
    a.output.mkdir(parents=True,exist_ok=True)
    # Reserve before new dev/confirmation generation; no new confirmation data is read here.
    seeds=reserve_seeds(a.workspace,a.output)
    m=engine_manifest(a.output)
    from completion_analysis import analyze_stage,freeze,make_reports,regression_audit,timing
    if a.phase=='preflight':print(json.dumps({k:seeds[k] for k in ['dev_seeds','confirmation_seeds','registry_hash']},indent=2));return
    if a.phase=='regression':
        execute(a.output,m,'regression',[601,602],['M0','selected',RC],a.workers)
        regression_audit(a.output,a.workspace)
    elif a.phase=='dev':
        execute(a.output,m,'dev',seeds['dev_seeds'],['M0','selected',RC,'P0','A','B','AB'],a.workers)
        analyze_stage(a.output,'dev')
    elif a.phase=='queue':
        diagnostic=json.loads((a.output/'dev_diagnostics.json').read_text())
        domains=diagnostic['queue_eligible_domains']
        if not domains:
            write_json(a.output/'queue_not_run.json',dict(reason='No valid unreviewed final residual coverage on dev',domains=[]));return
        execute(a.output,m,'queue',seeds['dev_seeds'],['M0','C','AC','BC','ABC'],a.workers,domains)
        analyze_stage(a.output,'queue')
    elif a.phase=='freeze':freeze(a.output,m,seeds)
    elif a.phase=='confirmation':
        f=json.loads((a.output/'frozen_protocol.json').read_text())
        assert f['source_sha256']==m['source_sha256'],'Source changed after freeze'
        global C_DOMAINS
        C_DOMAINS=set(f['c_domains'])
        for ds,pipelines in f['pipelines'].items():
            for method,digest in pipelines.items():
                assert legacy.stable_hash(asdict(config(ds,method)))==digest, 'Frozen pipeline changed'
        execute(a.output,m,'confirmation',f['confirmation_seeds'],['M0','selected',RC,'P0']+f['selected_methods'],a.workers,f['c_domains'])
        analyze_stage(a.output,'confirmation')
    elif a.phase=='timing':timing(a.output,m,seeds)
    elif a.phase=='report':make_reports(a.output,m,seeds)


if __name__=='__main__':main()
