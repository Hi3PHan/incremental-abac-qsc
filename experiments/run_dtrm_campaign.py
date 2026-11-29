"""Run DTRM fidelity gates and the complete 384-job dynamic pilot in order.

Full-corpus manifests are frozen after this resource/fidelity pilot. A pilot
completion is not a completion claim for the research programme.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter,sleep
import psutil
import yaml
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.run_research import fingerprint,algorithm_fingerprint,atomic_json,summary_record
from experiments.validate_research_sources import entries,semantic_fingerprint
from src.research.baselines import run_process


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def specifications(plan,stage,source_validation):
    corpus={e['id']:e for e in entries()};d=plan['dynamic_pilot'];rows=[]
    if stage=='pilot_quality':
        ids=d['abac_ids']+plan['configuration_audit']['dataset_ids']
        for identity in ids:
            for backend in d['backends']:
                rows.append(dict(dataset=identity,track='full_acl',method=backend,backend=backend,seed=101))
            if identity in d['abac_ids']:
                rows.append(dict(dataset=identity,track='full_acl',method='author_xu',backend='author_xu',seed=101))
    elif stage=='pilot_dynamic':
        for identity in d['abac_ids']+d['oral_ids']:
            scenarios=d['abac_scenarios'] if identity in d['abac_ids'] else d['oral_scenarios']
            for backend in d['backends']:
                for track,arms in [('dynamic_supervised',d['supervised_arms']),('dynamic_review',d['review_arms'])]:
                    for scenario in scenarios:
                        for arm in arms:
                            rows.append(dict(dataset=identity,track=track,method=arm,backend=backend,
                                update_strategy='recompute' if arm=='recompute' else 'incremental',
                                review_arm=arm if track=='dynamic_review' else None,scenario=scenario,seed=101))
        if len(rows)!=d['predicted_jobs']:raise ValueError('dynamic pilot matrix count disagrees with locked plan')
    else:raise ValueError(stage)
    for row in rows:
        entry=corpus[row['dataset']];gate=source_validation/row['dataset']/'validation.json'
        validation=json.loads(gate.read_text())
        if validation['status']!='validated' or validation['semantic_sha256']!=semantic_fingerprint():
            raise ValueError(f'stale source gate: {row["dataset"]}')
        row.update(path=entry['path'],source_sha256=entry['sha256'],source_gate_sha256=sha(gate),
            family=entry['family'],group=entry['group'],size_parameter=entry.get('size_parameter'),
            source_replica=entry.get('source_replica',entry.get('source_population')),
            language=validation['language'],path_length=3,constraint_limit=6,constraint_extra_distance=0,
            variant=('dtrm_log_extension' if row['track']=='dynamic_review' else 'dtrm_oral' if validation['language']=='ORAL2' else 'dtrm_abac_extension') if row['backend']=='dtrm' else 'author_code' if row['backend']=='author_xu' else 'bottomup_project_extension',
            criterion='gini' if row['backend']=='dtrm' else None,
            tie_breaker='feature_wsc_then_canonical_key' if row['backend']=='dtrm' else None,
            tie_tolerance=1e-12,threads=1,timeout_seconds=1800,memory_limit_gib=16,
            requests=d['requests_per_batch'],top_k=d['top_k'],ttl=d['ttl_batches'],edge_fraction=d['edge_fraction'],
            batches=d['batches'],change_batches=d['change_batches'],
            ranking={'lambda':.5,'warmup_batches':3,'consistency_threshold':.1},
            configuration_sha256=sha(ROOT/'experiments/dtrm_integration_plan.yaml'),
            integration_controller_sha256=sha(__file__))
    return rows


def prepare_manifest(specs,folder):
    code=fingerprint();algorithm=algorithm_fingerprint()
    for spec in specs:
        spec.update(code_sha256=code,algorithm_sha256=algorithm)
        spec['job_id']=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:20]
    folder.mkdir(parents=True,exist_ok=True)
    manifest=dict(schema_version=3,code_sha256=code,algorithm_sha256=algorithm,total_jobs=len(specs),jobs=specs,
        threads=1,seed_unit='source_population_then_sampling_seed',development_cohort=True)
    history=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    (folder/'manifests').mkdir(exist_ok=True)
    atomic_json(folder/'manifests'/f'{history}.json',manifest)
    atomic_json(folder/'manifest.json',manifest)
    return manifest


def execute(manifest,folder):
    rows=[];start=perf_counter();code=manifest['code_sha256']
    for n,spec in enumerate(manifest['jobs']):
        if fingerprint()!=code or sha(__file__)!=spec['integration_controller_sha256']:
            raise RuntimeError('implementation changed; checkpoint retained before another job')
        job=folder/'jobs'/spec['job_id'];job.mkdir(parents=True,exist_ok=True);report=job/'result.json'
        old=json.loads(report.read_text()) if report.exists() else {}
        if old.get('code_sha256')==code and old.get('job_id')==spec['job_id']:
            row=old
        else:
            atomic_json(job/'spec.json',spec)
            process=run_process([sys.executable,ROOT/'experiments/research_worker.py',job/'spec.json'],job,
                cwd=ROOT,timeout=spec['timeout_seconds'],memory_gib=spec['memory_limit_gib'])
            row=json.loads(report.read_text()) if report.exists() else dict(spec,status=process['status'],error='worker produced no result')
            if process['status']!='completed' and row.get('status')=='completed':row['status']=process['status']
            row['process']=process;atomic_json(report,row)
        rows.append(summary_record(row,job))
        atomic_json(folder/'results.json',rows)
        atomic_json(folder/'progress.json',dict(planned=len(manifest['jobs']),recorded=len(rows),
            counts=dict(Counter(r['status'] for r in rows)),elapsed_seconds=perf_counter()-start))
        print(f'{n+1}/{len(manifest["jobs"])}',spec['dataset'],spec['track'],spec['backend'],spec['method'],
              row['status'],row.get('f1'),row.get('error',''),flush=True)
    return rows


def exact_pilot_gate(rows):
    issues=[]
    for row in rows:
        if row['status']!='completed' or row.get('fp')!=0 or row.get('fn')!=0:
            issues.append(dict(dataset=row['dataset'],backend=row['backend'],status=row['status'],error=row.get('error'),fp=row.get('fp'),fn=row.get('fn')))
    return dict(status='passed' if not issues else 'failed',issues=issues,recorded=len(rows))


def incremental_gate(rows,folder):
    groups={};issues=[]
    for row in rows:
        if row['track']!='dynamic_supervised':continue
        key=(row['dataset'],row['backend'],row['scenario'],row['seed'])
        groups.setdefault(key,{})[row['method']]=row
    for key,arms in groups.items():
        if set(arms)!={'recompute','incremental'}:issues.append(dict(pair=key,error='missing arm'));continue
        a,b=arms['recompute'],arms['incremental']
        if a['status']!='completed' or b['status']!='completed':
            issues.append(dict(pair=key,error='incomplete pair',statuses=[a['status'],b['status']]));continue
        if a['tape_sha256']!=b['tape_sha256']:raise ValueError('paired tapes differ')
        aa=json.loads((folder/'jobs'/a['job_id']/'batches.json').read_text())
        bb=json.loads((folder/'jobs'/b['job_id']/'batches.json').read_text())
        if len(aa)!=len(bb):issues.append(dict(pair=key,error='batch count differs'));continue
        for left,right in zip(aa,bb):
            if left['batch']!=right['batch'] or left['mined_permission_sha256']!=right['mined_permission_sha256']:
                issues.append(dict(pair=key,batch=left['batch'],error='permission set differs'))
    return dict(status='passed' if not issues else 'failed',issues=issues,paired_sequences=len(groups))


def wait_for_audit(pid,output):
    """Only wait for an actually inspected process; guard against PID reuse."""
    try:p=psutil.Process(pid);birth=p.create_time();args=p.cmdline();cwd=p.cwd()
    except psutil.NoSuchProcess:return
    if 'experiments/run_dtrm_audit.py' not in args or Path(cwd).resolve()!=ROOT.resolve():
        raise ValueError('wait PID is not the expected DTRM audit controller')
    while True:
        try:
            if p.create_time()!=birth or p.status()==psutil.STATUS_ZOMBIE:break
            p.cmdline() # process inspection, not a lock/state-file inference
        except psutil.NoSuchProcess:break
        atomic_json(output/'status.json',dict(stage='waiting_for_live_audit',pid=pid,process_created_at=birth))
        sleep(10)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,default=ROOT/'outputs/research/dtrm_campaign')
    ap.add_argument('--audit',type=Path,default=ROOT/'outputs/research/dtrm_audit')
    ap.add_argument('--source-validation',type=Path,default=Path('/home/hi3phan/Data/NCKH/policy-mining-ewm-ahp/outputs/research/source_validation'))
    ap.add_argument('--wait-audit-pid',type=int);ap.add_argument('--plan-only',action='store_true');args=ap.parse_args()
    args.output=args.output.resolve();args.audit=args.audit.resolve();args.output.mkdir(parents=True,exist_ok=True)
    plan=yaml.safe_load((ROOT/'experiments/dtrm_integration_plan.yaml').read_text())
    manifests={stage:prepare_manifest(specifications(plan,stage,args.source_validation),args.output/stage)
               for stage in ['pilot_quality','pilot_dynamic']}
    atomic_json(args.output/'scope.json',dict(goal='DTRM integration and full staged experiments',
        current_stages={k:m['total_jobs'] for k,m in manifests.items()},
        remaining=['full_corpus_quality','incomplete_logs','confirmation_dynamic','scaling','robustness','statistics_report'],
        pilot_is_not_goal_completion=True))
    if args.plan_only:
        print(json.dumps({k:m['total_jobs'] for k,m in manifests.items()}));return 0
    if args.wait_audit_pid:wait_for_audit(args.wait_audit_pid,args.output)
    audit=run_process([sys.executable,ROOT/'experiments/run_dtrm_audit.py','--resume','--output',args.audit,
        '--source-validation',args.source_validation],args.output/'audit_process',cwd=ROOT,timeout=86400)
    if audit['status']!='completed':
        atomic_json(args.output/'status.json',dict(stage='audit_failed',process=audit));return 1
    audit_rows=json.loads((args.audit/'results.json').read_text());matrices={}
    for r in audit_rows:
        if r['spec']['stage']=='tree':matrices.setdefault(r['spec']['dataset'],set()).add(tuple(r['matrix_fingerprints']))
    if any(len(s)!=1 for s in matrices.values()):raise ValueError('audit feature matrices differ across arms')
    stages=[('tests',[sys.executable,'-m','pytest','tests','-q']),
            ('feature_gate',[sys.executable,ROOT/'experiments/validate_dtrm_features.py','--audit',args.audit,
                              '--output',args.output/'feature_gate.json'])]
    for stage,command in stages:
        atomic_json(args.output/'status.json',dict(stage=stage))
        process=run_process(command,args.output/stage,cwd=ROOT,timeout=1800)
        if process['status']!='completed':
            atomic_json(args.output/'status.json',dict(stage=stage+'_failed',process=process));return 1
    # Freeze executable manifests after development gates. Early manifests are
    # previews; their historical copies remain available. Once a timed stage
    # starts, execute() refuses implementation changes between jobs.
    manifests={stage:prepare_manifest(specifications(plan,stage,args.source_validation),args.output/stage)
               for stage in ['pilot_quality','pilot_dynamic']}
    # Copy validated sources into the isolated output tree for native adapters;
    # no worker will write to the historical campaign's gate artifacts.
    target=ROOT/'outputs/research/source_validation'
    target.mkdir(parents=True,exist_ok=True)
    for identity in {s['dataset'] for m in manifests.values() for s in m['jobs']}:
        src=args.source_validation/identity;dst=target/identity
        if not dst.exists():shutil.copytree(src,dst)
    for stage,manifest in manifests.items():
        atomic_json(args.output/'status.json',dict(stage=stage))
        rows=execute(manifest,args.output/stage)
        gate=exact_pilot_gate(rows) if stage=='pilot_quality' else incremental_gate(rows,args.output/stage)
        atomic_json(args.output/(stage+'_gate.json'),gate)
        if gate['status']!='passed':
            atomic_json(args.output/'status.json',dict(stage=stage+'_gate_failed',gate=gate));return 1
    analysis=run_process([sys.executable,ROOT/'experiments/analyze_research.py','--inputs',
        args.output/'pilot_quality',args.output/'pilot_dynamic','--output',args.output/'analysis'],
        args.output/'analysis_process',cwd=ROOT,timeout=1800)
    atomic_json(args.output/'status.json',dict(stage='pilot_finished_pending_full_corpus_freeze',analysis=analysis))
    return analysis['status']!='completed'


if __name__=='__main__':raise SystemExit(main())
