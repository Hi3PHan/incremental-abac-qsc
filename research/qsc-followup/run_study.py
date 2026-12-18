"""Source-locked development first, with a guarded optional confirmation stage."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
import argparse,hashlib,json,os,subprocess,sys
BASE=Path(__file__).resolve().parent;PROJECT=BASE.parents[1];WS=PROJECT.parent;OUT=WS/'reviews/qsc-followup-20261102'
DOMAINS=('university','workforce','edocument');STRATEGIES=('tail','diverse','random')
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2))
def env():
    result={k:v for k,v in os.environ.items() if not k.startswith('PYTHON')};result.update(PYTHONHASHSEED='0',PYTHONDONTWRITEBYTECODE='1');return result
def freeze():
    design=read(OUT/'study_design.json')
    assert all(sha(WS/n)==h for n,h in design['source_pins'].items())
    release=read(WS/'reviews/qsc-integration-20261102/release_files.json');assert all(sha(PROJECT/n)==h for n,h in release['files'].items())
    source={p.name:sha(p) for p in sorted(BASE.glob('*.py'))};payload=dict(source_files=source,design_sha256=sha(OUT/'study_design.json'),release_files_sha256=sha(WS/'reviews/qsc-integration-20261102/release_files.json'))
    p=OUT/'frozen_source.json'
    if p.exists():assert {k:v for k,v in read(p).items() if k!='locked_at_utc'}==payload
    else:write(p,dict(payload,locked_at_utc=datetime.now(timezone.utc).isoformat()))
    return payload
def cell(spec):
    frozen=freeze();spec=dict(spec,source_signature=hashlib.sha256(json.dumps(frozen,sort_keys=True).encode()).hexdigest())
    ident=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:20];folder=OUT/'runs'/ident
    if (folder/'summary.json').exists():
        row=read(folder/'summary.json');assert all(sha(folder/n)==h for n,h in row['artifact_hashes'].items());return dict(row,folder=str(folder.relative_to(OUT)))
    if folder.exists():
        target=OUT/'attempts'/(ident+'_'+datetime.now(timezone.utc).strftime('%H%M%S%f'));target.parent.mkdir(exist_ok=True);folder.rename(target)
    log=OUT/'logs'/f'{ident}.log';log.parent.mkdir(exist_ok=True)
    with log.open('w') as h:
        result=subprocess.run([sys.executable,'-P','-s','-B',str(BASE/'worker.py'),'--spec',json.dumps(spec),'--output',str(folder)],cwd=PROJECT,env=env(),stdout=h,stderr=subprocess.STDOUT,timeout=1200)
    if result.returncode:raise RuntimeError(f'Failed cell {spec}, inspect {log}')
    row=read(folder/'summary.json');assert read(folder/'audit.json')['status']=='passed';assert all(sha(folder/n)==h for n,h in row['artifact_hashes'].items())
    print('DONE',spec['kind'],spec['dataset'],spec['seed'],spec['strategy'],spec['followup'],row['followup_count'],flush=True)
    return dict(row,folder=str(folder.relative_to(OUT)))
def parallel(specs,workers):
    rows=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for f in as_completed([pool.submit(cell,s) for s in specs]):rows.append(f.result())
    return rows
def controls():
    rows=[]
    root=WS/'reviews/qsc-feedback-stress-20261102'
    for r in read(root/'stress_index.json')['rows']:
        if r['scenario']=='clean' and r['profile']=='qsc':rows.append(dict(dataset=r['dataset'],seed=r['seed'],strategy=r['strategy'],folder=str((root/r['folder']).relative_to(WS)),source='recent_clean'))
    root=WS/'reviews/log-qreview-compression-multidomain-20261102'
    for r in read(root/'confirmation_index.json')['rows']:
        if r['method']=='QSC':rows.append(dict(dataset=r['dataset'],seed=r['seed'],strategy=r['strategy'],folder=str((root/r['folder']).relative_to(WS)),source='historical_confirmation'))
    assert len(rows)==162;return rows
def preflight(workers):
    if (OUT/'preflight_audit.json').exists():assert read(OUT/'preflight_audit.json')['status']=='passed';return
    assert (OUT/'selector_tests.log').read_text().rstrip().endswith('OK')
    cases=[dict(kind='preflight',dataset=d,seed=s,strategy=t,followup=False) for d in DOMAINS for s,t in [(31119,'diverse'),(31134,'tail')]]
    rows=parallel(cases,workers);refs=controls();checks=[]
    for row in rows:
        ref=next(r for r in refs if (r['dataset'],r['seed'],r['strategy'])==(row['dataset'],row['seed'],row['strategy']));a=OUT/row['folder'];b=WS/ref['folder']
        for n in ('final_policy.json','batch_policies.json','review_sequence.json','config.json'):assert read(a/n)==read(b/n),(ref,n)
        old=read(b/'summary.json');assert row['request_sha256']==old['request_sha256']
        assert (row['actual_feedback'],row['actual_approved'])==(old.get('actual_feedback',old.get('total_reviewed')),old.get('actual_approved',old.get('total_approved')))
        # Serialized target layouts differ in the historical study; compare source
        # metrics there, then recompute all target semantics in the auditor.
        assert row['full_recovery']==old.get('full_recovery',old.get('heldout_recovery_rate'))
        assert row['permission_recovery']==old.get('permission_recovery',old.get('target_coverage_micro'))
        checks.append(dict(dataset=row['dataset'],seed=row['seed'],strategy=row['strategy'],exact_disabled_native_policy_feedback_and_metrics=True))
    write(OUT/'preflight_audit.json',dict(status='passed',selector_tests=8,disabled_native_replays=6,checks=checks));print('PREFLIGHT PASSED',flush=True)
def development(workers):
    freeze();preflight(workers);refs=controls();write(OUT/'controls.json',dict(rows=refs))
    rows=parallel([dict(kind='development',dataset=d,seed=s,strategy=t,followup=True) for d in DOMAINS for s in range(31119,31137) for t in STRATEGIES],workers)
    assert len(rows)==162;freeze();write(OUT/'development_index.json',dict(status='completed',rows=rows));print('DEVELOPMENT COMPLETE',flush=True)
def confirmation(workers):
    freeze();assert read(OUT/'development_decision.json')['pass_all_gates']
    protocol=read(OUT/'confirmation_protocol.json');assert protocol['locked_before_new_inputs']
    rows=parallel([dict(kind='confirmation',dataset=d,seed=s,strategy=t,followup=f) for d in DOMAINS for s in protocol['seeds'] for t in STRATEGIES for f in (False,True)],workers)
    assert len(rows)==216;freeze();write(OUT/'confirmation_index.json',dict(status='completed',rows=rows));print('CONFIRMATION COMPLETE',flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['preflight','development','confirmation'],default='development');p.add_argument('--workers',type=int,default=4);a=p.parse_args();freeze()
    if a.phase=='preflight':preflight(a.workers)
    elif a.phase=='development':development(a.workers)
    else:confirmation(a.workers)
if __name__=='__main__':main()
