"""Locked stress matrix first; strictly serial timing only after it completes."""
from pathlib import Path
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor,as_completed
import argparse,gzip,hashlib,json,os,subprocess,sys
BASE=Path(__file__).resolve().parent;PROJECT=BASE.parents[1];WS=PROJECT.parent;OUT=WS/'reviews/qsc-feedback-stress-20261102'
DOMAINS=['university','workforce','edocument'];STRATEGIES=['tail','diverse','random'];PROFILES=['baseline','qsc'];SCENARIOS=['clean','false_reject_5pct','symmetric_flip_5pct','negative_feedback_lag2','stale_truth_lag1batch']
def read(p):
 if p.suffix=='.gz':
  with gzip.open(p,'rt') as h:return json.load(h)
 return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2))
def now():return datetime.now(timezone.utc).isoformat()
def environment():
 env={k:v for k,v in os.environ.items() if not k.startswith('PYTHON')};env.update(PYTHONHASHSEED='0',PYTHONDONTWRITEBYTECODE='1');return env

def freeze():
 release=read(WS/'reviews/qsc-integration-20261102/release_files.json');assert all(sha(PROJECT/n)==h for n,h in release['files'].items());bundle=read(PROJECT/'vendor/qsc_v1/manifest.json');assert all(sha(PROJECT/'vendor/qsc_v1'/n)==h for n,h in bundle['files'].items())
 payload=dict(study_code={p.name:sha(p) for p in sorted(BASE.glob('*.py'))},study_design_sha256=sha(OUT/'study_design.json'),registry_sha256=sha(OUT/'seed_registry.json'),release_files_sha256=sha(WS/'reviews/qsc-integration-20261102/release_files.json'),native_source_sha256=bundle['origin_native_source_sha256'],runtime_bundle_sha256=bundle['bundle_sha256'])
 payload['signature']=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest();p=OUT/'frozen_study.json'
 if p.exists():assert {k:v for k,v in read(p).items() if k!='locked_at_utc'}==payload
 else:write(p,dict(payload,locked_at_utc=now()))
 return payload

def run_cell(spec):
 frozen=read(OUT/'frozen_study.json');spec=dict(spec,study_signature=frozen['signature']);identity=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:20];folder=OUT/'runs'/identity;summary=folder/'summary.json'
 if summary.exists():
  row=read(summary);assert all(row[k]==v for k,v in spec.items());assert all(sha(folder/n)==h for n,h in row['artifact_hashes'].items());return dict(row,folder=str(folder.relative_to(OUT)))
 if folder.exists():
  archive=OUT/'attempts'/(identity+'_'+datetime.now(timezone.utc).strftime('%H%M%S%f'));archive.parent.mkdir(exist_ok=True);folder.rename(archive)
 log=OUT/'logs'/(identity+'.log');log.parent.mkdir(exist_ok=True)
 with log.open('w') as h:r=subprocess.run([sys.executable,'-P','-s','-B',str(BASE/'worker.py'),'--spec',json.dumps(spec),'--output',str(folder)],cwd=PROJECT,env=environment(),stdout=h,stderr=subprocess.STDOUT,timeout=900)
 if r.returncode:raise RuntimeError(f'Cell failed {spec}; inspect {log}')
 row=read(summary);assert row['status']=='completed';assert all(sha(folder/n)==h for n,h in row['artifact_hashes'].items());print('DONE',spec['kind'],spec['dataset'],spec['seed'],spec['strategy'],spec['scenario'],spec['profile'],flush=True);return dict(row,folder=str(folder.relative_to(OUT)))

def clean(x):
 if isinstance(x,dict):return {k:clean(v) for k,v in x.items() if k not in {'scope_costs','elapsed_seconds'}}
 if isinstance(x,list):return [clean(v) for v in x]
 return x

def preflight(workers):
 p=OUT/'preflight_audit.json'
 if p.exists():assert read(p)['status']=='passed';return
 assert (OUT/'adapter_tests.log').read_text().rstrip().endswith('OK')
 native=PROJECT/'research/log-qreview-compression-multidomain/source'
 with (OUT/'native_tests.log').open('w') as h:r=subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','tests','-v'],cwd=native,env=environment(),stdout=h,stderr=subprocess.STDOUT)
 assert r.returncode==0 and 'Ran 198 tests' in (OUT/'native_tests.log').read_text()
 cases=[dict(kind='preflight',dataset=ds,seed=31119,strategy='diverse',profile=p,scenario='clean') for ds in DOMAINS for p in PROFILES];oldout=WS/'reviews/log-qreview-compression-multidomain-20261102';oldrows=read(oldout/'confirmation_index.json')['rows'];checks=[]
 with ThreadPoolExecutor(max_workers=workers) as pool:
  for row in pool.map(run_cell,cases):
   old=next(r for r in oldrows if (r['dataset'],r['seed'],r['strategy'],r['method'])==(row['dataset'],31119,'diverse','QSC' if row['profile']=='qsc' else 'QSW'));folder=OUT/row['folder'];original=oldout/old['folder']
   for name in ['final_policy.json','batch_policies.json','review_sequence.json']:assert read(folder/name)==read(original/name),(row['dataset'],row['profile'],name)
   for name in ['operational_trace.json.gz','ranking_trace.json.gz','evaluation_reference.json.gz']:assert clean(read(folder/name))==clean(read(original/name)),(row['dataset'],row['profile'],name)
   assert row['request_sha256']==old['request_sha256'];assert (row['actual_feedback'],row['actual_approved'])==(old['total_reviewed'],old['total_approved']);assert row['full_recovery']==old['heldout_recovery_rate'] and row['permission_recovery']==old['target_coverage_micro'];assert row['final_invalid_permissions']==0;assert read(folder/'audit.json')['status']=='passed'
   checks.append(dict(dataset=row['dataset'],profile=row['profile'],exact_clean_native_policy_feedback_trace_and_metrics=True))
 freeze();write(p,dict(status='passed',native_tests_repeated=198,new_adapter_tests=7,clean_replays=6,checks=checks));print('PREFLIGHT PASSED',flush=True)

def stress(workers):
 frozen=freeze();preflight(workers);seeds=read(OUT/'seed_registry.json')['stress_seeds'];p=OUT/'stress_protocol.json';payload=dict(locked_before_new_inputs=True,seeds=seeds,design_sha256=sha(OUT/'study_design.json'),frozen_study_sha256=sha(OUT/'frozen_study.json'),registry_sha256=sha(OUT/'seed_registry.json'),planned_new_quality_cells=540)
 if p.exists():assert {k:v for k,v in read(p).items() if k!='locked_at_utc'}==payload
 else:write(p,dict(payload,locked_at_utc=now()))
 cases=[dict(kind='stress',dataset=ds,seed=s,strategy=st,profile=p,scenario=condition) for ds in DOMAINS for s in seeds for st in STRATEGIES for condition in SCENARIOS for p in PROFILES];assert len(cases)==540;rows=[]
 with ThreadPoolExecutor(max_workers=workers) as pool:
  for future in as_completed([pool.submit(run_cell,c) for c in cases]):rows.append(future.result())
 assert len(rows)==540;freeze();write(OUT/'stress_index.json',dict(status='completed',new_quality_cells=540,rows=rows));write(OUT/'stress_completion.json',dict(status='completed',cells=540,new_seeds=seeds,default_changed=False));print('STRESS MATRIX COMPLETE',flush=True)

def timing():
 freeze();assert read(OUT/'stress_completion.json')['status']=='completed';plan=read(OUT/'study_design.json')['timing'];protocol=OUT/'timing_protocol.json'
 if not protocol.exists():write(protocol,dict(locked_before_timing=True,locked_at_utc=now(),plan=plan,frozen_study_sha256=sha(OUT/'frozen_study.json'),stress_index_sha256=sha(OUT/'stress_index.json'),process_execution='One worker cell at a time, after stress completion.'))
 else:assert read(protocol)['stress_index_sha256']==sha(OUT/'stress_index.json')
 rows=[]
 for ds in DOMAINS:
  for profile in PROFILES:rows.append(run_cell(dict(kind='timing',dataset=ds,seed=31119,strategy='diverse',profile=profile,scenario='clean',phase='warmup',repetition=0)))
 for di,ds in enumerate(DOMAINS):
  for si,seed in enumerate(plan['panel_seeds']):
   for rep in range(3):
    order=PROFILES if (di+si+rep)%2==0 else list(reversed(PROFILES))
    for profile in order:rows.append(run_cell(dict(kind='timing',dataset=ds,seed=seed,strategy='diverse',profile=profile,scenario='clean',phase='measured',repetition=rep)))
 assert len(rows)==60 and sum(r['phase']=='measured' for r in rows)==54;freeze();write(OUT/'timing_index.json',dict(status='completed',serial=True,rows=rows));write(OUT/'completion.json',dict(status='completed',stress_cells=540,timing_warmup_cells=6,timing_measured_cells=54,default_changed=False));print('TIMING COMPLETE',flush=True)

def main():
 p=argparse.ArgumentParser();p.add_argument('--phase',choices=['preflight','stress','timing','all'],default='all');p.add_argument('--workers',type=int,default=4);a=p.parse_args();freeze()
 if a.phase=='preflight':preflight(a.workers)
 if a.phase in {'stress','all'}:stress(a.workers)
 if a.phase in {'timing','all'}:timing()
if __name__=='__main__':main()
