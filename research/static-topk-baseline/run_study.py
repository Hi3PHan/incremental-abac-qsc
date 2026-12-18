"""Lock design, preflight S0 against the M0 preflight cells, then run the 216-cell matrix once."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
import argparse,gzip,hashlib,json,os,subprocess
BASE=Path(__file__).resolve().parent;PROJECT=BASE.parents[1];ROOT=PROJECT.parent;OUT=ROOT/'reviews/static-topk-baseline-20261103'
STRESS_OUT=ROOT/'reviews/flow-noise-stress-20261102';PY=PROJECT/'.research-venv/bin/python';FNS=BASE.parent/'flow-noise-stress';QFS=BASE.parent/'qsc-feedback-stress'
def read(p):
 if p.suffix=='.gz':
  with gzip.open(p,'rt') as f:return json.load(f)
 return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2))
def environment():
 env={k:v for k,v in os.environ.items() if not k.startswith('PYTHON')};env.update(PYTHONHASHSEED='0',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1');return env
def sources():
 own={p.name:sha(p) for p in sorted(BASE.iterdir()) if p.is_file() and p.suffix in {'.py','.json'}}
 reused={'flow-noise-stress/worker.py':sha(FNS/'worker.py'),**{f'qsc-feedback-stress/{n}':sha(QFS/n) for n in ['feedback.py','stress_review.py','stress_audit.py']}}
 return dict(own=own,reused=reused,stress_lock=sha(STRESS_OUT/'study_lock.json'))
def pinned():
 r=read(ROOT/'reviews/qsc-integration-20261102/release_files.json');assert all(sha(PROJECT/k)==v for k,v in r['files'].items())
def lock():
 pinned();design=read(BASE/'design.json');p=OUT/'study_lock.json';payload=dict(source=sources())
 if p.exists():assert read(p)['source']==payload['source'],'Locked source changed'
 else:write(p,dict(payload,seeds=design['seeds'],locked_at_utc=datetime.now(timezone.utc).isoformat(),s0_outcomes_seen=False));write(OUT/'study_design.json',design)
 return design
def execute(spec):
 key='_'.join(str(spec[k]) for k in ['dataset','seed','strategy','method','scenario']);folder=OUT/spec['kind']/key
 if (folder/'summary.json').exists():
  r=read(folder/'summary.json');assert all(r.get(k)==v for k,v in spec.items());assert all(sha(folder/n)==h for n,h in r['artifact_hashes'].items());assert read(folder/'static_check.json')['status']=='passed';return r|{'folder':str(folder)}
 assert not folder.exists(),f'Incomplete cell retained: {folder}'
 folder.parent.mkdir(parents=True,exist_ok=True)
 with folder.with_suffix('.log').open('w') as f:rc=subprocess.run([str(PY),'-P','-s','-B',str(BASE/'worker.py'),'--spec',json.dumps(spec),'--output',str(folder)],cwd=PROJECT,env=environment(),stdout=f,stderr=subprocess.STDOUT,timeout=1800).returncode
 assert rc==0,(rc,str(folder));assert read(folder/'static_check.json')['status']=='passed';return read(folder/'summary.json')|{'folder':str(folder)}
def preflight():
 p=OUT/'preflight_audit.json'
 if p.exists():assert read(p)['passed'];return
 checks=[]
 for ds in ['university','workforce','edocument']:
  new=execute(dict(kind='preflight',dataset=ds,seed=31119,strategy='diverse',method='S0',scenario='clean'));a=Path(new['folder']);b=STRESS_OUT/f'preflight/{ds}_31119_diverse_M0_clean'
  base=read(b/'summary.json');assert new['request_sha256']==base['request_sha256']
  ca,cb=read(a/'config.json'),read(b/'config.json');diff=sorted(k for k in set(ca)|set(cb) if ca.get(k)!=cb.get(k));assert diff==['budget_aware_review'] and ca['budget_aware_review'] is False,(ds,diff)
  assert new['metrics']['final_false']==0==new['metrics']['max_false']
  checks.append(dict(dataset=ds,config_diff=diff,static_order=read(a/'static_check.json')['status'],full=new['metrics']['full_recovery'],feedback=new['metrics']['actual_feedback']));print('preflight',ds,checks[-1],flush=True)
 write(p,dict(passed=True,checks=checks))
def matrix(design,workers):
 specs=[dict(kind='baseline',dataset=d,seed=s,strategy=t,method='S0',scenario=c) for d in design['domains'] for s in design['seeds'] for t in design['strategies'] for c in design['scenarios']];assert len(specs)==design['cells'];rows=[]
 with ThreadPoolExecutor(max_workers=workers) as pool:
  for i,f in enumerate(as_completed([pool.submit(execute,s) for s in specs]),1):
   rows.append(f.result())
   if i%24==0:print('cells',i,'of',len(specs),datetime.now().strftime('%H:%M:%S'),flush=True)
 assert read(OUT/'study_lock.json')['source']==sources();pinned()
 tapes={(r['dataset'],r['seed'],r['strategy']):r['request_sha256'] for r in read(STRESS_OUT/'stress_index.json')['rows']}
 assert all(r['request_sha256']==tapes[r['dataset'],r['seed'],r['strategy']] for r in rows),'S0 tape differs from the paired M0/QSC tape'
 write(OUT/'baseline_index.json',dict(rows=sorted(rows,key=lambda r:(r['dataset'],r['seed'],r['strategy'],r['scenario']))));write(OUT/'execution_complete.json',dict(passed=True,cells=len(rows),default_changed=False));print('EXECUTION COMPLETE',flush=True)
def main():
 p=argparse.ArgumentParser();p.add_argument('--phase',choices=['preflight','all'],default='all');p.add_argument('--workers',type=int,default=8);a=p.parse_args();design=lock();preflight()
 if a.phase=='all':matrix(design,a.workers)
if __name__=='__main__':main()
