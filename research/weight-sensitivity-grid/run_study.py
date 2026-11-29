"""Lock design, preflight every configuration against the AHP preflight cells, then run the 5832-cell grid once."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
import argparse,gzip,hashlib,json,os,subprocess,sys
BASE=Path(__file__).resolve().parent;PROJECT=BASE.parents[1];ROOT=PROJECT.parent;OUT=ROOT/'reviews/weight-sensitivity-grid-20261114'
STRESS_OUT=ROOT/'reviews/flow-noise-stress-20261102';PY=PROJECT/'.research-venv/bin/python';FNS=BASE.parent/'flow-noise-stress';QFS=BASE.parent/'qsc-feedback-stress'
sys.path.insert(0,str(BASE))
from configs import grid
MODEKEY={'triage':'weighting_mode','candidate':'scoring_mode'}
def read(p):
 if p.suffix=='.gz':
  with gzip.open(p,'rt') as f:return json.load(f)
 return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2))
def environment():
 env={k:v for k,v in os.environ.items() if not k.startswith('PYTHON')};env.update(PYTHONHASHSEED='0',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1');return env
def sources():
 own={p.name:sha(p) for p in sorted(BASE.iterdir()) if p.is_file() and p.suffix in {'.py','.json'} and p.name!='analyze.py'}
 reused={'flow-noise-stress/worker.py':sha(FNS/'worker.py'),**{f'qsc-feedback-stress/{n}':sha(QFS/n) for n in ['feedback.py','stress_review.py','stress_audit.py']}}
 return dict(own=own,reused=reused,stress_lock=sha(STRESS_OUT/'study_lock.json'))
def pinned():
 r=read(ROOT/'reviews/qsc-integration-20261102/release_files.json');assert all(sha(PROJECT/k)==v for k,v in r['files'].items())
def lock():
 pinned();design=read(BASE/'design.json');p=OUT/'study_lock.json';payload=dict(source=sources())
 if p.exists():assert read(p)['source']==payload['source'],'Locked source changed'
 else:write(p,dict(payload,seeds=design['seeds'],configs=sorted(grid()),locked_at_utc=datetime.now(timezone.utc).isoformat(),outcomes_seen=False));write(OUT/'study_design.json',design)
 return design
def execute(spec):
 key='_'.join(str(spec[k]) for k in ['dataset','seed','strategy','method','weights']);folder=OUT/spec['kind']/key
 if (folder/'summary.json').exists():
  r=read(folder/'summary.json');assert all(r.get(k)==v for k,v in spec.items());assert all(sha(folder/n)==h for n,h in r['artifact_hashes'].items());return r|{'folder':str(folder)}
 assert not folder.exists(),f'Incomplete cell retained: {folder}'
 folder.parent.mkdir(parents=True,exist_ok=True)
 with folder.with_suffix('.log').open('w') as f:rc=subprocess.run([str(PY),'-P','-s','-B',str(BASE/'worker.py'),'--spec',json.dumps(spec),'--output',str(folder)],cwd=PROJECT,env=environment(),stdout=f,stderr=subprocess.STDOUT,timeout=3600).returncode
 assert rc==0,(rc,str(folder));return read(folder/'summary.json')|{'folder':str(folder)}
def expected_diff(change):
 out=set()
 for stage,c in change.items():
  if c['mode']!='ahp':out.add(f"{stage}.{MODEKEY[stage]}")
  if 'weights' in c or 'matrix' in c:out.add(f'{stage}.ahp_pairwise_matrix')
 return sorted(out)
def preflight(workers):
 p=OUT/'preflight_audit.json'
 if p.exists():assert read(p)['passed'];return
 configs=grid();specs=[dict(kind='preflight',dataset=ds,seed=31119,strategy='diverse',method=m,scenario='clean',weights=w) for w in configs for ds in ['university','workforce','edocument'] for m in ['M0','QSC']]
 checks=[]
 with ThreadPoolExecutor(max_workers=workers) as pool:
  for f in as_completed([pool.submit(execute,s) for s in specs]):
   new=f.result();ds,m,w=new['dataset'],new['method'],new['weights'];a=Path(new['folder']);b=STRESS_OUT/f'preflight/{ds}_31119_diverse_{m}_clean'
   base=read(b/'summary.json');assert new['request_sha256']==base['request_sha256'],(ds,m,w)
   ca,cb=read(a/'config.json'),read(b/'config.json')
   diff=sorted(f'{k}.{j}' if isinstance(ca[k],dict) else k for k in set(ca)|set(cb) if ca.get(k)!=cb.get(k) for j in ([x for x in ca[k] if ca[k].get(x)!=cb[k].get(x)] if isinstance(ca.get(k),dict) else [None]))
   assert diff==expected_diff(configs[w]),(ds,m,w,diff)
   assert new['metrics']['final_false']==0==new['metrics']['max_false'],(ds,m,w)
   checks.append(dict(dataset=ds,method=m,weights=w,config_diff=diff,full=new['metrics']['full_recovery'],feedback=new['metrics']['actual_feedback']))
 print('preflight passed',len(checks),flush=True)
 write(p,dict(passed=True,cells=len(checks),checks=sorted(checks,key=lambda c:(c['weights'],c['dataset'],c['method']))))
def matrix(design,workers):
 configs=sorted(grid())
 specs=[dict(kind='grid',dataset=d,seed=s,strategy=t,method=m,scenario='clean',weights=w) for w in configs for d in design['domains'] for s in design['seeds'] for t in design['strategies'] for m in design['methods']];assert len(specs)==design['cells'];rows=[]
 with ThreadPoolExecutor(max_workers=workers) as pool:
  for i,f in enumerate(as_completed([pool.submit(execute,s) for s in specs]),1):
   rows.append(f.result())
   if i%108==0:print('cells',i,'of',len(specs),datetime.now().strftime('%H:%M:%S'),flush=True)
 assert read(OUT/'study_lock.json')['source']==sources();pinned()
 tapes={(r['dataset'],r['seed'],r['strategy']):r['request_sha256'] for r in read(STRESS_OUT/'stress_index.json')['rows']}
 assert all(r['request_sha256']==tapes[r['dataset'],r['seed'],r['strategy']] for r in rows),'grid stream differs from the paired AHP stream'
 write(OUT/'grid_index.json',dict(rows=sorted(rows,key=lambda r:(r['weights'],r['dataset'],r['seed'],r['strategy'],r['method']))));write(OUT/'execution_complete.json',dict(passed=True,cells=len(rows),default_changed=False));print('EXECUTION COMPLETE',flush=True)
def main():
 p=argparse.ArgumentParser();p.add_argument('--phase',choices=['preflight','all'],default='all');p.add_argument('--workers',type=int,default=16);a=p.parse_args();design=lock();preflight(a.workers)
 if a.phase=='all':matrix(design,a.workers)
if __name__=='__main__':main()
