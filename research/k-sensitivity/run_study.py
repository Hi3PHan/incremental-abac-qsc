"""Lock design, preflight, then run 432 K-sensitivity cells with memory-aware scheduling."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
from datetime import datetime,timezone
import argparse,gzip,hashlib,json,os,subprocess
BASE=Path(__file__).resolve().parent;PROJECT=BASE.parents[1];ROOT=PROJECT.parent;OUT=ROOT/'reviews/k-sensitivity-20261118'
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
 reused={'flow-noise-stress/worker.py':sha(FNS/'worker.py'),'followup-grid/analyze.py':sha(BASE.parent/'followup-grid/analyze.py'),**{f'qsc-feedback-stress/{n}':sha(QFS/n) for n in ['feedback.py','stress_review.py','stress_audit.py']}}
 return dict(own=own,reused=reused,stress_lock=sha(STRESS_OUT/'study_lock.json'),stress_index=sha(STRESS_OUT/'stress_index.json'))
def pinned():
 r=read(ROOT/'reviews/qsc-integration-20261102/release_files.json');assert all(sha(PROJECT/k)==v for k,v in r['files'].items())
def lock():
 pinned();design=read(BASE/'design.json');p=OUT/'study_lock.json';payload=dict(source=sources())
 assert len(specs(design))==432
 if p.exists():
  assert read(p)['source']==payload['source'],'Locked source changed'
  assert read(OUT/'study_design.json')==design,'Locked design changed'
 else:write(p,dict(payload,locked_at_utc=datetime.now(timezone.utc).isoformat(),outcomes_seen=False));write(OUT/'study_design.json',design)
 return design
KEYS=['dataset','seed','strategy','method','scenario','k']
def execute(spec):
 key='_'.join(str(spec[k]) for k in KEYS);folder=OUT/spec['kind']/key
 if (folder/'summary.json').exists() and (folder/'summary.json').stat().st_size:
  r=read(folder/'summary.json');assert all(r.get(k)==v for k,v in spec.items());assert all(sha(folder/n)==h for n,h in r['artifact_hashes'].items());return r|{'folder':str(folder)}
 assert not folder.exists(),f'Incomplete cell retained: {folder}'
 folder.parent.mkdir(parents=True,exist_ok=True)
 with folder.with_suffix('.log').open('w') as f:rc=subprocess.run([str(PY),'-P','-s','-B',str(BASE/'worker.py'),'--spec',json.dumps(spec),'--output',str(folder)],cwd=PROJECT,env=environment(),stdout=f,stderr=subprocess.STDOUT,timeout=3600).returncode
 assert rc==0,(rc,str(folder));return read(folder/'summary.json')|{'folder':str(folder)}
def specs(design):
 out=[dict(kind='cells',dataset=d,seed=s,strategy=t,method=m,scenario=design['scenario'],k=k) for d in design['domains'] for s in design['seeds_paired'] for t in design['strategies'] for m in design['methods'] for k in design['k']]
 assert len(out)==design['cells'];return out
def schedule(todo,workers,edoc):
 heavy=[s for s in todo if s['dataset']=='edocument'];light=[s for s in todo if s['dataset']!='edocument'];running={};rows=[]
 with ThreadPoolExecutor(max_workers=workers) as pool:
  while heavy or light or running:
   while len(running)<workers and (heavy or light):
    n=sum(1 for s in running.values() if s['dataset']=='edocument')
    s=heavy.pop(0) if heavy and n<edoc else (light.pop(0) if light else None)
    if s is None:break
    running[pool.submit(execute,s)]=s
   done,_=wait(list(running),return_when=FIRST_COMPLETED)
   for f in done:
    rows.append(f.result());running.pop(f)
    if len(rows)%100==0:print('cells',len(rows),'of',len(todo),datetime.now().strftime('%H:%M:%S'),flush=True)
 return rows
def budget_ok(r):
 folder=Path(r['folder']);frames=read(folder/'operational_trace.json.gz');sequence=read(folder/'review_sequence.json');counts=[]
 assert read(folder/'config.json')['review_top_k']==r['k']
 assert len(frames)==len(sequence)==8
 for b,(frame,review) in enumerate(zip(frames,sequence)):
  assert frame['batch_id']==review['batch']==b
  assert frame['review_order']==review['review_order']
  n=len(frame['review_order']);assert n<=r['k'],(folder,b,n,r['k']);counts.append(n)
 assert sum(counts)==r['metrics']['actual_feedback']
 return counts
def preflight(workers,edoc):
 p=OUT/'preflight_audit.json'
 if p.exists():assert read(p)['passed'];return
 todo=[dict(kind='preflight',dataset=d,seed=31119,strategy='diverse',method='QSC',scenario='clean',k=k) for d in ['university','workforce','edocument'] for k in [5,20]]
 checks=[]
 for r in schedule(todo,workers,edoc):
  base=read(STRESS_OUT/f"preflight/{r['dataset']}_31119_diverse_QSC_clean/summary.json")
  assert r['request_sha256']==base['request_sha256'];assert r['metrics']['final_false']==0==r['metrics']['max_false']
  counts=budget_ok(r)
  checks.append(dict(dataset=r['dataset'],k=r['k'],request_sha256=r['request_sha256'],actual_feedback_by_batch=counts,full=r['metrics']['full_recovery'],feedback=r['metrics']['actual_feedback'],final_false=r['metrics']['final_false'],max_false=r['metrics']['max_false']))
 assert read(OUT/'study_lock.json')['source']==sources();pinned()
 print('preflight passed',len(checks),flush=True);write(p,dict(passed=True,checks=sorted(checks,key=lambda r:(r['dataset'],r['k']))))
def matrix(design,workers,edoc):
 baseline=[r for r in read(STRESS_OUT/'stress_index.json')['rows'] if r['scenario']=='clean' and r['method'] in design['methods'] and r['dataset'] in design['domains'] and r['seed'] in design['seeds_paired'] and r['strategy'] in design['strategies']]
 assert len(baseline)==216
 tapes={};paired={}
 for r in baseline:
  key=(r['dataset'],r['seed'],r['strategy']);assert tapes.setdefault(key,r['request_sha256'])==r['request_sha256']
  pair=(*key,r['method']);assert pair not in paired;paired[pair]=r['request_sha256']
 rows=schedule(specs(design),workers,edoc)
 assert read(OUT/'study_lock.json')['source']==sources();pinned()
 for r in rows:
  key=(r['dataset'],r['seed'],r['strategy'])
  assert r['request_sha256']==tapes[key]==paired[(*key,r['method'])],'stream differs from the paired K=10 stream'
  budget_ok(r)
 write(OUT/'k_index.json',dict(rows=sorted(rows,key=lambda r:tuple(str(r[k]) for k in KEYS))));write(OUT/'execution_complete.json',dict(passed=True,cells=len(rows),default_changed=False));print('EXECUTION COMPLETE',flush=True)
def main():
 p=argparse.ArgumentParser();p.add_argument('--phase',choices=['preflight','all'],default='all');p.add_argument('--workers',type=int,default=24);p.add_argument('--edoc',type=int,default=10);a=p.parse_args()
 assert a.workers>0 and a.edoc>0
 design=lock();preflight(a.workers,a.edoc)
 if a.phase=='all':matrix(design,a.workers,a.edoc)
if __name__=='__main__':main()
