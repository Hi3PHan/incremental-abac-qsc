"""Lock design, preflight, then run the 1404 follow-up cells once with memory-aware scheduling."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
from datetime import datetime,timezone
from fractions import Fraction
import argparse,gzip,hashlib,json,os,subprocess,sys
BASE=Path(__file__).resolve().parent;PROJECT=BASE.parents[1];ROOT=PROJECT.parent;OUT=ROOT/'reviews/followup-grid-20261114'
STRESS_OUT=ROOT/'reviews/flow-noise-stress-20261102';PY=PROJECT/'.research-venv/bin/python';FNS=BASE.parent/'flow-noise-stress';QFS=BASE.parent/'qsc-feedback-stress';GRID=BASE.parent/'weight-sensitivity-grid'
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
 reused={'flow-noise-stress/worker.py':sha(FNS/'worker.py'),'weight-sensitivity-grid/configs.py':sha(GRID/'configs.py'),**{f'qsc-feedback-stress/{n}':sha(QFS/n) for n in ['feedback.py','stress_review.py','stress_audit.py']}}
 return dict(own=own,reused=reused,stress_lock=sha(STRESS_OUT/'study_lock.json'))
def pinned():
 r=read(ROOT/'reviews/qsc-integration-20261102/release_files.json');assert all(sha(PROJECT/k)==v for k,v in r['files'].items())
def lock():
 pinned();design=read(BASE/'design.json');p=OUT/'study_lock.json';payload=dict(source=sources())
 if p.exists():assert read(p)['source']==payload['source'],'Locked source changed'
 else:write(p,dict(payload,locked_at_utc=datetime.now(timezone.utc).isoformat(),outcomes_seen=False));write(OUT/'study_design.json',design)
 return design
KEYS=['experiment','dataset','seed','strategy','method','scenario','weights','gamma']
def execute(spec):
 key='_'.join(str(spec[k]) for k in KEYS);folder=OUT/spec['kind']/key
 if (folder/'summary.json').exists() and (folder/'summary.json').stat().st_size:
  r=read(folder/'summary.json');assert all(r.get(k)==v for k,v in spec.items());assert all(sha(folder/n)==h for n,h in r['artifact_hashes'].items());return r|{'folder':str(folder)}
 assert not folder.exists(),f'Incomplete cell retained: {folder}'
 folder.parent.mkdir(parents=True,exist_ok=True)
 with folder.with_suffix('.log').open('w') as f:rc=subprocess.run([str(PY),'-P','-s','-B',str(BASE/'worker.py'),'--spec',json.dumps(spec),'--output',str(folder)],cwd=PROJECT,env=environment(),stdout=f,stderr=subprocess.STDOUT,timeout=3600).returncode
 assert rc==0,(rc,str(folder));return read(folder/'summary.json')|{'folder':str(folder)}
def specs(design):
 D,T=design['domains'],design['strategies'];out=[]
 for w in ['ahp','dominant_triage_support','oat_triage_support_double']:
  out+=[dict(kind='cells',experiment='E1',dataset=d,seed=s,strategy=t,method='QSC',scenario='clean',weights=w,gamma=1) for d in D for s in design['seeds_fresh'] for t in T]
 for g in [2,3]:
  out+=[dict(kind='cells',experiment='E2',dataset=d,seed=s,strategy=t,method='QSC',scenario='clean',weights='ahp',gamma=g) for d in D for s in design['seeds_fresh'] for t in T]
 for w in ['equal','ewm','dominant_candidate_reliability','dominant_triage_support']:
  out+=[dict(kind='cells',experiment='E3',dataset=d,seed=s,strategy=t,method=m,scenario='symmetric_flip_5pct',weights=w,gamma=1) for d in D for s in design['seeds_paired'] for t in T for m in ['M0','QSC']]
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
def gamma_ok(folder,gamma):
 fr=read(folder/'operational_trace.json.gz');n=0
 for f in fr:
  wsc={c['candidate_id']:c['wsc'] for c in f['candidates']}
  for s in f['review_selection']:
   q=Fraction(s['q_numerator'],s['q_denominator']);d,m=s['demand_count'],s['new_allow_count']
   assert q==Fraction(d)*Fraction(d,m)**gamma/(1+Fraction(str(wsc[s['candidate_id']]))),(folder,s['candidate_id']);n+=1
 return n
def preflight(workers,edoc):
 p=OUT/'preflight_audit.json'
 if p.exists():assert read(p)['passed'];return
 todo=[dict(kind='preflight',experiment=e,dataset=d,seed=31119,strategy='diverse',method='QSC',scenario='clean',weights=w,gamma=g) for d in ['university','workforce','edocument'] for e,w,g in [('E1','dominant_triage_support',1),('E1','oat_triage_support_double',1),('E2','ahp',2),('E2','ahp',3),('E3','ewm',1)]]
 checks=[]
 for r in schedule(todo,workers,edoc):
  base=read(STRESS_OUT/f"preflight/{r['dataset']}_31119_diverse_QSC_clean/summary.json")
  assert r['request_sha256']==base['request_sha256'];assert r['metrics']['final_false']==0==r['metrics']['max_false']
  q=gamma_ok(Path(r['folder']),r['gamma']) if r['gamma']!=1 else None
  checks.append(dict(experiment=r['experiment'],dataset=r['dataset'],weights=r['weights'],gamma=r['gamma'],q_checked=q,full=r['metrics']['full_recovery'],feedback=r['metrics']['actual_feedback']))
 print('preflight passed',len(checks),flush=True);write(p,dict(passed=True,checks=checks))
def matrix(design,workers,edoc):
 all_specs=specs(design);rows=schedule(all_specs,workers,edoc)
 assert read(OUT/'study_lock.json')['source']==sources();pinned()
 tapes={(r['dataset'],r['seed'],r['strategy']):r['request_sha256'] for r in read(STRESS_OUT/'stress_index.json')['rows']}
 by={}
 for r in rows:
  k=(r['dataset'],r['seed'],r['strategy'])
  if k in tapes:assert r['request_sha256']==tapes[k],'E3 stream differs from the paired AHP stream'
  assert by.setdefault(k,r['request_sha256'])==r['request_sha256'],'flows on one stream saw different requests'
 for r in rows:
  if r['gamma']!=1:gamma_ok(Path(r['folder']),r['gamma'])
 write(OUT/'followup_index.json',dict(rows=sorted(rows,key=lambda r:tuple(str(r[k]) for k in KEYS))));write(OUT/'execution_complete.json',dict(passed=True,cells=len(rows),default_changed=False));print('EXECUTION COMPLETE',flush=True)
def main():
 p=argparse.ArgumentParser();p.add_argument('--phase',choices=['preflight','all'],default='all');p.add_argument('--workers',type=int,default=24);p.add_argument('--edoc',type=int,default=10);a=p.parse_args()
 design=lock();preflight(a.workers,a.edoc)
 if a.phase=='all':matrix(design,a.workers,a.edoc)
if __name__=='__main__':main()
