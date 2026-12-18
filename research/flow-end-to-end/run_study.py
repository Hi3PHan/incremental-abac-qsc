from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from collections import defaultdict
from datetime import datetime,timezone
import gzip,hashlib,json,os,subprocess,sys,statistics
from semantics import semantics_factory
BASE=Path(__file__).resolve().parent;PROJECT=BASE.parents[1];ROOT=PROJECT.parent;OUT=ROOT/'reviews/flow-end-to-end-20261102';PY=PROJECT/'.research-venv/bin/python';DOMAINS=['university','workforce','edocument'];STRATEGIES=['tail','diverse','random'];SEEDS=list(range(31119,31131))
def read(p):
 if p.suffix=='.gz':
  with gzip.open(p,'rt') as f:return json.load(f)
 return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2))
def pinned():
 r=read(ROOT/'reviews/qsc-integration-20261102/release_files.json');assert all(sha(PROJECT/k)==v for k,v in r['files'].items())
def frozen():return {p.name:sha(p) for p in BASE.iterdir() if p.is_file() and p.suffix in {'.py','.json'}}
def check_frozen(lock):assert frozen()==lock['source'];pinned()
def execute(spec):
 key='_'.join(str(spec[k]) for k in ['dataset','seed','strategy','method']);key+=f"_r{spec.get('repeat',0)}";folder=OUT/spec['kind']/key
 if (folder/'summary.json').exists():
  r=read(folder/'summary.json');assert all(r.get(k)==v for k,v in spec.items());assert all(sha(folder/n)==h for n,h in r['artifact_hashes'].items());return r|{'folder':str(folder)}
 assert not folder.exists(),f'Incomplete cell retained: {folder}'
 folder.parent.mkdir(parents=True,exist_ok=True);env={k:v for k,v in os.environ.items() if not k.startswith('PYTHON')};env['PYTHONHASHSEED']='0';env['OPENBLAS_NUM_THREADS']='1';env['OMP_NUM_THREADS']='1'
 log=folder.with_suffix('.log')
 with log.open('w') as f:rc=subprocess.run([str(PY),'-P','-s','-B',str(BASE/'worker.py'),'--spec',json.dumps(spec),'--output',str(folder)],env=env,stdout=f,stderr=subprocess.STDOUT).returncode
 assert rc==0,(rc,str(log));return read(folder/'summary.json')|{'folder':str(folder)}
def safety(folder,hashes):
 folder=Path(folder);names=['evaluation_reference.json.gz','batch_policies.json','final_policy.json','config.json','review_sequence.json']
 for n in names:assert sha(folder/n)==hashes[n],(folder,n)
 ref=read(folder/names[0]);policies=read(folder/names[1]);sem=semantics_factory(ref['users'],ref['objects']);initial=sem(ref['initial_policy']);states=[];checks=[]
 assert len(policies)==8
 for b,rs in enumerate(policies):
  s=sem(rs);truth=sem(ref['ground_truth'][b]);checks.append(dict(batch=b,allowed=len(s),false_permissions=len(s-truth),P0_preserved=initial<=s));states.append(s)
 assert sem(read(folder/'final_policy.json'))==states[-1]
 union=set();events=[]
 for t in ref['targets']:
  delta=set(map(tuple,t['delta']));union|=delta;events.append(any(delta<=states[b] for b in range(t['activation'],8)))
 return dict(max_false=max(c['false_permissions'] for c in checks),final_false=checks[-1]['false_permissions'],minimum_precision=min(1-c['false_permissions']/c['allowed'] if c['allowed'] else 1. for c in checks),P0_preserved=all(c['P0_preserved'] for c in checks),full_recovery=sum(events)/len(events),permission_recovery=len(union&states[-1])/len(union),batch_checks=checks)
def cached(r):
 root=ROOT/'reviews/log-qreview-compression-multidomain-20261102';folder=root/r['folder'];a=safety(folder,r['artifact_hashes']);assert abs(a['full_recovery']-r['heldout_recovery_rate'])<1e-12 and abs(a['permission_recovery']-r['target_coverage_micro'])<1e-12
 method='QSC' if r['method']=='QSC' else 'QSW' if r['dataset']=='workforce' else 'V'
 metrics={**{k:a[k] for k in ['max_false','final_false','minimum_precision','full_recovery','permission_recovery']},'actual_feedback':r['total_reviewed'],'actual_approved':r['total_approved'],'review_precision':r['review_precision'],'final_wsc':r['final_policy_wsc']}
 row=dict(dataset=r['dataset'],seed=r['seed'],strategy=r['strategy'],method=method,request_sha256=r['request_sha256'],folder=str(folder),metrics=metrics,artifact_hashes=r['artifact_hashes'],cached=True,audit=a);write(OUT/'cached_audits'/f"{r['dataset']}_{r['seed']}_{r['strategy']}_{method}.json",row);return row
def preflight():
 checks=[]
 for dn,idx,ds,seed,st,methods in [('log-qreview-independent-validation-20261101','confirmation_index.json',d,31035,'tail',['M0','V']) for d in DOMAINS]+[('log-qreview-single-subject-workforce-20261102','pilot_index.json','workforce',31059,'diverse',['M0','V','QSW'])]:
  root=ROOT/'reviews'/dn;old=read(root/idx)['rows']
  for method in methods:
   r=next(r for r in old if (r['dataset'],r['seed'],r['strategy'],r['method'])==(ds,seed,st,method));new=execute(dict(kind='preflight',dataset=ds,seed=seed,strategy=st,method=method));a=Path(new['folder']);b=root/r['folder']
   assert new['request_sha256']==r['request_sha256']
   for n in ['batch_policies.json','final_policy.json','review_sequence.json']:assert read(a/n)==read(b/n),(method,ds,n)
   ca,cb=read(a/'config.json'),read(b/'config.json')
   for k in ca.keys()|cb.keys():assert ca.get(k,False)==cb.get(k,False),(ds,method,k)
   assert new['metrics']['actual_feedback']==r['total_reviewed'] and new['metrics']['actual_approved']==r['total_approved']
   checks.append(dict(dataset=ds,seed=seed,strategy=st,method=method,exact=True));print('preflight',len(checks),'of9',flush=True)
 write(OUT/'preflight_audit.json',dict(passed=True,checks=checks))
def quality(lock):
 index=ROOT/'reviews/log-qreview-compression-multidomain-20261102/confirmation_index.json';source=read(index)['rows'];assert len(source)==216
 rows=[]
 with ThreadPoolExecutor(max_workers=3) as pool:
  futures=[pool.submit(cached,r) for r in source]
  for f in as_completed(futures):
   rows.append(f.result())
   if len(rows)%36==0:print('cached audited',len(rows),'of216',flush=True)
 specs=[dict(kind='quality',dataset=d,seed=s,strategy=t,method=m) for d in DOMAINS for s in SEEDS for t in STRATEGIES for m in (['M0','V'] if d=='workforce' else ['M0'])]
 assert len(specs)==144
 with ThreadPoolExecutor(max_workers=3) as pool:
  futures=[pool.submit(execute,s) for s in specs]
  for i,f in enumerate(as_completed(futures),1):
   r=f.result();a=safety(r['folder'],r['artifact_hashes']);assert all(abs(r['metrics'][k]-a[k])<1e-12 for k in ['max_false','final_false','minimum_precision','full_recovery','permission_recovery']);r['audit']=a;r['cached']=False;rows.append(r)
   if i%12==0:print('new quality',i,'of144',flush=True)
 assert len(rows)==360
 for d in DOMAINS:
  for s in SEEDS:
   for t in STRATEGIES:
    group=[r for r in rows if (r['dataset'],r['seed'],r['strategy'])==(d,s,t)];assert len(group)==(4 if d=='workforce' else 3);assert len({r['request_sha256'] for r in group})==1
    # All arms use identical users, objects, targets and time-indexed truth.
    refs=[read(Path(r['folder'])/'evaluation_reference.json.gz') for r in group];assert all(ref==refs[0] for ref in refs)
 check_frozen(lock);write(OUT/'quality_index.json',dict(rows=sorted(rows,key=lambda r:(r['dataset'],r['seed'],r['strategy'],r['method'])),cached_index_sha256=sha(index)))
 safe=all(r['metrics']['max_false']==0 and r['audit']['P0_preserved'] for r in rows);write(OUT/'quality_gate.json',dict(passed=safe,cells=360,new=144,cached=216,snapshots=2880,identical_input_truth_targets=True))
 assert safe,'Unsafe quality output: timing blocked'
 return rows
def timing(rows,lock):
 by={(r['dataset'],r['seed'],r['strategy'],r['method']):r for r in rows};measured=[];warm=[]
 for ds in DOMAINS:
  for m in ['M0','QSC']:warm.append(execute(dict(kind='warmup',dataset=ds,seed=31119,strategy='tail',method=m)))
 write(OUT/'warmup_index.json',warm)
 for di,ds in enumerate(DOMAINS):
  for si,seed in enumerate([31119,31124,31130]):
   for ti,st in enumerate(STRATEGIES):
    for rep in range(3):
     order=['M0','QSC'] if (di+si+ti+rep)%2==0 else ['QSC','M0']
     for m in order:
      r=execute(dict(kind='timing',dataset=ds,seed=seed,strategy=st,method=m,repeat=rep));base=by[ds,seed,st,m];assert r['request_sha256']==base['request_sha256']
      for n in ['batch_policies.json','final_policy.json','review_sequence.json']:assert read(Path(r['folder'])/n)==read(Path(base['folder'])/n),(ds,seed,st,m,n)
      for k in r['metrics']:assert abs(r['metrics'][k]-base['metrics'][k])<1e-12,(k,r['metrics'][k],base['metrics'][k])
      r['quality_equivalent']=True;measured.append(r);write(OUT/'timing_index.json',measured)
     print('timing',len(measured),'of162',ds,flush=True)
 check_frozen(lock);assert len(measured)==162;write(OUT/'timing_gate.json',dict(passed=True,serial=True,measured=162,warmups=6,all_quality_equivalent=True))
def main():
 assert read(OUT/'existing_safety_gate.json')['passed'];pinned();lock=dict(source=frozen(),locked_at_utc=datetime.now(timezone.utc).isoformat(),existing_safety_gate_sha256=sha(OUT/'existing_safety_gate.json'),release_files_sha256=sha(ROOT/'reviews/qsc-integration-20261102/release_files.json'))
 path=OUT/'study_lock.json'
 if path.exists():
  lock=read(path);check_frozen(lock)
 else:write(path,lock);write(OUT/'study_design.json',read(BASE/'design.json'))
 preflight()
 if (OUT/'quality_index.json').exists():
  assert read(OUT/'quality_gate.json')['passed'];rows=read(OUT/'quality_index.json')['rows']
 else:rows=quality(lock)
 timing(rows,lock);write(OUT/'execution_complete.json',dict(passed=True,default_changed=False,quality_cells=360,timing_runs=162));print('EXECUTION COMPLETE',flush=True)
if __name__=='__main__':main()
