"""Lock design and seeds, prove clean replays, then run the 864-cell matrix once."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
import argparse,gzip,hashlib,json,os,re,subprocess,sys
BASE=Path(__file__).resolve().parent;PROJECT=BASE.parents[1];ROOT=PROJECT.parent;OUT=ROOT/'reviews/flow-noise-stress-20261102';PY=PROJECT/'.research-venv/bin/python';STRESS=BASE.parent/'qsc-feedback-stress';FLOW=BASE.parent/'flow-end-to-end'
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
 reused={f'qsc-feedback-stress/{n}':sha(STRESS/n) for n in ['feedback.py','stress_review.py','stress_audit.py','test_feedback.py']};reused['flow-end-to-end/semantics.py']=sha(FLOW/'semantics.py')
 return dict(own=own,reused=reused,release_files_sha256=sha(ROOT/'reviews/qsc-integration-20261102/release_files.json'))
def pinned():
 r=read(ROOT/'reviews/qsc-integration-20261102/release_files.json');assert all(sha(PROJECT/k)==v for k,v in r['files'].items())
def seeds_unused(seeds):
 used=set(read(ROOT/'reviews/qsc-feedback-stress-20261102/seed_registry.json')['used_or_reserved_seeds']);hits=set()
 # Execution indexes and designs across every study: a seed in one of them was already seen.
 for p in list((ROOT/'reviews').glob('*/*index*.json'))+list((ROOT/'reviews').glob('*/study_design.json'))+list((PROJECT/'research').glob('*/design*.json')):
  if p==BASE/'design.json' or p.parent==OUT:continue
  hits|={int(x) for x in re.findall(r'\b(311[3-4][0-9])\b',p.read_text(errors='ignore'))}
 clash=sorted(set(seeds)&(used|hits));assert not clash,f'Seeds already used: {clash}'
 return dict(registry_seeds=len(used),seeds_scanned_in_blocks=sorted(hits))
def lock():
 pinned();design=read(BASE/'design.json');p=OUT/'study_lock.json';payload=dict(source=sources())
 if p.exists():assert read(p)['source']==payload['source'],'Locked source changed'
 else:write(p,dict(payload,seed_check=seeds_unused(design['seeds']),seeds=design['seeds'],locked_at_utc=datetime.now(timezone.utc).isoformat(),inputs_generated=False));write(OUT/'study_design.json',design)
 return design
def execute(spec):
 key='_'.join(str(spec[k]) for k in ['dataset','seed','strategy','method','scenario']);folder=OUT/spec['kind']/key
 if (folder/'summary.json').exists():
  r=read(folder/'summary.json');assert all(r.get(k)==v for k,v in spec.items());assert all(sha(folder/n)==h for n,h in r['artifact_hashes'].items());return r|{'folder':str(folder)}
 assert not folder.exists(),f'Incomplete cell retained: {folder}'
 folder.parent.mkdir(parents=True,exist_ok=True)
 with folder.with_suffix('.log').open('w') as f:rc=subprocess.run([str(PY),'-P','-s','-B',str(BASE/'worker.py'),'--spec',json.dumps(spec),'--output',str(folder)],cwd=PROJECT,env=environment(),stdout=f,stderr=subprocess.STDOUT,timeout=1800).returncode
 assert rc==0,(rc,str(folder));return read(folder/'summary.json')|{'folder':str(folder)}
def preflight():
 p=OUT/'preflight_audit.json'
 if p.exists():assert read(p)['passed'];return
 log=OUT/'adapter_tests.log'
 with log.open('w') as f:rc=subprocess.run([str(PY),'-B','test_feedback.py'],cwd=STRESS,env=environment(),stdout=f,stderr=subprocess.STDOUT).returncode
 assert rc==0 and log.read_text().rstrip().endswith('OK'),'Adapter tests failed'
 old={(r['dataset'],r['seed'],r['strategy'],r['method']):r for r in read(ROOT/'reviews/flow-end-to-end-20261102/quality_index.json')['rows']};checks=[]
 for ds in ['university','workforce','edocument']:
  for m in ['M0','QSC']:
   new=execute(dict(kind='preflight',dataset=ds,seed=31119,strategy='diverse',method=m,scenario='clean'));base=old[ds,31119,'diverse',m];a,b=Path(new['folder']),Path(base['folder'])
   assert new['request_sha256']==base['request_sha256']
   for n in ['batch_policies.json','final_policy.json','review_sequence.json']:assert read(a/n)==read(b/n),(ds,m,n)
   for k in ['actual_feedback','actual_approved','full_recovery','permission_recovery','final_wsc']:assert abs(new['metrics'][k]-base['metrics'][k])<1e-12,(ds,m,k)
   assert new['metrics']['final_false']==0==new['metrics']['max_false'];checks.append(dict(dataset=ds,method=m,exact=True));print('preflight',len(checks),'of6',flush=True)
 write(p,dict(passed=True,adapter_tests='OK',clean_replays=checks))
def matrix(design,workers):
 specs=[dict(kind='stress',dataset=d,seed=s,strategy=t,method=m,scenario=c) for d in design['domains'] for s in design['seeds'] for t in design['strategies'] for c in design['scenarios'] for m in design['methods']];assert len(specs)==design['cells'];rows=[]
 with ThreadPoolExecutor(max_workers=workers) as pool:
  for i,f in enumerate(as_completed([pool.submit(execute,s) for s in specs]),1):
   rows.append(f.result())
   if i%24==0:print('cells',i,'of',len(specs),datetime.now().strftime('%H:%M:%S'),flush=True)
 assert read(OUT/'study_lock.json')['source']==sources();pinned()
 for d in design['domains']:
  for s in design['seeds']:
   for t in design['strategies']:
    assert len({r['request_sha256'] for r in rows if (r['dataset'],r['seed'],r['strategy'])==(d,s,t)})==1,(d,s,t)
 write(OUT/'stress_index.json',dict(rows=sorted(rows,key=lambda r:(r['dataset'],r['seed'],r['strategy'],r['scenario'],r['method']))));write(OUT/'execution_complete.json',dict(passed=True,cells=len(rows),default_changed=False));print('EXECUTION COMPLETE',flush=True)
def main():
 p=argparse.ArgumentParser();p.add_argument('--phase',choices=['preflight','all'],default='all');p.add_argument('--workers',type=int,default=6);a=p.parse_args();design=lock();preflight()
 if a.phase=='all':matrix(design,a.workers)
if __name__=='__main__':main()
