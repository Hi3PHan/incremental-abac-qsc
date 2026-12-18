"""Readback of every stored cell, separate from the run; run after analyze.py."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import gzip,hashlib,json,sys
BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[2];OUT=ROOT/'reviews/flow-noise-stress-20261102'
sys.path.insert(0,str(BASE.parent/'flow-end-to-end'))
from semantics import semantics_factory
def read(p):
 if p.suffix=='.gz':
  with gzip.open(p,'rt') as f:return json.load(f)
 return json.loads(p.read_text())
def check(row):
 f=Path(row['folder']);s=read(f/'summary.json')
 for n,h in s['artifact_hashes'].items():assert hashlib.sha256((f/n).read_bytes()).hexdigest()==h,(f,n)
 back=read(f/'readback.json');assert back['replay']['status']=='passed';assert (back['stress_audit'] or {}).get('status')==('passed' if s['method']=='QSC' else None)
 ref=read(f/'evaluation_reference.json.gz');pol=read(f/'batch_policies.json');sem=semantics_factory(ref['users'],ref['objects']);states=[sem(p) for p in pol];false=[len(x-sem(ref['ground_truth'][b])) for b,x in enumerate(states)];m=s['metrics']
 assert (false[-1],max(false))==(m['final_false'],m['max_false']),f;union=set();events=0
 for t in ref['targets']:
  d=set(map(tuple,t['delta']));union|=d;events+=any(d<=states[b] for b in range(t['activation'],8))
 assert abs(events/len(ref['targets'])-m['full_recovery'])<1e-12 and abs(len(union&states[-1])/len(union)-m['permission_recovery'])<1e-12,f
 tr=read(f/'feedback_trace.json.gz');ev=tr['actual'];assert len(ev)==m['actual_feedback'] and sum(e['approve'] for e in ev)==m['actual_approved'] and sum(e['false_approval'] for e in ev)==m['false_approvals'] and sum(e['truly_valid'] for e in tr['inferences'])==m['wrongly_inferred_valid'],f
 flips=sum(e['coin_uint64']*20<2**64 for e in ev);invalid_offered=sum(e['new_invalid_count']>0 for e in ev)
 return dict(dataset=s['dataset'],scenario=s['scenario'],method=s['method'],reference=hashlib.sha256(json.dumps(ref,sort_keys=True).encode()).hexdigest(),key=(s['dataset'],s['seed'],s['strategy']),events=len(ev),flips=flips,invalid_offered=invalid_offered,false_approvals=m['false_approvals'],invalid_offered_size=sum(e['new_invalid_count'] for e in ev))
def main():
 rows=read(OUT/'stress_index.json')['rows'];assert len(rows)==864
 with ProcessPoolExecutor(max_workers=6) as pool:out=list(pool.map(check,rows,chunksize=8))
 refs={};rates={}
 for r in out:
  assert refs.setdefault(tuple(r['key']),r['reference'])==r['reference'],r['key']
  a=rates.setdefault(f"{r['dataset']}/{r['scenario']}/{r['method']}",dict(events=0,flips=0,invalid_offered=0,false_approvals=0,invalid_offered_size=0))
  for k in a:a[k]+=r[k]
 for a in rates.values():a['flip_rate']=a['flips']/a['events'];a['false_approval_rate_on_invalid']=a['false_approvals']/a['invalid_offered'] if a['invalid_offered'] else None
 design=read(OUT/'study_design.json');lock=read(OUT/'study_lock.json');assert all(not (OUT/'stress'/r['folder'].split('/')[-1]/'failure.json').exists() for r in rows)
 result=dict(passed=True,cells=len(out),matched_inputs=len(refs),seeds=design['seeds'],locked_at_utc=lock['locked_at_utc'],rates=rates,default_changed=False);(OUT/'final_audit.json').write_text(json.dumps(result,indent=2));print('FINAL AUDIT PASSED',len(out),len(refs));
 for k,a in sorted(rates.items()):
  if 'symmetric' in k or 'clean' in k:print(k,a['events'],round(a['flip_rate'],4),a['invalid_offered'],a['false_approvals'],a['false_approval_rate_on_invalid'] and round(a['false_approval_rate_on_invalid'],4),a['invalid_offered_size'])
if __name__=='__main__':main()
