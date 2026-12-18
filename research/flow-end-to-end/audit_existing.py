from pathlib import Path
from collections import defaultdict
import hashlib,json,gzip,sys
from semantics import semantics_factory
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'reviews/flow-end-to-end-20261102'
def read(p):
 if p.suffix=='.gz':
  with gzip.open(p,'rt') as f:return json.load(f)
 return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,indent=2))
def main():
 specs=[('log-qreview-independent-validation-20261101','confirmation_index.json',{'M0','V'}),('log-qreview-single-subject-workforce-20261102','pilot_index.json',{'M0','V','QSW'})];rows=[];sources=[]
 for dn,index,methods in specs:
  root=ROOT/'reviews'/dn;idx=root/index;sources.append(dict(path=str(idx),sha256=sha(idx)))
  for r in read(idx)['rows']:
   if r['method'] not in methods:continue
   folder=root/r['folder'];names=['evaluation_reference.json.gz','batch_policies.json','final_policy.json'];receipts={}
   for name in names:
    actual=sha(folder/name);assert actual==r['artifact_hashes'][name],(folder,name);receipts[name]=actual
   ref=read(folder/names[0]);policies=read(folder/names[1]);final=read(folder/names[2]);assert len(policies)==len(ref['ground_truth'])==8
   sem=semantics_factory(ref['users'],ref['objects']);initial=sem(ref['initial_policy']);checks=[];previous=initial;wrong_union=set();false_grants=0
   for b,rs in enumerate(policies):
    allowed=sem(rs);truth=sem(ref['ground_truth'][b]);wrong=allowed-truth;wrong_union|=wrong;false_grants+=len((allowed-previous)-truth)
    checks.append(dict(batch=b,allowed=len(allowed),truth=len(truth),false_permissions=len(wrong),false_new_permissions=len((allowed-previous)-truth),precision=len(allowed&truth)/len(allowed) if allowed else 1.,P0_preserved=initial<=allowed,examples=sorted(wrong)[:5]));previous=allowed
   assert sem(final)==previous
   assert abs(checks[-1]['precision']-r['final_policy_precision'])<1e-12
   rows.append(dict(cohort=dn,dataset=r['dataset'],seed=r['seed'],strategy=r['strategy'],method=r['method'],folder=str(folder),artifact_hashes=receipts,batches=checks,final_false=checks[-1]['false_permissions'],ever_false=len(wrong_union),false_new_grant_events=false_grants,final_precision=checks[-1]['precision']))
   if len(rows)%30==0:print('audited',len(rows),flush=True)
 grouped=defaultdict(list)
 for r in rows:grouped[r['cohort'],r['dataset'],r['method']].append(r)
 groups=[dict(cohort=k[0],dataset=k[1],method=k[2],streams=len(v),batch_snapshots=8*len(v),final_false_sum=sum(r['final_false'] for r in v),ever_false_sum=sum(r['ever_false'] for r in v),maximum_false_any_batch=max(b['false_permissions'] for r in v for b in r['batches']),minimum_precision=min(b['precision'] for r in v for b in r['batches'])) for k,v in sorted(grouped.items())]
 safe=all(r['ever_false']==0 and all(b['P0_preserved'] for b in r['batches']) for r in rows)
 write(OUT/'existing_safety_cells.json',rows);write(OUT/'existing_safety_gate.json',dict(passed=safe,criterion='zero unauthorized permissions at all eight snapshots, not only final; P0 retained',streams=len(rows),snapshots=8*len(rows),groups=groups,sources=sources,audit_source_sha256=sha(Path(__file__)),semantics_source_sha256=sha(Path(__file__).with_name('semantics.py')),limitation='Fixed finite catalogues and perfect fresh simulated reviewer; no claim about noisy human feedback'))
 print(json.dumps(dict(passed=safe,streams=len(rows),groups=groups)),flush=True)
if __name__=='__main__':main()
