"""Paired summaries by scenario; every adverse stream is kept."""
from pathlib import Path
from collections import defaultdict
import json,statistics
import numpy as np
BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[2];OUT=ROOT/'reviews/flow-noise-stress-20261102'
KEYS=['full_recovery','permission_recovery','actual_feedback','actual_approved','review_precision','final_wsc','final_false','max_false','final_precision','minimum_precision','false_approvals','false_rejections','inferred_rejections','wrongly_inferred_valid']
WORSE_IF_HIGHER={'actual_feedback','final_wsc','final_false','max_false','false_approvals','false_rejections','wrongly_inferred_valid'}
def read(p):return json.loads(p.read_text())
def write(p,x):p.write_text(json.dumps(x,indent=2))
def interval(values):
 a=np.asarray(values,dtype=float);rng=np.random.default_rng(42);v=a[rng.integers(0,len(a),size=(10000,len(a)))].mean(axis=1)
 return dict(mean=float(a.mean()),ci_low=float(np.quantile(v,.025)),ci_high=float(np.quantile(v,.975)),positive=int((a>1e-12).sum()),negative=int((a<-1e-12).sum()),tie=int((abs(a)<=1e-12).sum()))
def main():
 assert read(OUT/'execution_complete.json')['passed'];rows=read(OUT/'stress_index.json')['rows'];assert len(rows)==864
 groups=defaultdict(list)
 for r in rows:groups[r['dataset'],r['scenario'],r['method'],r['seed']].append(r)
 seedrows=[]
 for (d,c,m,s),v in sorted(groups.items()):
  assert len(v)==3;seedrows.append(dict(dataset=d,scenario=c,method=m,seed=s,**{k:statistics.mean(r['metrics'][k] for r in v) for k in KEYS}))
 by=defaultdict(list)
 for r in seedrows:by[r['dataset'],r['scenario'],r['method']].append(r)
 streams=defaultdict(list)
 for r in rows:streams[r['dataset'],r['scenario'],r['method']].append(r)
 summary=[]
 for key,v in sorted(by.items()):
  st=streams[key];sizes=[x for r in st for x in r['false_approval_invalid_sizes']]
  summary.append(dict(dataset=key[0],scenario=key[1],method=key[2],seeds=len(v),streams=len(st),**{k:statistics.mean(r[k] for r in v) for k in KEYS},final_false_median=statistics.median(r['metrics']['final_false'] for r in st),unsafe_final_streams=sum(r['metrics']['final_false']>0 for r in st),unsafe_any_batch_streams=sum(r['metrics']['max_false']>0 for r in st),P0_lost_streams=sum(not r['metrics']['P0_preserved'] for r in st),false_approval_count=len(sizes),invalid_per_false_approval_median=statistics.median(sizes) if sizes else None,invalid_per_false_approval_mean=statistics.mean(sizes) if sizes else None,invalid_per_false_approval_max=max(sizes) if sizes else None))
 pairs=[];adverse=[];own=[]
 cell={(r['dataset'],r['scenario'],r['method'],r['seed']):r for r in seedrows}
 for d in sorted({r['dataset'] for r in rows}):
  for c in sorted({r['scenario'] for r in rows}):
   seeds=sorted({r['seed'] for r in rows})
   for k in KEYS:pairs.append(dict(dataset=d,scenario=c,metric=k,comparison='QSC-M0',**interval([cell[d,c,'QSC',s][k]-cell[d,c,'M0',s][k] for s in seeds])))
   if c!='clean':
    for m in ['M0','QSC']:
     for k in ['full_recovery','permission_recovery']:own.append(dict(dataset=d,scenario=c,method=m,metric=k,comparison='noisy-clean',**interval([cell[d,c,m,s][k]-cell[d,'clean',m,s][k] for s in seeds])))
 control={(r['dataset'],r['seed'],r['strategy'],r['scenario']):r for r in rows if r['method']=='M0'}
 for r in rows:
  if r['method']!='QSC':continue
  b=control[r['dataset'],r['seed'],r['strategy'],r['scenario']]
  for k in ['full_recovery','permission_recovery','final_false','max_false','actual_feedback','review_precision']:
   delta=r['metrics'][k]-b['metrics'][k]
   if (delta>1e-12 if k in WORSE_IF_HIGHER else delta<-1e-12):adverse.append(dict(dataset=r['dataset'],seed=r['seed'],strategy=r['strategy'],scenario=r['scenario'],metric=k,delta=delta))
 write(OUT/'summary.json',summary);write(OUT/'seed_metrics.json',seedrows);write(OUT/'intervals.json',pairs);write(OUT/'noise_vs_clean.json',own);write(OUT/'all_adverse_streams.json',adverse);write(OUT/'analysis_complete.json',dict(passed=True,cells=len(rows),adverse=len(adverse)));print('ANALYSIS COMPLETE',len(adverse),flush=True)
if __name__=='__main__':main()
