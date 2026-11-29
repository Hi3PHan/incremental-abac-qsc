"""Paired summaries for E1 (triage weights, fresh seeds), E2 (Q exponent) and E3 (weights under 5% flipped feedback)."""
from pathlib import Path
from collections import defaultdict
import json,statistics
import numpy as np
BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[2]
OUT=ROOT/'reviews/followup-grid-20261114';STRESS=ROOT/'reviews/flow-noise-stress-20261102'
KEYS=['full_recovery','permission_recovery','actual_feedback','review_precision','final_false']
SCALE={'full_recovery':100,'permission_recovery':100,'actual_feedback':1,'review_precision':100,'final_false':1}
DOMAINS=['university','workforce','edocument']
def read(p):return json.loads(p.read_text())
def interval(values):
 a=np.asarray(values,dtype=float);rng=np.random.default_rng(42);v=a[rng.integers(0,len(a),size=(10000,len(a)))].mean(axis=1)
 return dict(mean=float(a.mean()),ci_low=float(np.quantile(v,.025)),ci_high=float(np.quantile(v,.975)),up=int((a>1e-12).sum()),down=int((a<-1e-12).sum()),tie=int((abs(a)<=1e-12).sum()))
def seed_means(rows,arm):
 g=defaultdict(list)
 for r in rows:g[arm(r),r['dataset'],r['method'],r['seed']].append(r)
 for k,v in g.items():assert len(v)==3,k
 return {k:{m:statistics.mean(r['metrics'][m] for r in v) for m in KEYS} for k,v in g.items()}
def compare(cells,arm,ref,methods,seeds):
 out=[]
 for d in DOMAINS:
  for m in methods:
   for k in KEYS:
    diff=[(cells[arm,d,m,s][k]-cells[ref,d,m,s][k])*SCALE[k] for s in seeds]
    out.append(dict(arm=arm,reference=ref,dataset=d,method=m,metric=k,level=statistics.mean(cells[arm,d,m,s][k] for s in seeds)*SCALE[k],
                    reference_level=statistics.mean(cells[ref,d,m,s][k] for s in seeds)*SCALE[k],**interval(diff)))
 return out
def main():
 assert read(OUT/'execution_complete.json')['passed'];rows=read(OUT/'followup_index.json')['rows'];assert len(rows)==1404
 design=read(OUT/'study_design.json');fresh,paired=design['seeds_fresh'],design['seeds_paired']
 e12=[r for r in rows if r['experiment'] in ('E1','E2')]
 cells=seed_means(e12,lambda r:r['weights'] if r['gamma']==1 else f"gamma{r['gamma']}")
 res=[]
 for arm in ['dominant_triage_support','oat_triage_support_double']:res+=[dict(experiment='E1',**x) for x in compare(cells,arm,'ahp',['QSC'],fresh)]
 for arm in ['gamma2','gamma3']:res+=[dict(experiment='E2',**x) for x in compare(cells,arm,'ahp',['QSC'],fresh)]
 ahp_flip=[r for r in read(STRESS/'stress_index.json')['rows'] if r['scenario']=='symmetric_flip_5pct']
 cells3=seed_means([r for r in rows if r['experiment']=='E3']+ahp_flip,lambda r:r.get('weights','ahp') if r.get('experiment')=='E3' else 'ahp')
 for arm in ['equal','ewm','dominant_candidate_reliability','dominant_triage_support']:res+=[dict(experiment='E3',**x) for x in compare(cells3,arm,'ahp',['M0','QSC'],paired)]
 # E3: does the QSC - M0 gap under flips keep its sign?
 gaps=[]
 for arm in ['ahp','equal','ewm','dominant_candidate_reliability','dominant_triage_support']:
  for d in DOMAINS:
   for k in KEYS:
    gaps.append(dict(arm=arm,dataset=d,metric=k,**interval([(cells3[arm,d,'QSC',s][k]-cells3[arm,d,'M0',s][k])*SCALE[k] for s in paired])))
 (OUT/'followup_summary.json').write_text(json.dumps(dict(results=res,e3_qsc_minus_m0=gaps),indent=2))
 ex=lambda r:r['ci_low']>0 or r['ci_high']<0
 for r in res:
  if r['metric']!='final_false' or r['experiment']=='E3':
   print(f"{r['experiment']} {r['arm']:31s} {r['dataset']:10s} {r['method']:3s} {r['metric']:20s} ref={r['reference_level']:8.2f} arm={r['level']:8.2f} d={r['mean']:+8.2f} [{r['ci_low']:+.2f},{r['ci_high']:+.2f}]{' *' if ex(r) else ''}")
 print('E3 QSC-M0 gaps');[print(f"  {g['arm']:31s} {g['dataset']:10s} {g['metric']:20s} {g['mean']:+9.2f} [{g['ci_low']:+.2f},{g['ci_high']:+.2f}]") for g in gaps]
if __name__=='__main__':main()
