"""Paired summary: group Saaty matrices minus original AHP (clean, seeds 31138-31149), and QSC - M0 gaps under each."""
from pathlib import Path
import json,sys
BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[2]
sys.path.insert(0,str(BASE.parent/'followup-grid'))
from analyze import KEYS,SCALE,DOMAINS,read,interval,seed_means
OUT=ROOT/'reviews/saaty-group-20261115';STRESS=ROOT/'reviews/flow-noise-stress-20261102'
def main():
 assert read(OUT/'execution_complete.json')['passed'];rows=read(OUT/'saaty_index.json')['rows'];assert len(rows)==216
 seeds=read(OUT/'study_design.json')['seeds_paired']
 ahp=[r for r in read(STRESS/'stress_index.json')['rows'] if r['scenario']=='clean']
 cells=seed_means(rows+ahp,lambda r:r.get('weights','ahp'))
 res,gaps=[],[]
 for d in DOMAINS:
  for k in KEYS:
   for m in ['M0','QSC']:
    diff=[(cells['saaty_group',d,m,s][k]-cells['ahp',d,m,s][k])*SCALE[k] for s in seeds]
    res.append(dict(dataset=d,method=m,metric=k,ahp=sum(cells['ahp',d,m,s][k] for s in seeds)/len(seeds)*SCALE[k],group=sum(cells['saaty_group',d,m,s][k] for s in seeds)/len(seeds)*SCALE[k],**interval(diff)))
   for arm in ['ahp','saaty_group']:
    gaps.append(dict(arm=arm,dataset=d,metric=k,**interval([(cells[arm,d,'QSC',s][k]-cells[arm,d,'M0',s][k])*SCALE[k] for s in seeds])))
 (OUT/'saaty_summary.json').write_text(json.dumps(dict(group_minus_ahp=res,qsc_minus_m0=gaps),indent=2))
 ex=lambda r:r['ci_low']>0 or r['ci_high']<0
 for r in res:print(f"{r['dataset']:10s} {r['method']:3s} {r['metric']:20s} ahp={r['ahp']:9.2f} group={r['group']:9.2f} d={r['mean']:+8.2f} [{r['ci_low']:+.2f},{r['ci_high']:+.2f}]{' *' if ex(r) else ''}")
 print('QSC-M0 gaps')
 for g in gaps:print(f"  {g['arm']:12s} {g['dataset']:10s} {g['metric']:20s} {g['mean']:+9.2f} [{g['ci_low']:+.2f},{g['ci_high']:+.2f}]{' *' if ex(g) else ''}")
if __name__=='__main__':main()
