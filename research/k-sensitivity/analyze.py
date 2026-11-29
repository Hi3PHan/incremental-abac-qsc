"""Paired K minus 10 summaries and QSC minus M0 gaps at K=5,10,20."""
from pathlib import Path
import json,sys
BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[2]
sys.path.insert(0,str(BASE.parent/'followup-grid'))
from analyze import KEYS,SCALE,DOMAINS,read,interval,seed_means,compare
OUT=ROOT/'reviews/k-sensitivity-20261118';STRESS=ROOT/'reviews/flow-noise-stress-20261102'
def main():
 assert read(OUT/'execution_complete.json')['passed'];rows=read(OUT/'k_index.json')['rows'];assert len(rows)==432
 design=read(OUT/'study_design.json');seeds=design['seeds_paired']
 baseline=[r for r in read(STRESS/'stress_index.json')['rows'] if r['scenario']=='clean' and r['dataset'] in design['domains'] and r['method'] in design['methods'] and r['seed'] in seeds and r['strategy'] in design['strategies']]
 assert len(baseline)==216
 cells=seed_means(rows+baseline,lambda r:r.get('k',10));res=[];gaps=[]
 for arm in [5,20]:res+=compare(cells,arm,10,['M0','QSC'],seeds)
 for arm in [5,10,20]:
  for d in DOMAINS:
   for k in KEYS:
    gaps.append(dict(k=arm,dataset=d,metric=k,**interval([(cells[arm,d,'QSC',s][k]-cells[arm,d,'M0',s][k])*SCALE[k] for s in seeds])))
 (OUT/'k_summary.json').write_text(json.dumps(dict(k_minus_10=res,qsc_minus_m0=gaps),indent=2))
 ex=lambda r:r['ci_low']>0 or r['ci_high']<0
 for r in res:print(f"K={r['arm']:2d} {r['dataset']:10s} {r['method']:3s} {r['metric']:20s} ref={r['reference_level']:8.2f} arm={r['level']:8.2f} d={r['mean']:+8.2f} [{r['ci_low']:+.2f},{r['ci_high']:+.2f}]{' *' if ex(r) else ''}")
 print('QSC-M0 gaps')
 for g in gaps:print(f"  K={g['k']:2d} {g['dataset']:10s} {g['metric']:20s} {g['mean']:+9.2f} [{g['ci_low']:+.2f},{g['ci_high']:+.2f}]{' *' if ex(g) else ''}")
if __name__=='__main__':main()
