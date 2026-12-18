"""Pair S0 with the stored M0/QSC cells on the same tapes; RMST H3 as in flow-noise-stress/rmst.py."""
from pathlib import Path
from collections import defaultdict
import hashlib,json,statistics
import numpy as np
BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[3];OUT=ROOT/'reviews/static-topk-baseline-20261103';STRESS_OUT=ROOT/'reviews/flow-noise-stress-20261102'
KEYS=['full_recovery','permission_recovery','actual_feedback','review_precision','final_wsc','final_false','final_precision','false_approvals']
HORIZON=3;LAST_BATCH=7;ARMS=['S0','M0','QSC']
def read(p):return json.loads(p.read_text())
def interval(values):
 a=np.asarray(values,dtype=float);rng=np.random.default_rng(42);v=a[rng.integers(0,len(a),size=(10000,len(a)))].mean(axis=1)
 return dict(mean=float(a.mean()),ci_low=float(np.quantile(v,.025)),ci_high=float(np.quantile(v,.975)),positive=int((a>1e-12).sum()),negative=int((a<-1e-12).sum()),tie=int((abs(a)<=1e-12).sum()))
def rmst(r):
 p=Path(r['folder'])/'targets.json';assert hashlib.sha256(p.read_bytes()).hexdigest()==r['artifact_hashes']['targets.json']
 t=read(p);assert t and all(LAST_BATCH-x['activation']>=HORIZON for x in t)
 return statistics.mean(min((x['first'] if x['first'] is not None else LAST_BATCH)-x['activation'],HORIZON) for x in t)
def main():
 assert read(OUT/'execution_complete.json')['passed'] and read(STRESS_OUT/'final_audit.json')['passed']
 s0=read(OUT/'baseline_index.json')['rows'];assert len(s0)==216
 scen={r['scenario'] for r in s0};old=[r for r in read(STRESS_OUT/'stress_index.json')['rows'] if r['scenario'] in scen]
 rows=s0+old;assert len(rows)==648
 cell=defaultdict(list)
 for r in rows:cell[r['dataset'],r['scenario'],r['method'],r['seed']].append(dict(r['metrics'],rmst_h3=rmst(r),strategy=r['strategy'],request=r['request_sha256']))
 tapes=defaultdict(set)
 for k,v in cell.items():
  assert len(v)==3
  for x in v:tapes[k[0],k[3],x['strategy']].add(x['request'])
 assert all(len(v)==1 for v in tapes.values()),'Arms are not paired on identical tapes'
 keys=KEYS+['rmst_h3'];seed={k:{m:statistics.mean(x[m] for x in v) for m in keys} for k,v in cell.items()}
 summary=[];pairs=[]
 for d in ['university','workforce','edocument']:
  for c in sorted(scen):
   seeds=sorted({k[3] for k in seed if k[:2]==(d,c)});assert len(seeds)==12
   for m in ARMS:
    streams=[r for r in rows if (r['dataset'],r['scenario'],r['method'])==(d,c,m)]
    summary.append(dict(dataset=d,scenario=c,method=m,**{k:statistics.mean(seed[d,c,m,s][k] for s in seeds) for k in keys},final_false_median=statistics.median(r['metrics']['final_false'] for r in streams),unsafe_final_streams=sum(r['metrics']['final_false']>0 for r in streams),streams=len(streams)))
   for a in ['M0','QSC']:
    for k in keys:pairs.append(dict(dataset=d,scenario=c,comparison=f'{a}-S0',metric=k,**interval([seed[d,c,a,s][k]-seed[d,c,'S0',s][k] for s in seeds])))
 out=dict(design=read(OUT/'study_design.json'),summary=summary,intervals=pairs,
  rmst_note='RMST H3 uses the definition of flow-noise-stress/rmst.py and was named in the S0 design before running.')
 (OUT/'baseline_summary.json').write_text(json.dumps(out,indent=2))
 for r in summary:print(r['dataset'],r['scenario'],r['method'],' '.join(f"{k}={r[k]:.4g}" for k in keys),'unsafe',r['unsafe_final_streams'],'median_false',r['final_false_median'])
 for p in pairs:print(p['dataset'],p['scenario'],p['comparison'],p['metric'],'%.4f [%.4f; %.4f] +%d -%d =%d'%(p['mean'],p['ci_low'],p['ci_high'],p['positive'],p['negative'],p['tie']))
if __name__=='__main__':main()
