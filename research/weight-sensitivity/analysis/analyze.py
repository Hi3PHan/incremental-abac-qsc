"""Pair equal-weight cells with the stored AHP cells on the same tapes; RMST H3 as in flow-noise-stress/rmst.py."""
from pathlib import Path
from collections import defaultdict
import hashlib,json,statistics
import numpy as np
BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[3];OUT=ROOT/'reviews/weight-sensitivity-20261103';STRESS_OUT=ROOT/'reviews/flow-noise-stress-20261102'
KEYS=['full_recovery','permission_recovery','actual_feedback','review_precision','final_wsc','final_false']
HORIZON=3;LAST_BATCH=7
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
 eq=read(OUT/'sensitivity_index.json')['rows'];assert len(eq)==216
 ahp=[dict(r,weights='ahp') for r in read(STRESS_OUT/'stress_index.json')['rows'] if r['scenario']=='clean'];assert len(ahp)==216
 cell=defaultdict(list);tapes=defaultdict(set)
 for r in eq+ahp:
  cell[r['dataset'],r['method'],r['weights'],r['seed']].append(dict(r['metrics'],rmst_h3=rmst(r)));tapes[r['dataset'],r['seed'],r['strategy']].add(r['request_sha256'])
 assert all(len(v)==1 for v in tapes.values()) and all(len(v)==3 for v in cell.values())
 keys=KEYS+['rmst_h3'];seed={k:{m:statistics.mean(x[m] for x in v) for m in keys} for k,v in cell.items()}
 summary=[];pairs=[]
 for d in ['university','workforce','edocument']:
  seeds=sorted({k[3] for k in seed if k[0]==d});assert len(seeds)==12
  for m in ['M0','QSC']:
   for w in ['ahp','equal']:summary.append(dict(dataset=d,method=m,weights=w,**{k:statistics.mean(seed[d,m,w,s][k] for s in seeds) for k in keys}))
   for k in keys:pairs.append(dict(dataset=d,comparison=f'{m}: equal-ahp',metric=k,**interval([seed[d,m,'equal',s][k]-seed[d,m,'ahp',s][k] for s in seeds])))
  for w in ['ahp','equal']:
   for k in keys:pairs.append(dict(dataset=d,comparison=f'QSC-M0 under {w}',metric=k,**interval([seed[d,'QSC',w,s][k]-seed[d,'M0',w,s][k] for s in seeds])))
  for k in keys:pairs.append(dict(dataset=d,comparison='(QSC-M0) equal minus (QSC-M0) ahp',metric=k,**interval([(seed[d,'QSC','equal',s][k]-seed[d,'M0','equal',s][k])-(seed[d,'QSC','ahp',s][k]-seed[d,'M0','ahp',s][k]) for s in seeds])))
 (OUT/'sensitivity_summary.json').write_text(json.dumps(dict(design=read(OUT/'study_design.json'),summary=summary,intervals=pairs),indent=2))
 for r in summary:print(r['dataset'],r['method'],r['weights'],' '.join(f"{k}={r[k]:.4g}" for k in keys))
 for p in pairs:print(p['dataset'],p['comparison'],p['metric'],'%.4f [%.4f; %.4f] +%d -%d =%d'%(p['mean'],p['ci_low'],p['ci_high'],p['positive'],p['negative'],p['tie']))
if __name__=='__main__':main()
