"""Pair the external arms with stored S0/M0/QSC University cells on the same tapes; RMST H3 as in flow-noise-stress/rmst.py."""
from pathlib import Path
from collections import defaultdict
import hashlib,json,statistics
import numpy as np
BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[3]
OUT=ROOT/'reviews/external-baseline-university-20261103';STRESS=ROOT/'reviews/flow-noise-stress-20261102';S0=ROOT/'reviews/static-topk-baseline-20261103'
KEYS=['full_recovery','permission_recovery','actual_feedback','actual_approved','review_precision','final_wsc','final_false']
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
 assert read(OUT/'execution_complete.json')['passed']
 ext=[dict(r,label=r['arm']) for r in read(OUT/'external_index.json')['rows']];assert len(ext)==72
 s0=[dict(r,label='S0') for r in read(S0/'baseline_index.json')['rows'] if r['dataset']=='university' and r['scenario']=='clean']
 st=[dict(r,label=r['method']) for r in read(STRESS/'stress_index.json')['rows'] if r['dataset']=='university' and r['scenario']=='clean']
 rows=ext+s0+st;assert len(rows)==72+36+72
 cell=defaultdict(list);tapes=defaultdict(set)
 for r in rows:
  cell[r['label'],r['seed']].append(dict(r['metrics'],rmst_h3=rmst(r)));tapes[r['seed'],r['strategy']].add(r['request_sha256'])
 assert all(len(v)==1 for v in tapes.values()) and all(len(v)==3 for v in cell.values())
 keys=KEYS+['rmst_h3'];seed={k:{m:statistics.mean(x[m] for x in v) for m in keys} for k,v in cell.items()}
 seeds=sorted({s for _,s in seed});assert len(seeds)==12
 labels=['S0','M0','QSC','EXTG','EXTQ']
 summary=[dict(arm=l,**{k:statistics.mean(seed[l,s][k] for s in seeds) for k in keys}) for l in labels]
 pairs=[dict(comparison=f'{a}-{b}',metric=k,**interval([seed[a,s][k]-seed[b,s][k] for s in seeds]))
        for a,b in [('EXTG','S0'),('EXTG','M0'),('QSC','EXTG'),('QSC','EXTQ')] for k in keys]
 gen=defaultdict(list)
 for r in ext:
  for g in read(Path(r['folder'])/'external_generation.json'):gen[r['arm']].append(g)
 gen_summary={a:{k:statistics.mean(g.get(k,0) for g in v) for k in ['raw','denial_rejected','pruned_pool','greedy_selected','no_new_or_demand','adapter_rejected','pool']} for a,v in gen.items()}
 (OUT/'external_summary.json').write_text(json.dumps(dict(design=read(OUT/'study_design.json'),summary=summary,intervals=pairs,generation_per_batch_mean=gen_summary),indent=2))
 for r in summary:print(r['arm'],' '.join(f"{k}={r[k]:.4g}" for k in keys))
 for p in pairs:print(p['comparison'],p['metric'],'%.4f [%.4f; %.4f] +%d -%d =%d'%(p['mean'],p['ci_low'],p['ci_high'],p['positive'],p['negative'],p['tie']))
 print(json.dumps(gen_summary,indent=1))
if __name__=='__main__':main()
