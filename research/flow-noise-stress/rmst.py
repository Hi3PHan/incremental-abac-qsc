"""RMST H3 added after results; reads stored targets only, the locked analysis is untouched."""
from pathlib import Path
from collections import defaultdict
import hashlib,json,statistics
import numpy as np
BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[2];OUT=ROOT/'reviews/flow-noise-stress-20261102';HORIZON=3;LAST_BATCH=7
def read(p):return json.loads(p.read_text())
def interval(values):
 a=np.asarray(values,dtype=float);rng=np.random.default_rng(42);v=a[rng.integers(0,len(a),size=(10000,len(a)))].mean(axis=1)
 return dict(mean=float(a.mean()),ci_low=float(np.quantile(v,.025)),ci_high=float(np.quantile(v,.975)),positive=int((a>1e-12).sum()),negative=int((a<-1e-12).sum()),tie=int((abs(a)<=1e-12).sum()))
def stream_rmst(folder,summary_hashes):
 p=Path(folder)/'targets.json';assert hashlib.sha256(p.read_bytes()).hexdigest()==summary_hashes['targets.json'],folder
 targets=read(p);assert targets
 # Unrecovered targets count the full horizon; every activation leaves at least three follow-up batches.
 assert all(LAST_BATCH-t['activation']>=HORIZON for t in targets)
 return statistics.mean(min((t['first'] if t['first'] is not None else LAST_BATCH)-t['activation'],HORIZON) for t in targets)
def main():
 assert read(OUT/'final_audit.json')['passed'];rows=read(OUT/'stress_index.json')['rows'];assert len(rows)==864
 per_seed=defaultdict(list)
 for r in rows:per_seed[r['dataset'],r['scenario'],r['method'],r['seed']].append(stream_rmst(r['folder'],r['artifact_hashes']))
 seed={k:statistics.mean(v) for k,v in per_seed.items()};assert all(len(v)==3 for v in per_seed.values())
 summary=[];pairs=[]
 for d in sorted({k[0] for k in seed}):
  for c in sorted({k[1] for k in seed}):
   seeds=sorted({k[3] for k in seed if k[:2]==(d,c)})
   for m in ['M0','QSC']:summary.append(dict(dataset=d,scenario=c,method=m,seeds=len(seeds),rmst_h3=statistics.mean(seed[d,c,m,s] for s in seeds)))
   pairs.append(dict(dataset=d,scenario=c,comparison='QSC-M0',metric='rmst_h3',**interval([seed[d,c,'QSC',s]-seed[d,c,'M0',s] for s in seeds])))
   if c!='clean':
    for m in ['M0','QSC']:pairs.append(dict(dataset=d,scenario=c,method=m,comparison='noisy-clean',metric='rmst_h3',**interval([seed[d,c,m,s]-seed[d,'clean',m,s] for s in seeds])))
 out=dict(added_after_results=True,definition=f'Per stream mean over targets of min(first recovery batch - activation, {HORIZON}); unrecovered = horizon. Mean 3 strategies in seed, then mean seeds; paired bootstrap 10000 by seed, RNG42. Lower is faster.',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),summary=summary,intervals=pairs)
 (OUT/'rmst_h3.json').write_text(json.dumps(out,indent=2))
 for r in summary:print(r['dataset'],r['scenario'],r['method'],round(r['rmst_h3'],3))
 for p in pairs:print(p['dataset'],p['scenario'],p.get('method',''),p['comparison'],'%.3f [%.3f; %.3f] +%d -%d =%d'%(p['mean'],p['ci_low'],p['ci_high'],p['positive'],p['negative'],p['tie']))
if __name__=='__main__':main()
