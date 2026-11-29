"""Per-batch denied valid requests (unmet demand) before and after each batch, for S0, M0 and QSC on the stored clean cells."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json,sys
BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[2];sys.path.insert(0,str(BASE))
from decisions import table
OUT=ROOT/'reviews/fig-request-change-20261116'
def cells():
 out=[]
 for f,m in [('flow-noise-stress-20261102/stress_index.json',('M0','QSC')),('static-topk-baseline-20261103/baseline_index.json',('S0',))]:
  for r in json.loads((ROOT/'reviews'/f).read_text())['rows']:
   if r['scenario']=='clean' and r['method'] in m:out.append(dict(dataset=r['dataset'],seed=r['seed'],strategy=r['strategy'],method=r['method'],folder=r['folder']))
 return out
def one(c):
 rows=table(c['folder']);per=[]
 for t in range(8):
  b=[r for r in rows if r['batch']==t]
  per.append(dict(batch=t,valid=sum(r['truth'] for r in b),unmet_before=sum(r['truth'] and not r['before'] for r in b),
   unmet_after=sum(r['truth'] and not r['after'] for r in b),overgrant_after=sum(r['after'] and not r['truth'] for r in b),
   logged_mismatch=sum(r['before']!=r['logged'] for r in b)))
 return c|dict(batches=per)
if __name__=='__main__':
 cs=cells();assert len(cs)==324,len(cs)
 with ProcessPoolExecutor(12) as p:res=list(p.map(one,cs))
 assert sum(b['logged_mismatch'] for r in res for b in r['batches'])==0
 OUT.mkdir(parents=True,exist_ok=True);(OUT/'per_batch.json').write_text(json.dumps(res,indent=1));print('ok',len(res))
