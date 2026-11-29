"""Memory-aware resume of the locked weight grid: all cores, at most --edoc eDocument cells at once.

Reuses lock() and execute() of research/weight-sensitivity-grid/run_study.py unchanged, so every cell is
produced and verified exactly as by the locked runner. Afterwards run the locked runner once
(`run_study.py --phase all`) to verify all cells and write grid_index.json.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
from datetime import datetime
import argparse,sys
GRID=Path(__file__).resolve().parents[1]/'weight-sensitivity-grid'
sys.path.insert(0,str(GRID))
import run_study as rs
from configs import grid

def main():
 p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=24);p.add_argument('--edoc',type=int,default=10);a=p.parse_args()
 design=rs.lock();assert rs.read(rs.OUT/'preflight_audit.json')['passed']
 specs=[dict(kind='grid',dataset=d,seed=s,strategy=t,method=m,scenario='clean',weights=w) for w in sorted(grid()) for d in design['domains'] for s in design['seeds'] for t in design['strategies'] for m in design['methods']]
 assert len(specs)==design['cells']
 key=lambda s:'_'.join(str(s[k]) for k in ['dataset','seed','strategy','method','weights'])
 todo=[s for s in specs if not (rs.OUT/'grid'/key(s)/'summary.json').exists()]
 heavy=[s for s in todo if s['dataset']=='edocument'];light=[s for s in todo if s['dataset']!='edocument']
 print('resume',len(todo),'of',len(specs),'workers',a.workers,'edoc',a.edoc,flush=True)
 running={};done=0
 with ThreadPoolExecutor(max_workers=a.workers) as pool:
  while heavy or light or running:
   # fill free slots: heavy cells while under the memory cap, light cells otherwise
   while len(running)<a.workers and (heavy or light):
    n_heavy=sum(1 for s in running.values() if s['dataset']=='edocument')
    s=heavy.pop(0) if heavy and n_heavy<a.edoc else (light.pop(0) if light else None)
    if s is None:break
    running[pool.submit(rs.execute,s)]=s
   finished,_=wait(list(running),return_when=FIRST_COMPLETED)
   for f in finished:
    f.result();running.pop(f);done+=1
    if done%100==0:print('resumed',done,'of',len(todo),datetime.now().strftime('%H:%M:%S'),flush=True)
 print('RESUME COMPLETE',flush=True)

if __name__=='__main__':main()
