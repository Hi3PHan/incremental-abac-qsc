"""Strategy means within seed, then paired seed bootstrap against QSC.

Amendment 2026-11-18: use dictionary unpacking to replace batch metrics;
dict(**r, metrics=...) duplicates a keyword. Analysis-only serialization fix;
all design/model parameters unchanged, followed by relock and a full rerun.
"""
from pathlib import Path
from collections import defaultdict
import argparse,json,statistics,sys,time
import numpy as np
BASE=Path(__file__).resolve().parent;sys.path.insert(0,str(BASE))
from run import OUT,read,write,sha,sources,DECISION_KEYS
KEYS=DECISION_KEYS+['delta_recall','over_grant','supervision_used']
DISPLAY=['macro_f1','permit_f1','deny_f1','false_grants','false_denials','delta_recall','over_grant','supervision_used']
SCALE={k:(100 if k in DECISION_KEYS and k not in ['false_grants','false_denials'] or k=='delta_recall' else 1) for k in KEYS}
def interval(values):
 a=np.asarray(values,dtype=float);rng=np.random.default_rng(42);v=a[rng.integers(0,len(a),size=(10000,len(a)))].mean(axis=1)
 return dict(mean=float(a.mean()),ci_low=float(np.quantile(v,.025)),ci_high=float(np.quantile(v,.975)),up=int((a>1e-12).sum()),down=int((a<-1e-12).sum()),tie=int((abs(a)<=1e-12).sum()))
def seed_means(rows,design):
 groups=defaultdict(list)
 for r in rows:groups[r['dataset'],r['flow'],r['seed']].append(r)
 for k,v in groups.items():assert len(v)==3 and {r['strategy'] for r in v}==set(design['strategies']),k
 return {k:{m:statistics.mean(r['metrics'][m] for r in v) if all(r['metrics'][m] is not None for r in v) else None for m in KEYS} for k,v in groups.items()}
def summaries(cells,design):
 levels=[];differences=[]
 for d in design['domains']:
  for flow in design['flows']:
   values={m:[cells[d,flow,s][m] for s in design['seeds']] for m in KEYS}
   levels.append(dict(dataset=d,flow=flow,metrics={m:statistics.mean(v) if all(x is not None for x in v) else None for m,v in values.items()}))
   if flow in ['RF','SGD']:
    for m,v in values.items():
     ref=[cells[d,'QSC',s][m] for s in design['seeds']]
     result=interval([a-b for a,b in zip(v,ref)]) if all(x is not None for x in v+ref) else None
     differences.append(dict(dataset=d,flow=flow,reference='QSC',metric=m,statistics=result))
 return levels,differences
def main():
 started=time.perf_counter();p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=OUT);a=p.parse_args();out=a.output.resolve()
 assert read(out/'study_lock.json')['source']==sources(),'Locked source differs'
 design=read(out/'design.json');assert read(out/'hash_check.json')['passed']==108 and read(out/'hash_check.json')['all_passed']
 timing=read(out/'runtime.json');assert timing['status']=='completed' and timing['completed_streams']==108
 index=read(out/'you_index.json')['rows'];assert len(index)==540
 rows=[]
 for item in index:
  path=Path(item['file']);assert sha(path)==item['sha256'];r=read(path);assert all(item[k]==r[k] for k in ['dataset','seed','strategy','flow']);rows.append(r)
 assert len({(r['dataset'],r['seed'],r['strategy'],r['flow']) for r in rows})==540
 for r in rows:
  assert len(r['requests'])==960 and len(r['batches'])==8 and r['metrics']['n']==720
  if r['flow'] in ['RF','SGD']:assert r['cost']['labels_used']==1080 and r['training']['updates'][-1]['labels_after']==1080
 cells=seed_means(rows,design);levels,differences=summaries(cells,design);batch_results=[]
 for t in range(8):
  br=[{**r,'metrics':{**r['metrics'],**r['batches'][t]}} for r in rows];bl,bd=summaries(seed_means(br,design),design)
  batch_results.append(dict(batch=t,levels=[{**r,'metrics':{k:v for k,v in r['metrics'].items() if k in DECISION_KEYS}} for r in bl],classifier_minus_qsc=[r for r in bd if r['metric'] in DECISION_KEYS]))
 seed_rows=[dict(dataset=k[0],flow=k[1],seed=k[2],metrics=v) for k,v in sorted(cells.items())]
 write(out/'you_summary.json',dict(levels=levels,classifier_minus_qsc=differences,seed_means=seed_rows,per_batch=batch_results,
   statistics=design['statistics'],units=dict(ratios='fraction in JSON; percentage / percentage-point differences in stdout',false_grants='count over 720 requests',false_denials='count over 720 requests',over_grant='full-grid permission count',supervision_used='request labels for classifiers; reviewer queries for stored flows; different units'),verified=dict(stream_hashes=108,flow_results=540,stored_logged_decisions=311040)))
 lines=['Means: three strategies within seed, then 12 seeds. Ratios in %; counts per stream.',
        'd = classifier - QSC; brackets = paired seed bootstrap 95% CI (10000, RNG 42).',
        'Labels/Q = request labels for RF/SGD, reviewer queries for S0/M0/QSC; different units.']
 for d in design['domains']:
  lines.extend(['',d,'flow       macroF1  permitF1    denyF1       FG       FD  DhRecall    OGrant  Labels/Q'])
  for r in levels:
   if r['dataset']==d:
    vals=['NA' if r['metrics'][k] is None else f"{r['metrics'][k]*SCALE[k]:.2f}" for k in DISPLAY]
    lines.append(f"{r['flow']:9s} "+' '.join(f'{v:>9s}' for v in vals))
  for flow in ['RF','SGD']:
   stats={r['metric']:r['statistics'] for r in differences if r['dataset']==d and r['flow']==flow};vals=[]
   for k in DISPLAY:
    v=stats[k];scale=SCALE[k];vals.append('NA' if v is None else f"{v['mean']*scale:+.2f}[{v['ci_low']*scale:+.2f},{v['ci_high']*scale:+.2f}]")
   lines.append(f'd {flow}-QSC '+' | '.join(f'{k}={v}' for k,v in zip(['macroF1','permitF1','denyF1','FG','FD','DhRecall','OGrant','Labels/Q'],vals)))
 text='\n'.join(lines)+'\n';(out/'analyze_stdout.txt').write_text(text);sys.stdout.write(text)
 timing.update(analysis_wall_seconds=time.perf_counter()-started,total_wall_seconds=timing['wall_seconds']+time.perf_counter()-started);write(out/'runtime.json',timing)
if __name__=='__main__':main()
