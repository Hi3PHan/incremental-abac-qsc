"""Evaluation-only static top-10 readback; never generates/reviews/updates policy."""
from pathlib import Path
from collections import defaultdict
from time import perf_counter
import csv,gzip,json,statistics
from fractions import Fraction
import numpy as np
from native_adapter import read,rule,catalogue,SemanticCache,digest

DOMAINS=('university','workforce','edocument');TRAJECTORIES=('U','B')
METRICS=('coverage','correct_top10','correct_fraction','mean_new_allow','mean_scope_per_demand')
def dump(path,x):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
 data=json.dumps(x,ensure_ascii=False,sort_keys=True).encode()
 if p.suffix=='.gz':
  with p.open('wb') as f:
   with gzip.GzipFile(fileobj=f,mode='wb',mtime=0) as z:z.write(data)
 else:p.write_bytes(data+b'\n')
def csvwrite(path,rs):
 with Path(path).open('w',newline='') as f:
  if rs:
   keys=list(dict.fromkeys(k for r in rs for k in r));w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rs)
def mean(xs):
 vs=[x for x in xs if x is not None];return statistics.mean(vs) if vs else None

def evaluate_top(order,new_allow,valid,residual):
 selected=order[:10];covered=set()
 for identity in selected:
  if valid[identity]:covered.update(new_allow[identity]&residual)
 return selected,covered


def evaluate_stream(prior,row,public,rankings,output):
 start=perf_counter();folder=prior/row['folder'];reference=read(folder/'evaluation_reference.json.gz')
 users,objects=catalogue(reference);policies=read(folder/'batch_policies.json');frames=read(folder/'operational_trace.json.gz')
 cache=SemanticCache(maxsize=16);truth_cache=SemanticCache(maxsize=16);results=[];details=[];shifts=[];regressions=[]
 for b,(f,p,r) in enumerate(zip(frames,public['frames'],rankings['frames'])):
  assert p['batch']==r['batch']==b and r['eligible_sha256']==p['eligible_sha256']
  policy=reference['initial_policy'] if b==0 else policies[b-1]
  assert digest(policy)==p['policy_sha256']
  current=cache.policy([rule(x) for x in policy],users,objects)
  truth=truth_cache.policy([rule(x) for x in reference['ground_truth'][b]],users,objects)
  residual=set().union(*(set(map(tuple,t['delta'])) for t in reference['targets'] if t['activation']<=b))-current
  expected={c['candidate_id']:c for c in p['candidates']};new_allow={};new_sizes={};residual_sizes={};valid={};candidate_rules={}
  for c in f['candidates']:
   identity=c['candidate_id']
   if identity not in expected:continue
   new=cache.rule(rule(c['rule']),users,objects)-current
   assert len(new)==expected[identity]['new_allow_count'] and new
   valid[identity]=new<=truth;new_sizes[identity]=len(new);residual_sizes[identity]=len(new&residual)
   new_allow[identity]=(new&residual) if valid[identity] else set();candidate_rules[identity]=c['rule']
  ahp=r['AHP'];qrows=r['Q-review'];qids=[x['candidate_id'] for x in qrows]
  assert ahp==[c['candidate_id'] for c in p['candidates']]
  assert set(ahp)==set(qids)==set(expected) and len(ahp)==len(qids)==len(expected)
  # Independent check of rational Q and complete lexicographic ordering.
  def key(identity):
   c=expected[identity];q=Fraction(c['demand_count']**2,c['new_allow_count'])/(1+Fraction(str(c['wsc'])))
   return -q,-c['ahp_score'],c['canonical_key'],identity
  assert qids==sorted(expected,key=key)
  for x in qrows:
   assert Fraction(x['q_numerator'],x['q_denominator'])==-key(x['candidate_id'])[0]
  covers={};selections={};byrule={}
  pool_correct=set().union(*(new_allow[i]&residual for i in expected if valid[i])) if expected else set()
  for method,order in [('AHP',ahp),('Q-review',qids)]:
   selected,covered=evaluate_top(order,new_allow,valid,residual);covers[method]=covered;selections[method]=selected
   scopes=[expected[i]['new_allow_count'] for i in selected]
   scope_ratios=[expected[i]['new_allow_count']/expected[i]['demand_count'] for i in selected if expected[i]['demand_count']]
   results.append(dict(trajectory=row['profile'],dataset=row['dataset'],seed=row['seed'],strategy=row['strategy'],batch=b,method=method,
      residual=len(residual),eligible=len(expected),selected=len(selected),covered=len(covered),
      coverage=len(covered)/len(residual) if residual else None,correct_top10=sum(valid[i] for i in selected),
      correct_fraction=sum(valid[i] for i in selected)/len(selected) if selected else None,
      mean_new_allow=mean(scopes),max_new_allow=max(scopes,default=0),mean_scope_per_demand=mean(scope_ratios),
      correct_pool_residual=len(pool_correct)))
   assert covered<=pool_correct<=residual
  gained=covers['Q-review']-covers['AHP'];lost=covers['AHP']-covers['Q-review']
  ranks0={i:k for k,i in enumerate(ahp,1)};ranks1={i:k for k,i in enumerate(qids,1)}
  for identity,c in expected.items():
   change=dict(trajectory=row['profile'],dataset=row['dataset'],seed=row['seed'],strategy=row['strategy'],batch=b,candidate_id=identity,
      AHP_rank=ranks0[identity],Q_rank=ranks1[identity],rank_change=ranks0[identity]-ranks1[identity],
      correct_full_NewAllow=valid[identity],new_allow_count=new_sizes[identity],demand_count=c['demand_count'],
      residual_covered=residual_sizes[identity],new_top10=ranks0[identity]>10 and ranks1[identity]<=10,
      dropped_top10=ranks0[identity]<=10 and ranks1[identity]>10)
   shifts.append(change)
   if change['new_top10'] or change['dropped_top10']:
    byrule[identity]=dict(**change,rule=candidate_rules[identity],Q_extra_residual=sorted(new_allow[identity]&gained),
       AHP_lost_residual=sorted(new_allow[identity]&lost))
  if residual and len(covers['Q-review'])<len(covers['AHP']):
   regressions.append(dict(trajectory=row['profile'],dataset=row['dataset'],seed=row['seed'],strategy=row['strategy'],batch=b,
       residual=len(residual),AHP_covered=len(covers['AHP']),Q_covered=len(covers['Q-review']),delta=(len(covers['Q-review'])-len(covers['AHP']))/len(residual),
       witness=str((Path('evaluated')/row['profile']/f"{row['dataset']}_{row['seed']}_{row['strategy']}.json.gz"))))
  details.append(dict(batch=b,residual_count=len(residual),residual=sorted(residual),
     AHP_top10=selections['AHP'],Q_top10=selections['Q-review'],AHP_covered=sorted(covers['AHP']),Q_covered=sorted(covers['Q-review']),
     gained=sorted(gained),lost=sorted(lost),crossed_top10=byrule,
     validity=[dict(candidate_id=i,correct_full_NewAllow=valid[i]) for i in ahp]))
 path=output/'evaluated'/row['profile']/f"{row['dataset']}_{row['seed']}_{row['strategy']}.json.gz"
 dump(path,dict(trajectory=row['profile'],dataset=row['dataset'],seed=row['seed'],strategy=row['strategy'],frames=details,
      no_new_feedback=True,no_policy_updates=True))
 return results,shifts,regressions,dict(trajectory=row['profile'],dataset=row['dataset'],seed=row['seed'],strategy=row['strategy'],
    evaluator_seconds=perf_counter()-start,semantic_cache=cache.info(),truth_cache=truth_cache.info())


def aggregate(output,rows,correctness):
 streams=[];seeds=[];summaries=[];ci=[]
 grouped=defaultdict(list)
 for r in rows:grouped[r['trajectory'],r['dataset'],r['seed'],r['strategy'],r['method']].append(r)
 for key,rs in sorted(grouped.items()):
  trajectory,ds,seed,strategy,method=key;assert len(rs)==8
  valid=[r for r in rs if r['residual']>0]
  x=dict(trajectory=trajectory,dataset=ds,seed=seed,strategy=strategy,method=method,snapshots=8,residual_snapshots=len(valid))
  x.update({m:mean([r[m] for r in valid]) for m in METRICS});streams.append(x)
 grouped=defaultdict(list)
 for r in streams:grouped[r['trajectory'],r['dataset'],r['seed'],r['method']].append(r)
 for key,rs in sorted(grouped.items()):
  t,d,s,m=key;assert len(rs)==3
  x=dict(trajectory=t,dataset=d,seed=s,method=m,strategies=3,valid_strategies=sum(r['coverage'] is not None for r in rs))
  x.update({k:mean([r[k] for r in rs]) for k in METRICS});seeds.append(x)
 for t in TRAJECTORIES:
  for d in DOMAINS:
   for m in ['AHP','Q-review']:
    a=[r for r in seeds if (r['trajectory'],r['dataset'],r['method'])==(t,d,m)];assert len(a)==6
    snapshots=[r for r in rows if (r['trajectory'],r['dataset'],r['method'])==(t,d,m)]
    summary=dict(trajectory=t,dataset=d,method=m,seeds=6,valid_seeds=sum(r['coverage'] is not None for r in a),
      pooled_covered=sum(r['covered'] for r in snapshots),pooled_residual=sum(r['residual'] for r in snapshots),
      pooled_correct=sum(r['correct_top10'] for r in snapshots),pooled_selected=sum(r['selected'] for r in snapshots),
      residual_snapshots=sum(r['residual']>0 for r in snapshots),empty_eligible=sum(r['eligible']==0 for r in snapshots))
    summary['pooled_coverage']=summary['pooled_covered']/summary['pooled_residual'] if summary['pooled_residual'] else None
    summary['pooled_correct_fraction']=summary['pooled_correct']/summary['pooled_selected'] if summary['pooled_selected'] else None
    summary.update({k:mean([r[k] for r in a]) for k in METRICS});summaries.append(summary)
   for k in METRICS:
    a={r['seed']:r[k] for r in seeds if (r['trajectory'],r['dataset'],r['method'])==(t,d,'AHP')}
    q={r['seed']:r[k] for r in seeds if (r['trajectory'],r['dataset'],r['method'])==(t,d,'Q-review')}
    row=dict(trajectory=t,dataset=d,metric=k,primary=t=='U',unit='fraction' if k in ['coverage','correct_fraction'] else 'count_or_scope')
    if any(a[s] is None or q[s] is None for s in a):row.update(mean=None,ci_low=None,ci_high=None,status='NA seed retained; no interval')
    else:
     delta=np.array([q[s]-a[s] for s in sorted(a)]);rng=np.random.default_rng(42)
     draws=delta[rng.integers(0,6,size=(10000,6))].mean(axis=1)
     row.update(mean=float(delta.mean()),ci_low=float(np.quantile(draws,.025)),ci_high=float(np.quantile(draws,.975)),
       positive=int(sum(delta>1e-12)),negative=int(sum(delta< -1e-12)),ties=int(sum(abs(delta)<=1e-12)),status='Exploratory paired six-seed percentile bootstrap10000 RNG42')
    ci.append(row)
 by={(r['trajectory'],r['dataset'],r['method']):r for r in summaries}
 gains={d:by['U',d,'Q-review']['coverage']-by['U',d,'AHP']['coverage'] for d in DOMAINS}
 ed=next(r for r in ci if (r['trajectory'],r['dataset'],r['metric'])==('U','edocument','coverage'))
 eligible=correctness and all(by['U',d,m]['valid_seeds']==6 for d in DOMAINS for m in ['AHP','Q-review']) and gains['edocument']>=.01-1e-12 and ed['positive']>=4 and gains['workforce']>=-1e-12 and gains['university']>=-1e-12
 decision=dict(status='completed',primary_trajectory='U',secondary_trajectory='B',correctness=correctness,
    primary_edocument_gain_pp=100*gains['edocument'],positive_edocument_seeds=ed['positive'],
    workforce_nonregression=gains['workforce']>=-1e-12,university_nonregression=gains['university']>=-1e-12,
    eligible_for_pipeline_trial=bool(eligible),primary_deltas=gains,no_new_feedback=True,no_new_seeds=True,no_new_pipeline_runs=True,
    actual_recovery_measured=False,default_changed=False,workflow_adopted=False)
 for name,values in [('snapshot_results',rows),('stream_metrics',streams),('seed_metrics',seeds),('summary',summaries),('paired_confidence_intervals',ci)]:csvwrite(output/(name+'.csv'),values)
 dump(output/'decision.json',decision);return decision
