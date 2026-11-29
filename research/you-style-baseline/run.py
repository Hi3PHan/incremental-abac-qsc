"""Lock, verify exact tapes, then evaluate five flows on 108 paired streams.

Amendment 2026-11-18: the first attempt failed before training because the
PolicyRule dataclass contains unhashable Constraint instances. Cache policy
grids by immutable canonical rule keys instead; no design/model change.

Second amendment: upstream omits empty deltas, so Workforce 31139 diverse,
31139 random, 31146 diverse and 31149 diverse each store one nonempty target.
Accept one or two stored targets and union their deltas for every flow. This
equals the union including the omitted empty set; no metric/model change.
Only run.py is amended after failures, as required by the brief; these notes
and output/amendment.json supplement the already locked README.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from datetime import datetime,timezone
from itertools import product
import argparse,csv,gzip,hashlib,json,os,sys,time,traceback
BASE=Path(__file__).resolve().parent;PROJECT=BASE.parents[1];ROOT=PROJECT.parent
OUT=ROOT/'reviews/you-style-baseline-20261118';PY=PROJECT/'.research-venv/bin/python'
sys.path[:0]=[str(PROJECT/'vendor/qsc_v1'),str(PROJECT/'src/qsc'),str(BASE.parent/'qsc-feedback-stress'),str(BASE.parent/'flow-end-to-end'),str(BASE.parent/'fig-request-change')]
from contract import verify_runtime,dataset_path
from src.incremental.evolution import EvolutionScenario,EvolutionConfig
from src.incremental.replay import build_tape,tape_hash
from decisions import load,permits,table,_rule
import networkx as nx
import numpy as np
import scipy,sklearn
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.utils.class_weight import compute_sample_weight

STRESS=ROOT/'reviews/flow-noise-stress-20261102/stress_index.json'
STATIC=ROOT/'reviews/static-topk-baseline-20261103/baseline_index.json'
CATALOG={};POLICY_GRIDS={}
DECISION_KEYS=['accuracy','macro_f1','permit_precision','permit_recall','permit_f1','deny_precision','deny_recall','deny_f1','false_grants','false_denials']
def read(p):
 if p.suffix=='.gz':
  with gzip.open(p,'rt') as f:return json.load(f)
 return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,allow_nan=False))
def utc():return datetime.now(timezone.utc).isoformat()
def sources():
 own={p.name:sha(p) for p in sorted(BASE.iterdir()) if p.is_file() and p.suffix in {'.py','.json','.md'}}
 reused={str(p.relative_to(PROJECT)):sha(p) for p in [BASE.parent/'fig-request-change/decisions.py',PROJECT/'src/qsc/contract.py',PROJECT/'vendor/qsc_v1/manifest.json',PROJECT/'experiments/qsc_profiles_v1.json',*sorted((PROJECT/'vendor/qsc_v1').rglob('*.py'))]}
 return dict(own=own,reused=reused,indexes={str(p):sha(p) for p in [STRESS,STATIC]},datasets={d:sha(dataset_path(d)) for d in read(BASE/'design.json')['domains']})
def runtime(design):
 assert sys.flags.safe_path and sys.flags.no_user_site and not sys.flags.hash_randomization,'Use the pinned interpreter with -P -s -B and PYTHONHASHSEED=0'
 assert Path(sys.prefix)==PY.parent.parent,(sys.prefix,str(PY))
 for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:assert os.environ.get(k)=='1',k
 assert os.environ.get('PYTHONHASHSEED')=='0'
 actual=dict(networkx=nx.__version__,sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__)
 assert actual==design['execution']['versions'],actual
 verify_runtime();return actual
def lock(out,relock=False):
 design=read(BASE/'design.json');versions=runtime(design);current=sources();p=out/'study_lock.json'
 if p.exists() and not relock:assert read(p)['source']==current,'Locked source differs; refuse to run (explicit --relock required)'
 else:
  if p.exists():write(out/f"study_lock_before_relock_{time.time_ns()}.json",read(p))
  write(p,dict(source=current,locked_at_utc=utc(),versions=versions,explicit_relock=relock,inputs_generated=False))
  write(out/'design.json',design)
 assert read(out/'design.json')==design
 return design
def input_rows(design):
 rows=[r for p in [STRESS,STATIC] for r in read(p)['rows'] if r['dataset'] in design['domains'] and r['seed'] in design['seeds'] and r['strategy'] in design['strategies'] and r['scenario']=='clean' and r['method'] in ['S0','M0','QSC']]
 keyed={(r['dataset'],r['seed'],r['strategy'],r['method']):r for r in rows}
 assert len(rows)==len(keyed)==design['streams']*3
 return keyed
def spec_key(spec):return f"{spec['dataset']}_{spec['seed']}_{spec['strategy']}"
def verify_stream(spec,rows,design):
 ds,seed,strategy=spec['dataset'],spec['seed'],spec['strategy'];cfg=design['stream']
 ref=EvolutionScenario.from_abac_file(dataset_path(ds),EvolutionConfig(total_batches=cfg['total_batches'],requests_per_batch=cfg['requests_per_batch'],seed=seed),holdout_count=cfg['holdout_count'],holdout_strategy=strategy,holdout_seed=seed+cfg['holdout_seed_offset'])
 tape=build_tape(ref,cfg['total_batches']*cfg['requests_per_batch']);actual=tape_hash(tape)
 expected={m:r['request_sha256'] for m,r in rows.items()};assert set(expected.values())=={actual},(spec,actual,expected)
 return ref,tape,dict(**spec,passed=True,requests=len(tape),actual=actual,expected=expected)
def metrics(truth,pred):
 y,p=np.asarray(truth,dtype=bool),np.asarray(pred,dtype=bool);assert y.shape==p.shape and len(y)
 tp=int((y&p).sum());tn=int((~y&~p).sum());fp=int((~y&p).sum());fn=int((y&~p).sum())
 div=lambda a,b:a/b if b else 0.
 pf,df=div(2*tp,2*tp+fp+fn),div(2*tn,2*tn+fp+fn)
 return dict(accuracy=(tp+tn)/len(y),macro_f1=(pf+df)/2,permit_precision=div(tp,tp+fp),permit_recall=div(tp,tp+fn),permit_f1=pf,
             deny_precision=div(tn,tn+fn),deny_recall=div(tn,tn+fp),deny_f1=df,false_grants=fp,false_denials=fn,n=len(y),tp=tp,tn=tn,fp=fp,fn=fn)
def tokens(attrs,excluded):
 return [(k,json.dumps(v,sort_keys=True)) for k,vs in sorted(attrs.items()) if k.lower() not in excluded and vs is not None
         for v in (sorted(vs,key=str) if isinstance(vs,(set,frozenset,list,tuple)) else [vs])]
class Features:
 def __init__(self,users,objects,ops,design):
  self.us,self.ob,self.ops=sorted(users),sorted(objects),sorted(ops);self.nu,self.no,self.na=len(users),len(objects),len(ops)
  self.ui={s:i for i,s in enumerate(self.us)};self.oi={o:i for i,o in enumerate(self.ob)};self.ai={a:i for i,a in enumerate(self.ops)}
  g=nx.Graph();excluded=set(design['graph']['excluded_attributes']);dicts=[];nodes=[]
  for side,ids,catalog in [('u',self.us,users),('o',self.ob,objects)]:
   for ident in ids:
    node=(side,ident);nodes.append(node);g.add_node(node);ts=tokens(catalog[ident],excluded)
    for k,v in ts:g.add_edge(node,('a',k,v))
    dicts.append({json.dumps([k,v]):1. for k,v in ts})
  v=DictVectorizer(dtype=np.float64,sparse=True,sort=True);encoded=v.fit_transform(dicts).tocsr();self.user=encoded[:self.nu];self.obj=encoded[self.nu:]
  self.action=sparse.eye(self.na,format='csr');pr=nx.pagerank(g,**design['graph']['pagerank']);c=design['graph']['community']
  if hasattr(nx.community,'louvain_communities'):
   communities=nx.community.louvain_communities(g,seed=c['seed'],resolution=c['resolution'],threshold=c['threshold'],weight=c['weight']);method='louvain_communities'
  else:communities=nx.community.greedy_modularity_communities(g,resolution=c['resolution'],weight=c['weight']);method='greedy_modularity_communities'
  community={n:i for i,group in enumerate(communities) for n in group};neighbours={n:set(g[n]) for n in nodes}
  topo=[]
  for s,o in product(nodes[:self.nu],nodes[self.nu:]):
   ds,do=g.degree(s),g.degree(o);topo.append([pr[s],pr[o],ds,do,len(neighbours[s]&neighbours[o]),ds*do,int(community[s]==community[o])])
  topo=np.asarray(topo,dtype=np.float64);scale=np.maximum(topo.max(axis=0),np.finfo(float).tiny);scale[topo.max(axis=0)==0]=1.
  self.topo=sparse.csr_matrix(topo/scale)
  self.metadata=dict(nodes=g.number_of_nodes(),edges=g.number_of_edges(),communities=len(communities),community_method=method,topological_scale=scale.tolist(),categorical_columns=len(v.feature_names_),feature_columns=self.user.shape[1]+self.obj.shape[1]+self.na+7)
 def indices(self,permissions):return np.asarray([(self.ui[s]*self.no+self.oi[o])*self.na+self.ai[a] for s,o,a in permissions],dtype=np.int64)
 def permissions(self,indices):return [(self.us[i//(self.no*self.na)],self.ob[i//self.na%self.no],self.ops[i%self.na]) for i in indices]
 def matrix(self,indices):
  a=np.asarray(indices,dtype=np.int64);u=a//(self.no*self.na);o=a//self.na%self.no
  return sparse.hstack([self.user[u],self.obj[o],self.action[a%self.na],self.topo[a//self.na]],format='csr')
 def size(self):return self.nu*self.no*self.na
def policy_grid(dataset,rules):
 key=(dataset,tuple(r.canonical_key for r in rules))
 if key in POLICY_GRIDS:return POLICY_GRIDS[key]
 users,objects,ops=CATALOG[dataset]
 result=np.fromiter((permits(rules,users,objects,p) for p in product(sorted(users),sorted(objects),ops)),dtype=bool,count=len(users)*len(objects)*len(ops))
 if len(POLICY_GRIDS)>=24:POLICY_GRIDS.pop(next(iter(POLICY_GRIDS)))
 POLICY_GRIDS[key]=result;return result
def stored(spec,rows,tape,ref):
 flows={};reference=None;request_ids=None
 for method,row in rows.items():
  cell=Path(row['folder']);summary=read(cell/'summary.json');assert summary['request_sha256']==tape_hash(tape)
  for name,h in summary['artifact_hashes'].items():assert sha(cell/name)==h,(cell,name)
  users,objects,p0,snaps,truth,frames=load(cell);r=read(cell/'evaluation_reference.json.gz')
  if reference is None:reference=r
  else:assert r==reference,'Catalog/P0/truth/target mismatch across flows'
  assert users==ref.users and objects==ref.objects and p0==ref.initial_policy()
  assert truth==[ref.ground_truth_rules(t) for t in range(8)]
  checked=table(cell);assert len(checked)==960 and all(x['before']==x['logged'] for x in checked),'Logged decisions differ from evaluator'
  records={record['id']:(frame['batch_id'],tuple(record['permission'])) for frame in frames for record in frame['records']}
  assert len(records)==960 and len(checked)==len(records)
  ids=set(records)
  if request_ids is None:request_ids=ids
  else:assert ids==request_ids,'Request id sets differ'
  ordered=sorted(checked,key=lambda x:x['id']);pred=[];labels=[]
  for item,x in zip(tape,ordered):
   ident=f"tape-{item['index']:08d}";perm=(item['subject'],item['object'],item['action']);batch=item['index']//120
   assert x['id']==ident and x['batch']==batch and records[ident]==(batch,perm)
   assert x['truth']==item['truth_permit'];pred.append(x['before']);labels.append(x['truth'])
  final=[_rule(x) for x in read(cell/'final_policy.json')];final_grid=policy_grid(spec['dataset'],tuple(final))
  assert np.array_equal(final_grid,policy_grid(spec['dataset'],tuple(snaps[7]))),'Final policy/snapshot semantics differ'
  feedback=summary.get('metrics',{}).get('actual_feedback',summary.get('actual_feedback'))
  flows[method]=dict(predictions=pred,truth=labels,final=final_grid,cost=dict(labels_used=None,reviewer_queries=feedback,supervision_used=feedback,unit='reviewer queries',source=str(cell/'summary.json')),source_cell=str(cell),logged_decisions_verified=960)
 return flows,reference
def online(features,permissions,p0,users,objects,truth,seed,design):
 rng=np.random.default_rng(seed+design['warmup']['seed_offset']);warm=rng.choice(features.size(),size=design['warmup']['requests'],replace=design['warmup']['replacement'])
 wy=np.asarray([permits(p0,users,objects,p) for p in features.permissions(warm)],dtype=np.int64);wx=features.matrix(warm)
 rf=RandomForestClassifier(**design['RF']);sgd=SGDClassifier(**design['SGD']);xs=[wx];ys=[wy];rf.fit(wx,wy);sgd.partial_fit(wx,wy,classes=np.array([0,1]),sample_weight=compute_sample_weight('balanced',wy))
 predictions={m:[] for m in ['RF','SGD']};updates=[];classes=set(wy.tolist())
 for t in range(8):
  bx=features.matrix(features.indices(permissions[t*120:(t+1)*120]))
  predictions['RF'].extend(rf.predict(bx).astype(bool).tolist())
  sp=sgd.predict(bx) if len(classes)==2 else np.full(120,next(iter(classes)))
  predictions['SGD'].extend(sp.astype(bool).tolist())
  # The batch labels enter training only after both variants have predicted it.
  by=np.asarray(truth[t*120:(t+1)*120],dtype=np.int64);xs.append(bx);ys.append(by);classes.update(by.tolist())
  rf=RandomForestClassifier(**design['RF']);rf.fit(sparse.vstack(xs,format='csr'),np.concatenate(ys))
  sgd.partial_fit(bx,by,classes=np.array([0,1]),sample_weight=compute_sample_weight('balanced',by))
  updates.append(dict(batch=t,predicted_with_labels=120+t*120,labels_after=240+t*120,permit_labels=int(by.sum()),deny_labels=int((by==0).sum())))
 return predictions,dict(RF=rf,SGD=sgd),classes,dict(warmup_indices=warm.tolist(),warmup_permit_labels=int(wy.sum()),warmup_deny_labels=int((wy==0).sum()),updates=updates)
def execute(spec,rows,out,design,expected_sources):
 started=time.perf_counter();key=spec_key(spec)
 try:
  assert read(out/'study_lock.json')['source']==sources()==expected_sources
  ref,tape,check=verify_stream(spec,rows,design);users,objects=ref.users,ref.objects;ops=sorted(ref.actions)
  if spec['dataset'] in CATALOG:assert CATALOG[spec['dataset']]==(users,objects,ops)
  else:CATALOG[spec['dataset']]=(users,objects,ops)
  stored_flows,reference=stored(spec,rows,tape,ref);features=Features(users,objects,ops,design)
  permissions=[(x['subject'],x['object'],x['action']) for x in tape];truth=stored_flows['QSC']['truth']
  predictions,models,classes,training=online(features,permissions,ref.initial_policy(),users,objects,truth,spec['seed'],design)
  delta=set().union(*(set(map(tuple,t['delta'])) for t in reference['targets'] if t['delta']))
  assert 1<=len(reference['targets'])<=design['stream']['holdout_count'] and delta
  delta_indices=features.indices(sorted(delta));truth_final=policy_grid(spec['dataset'],tuple(ref.ground_truth_rules(7)))
  assert truth_final[delta_indices].all()
  final_counts={m:dict(delta_hits=0,over_grant=0,final_permits=0) for m in ['RF','SGD']}
  for start in range(0,features.size(),design['execution']['grid_chunk_size']):
   ids=np.arange(start,min(start+design['execution']['grid_chunk_size'],features.size()));x=features.matrix(ids);dmask=np.isin(ids,delta_indices)
   for m,model in models.items():
    p=(model.predict(x) if m=='RF' or len(classes)==2 else np.full(len(ids),next(iter(classes)))).astype(bool)
    final_counts[m]['delta_hits']+=int((p&dmask).sum());final_counts[m]['over_grant']+=int((p&~truth_final[ids]).sum());final_counts[m]['final_permits']+=int(p.sum())
  result_rows=[]
  for method in design['flows']:
   if method in models:
    pred=predictions[method];cost=dict(labels_used=1080,reviewer_queries=None,supervision_used=1080,unit='request labels (120 P0 + 960 truth)',source='locked online protocol');counts=final_counts[method]
   else:
    flow=stored_flows[method];pred=flow['predictions'];cost=flow['cost'];p=flow['final']
    counts=dict(delta_hits=int(p[delta_indices].sum()),over_grant=int((p&~truth_final).sum()),final_permits=int(p.sum()))
   batches=[dict(batch=t,**metrics(truth[t*120:(t+1)*120],pred[t*120:(t+1)*120])) for t in range(8)]
   aggregate=metrics(truth[240:],pred[240:]);aggregate.update(delta_recall=counts['delta_hits']/len(delta),over_grant=counts['over_grant'],supervision_used=cost['supervision_used'])
   result=dict(**spec,flow=method,request_sha256=check['actual'],metrics=aggregate,batches=batches,cost=cost,final=dict(**counts,delta_size=len(delta),stored_nonempty_targets=len(reference['targets']),configured_holdout_count=design['stream']['holdout_count'],grid_size=features.size(),truth_permits=int(truth_final.sum())),
               requests=[dict(id=f'tape-{i:08d}',batch=i//120,truth=bool(y),prediction=bool(p)) for i,(y,p) in enumerate(zip(truth,pred))],verification=dict(hash_passed=True,identical_request_ids=True,logged_decisions_checked=960 if method in stored_flows else 0))
   if method in models:result.update(features=features.metadata,training=training)
   else:result['source_cell']=stored_flows[method]['source_cell']
   path=out/'streams'/f'{key}_{method}.json';assert not path.exists(),f'Existing results retained: {path}';write(path,result)
   result_rows.append(dict(**spec,flow=method,file=str(path),sha256=sha(path)))
  return dict(hash_check=check,rows=result_rows,wall_seconds=time.perf_counter()-started)
 except Exception as e:
  write(out/'failures'/f'{key}_{time.time_ns()}.json',dict(**spec,type=type(e).__name__,reason=str(e),traceback=traceback.format_exc()));raise
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=OUT);p.add_argument('--workers',type=int,default=12);p.add_argument('--relock',action='store_true');p.add_argument('--lock-only',action='store_true');a=p.parse_args()
 assert 1<=a.workers<=12;out=a.output.resolve();design=lock(out,a.relock)
 if a.lock_only:print('LOCKED',out/'study_lock.json');return
 assert not (out/'runtime.json').exists(),'Existing execution retained; use a fresh output folder'
 started=time.perf_counter();status='failed';results=[];locked=read(out/'study_lock.json')['source'];rows=input_rows(design)
 specs=[dict(dataset=d,seed=s,strategy=t) for d,s,t in product(design['domains'],design['seeds'],design['strategies'])];assert len(specs)==108
 with (out/'run.log').open('x') as log:
  def note(message):print(message,flush=True);log.write(message+'\n');log.flush()
  note(f'START {utc()} streams=108 flows=5 workers={a.workers}')
  try:
   with ProcessPoolExecutor(max_workers=a.workers) as pool:
    tasks={pool.submit(execute,s,{m:rows[s['dataset'],s['seed'],s['strategy'],m] for m in ['S0','M0','QSC']},out,design,locked):s for s in specs}
    for i,f in enumerate(as_completed(tasks),1):
     result=f.result();results.append(result);note(f"streams {i}/108 {spec_key(tasks[f])} wall={result['wall_seconds']:.2f}s")
     checks=sorted((r['hash_check'] for r in results),key=lambda r:(r['dataset'],r['seed'],r['strategy']));write(out/'hash_check.json',dict(passed=len(checks),expected=108,all_passed=len(checks)==108,checks=checks))
   assert sources()==locked;all_rows=sorted([r for x in results for r in x['rows']],key=lambda r:(r['dataset'],r['seed'],r['strategy'],r['flow']));assert len(all_rows)==540
   write(out/'you_index.json',dict(rows=all_rows))
   batch_rows=[dict(**{k:r[k] for k in ['dataset','seed','strategy','flow']},**b) for r in all_rows for b in read(Path(r['file']))['batches']]
   with (out/'per_batch.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(batch_rows[0]));writer.writeheader();writer.writerows(batch_rows)
   status='completed';note('EXECUTION COMPLETE 108 hashes, 540 flow results, 4320 batch rows')
  except Exception as e:note(f'FAILED {type(e).__name__}: {e}');raise
  finally:write(out/'runtime.json',dict(status=status,wall_seconds=time.perf_counter()-started,workers=a.workers,completed_streams=len(results),finished_at_utc=utc(),scope='stream reconstruction, validation, training, full-grid evaluation and output; analysis separately recorded'))
if __name__=='__main__':main()
