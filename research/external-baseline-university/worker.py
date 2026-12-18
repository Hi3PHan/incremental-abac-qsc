"""One University cell with the external SG/FCA miner plugged into the pinned engine."""
from pathlib import Path
from collections import Counter
import argparse,gzip,hashlib,importlib.util,json,sys
import numpy as np
BASE=Path(__file__).resolve().parent
_spec=importlib.util.spec_from_file_location('fns_worker',BASE.parent/'flow-noise-stress'/'worker.py')
fns=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(fns)
sys.path.insert(0,str(BASE/'third_party'))
import kumar2026_core as K
from src.incremental.scope_pool import adapt
from src.incremental.policy import PolicyRule
pipeline_module=fns.pipeline_module
native_profile=fns.profile_config
EXCLUDED={'id','uid','rid'}
STATE=dict(engine=None,arm=None,log=[])
CAP=128


def values(v):
 return [] if v is None else [str(x) for x in (v if isinstance(v,(list,set,frozenset,tuple)) else [v])]


def schema_of(users,objects):
 schema={}
 for side,ents in (('s',users),('o',objects)):
  for attrs in ents.values():
   for k,v in attrs.items():
    if k.lower() in EXCLUDED:continue
    schema.setdefault(f'{side}.{k}',set()).update(values(v))
 return {k:sorted(v) for k,v in sorted(schema.items())}


def mask(enc,users,objects,u,o):
 # Adapter: a multi-valued attribute sets one bit per value.
 m=0
 for side,attrs in (('s',users[u]),('o',objects[o])):
  for k,v in attrs.items():
   if k.lower() in EXCLUDED:continue
   for x in values(v):m|=1<<enc.bit[(f'{side}.{k}',x)]
 return m


def to_rule(enc,m,action):
 preds=[p for p in enc.preds if m>>enc.bit[p]&1]
 subj=tuple((d[2:],frozenset({v})) for d,v in preds if d.startswith('s.'))
 obj=tuple((d[2:],frozenset({v})) for d,v in preds if d.startswith('o.'))
 provisional=PolicyRule('ext',subj,obj,frozenset({action}),source='external-sg-fca')
 rid='ext:'+hashlib.sha1(repr(provisional.canonical_key).encode()).hexdigest()[:12]
 return PolicyRule(rid,subj,obj,frozenset({action}),source='external-sg-fca')


def ext_pool(biclique_index,graph_store,users,objects,current_rules,active_demand_records,current_batch,config,
             semantic_cache=None,diagnostics=None,*,promoted_records=(),mode='m0',risk_limit=1.,trace=False,costs=None,
             allow_single_subject_multi_object=False):
 eng=STATE['engine'];cache=semantic_cache;stats=Counter()
 schema=schema_of(users,objects);enc=K.Encoder(schema)
 before=cache.policy(current_rules,users,objects)
 promoted=list(promoted_records);active=list(active_demand_records)
 perm=lambda r:r.request.permission
 Pi={perm(r) for r in promoted};D={perm(r) for r in active}
 neg_all={perm(r) for r in eng.seen_denied}-Pi-before
 ranked=[]
 for action in sorted({a for _,_,a in Pi}):
  pos=sorted(p for p in Pi if p[2]==action);neg=sorted(p for p in neg_all if p[2]==action)
  pm=np.array([mask(enc,users,objects,u,o) for u,o,_ in pos],dtype=np.int64)
  nm=np.array([mask(enc,users,objects,u,o) for u,o,_ in neg],dtype=np.int64)
  empty=np.array([],dtype=np.int64)
  inst=K.ProblemInstance(name=action,schema=schema,enc=enc,gt_rules=[],pos_train=pm,neg_train=nm,pos_test=empty,neg_test=empty)
  raw=set(K.gen_sg(inst))|set(K.gen_fca(inst))
  admitted,rejected=K.validity_filter(raw,nm);kept=K.prune_dominated(admitted,pm)
  order,gains=K.greedy_abac(kept,pm)
  stats.update(raw=len(raw),denial_rejected=rejected,pruned_pool=len(kept),greedy_selected=len(order))
  rest=sorted(set(kept)-set(order),key=lambda r:(-int(K.covers(r,pm).sum()),r))
  ranked+=[(0,-g,action,i,m) for i,(m,g) in enumerate(zip(order,gains))]+[(1,0,action,i,m) for i,m in enumerate(rest)]
 out=[];seen=set()
 for *_,action,_,m in sorted(ranked,key=lambda x:x[:4]):
  if len(out)>=CAP:stats['cap_dropped']+=1;continue
  rule=to_rule(enc,int(m),action)
  if rule.canonical_key in seen:stats['duplicate']+=1;continue
  cover=cache.rule(rule,users,objects);new=cover-before
  if not new or not new&D:stats['no_new_or_demand']+=1;continue
  exported=dict(rule=dict(rule_id=rule.rule_id,subject_conditions=[(k,sorted(v)) for k,v in rule.subject_conditions],
      object_conditions=[(k,sorted(v)) for k,v in rule.object_conditions],actions=[action],constraints=[],source=rule.source),
      evidence_permissions=sorted(p for p in Pi if p in cover),new_allow_count=len(new),expansion_risk=len(new-D)/len(new))
  try:candidate,*_=adapt(exported,graph_store,users,objects,current_rules,promoted,active,current_batch,cache,before,
        allow_single_subject_multi_object=allow_single_subject_multi_object)
  except AssertionError:stats['adapter_rejected']+=1;continue
  seen.add(rule.canonical_key);out.append(candidate)
 stats['pool']=len(out)
 STATE['log'].append(dict(batch=current_batch,**stats))
 if diagnostics is not None:diagnostics.update(external_generator='kumar2026 SG+FCA',external_counters=dict(stats))
 return out


class Recording(fns.IncrementalExperiment):
 def __init__(self,*a,**k):
  super().__init__(*a,**k);self.seen_denied=[];STATE['engine']=self
  native=self.triage.process
  def process(records,**kw):
   self.seen_denied.extend(records);return native(records,**kw)
  self.triage.process=process


def arm_profile(dataset,profile):
 cfg=native_profile(dataset,profile)
 if STATE['arm']=='EXTG':cfg.update(compress_rejection_reviews=False,review_selection_mode='ahp_global',candidate_pool_mode='m0',q_single_subject_multi_object=False,budget_aware_review=False)
 return cfg


def main():
 p=argparse.ArgumentParser();p.add_argument('--spec',required=True);p.add_argument('--output',required=True);a=p.parse_args()
 spec=json.loads(a.spec);assert spec['dataset']=='university' and spec['arm'] in ('EXTG','EXTQ')
 assert spec['method']==('M0' if spec['arm']=='EXTG' else 'QSC')
 out=Path(a.output);out.mkdir(parents=True,exist_ok=False);fns.write(out/'spec.json',spec)
 STATE['arm']=spec['arm'];fns.profile_config=arm_profile;fns.IncrementalExperiment=Recording
 pipeline_module.generate_pool=ext_pool
 if spec['arm']=='EXTG':pipeline_module.rank_candidates=lambda pool,*x,**y:list(pool)
 try:
  fns.run(spec,out)
  fns.write(out/'external_generation.json',STATE['log'])
  if spec['arm']=='EXTG':
   with gzip.open(out/'operational_trace.json.gz','rt') as f:frames=json.load(f)
   for fr in frames:
    ranked=[c['candidate_id'] for c in fr['candidates']][:10]
    if fr['review_order']!=[i for i in ranked if fr['outcomes'].get(i)!='risk_filtered']:raise ValueError('EXTG static order mismatch')
 except Exception as e:
  fns.write(out/'failure.json',dict(type=type(e).__name__,reason=str(e)));raise
if __name__=='__main__':main()
