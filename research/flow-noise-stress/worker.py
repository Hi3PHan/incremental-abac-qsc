"""One M0/QSC cell under injected feedback; pinned engine and adapter are never edited."""
from pathlib import Path
from dataclasses import asdict
import argparse,gzip,hashlib,json,sys,time
BASE=Path(__file__).resolve().parent;PROJECT=BASE.parents[1]
STRESS=BASE.parent/'qsc-feedback-stress';FLOW=BASE.parent/'flow-end-to-end'
sys.path[:0]=[str(PROJECT/'vendor/qsc_v1'),str(PROJECT/'src/qsc'),str(STRESS),str(FLOW)]
from contract import verify_runtime,profile_config,dataset_path
from src.abac_parser import Constraint
from src.incremental.pipeline import IncrementalExperiment,PipelineConfig
from src.incremental.candidates import CandidateConfig
from src.incremental.triage import TriageConfig
from src.incremental.evolution import EvolutionScenario,EvolutionConfig
from src.incremental.replay import ReplayScenario,build_tape,tape_hash
from src.incremental.policy import PolicyRule,SemanticCache
import src.incremental.pipeline as pipeline_module
from qsc_observation import observe
from feedback import FeedbackContext,coin
from stress_review import stress_review
from stress_audit import audit_run
from semantics import semantics_factory

def serial(x):
 if isinstance(x,(set,frozenset)):return sorted(x)
 raise TypeError(type(x).__name__)
def write(p,x):p.write_text(json.dumps(x,indent=2,default=serial))
def gz(p,x):
 with gzip.GzipFile(filename=str(p),mode='wb',mtime=0) as f:f.write(json.dumps(x,sort_keys=True,default=serial).encode())
def rule(v):return PolicyRule(v['rule_id'],tuple((k,frozenset(x)) for k,x in v['subject_conditions']),tuple((k,frozenset(x)) for k,x in v['object_conditions']),frozenset(v['actions']),tuple(Constraint(**c) for c in v.get('constraints',[])),v.get('source','existing'))

def readback(engine,result,context):
 """Replay reviewer answers from coins and policy growth; applies to both arms."""
 cache=SemanticCache(maxsize=512);users,objects=engine.scenario.users,engine.scenario.objects;truth_at=lambda b:cache.policy(engine.scenario.ground_truth_rules(b),users,objects)
 current=set(cache.policy(engine.scenario.initial_policy(),users,objects));index=0
 for batch,frame in enumerate(engine.completion_frames):
  truth,stale=truth_at(batch),truth_at(max(0,batch-1));pool={c['candidate_id']:c for c in frame['candidates']}
  for identity in frame['review_order']:
   event=context.events[index];index+=1;r=rule(pool[identity]['rule']);new=cache.rule(r,users,objects)-current;valid=bool(new and new<=truth);draw=coin(context.seed,context.dataset,batch,r.canonical_key);flip=draw*20<2**64
   if context.scenario=='false_reject_5pct':approve=valid and not flip
   elif context.scenario=='symmetric_flip_5pct':approve=bool(new) and (not valid if flip else valid)
   elif context.scenario=='stale_truth_lag1batch':approve=bool(new and new<=stale)
   else:approve=valid
   if (event['batch'],event['candidate_id'],event['coin_uint64'],event['true_valid'],event['approve'],event['new_allow_count'],event['new_invalid_count'])!=(batch,identity,draw,valid,approve,len(new),len(new-truth)):raise ValueError('Feedback event readback mismatch')
   if frame['outcomes'][identity]!=('approved' if approve else 'over_granting' if new else 'redundant_rejected'):raise ValueError('Outcome readback mismatch')
   if approve:current|=new
  if current!=cache.policy(result.policy_snapshots[batch],users,objects):raise ValueError('Policy growth readback mismatch')
 if index!=len(context.events):raise ValueError('Feedback event count mismatch')
 return dict(status='passed',events=index)

def run(spec,out):
 assert sys.flags.safe_path and sys.flags.no_user_site and not sys.flags.hash_randomization
 verify_runtime();ds,method=spec['dataset'],spec['method'];cfg=profile_config(ds,'qsc')
 if method=='M0':cfg.update(compress_rejection_reviews=False,review_selection_mode='ahp_global',candidate_pool_mode='m0',q_single_subject_multi_object=False)
 cfg['completion_trace']=True
 config=PipelineConfig(**{**cfg,'candidate':CandidateConfig(**cfg['candidate']),'triage':TriageConfig(**cfg['triage'])})
 ref=EvolutionScenario.from_abac_file(dataset_path(ds),EvolutionConfig(total_batches=8,requests_per_batch=120,seed=spec['seed']),holdout_count=2,holdout_strategy=spec['strategy'],holdout_seed=spec['seed']+50000);tape=build_tape(ref,960);ref.universe=[];scenario=ReplayScenario(ref,tape,120)
 context=None
 class StressExperiment(IncrementalExperiment):
  def process_batch(self,b):
   context.begin(b);return super().process_batch(b)
 engine=StressExperiment(scenario,config);context=FeedbackContext(engine,ds,spec['seed'],spec['scenario'])
 original=pipeline_module.oracle_review;pipeline_module.oracle_review=lambda *a,**kw:stress_review(*a,**kw,feedback_context=context)
 try:
  with observe(engine):
   wall=time.perf_counter();result=engine.run();wall=time.perf_counter()-wall
 finally:pipeline_module.oracle_review=original
 assert not result.summary['enumeration_truncated']
 # Unsafe policies are measured outcomes here, so nothing asserts safety.
 replay=readback(engine,result,context)
 policies=json.loads(json.dumps([[asdict(r) for r in rs] for rs in result.policy_snapshots],default=serial));final=json.loads(json.dumps([asdict(r) for r in result.current_rules],default=serial))
 reference=json.loads(json.dumps(dict(users=scenario.users,objects=scenario.objects,initial_policy=[asdict(r) for r in scenario.initial_policy()],ground_truth=[[asdict(r) for r in scenario.ground_truth_rules(b)] for b in range(8)],targets=[dict(target_id=t['target_id'],activation=t['injection_batch'],delta=sorted(t['semantics'])) for t in engine.holdout_targets]),default=serial))
 sem=semantics_factory(reference['users'],reference['objects']);initial=sem(reference['initial_policy']);states=[];safety=[]
 for b,rs in enumerate(policies):
  state=sem(rs);truth=sem(reference['ground_truth'][b]);states.append(state);safety.append(dict(batch=b,allowed=len(state),false_permissions=len(state-truth),precision=len(state&truth)/len(state) if state else 1.,P0_preserved=initial<=state))
 assert sem(final)==states[-1];targets=[];union=set()
 for t in reference['targets']:
  delta=set(map(tuple,t['delta']));union|=delta;first=next((b for b in range(t['activation'],8) if delta<=states[b]),None);targets.append(dict(target_id=t['target_id'],event=int(first is not None),activation=t['activation'],first=first,partial=len(delta&states[-1])/len(delta)))
 feedback,approved=result.summary['total_reviewed'],result.summary['total_approved'];false_sizes=[e['new_invalid_count'] for e in context.events if e['false_approval']]
 metrics=dict(full_recovery=sum(t['event'] for t in targets)/len(targets),permission_recovery=len(union&states[-1])/len(union),actual_feedback=feedback,actual_approved=approved,review_precision=approved/feedback if feedback else 0.,final_wsc=result.summary['final_policy_wsc'],final_false=safety[-1]['false_permissions'],max_false=max(s['false_permissions'] for s in safety),final_precision=safety[-1]['precision'],minimum_precision=min(s['precision'] for s in safety),P0_preserved=all(s['P0_preserved'] for s in safety),false_approvals=len(false_sizes),false_rejections=sum(e['false_rejection'] for e in context.events),inferred_rejections=sum(v for k,v in result.review_outcomes.items() if k=='rejection_implied'),wrongly_inferred_valid=sum(e['truly_valid'] for e in context.inferences))
 audit=audit_run(engine,result,[dict(target_id=t['target_id'],event=int(t['first'] is not None),duration=(t['first'] if t['first'] is not None else 7)-t['activation'],followup=7-t['activation'],partial_recovery=t['partial']) for t in targets],context) if method=='QSC' else None
 write(out/'config.json',cfg);write(out/'batch_policies.json',policies);write(out/'final_policy.json',final);write(out/'review_sequence.json',engine.review_sequence_history);write(out/'targets.json',targets);write(out/'safety.json',safety);write(out/'readback.json',dict(replay=replay,stress_audit=audit))
 gz(out/'evaluation_reference.json.gz',reference);gz(out/'operational_trace.json.gz',engine.completion_frames);gz(out/'feedback_trace.json.gz',dict(actual=context.events,inferences=context.inferences))
 summary=dict(**spec,status='completed',request_sha256=tape_hash(tape),engine_wall_seconds=wall,metrics=metrics,false_approval_invalid_sizes=false_sizes)
 summary['artifact_hashes']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir()) if p.is_file()};write(out/'summary.json',summary);print(json.dumps(dict(spec=spec,metrics=metrics,wall=wall)),flush=True)

def main():
 p=argparse.ArgumentParser();p.add_argument('--spec',required=True);p.add_argument('--output',required=True);a=p.parse_args();spec=json.loads(a.spec);out=Path(a.output);out.mkdir(parents=True,exist_ok=False);write(out/'spec.json',spec)
 try:run(spec,out)
 except Exception as e:write(out/'failure.json',dict(type=type(e).__name__,reason=str(e)));raise
if __name__=='__main__':main()
