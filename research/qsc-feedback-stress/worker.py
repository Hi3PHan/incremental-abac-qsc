"""One isolated robustness/timing cell; shipped engine is never edited."""
from pathlib import Path
from dataclasses import asdict
from datetime import datetime,timezone
import argparse,csv,gzip,hashlib,json,os,sys,time
BASE=Path(__file__).resolve().parent;PROJECT=BASE.parents[1]
sys.path[:0]=[str(PROJECT/'vendor/qsc_v1'),str(BASE),str(PROJECT/'src/qsc')]
from contract import verify_runtime,profile_config,dataset_path,NATIVE_SHA256
from src.incremental.pipeline import IncrementalExperiment,PipelineConfig
from src.incremental.candidates import CandidateConfig
from src.incremental.triage import TriageConfig
from src.incremental.evolution import EvolutionConfig,EvolutionScenario
from src.incremental.replay import ReplayScenario,build_tape,tape_hash
from src.incremental.policy import SemanticCache
from qsc_observation import observe
from feedback import FeedbackContext
from stress_review import stress_review
from stress_audit import audit_run
import src.incremental.pipeline as pipeline_module

def serial(x):
 if isinstance(x,(set,frozenset)):return sorted(x)
 raise TypeError(type(x).__name__)
def write(path,x):path.write_text(json.dumps(x,indent=2,default=serial))
def gz(path,x):
 with gzip.GzipFile(filename=str(path),mode='wb',mtime=0) as h:h.write(json.dumps(x,sort_keys=True,default=serial).encode())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def run(spec,out):
 if sys.flags.hash_randomization!=0 or not sys.flags.safe_path or not sys.flags.no_user_site:raise RuntimeError('Fixed hash seed and safe import mode required')
 verify_runtime();cfg=profile_config(spec['dataset'],spec['profile']);cfg['completion_trace']=spec['kind']!='timing';config=PipelineConfig(**{**cfg,'candidate':CandidateConfig(**cfg['candidate']),'triage':TriageConfig(**cfg['triage'])})
 t0=time.perf_counter();ref=EvolutionScenario.from_abac_file(dataset_path(spec['dataset']),EvolutionConfig(total_batches=8,requests_per_batch=120,seed=spec['seed']),holdout_count=2,holdout_strategy=spec['strategy'],holdout_seed=spec['seed']+50000);tape=build_tape(ref,960);ref.universe=[];scenario=ReplayScenario(ref,tape,120);input_seconds=time.perf_counter()-t0
 context=None
 class StressExperiment(IncrementalExperiment):
  def process_batch(self,b):
   if context is not None:context.begin(b)
   return super().process_batch(b)
 t0=time.perf_counter();engine=(IncrementalExperiment if spec['kind']=='timing' else StressExperiment)(scenario,config);init_seconds=time.perf_counter()-t0
 original_review=pipeline_module.oracle_review
 if spec['kind']!='timing':
  context=FeedbackContext(engine,spec['dataset'],spec['seed'],spec['scenario'])
  def adapter(*a,**kw):return stress_review(*a,**kw,feedback_context=context)
  pipeline_module.oracle_review=adapter
 try:
  if spec['kind']=='timing':
   wall0=time.perf_counter();cpu0=time.process_time();result=engine.run();cpu=time.process_time()-cpu0;wall=time.perf_counter()-wall0
  else:
   with observe(engine):
    wall0=time.perf_counter();cpu0=time.process_time();result=engine.run();cpu=time.process_time()-cpu0;wall=time.perf_counter()-wall0
 finally:pipeline_module.oracle_review=original_review
 # No assertion that noisy reviewer is safe: safety degradation is an output.
 if result.summary['enumeration_truncated']:raise RuntimeError('Incomplete candidate enumeration')
 cache=SemanticCache(maxsize=512);final=cache.policy(result.current_rules,scenario.users,scenario.objects);truth=cache.policy(scenario.ground_truth_rules(7),scenario.users,scenario.objects);initial=cache.policy(scenario.initial_policy(),scenario.users,scenario.objects)
 targets=[]
 for target in engine.holdout_targets:
  first=engine.recovery.first_recovery_batch.get(target['target_id']);delta=target['semantics'];activation=target['injection_batch'];targets.append(dict(target_id=target['target_id'],activation=activation,delta_size=len(delta),event=int(first is not None),duration=(first if first is not None else 7)-activation,followup=7-activation,partial_recovery=len(delta&final)/len(delta),residual_permissions=len(delta-final)))
 union={p for t in engine.holdout_targets for p in t['semantics']};full=sum(t['event'] for t in targets)/len(targets) if targets else None;permission=len(union&final)/len(union) if union else None
 nominal=sum(len(f.get('nominal_order',f['review_order'])) for f in engine.completion_frames) if config.completion_trace else None;inferred=sum(v for k,v in result.review_outcomes.items() if k=='rejection_implied')
 fingerprint=dict(request_sha256=tape_hash(tape),final_policy=[asdict(r) for r in result.current_rules],batch_policies=[[asdict(r) for r in rs] for rs in result.policy_snapshots],review_sequence=engine.review_sequence_history,targets=targets,feedback=result.summary['total_reviewed'],approved=result.summary['total_approved'])
 summary=dict(**spec,status='completed',native_source_sha256=NATIVE_SHA256,request_sha256=tape_hash(tape),input_generation_seconds=input_seconds,engine_init_seconds=init_seconds,engine_run_wall_seconds=wall,engine_run_cpu_seconds=cpu,actual_feedback=result.summary['total_reviewed'],actual_approved=result.summary['total_approved'],actual_rejected=sum(b.reviewed-b.approved for b in result.batches),review_precision=result.summary['total_approved']/result.summary['total_reviewed'] if result.summary['total_reviewed'] else 0.,full_recovery=full,permission_recovery=permission,target_count=len(targets),final_invalid_permissions=len(final-truth),final_permission_count=len(final),policy_precision=len(final&truth)/len(final) if final else 1.,P0_preserved=initial<=final,final_wsc=result.summary['final_policy_wsc'],inferred_rejections=inferred,nominal_positions=nominal,false_actual_approvals=sum(e['false_approval'] for e in context.events) if context else 0,false_actual_rejections=sum(e['false_rejection'] for e in context.events) if context else 0,wrongly_inferred_valid_proposals=sum(e['truly_valid'] for e in context.inferences) if context else 0,quality_fingerprint=hashlib.sha256(json.dumps(fingerprint,sort_keys=True,default=serial).encode()).hexdigest())
 write(out/'config.json',cfg);write(out/'final_policy.json',fingerprint['final_policy']);write(out/'batch_policies.json',fingerprint['batch_policies']);write(out/'review_sequence.json',fingerprint['review_sequence']);write(out/'targets.json',targets)
 if spec['kind']!='timing':
  write(out/'requests.json',tape);gz(out/'operational_trace.json.gz',engine.completion_frames);gz(out/'ranking_trace.json.gz',engine.ranking_observations);gz(out/'feedback_trace.json.gz',dict(actual=context.events,inferences=context.inferences));gz(out/'evaluation_reference.json.gz',dict(users=scenario.users,objects=scenario.objects,initial_policy=[asdict(r) for r in scenario.initial_policy()],ground_truth=[[asdict(r) for r in scenario.ground_truth_rules(b)] for b in range(8)],targets=[dict(target_id=t['target_id'],activation=t['injection_batch'],delta=sorted(t['semantics'])) for t in engine.holdout_targets]))
 if context is not None:
  audit=audit_run(engine,result,targets,context);write(out/'audit.json',audit)
 summary['artifact_hashes']={p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.name not in {'summary.json','failure.json'}};write(out/'summary.json',summary);print(json.dumps({k:summary[k] for k in ['kind','dataset','seed','profile','scenario','status','actual_feedback','full_recovery','final_invalid_permissions']}),flush=True)

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--spec',required=True);parser.add_argument('--output',required=True);a=parser.parse_args();spec=json.loads(a.spec);out=Path(a.output);out.mkdir(parents=True,exist_ok=False);write(out/'spec.json',dict(spec=spec,started_at_utc=datetime.now(timezone.utc).isoformat()))
 try:run(spec,out)
 except Exception as e:write(out/'failure.json',dict(status='failed',type=type(e).__name__,reason=str(e)));raise
if __name__=='__main__':main()
