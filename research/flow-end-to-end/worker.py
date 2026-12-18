"""Isolated unchanged pinned engine. Audit/export is outside engine timing."""
from pathlib import Path
from dataclasses import asdict
import argparse,gzip,hashlib,json,sys,time
BASE=Path(__file__).resolve().parent;PROJECT=BASE.parents[1]
sys.path[:0]=[str(PROJECT/'vendor/qsc_v1'),str(PROJECT/'src/qsc'),str(BASE)]
from contract import verify_runtime,profile_config,dataset_path
from src.incremental.pipeline import IncrementalExperiment,PipelineConfig
from src.incremental.candidates import CandidateConfig
from src.incremental.triage import TriageConfig
from src.incremental.evolution import EvolutionScenario,EvolutionConfig
from src.incremental.replay import ReplayScenario,build_tape,tape_hash
from semantics import semantics_factory

def serial(x):
 if isinstance(x,(set,frozenset)):return sorted(x)
 raise TypeError(type(x).__name__)
def write(p,x):p.write_text(json.dumps(x,indent=2,default=serial))
def gz(p,x):
 with gzip.GzipFile(filename=str(p),mode='wb',mtime=0) as f:f.write(json.dumps(x,sort_keys=True,default=serial).encode())
def run(spec,out):
 assert sys.flags.safe_path and sys.flags.no_user_site and not sys.flags.hash_randomization
 verify_runtime();ds=spec['dataset'];method=spec['method'];cfg=profile_config(ds,'qsc')
 if method!='QSC':cfg['compress_rejection_reviews']=False
 if method=='M0':cfg.update(review_selection_mode='ahp_global',candidate_pool_mode='m0',q_single_subject_multi_object=False)
 if method=='V':cfg['q_single_subject_multi_object']=False
 cfg['completion_trace']=spec['kind'] not in {'timing','warmup'}
 config=PipelineConfig(**{**cfg,'candidate':CandidateConfig(**cfg['candidate']),'triage':TriageConfig(**cfg['triage'])})
 t=time.perf_counter();ref=EvolutionScenario.from_abac_file(dataset_path(ds),EvolutionConfig(total_batches=8,requests_per_batch=120,seed=spec['seed']),holdout_count=2,holdout_strategy=spec['strategy'],holdout_seed=spec['seed']+50000);tape=build_tape(ref,960);ref.universe=[];scenario=ReplayScenario(ref,tape,120);input_wall=time.perf_counter()-t
 t=time.perf_counter();engine=IncrementalExperiment(scenario,config);init_wall=time.perf_counter()-t
 w=time.perf_counter();c=time.process_time();result=engine.run();cpu=time.process_time()-c;wall=time.perf_counter()-w
 assert not result.summary['enumeration_truncated']
 policies=[[asdict(r) for r in rs] for rs in result.policy_snapshots];final=[asdict(r) for r in result.current_rules];reference=dict(users=scenario.users,objects=scenario.objects,initial_policy=[asdict(r) for r in scenario.initial_policy()],ground_truth=[[asdict(r) for r in scenario.ground_truth_rules(b)] for b in range(8)],targets=[dict(target_id=t['target_id'],activation=t['injection_batch'],delta=sorted(t['semantics'])) for t in engine.holdout_targets])
 policies=json.loads(json.dumps(policies,default=serial));final=json.loads(json.dumps(final,default=serial));reference=json.loads(json.dumps(reference,default=serial))
 # Independent Cartesian computation, not reported native precision.
 sem=semantics_factory(reference['users'],reference['objects']);initial=sem(reference['initial_policy']);states=[];safety=[]
 for b,rs in enumerate(policies):
  state=sem(rs);truth=sem(reference['ground_truth'][b]);states.append(state);safety.append(dict(batch=b,allowed=len(state),false_permissions=len(state-truth),precision=len(state&truth)/len(state) if state else 1.,P0_preserved=initial<=state))
 assert sem(final)==states[-1];targets=[];union=set()
 for target in reference['targets']:
  delta=set(map(tuple,target['delta']));union|=delta;first=next((b for b in range(target['activation'],8) if delta<=states[b]),None);targets.append(dict(target_id=target['target_id'],event=int(first is not None),activation=target['activation'],first=first,partial=len(delta&states[-1])/len(delta)))
 n=len(targets);feedback=result.summary['total_reviewed'];approved=result.summary['total_approved']
 metrics=dict(full_recovery=sum(t['event'] for t in targets)/n if n else None,permission_recovery=len(union&states[-1])/len(union) if union else None,actual_feedback=feedback,actual_approved=approved,review_precision=approved/feedback if feedback else 0.,final_wsc=result.summary['final_policy_wsc'],final_false=safety[-1]['false_permissions'],max_false=max(s['false_permissions'] for s in safety),minimum_precision=min(s['precision'] for s in safety))
 write(out/'config.json',cfg);write(out/'batch_policies.json',policies);write(out/'final_policy.json',final);write(out/'review_sequence.json',engine.review_sequence_history);write(out/'targets.json',targets);write(out/'safety.json',safety);gz(out/'evaluation_reference.json.gz',reference)
 if cfg['completion_trace']:gz(out/'operational_trace.json.gz',engine.completion_frames)
 summary=dict(**spec,status='completed',request_sha256=tape_hash(tape),input_generation_wall_seconds=input_wall,engine_init_wall_seconds=init_wall,engine_wall_seconds=wall,engine_cpu_seconds=cpu,metrics=metrics)
 summary['artifact_hashes']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()};write(out/'summary.json',summary)
 print(json.dumps(dict(spec=spec,metrics=metrics,wall=wall)),flush=True)
def main():
 p=argparse.ArgumentParser();p.add_argument('--spec',required=True);p.add_argument('--output',required=True);a=p.parse_args();spec=json.loads(a.spec);out=Path(a.output);out.mkdir(parents=True,exist_ok=False);write(out/'spec.json',spec)
 try:run(spec,out)
 except Exception as e:write(out/'failure.json',dict(type=type(e).__name__,reason=str(e)));raise
if __name__=='__main__':main()
