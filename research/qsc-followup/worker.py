"""Isolated full native pipeline with public-only research selection adapter."""
from pathlib import Path
from dataclasses import asdict
from datetime import datetime,timezone
import argparse,gzip,hashlib,json,sys,time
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
import src.incremental.qreview_selection as selection_module
from selector import FollowupSelector
from audit import verify_cell

def serial(x):
    if isinstance(x,(set,frozenset)):return sorted(x)
    raise TypeError(type(x).__name__)
def write(p,x):p.write_text(json.dumps(x,indent=2,default=serial))
def gz(p,x):
    with gzip.GzipFile(filename=str(p),mode='wb',mtime=0) as f:f.write(json.dumps(x,sort_keys=True,default=serial).encode())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def run(spec,out):
    assert sys.flags.hash_randomization==0 and sys.flags.safe_path and sys.flags.no_user_site
    verify_runtime();cfg=profile_config(spec['dataset'],'qsc');cfg['completion_trace']=spec.get('kind')!='timing'
    config=PipelineConfig(**{**cfg,'candidate':CandidateConfig(**cfg['candidate']),'triage':TriageConfig(**cfg['triage'])})
    t=time.perf_counter();ref=EvolutionScenario.from_abac_file(dataset_path(spec['dataset']),EvolutionConfig(total_batches=8,requests_per_batch=120,seed=spec['seed']),holdout_count=2,holdout_strategy=spec['strategy'],holdout_seed=spec['seed']+50000)
    tape=build_tape(ref,960);ref.universe=[];scenario=ReplayScenario(ref,tape,120);input_seconds=time.perf_counter()-t
    selector=FollowupSelector()
    class Experiment(IncrementalExperiment):
        def process_batch(self,b):
            selector.begin_batch();return super().process_batch(b)
    t=time.perf_counter();engine=Experiment(scenario,config);init_seconds=time.perf_counter()-t
    original=selection_module.choose_q
    def choose(pool,counts,index,*,trace=False):
        current=engine.semantic_cache.policy(engine.current_rules,scenario.users,scenario.objects)
        def cover(c):return engine.semantic_cache.rule(c.rule,scenario.users,scenario.objects)
        return selector.choose(pool,counts,index,current,cover,trace=trace)
    if spec['followup']:selection_module.choose_q=choose
    try:
        with observe(engine):
            t=time.perf_counter();c=time.process_time();result=engine.run();cpu=time.process_time()-c;wall=time.perf_counter()-t
    finally:selection_module.choose_q=original
    assert not result.summary['enumeration_truncated']
    cache=SemanticCache(maxsize=512);final=cache.policy(result.current_rules,scenario.users,scenario.objects)
    truth=cache.policy(scenario.ground_truth_rules(7),scenario.users,scenario.objects)
    initial=cache.policy(scenario.initial_policy(),scenario.users,scenario.objects)
    targets=[]
    for target in engine.holdout_targets:
        first=engine.recovery.first_recovery_batch.get(target['target_id']);delta=target['semantics'];b=target['injection_batch']
        targets.append(dict(target_id=target['target_id'],activation=b,delta_size=len(delta),event=int(first is not None),duration=(first if first is not None else 7)-b,followup=7-b,partial_recovery=len(delta&final)/len(delta),residual_permissions=len(delta-final)))
    union={p for t in engine.holdout_targets for p in t['semantics']}
    write(out/'config.json',cfg);write(out/'final_policy.json',[asdict(r) for r in result.current_rules]);write(out/'batch_policies.json',[[asdict(r) for r in rs] for rs in result.policy_snapshots]);write(out/'review_sequence.json',engine.review_sequence_history);write(out/'targets.json',targets)
    if config.completion_trace:
        write(out/'requests.json',tape);gz(out/'operational_trace.json.gz',engine.completion_frames);gz(out/'ranking_trace.json.gz',engine.ranking_observations)
        gz(out/'evaluation_reference.json.gz',dict(users=scenario.users,objects=scenario.objects,initial_policy=[asdict(r) for r in scenario.initial_policy()],ground_truth=[[asdict(r) for r in scenario.ground_truth_rules(b)] for b in range(8)],targets=[dict(target_id=t['target_id'],activation=t['injection_batch'],delta=sorted(t['semantics'])) for t in engine.holdout_targets]))
        write(out/'audit.json',verify_cell(out,spec['followup']))
    summary=dict(**spec,status='completed',native_source_sha256=NATIVE_SHA256,request_sha256=tape_hash(tape),input_generation_seconds=input_seconds,engine_init_seconds=init_seconds,engine_run_wall_seconds=wall,engine_run_cpu_seconds=cpu,
        actual_feedback=result.summary['total_reviewed'],actual_approved=result.summary['total_approved'],review_precision=result.summary['total_approved']/result.summary['total_reviewed'] if result.summary['total_reviewed'] else 0.,
        full_recovery=sum(t['event'] for t in targets)/len(targets) if targets else None,permission_recovery=len(union&final)/len(union) if union else None,target_count=len(targets),
        final_invalid_permissions=len(final-truth),P0_preserved=initial<=final,final_wsc=result.summary['final_policy_wsc'],rmst_h3=sum(min(3,t['duration']) for t in targets)/len(targets) if targets else None,
        followup_count=sum(c.get('followup',False) for f in engine.completion_frames for c in f['nominal_review_selection']),
        inferred_rejections=result.review_outcomes['rejection_implied'],nominal_positions=sum(len(f['nominal_order']) for f in engine.completion_frames))
    summary['artifact_hashes']={p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.name not in ('summary.json','failure.json')};write(out/'summary.json',summary)
    print(json.dumps({k:summary[k] for k in ['dataset','seed','strategy','followup','followup_count','actual_feedback','full_recovery']}),flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--spec',required=True);parser.add_argument('--output',required=True);args=parser.parse_args();spec=json.loads(args.spec);out=Path(args.output);out.mkdir(parents=True,exist_ok=False);write(out/'spec.json',dict(spec=spec,started_at_utc=datetime.now(timezone.utc).isoformat()))
    try:run(spec,out)
    except Exception as e:write(out/'failure.json',dict(type=type(e).__name__,reason=str(e)));raise
if __name__=='__main__':main()
