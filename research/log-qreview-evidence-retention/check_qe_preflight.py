"""Focused opt-in E+Q contract checks without changing the frozen runtime source."""
from pathlib import Path
from dataclasses import asdict
import json,hashlib,sys
BASE=Path(__file__).resolve().parent;ROOT=BASE/'source';sys.path.insert(0,str(ROOT))
from tests.test_evidence_core import small_scenario
from src.incremental.pipeline import IncrementalExperiment,PipelineConfig
from src.incremental.replay import ReplayScenario
from src.incremental.triage import TriageConfig
from src.incremental.candidates import CandidateConfig
OUT=ROOT.parents[3]/'reviews/log-qreview-evidence-retention-20261101'

def cfg(retain=True):
 return PipelineConfig(candidate_pool_mode='m0_plus_q_search',review_selection_mode='q_global',q_initial_gap_evidence=retain,
  mining_evidence_mode='initial_gap' if retain else 'current_deny',completion_trace=True,diagnostics=False,
  triage=TriageConfig(mode='no_triage'),candidate=CandidateConfig(scoring_mode='ahp'),budget_aware_review=True,efficient_review=True)

def clean(x):
 if isinstance(x,dict):return {k:clean(v) for k,v in x.items() if 'seconds' not in k}
 if isinstance(x,list):return [clean(v) for v in x]
 return x

source,tape,_=small_scenario();base=IncrementalExperiment(ReplayScenario(source,tape,4),cfg(False));a=base.run()
source,tape,_=small_scenario();retained=IncrementalExperiment(ReplayScenario(source,tape,4),cfg(True));b=retained.run()
assert [asdict(r) for r in a.current_rules]==[asdict(r) for r in b.current_rules]
assert b.summary['final_policy_precision']==1. and all(x.reviewed<=10 for x in b.batches)
assert len(retained.promoted_records)>len(base.promoted_records)
assert retained.evidence_stats['baseline_denied_operational_permit']>0
answers=[]
for flipped in [False,True]:
 source,tape,_=small_scenario()
 if flipped:
  for event in tape:event['truth_permit']=not event['truth_permit']
 e=IncrementalExperiment(ReplayScenario(source,tape,4),cfg(True));e.run()
 answers.append(clean(dict(frames=e.completion_frames,evidence=e.evidence_history,policy=[asdict(r) for r in e.current_rules])))
assert answers[0]==answers[1]
source,_,_=small_scenario()
try:IncrementalExperiment(source,PipelineConfig(candidate_pool_mode='m0_plus_q_search',review_selection_mode='q_global',mining_evidence_mode='initial_gap'))
except ValueError:pass
else:raise AssertionError('QE must be explicit opt-in')
for changes in [dict(candidate_pool_mode='m0'),dict(review_top_k=9),dict(review_selection_mode='ahp_global')]:
 from dataclasses import replace
 try:IncrementalExperiment(source,replace(cfg(True),**changes))
 except ValueError:pass
 else:raise AssertionError('invalid QE combination accepted')
result=dict(status='passed',retains_covered_P0_denied_events=True,current_policy_operational_semantics_preserved=True,
 evaluation_label_noninterference=True,explicit_opt_in_required=True,invalid_combinations_rejected=True,
 source_sha256=json.loads((OUT/'frozen_source.json').read_text())['source_sha256'],test_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
 before_new_development=not bool(list(OUT.glob('runs/development/**/summary.json'))))
(OUT/'extra_preflight.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
