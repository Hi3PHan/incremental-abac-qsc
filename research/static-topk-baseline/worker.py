"""One S0 cell: the unchanged flow-noise-stress worker with static Top-K review."""
from pathlib import Path
import argparse,gzip,importlib.util,json
BASE=Path(__file__).resolve().parent
_spec=importlib.util.spec_from_file_location('fns_worker',BASE.parent/'flow-noise-stress'/'worker.py')
fns=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(fns)
native_profile=fns.profile_config

def static_profile(dataset,profile):
 # Same translation as the stress worker applies to M0, plus the v2 review rule.
 cfg=native_profile(dataset,profile)
 cfg.update(compress_rejection_reviews=False,review_selection_mode='ahp_global',candidate_pool_mode='m0',q_single_subject_multi_object=False,budget_aware_review=False)
 return cfg

def static_check(out):
 """Every batch reviews the batch-start AHP shortlist in order, skipping only risk-filtered rules."""
 with gzip.open(out/'operational_trace.json.gz','rt') as f:frames=json.load(f)
 rows=[]
 for frame in frames:
  ranked=[c['candidate_id'] for c in frame['candidates']][:10]
  expected=[i for i in ranked if frame['outcomes'].get(i)!='risk_filtered']
  if frame['review_order']!=expected or len(frame['review_order'])>10:raise ValueError(f"Static Top-K order mismatch in batch {frame['batch_id']}")
  rows.append(dict(batch=frame['batch_id'],shortlist=len(ranked),reviewed=len(expected),risk_filtered=len(ranked)-len(expected)))
 return dict(status='passed',batches=rows)

def main():
 p=argparse.ArgumentParser();p.add_argument('--spec',required=True);p.add_argument('--output',required=True);a=p.parse_args()
 spec=json.loads(a.spec);assert spec['method']=='S0';out=Path(a.output);out.mkdir(parents=True,exist_ok=False);fns.write(out/'spec.json',spec)
 fns.profile_config=static_profile
 try:
  fns.run(spec,out);fns.write(out/'static_check.json',static_check(out))
 except Exception as e:
  fns.write(out/'failure.json',dict(type=type(e).__name__,reason=str(e)));raise
if __name__=='__main__':main()
