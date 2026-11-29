"""One equal-weight cell: the unchanged flow-noise-stress worker with all-ones AHP matrices."""
from pathlib import Path
import argparse,importlib.util,json
BASE=Path(__file__).resolve().parent
_spec=importlib.util.spec_from_file_location('fns_worker',BASE.parent/'flow-noise-stress'/'worker.py')
fns=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(fns)
native_profile=fns.profile_config

def equal_profile(dataset,profile):
 cfg=native_profile(dataset,profile)
 for part in ('triage','candidate'):
  n=len(cfg[part]['ahp_pairwise_matrix']);cfg[part]['ahp_pairwise_matrix']=[[1.0]*n for _ in range(n)]
 return cfg

def main():
 p=argparse.ArgumentParser();p.add_argument('--spec',required=True);p.add_argument('--output',required=True);a=p.parse_args()
 spec=json.loads(a.spec);assert spec['weights']=='equal' and spec['method'] in ('M0','QSC');out=Path(a.output);out.mkdir(parents=True,exist_ok=False);fns.write(out/'spec.json',spec)
 fns.profile_config=equal_profile
 try:fns.run(spec,out)
 except Exception as e:
  fns.write(out/'failure.json',dict(type=type(e).__name__,reason=str(e)));raise
if __name__=='__main__':main()
