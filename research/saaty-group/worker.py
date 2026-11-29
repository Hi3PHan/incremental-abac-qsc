"""One cell: the unchanged flow-noise-stress worker with the group Saaty matrices (geometric mean of the raters) in both stages."""
from pathlib import Path
import argparse,importlib.util,json,sys
BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[2]
GROUP=ROOT/'reviews/saaty-elicitation-20261114/group_matrices.json'
sys.path.insert(0,str(BASE.parent/'weight-sensitivity-grid'))
from configs import apply
_spec=importlib.util.spec_from_file_location('fns_worker',BASE.parent/'flow-noise-stress'/'worker.py')
fns=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(fns)
native_profile=fns.profile_config

def main():
 p=argparse.ArgumentParser();p.add_argument('--spec',required=True);p.add_argument('--output',required=True);a=p.parse_args()
 spec=json.loads(a.spec);assert spec['weights']=='saaty_group' and spec['method'] in ('M0','QSC') and spec['scenario']=='clean'
 g=json.loads(GROUP.read_text());assert all(g[s]['cr']<0.1 for s in ('triage','candidate'))
 config={s:dict(mode='ahp',matrix=g[s]['matrix']) for s in ('triage','candidate')}
 out=Path(a.output);out.mkdir(parents=True,exist_ok=False);fns.write(out/'spec.json',spec)
 fns.profile_config=lambda dataset,profile:apply(native_profile(dataset,profile),config)
 try:fns.run(spec,out)
 except Exception as e:
  fns.write(out/'failure.json',dict(type=type(e).__name__,reason=str(e)));raise
if __name__=='__main__':main()
