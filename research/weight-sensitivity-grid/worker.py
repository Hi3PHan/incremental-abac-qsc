"""One grid cell: the unchanged flow-noise-stress worker with one weighting configuration applied."""
from pathlib import Path
import argparse,importlib.util,json,sys
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE))
from configs import grid,apply
_spec=importlib.util.spec_from_file_location('fns_worker',BASE.parent/'flow-noise-stress'/'worker.py')
fns=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(fns)
native_profile=fns.profile_config

def main():
 p=argparse.ArgumentParser();p.add_argument('--spec',required=True);p.add_argument('--output',required=True);a=p.parse_args()
 spec=json.loads(a.spec);configs=grid();assert spec['weights'] in configs and spec['method'] in ('M0','QSC')
 out=Path(a.output);out.mkdir(parents=True,exist_ok=False);fns.write(out/'spec.json',spec)
 fns.profile_config=lambda dataset,profile:apply(native_profile(dataset,profile),configs[spec['weights']])
 try:fns.run(spec,out)
 except Exception as e:
  fns.write(out/'failure.json',dict(type=type(e).__name__,reason=str(e)));raise
if __name__=='__main__':main()
