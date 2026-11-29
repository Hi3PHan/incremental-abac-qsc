"""One cell: the unchanged flow-noise-stress worker with a different per-batch review budget K.

The frozen engine guards the QSC modes with literal K10 checks (config validation, Q-review feedback index,
independent stress audit). They are patched here to the cell's K; the engine source in vendor/ is not edited.
"""
from pathlib import Path
import argparse,dataclasses,importlib.util,json,sys
BASE=Path(__file__).resolve().parent
_spec=importlib.util.spec_from_file_location('fns_worker',BASE.parent/'flow-noise-stress'/'worker.py')
fns=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(fns)
native_profile=fns.profile_config

def patched(path,module,replacements):
 src=path.read_text()
 for old,new in replacements:
  assert src.count(old)==1,(path.name,old);src=src.replace(old,new)
 mod=type(sys)(module);mod.__file__=str(path);mod.__package__=module.rpartition('.')[0]
 exec(compile(src,str(path),'exec'),mod.__dict__);return mod

def main():
 p=argparse.ArgumentParser();p.add_argument('--spec',required=True);p.add_argument('--output',required=True);a=p.parse_args()
 spec=json.loads(a.spec);k=spec['k']
 assert set(spec)=={'kind','dataset','seed','strategy','method','scenario','k'}
 assert k in (5,20) and spec['method'] in ('M0','QSC') and spec['scenario']=='clean'
 out=Path(a.output);out.mkdir(parents=True,exist_ok=False);fns.write(out/'spec.json',spec)
 def profile_config(dataset,profile):
  cfg=native_profile(dataset,profile);cfg['review_top_k']=k;return cfg
 fns.profile_config=profile_config
 import src.incremental.pipeline as pipeline,src.incremental.qreview_selection as qsel
 # config validation: run the native checks with the nominal K10, then restore the cell's K
 native_init=pipeline.IncrementalExperiment.__init__
 def init(self,scenario,config=None):
  assert config.review_top_k==k
  native_init(self,scenario,dataclasses.replace(config,review_top_k=10));self.config=config
 pipeline.IncrementalExperiment.__init__=init
 # Q-review feedback index: [0, K) instead of [0, 10)
 qsel.choose_q=patched(Path(qsel.__file__),'src.incremental.qreview_selection',
  [('0 <= feedback_index < 10',f'0 <= feedback_index < {k}')]).choose_q
 # independent audit: at most K nominal slots per batch
 audit=patched(BASE.parent/'qsc-feedback-stress'/'stress_audit.py','stress_audit_k',[('len(ranked) <= 10',f'len(ranked) <= {k}')])
 fns.audit_run=audit.audit_run
 try:fns.run(spec,out)
 except Exception as e:
  fns.write(out/'failure.json',dict(type=type(e).__name__,reason=str(e)));raise
if __name__=='__main__':main()
