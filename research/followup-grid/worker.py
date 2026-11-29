"""One follow-up cell: the unchanged flow-noise-stress worker with a weighting and/or a Q exponent applied.

weights: 'ahp' (native) or a configuration name from weight-sensitivity-grid/configs.py.
gamma:   1 (native Q = d^2/(n(1+WSC))) or an integer >= 2 for Q = d (d/n)^gamma / (1+WSC), review selection only.
"""
from pathlib import Path
from fractions import Fraction
import argparse,importlib.util,json,sys
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE.parent/'weight-sensitivity-grid'))
from configs import grid,apply
_spec=importlib.util.spec_from_file_location('fns_worker',BASE.parent/'flow-noise-stress'/'worker.py')
fns=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(fns)
native_profile=fns.profile_config

def q_gamma(gamma):
 def q(c):
  return Fraction(c.demand_count)*Fraction(c.demand_count,c.new_allow_count)**gamma/(1+Fraction(str(c.wsc)))
 return property(q)

def main():
 p=argparse.ArgumentParser();p.add_argument('--spec',required=True);p.add_argument('--output',required=True);a=p.parse_args()
 spec=json.loads(a.spec);configs=grid()
 # 'equal' = all-ones pairwise matrices in both stages, as in weight-sensitivity-20261103 (amendment 1)
 configs['equal']={s:dict(mode='ahp',matrix=[[1.0]*n for _ in range(n)]) for s,n in (('triage',3),('candidate',5))}
 assert spec['weights']=='ahp' or spec['weights'] in configs
 assert isinstance(spec['gamma'],int) and spec['gamma']>=1 and spec['method'] in ('M0','QSC')
 out=Path(a.output);out.mkdir(parents=True,exist_ok=False);fns.write(out/'spec.json',spec)
 if spec['weights']!='ahp':
  fns.profile_config=lambda dataset,profile:apply(native_profile(dataset,profile),configs[spec['weights']])
 if spec['gamma']!=1:
  import src.incremental.qreview as qreview
  qreview.PublicCandidate.q=q_gamma(spec['gamma'])
  # keep the independent selection audit, recomputing Q with the same variant formula
  src=(BASE.parent/'qsc-feedback-stress'/'stress_audit.py').read_text()
  native="Fraction(d*d, n)/(1+Fraction(str(scored[i]['wsc'])))"
  assert src.count(native)==1,'audit Q expression not found exactly once'
  src=src.replace(native,f"Fraction(d)*Fraction(d, n)**{spec['gamma']}/(1+Fraction(str(scored[i]['wsc'])))")
  audit=type(sys)('stress_audit_gamma');audit.__file__=str(BASE.parent/'qsc-feedback-stress'/'stress_audit.py')
  exec(compile(src,audit.__file__,'exec'),audit.__dict__)
  fns.audit_run=audit.audit_run
 try:fns.run(spec,out)
 except Exception as e:
  fns.write(out/'failure.json',dict(type=type(e).__name__,reason=str(e)));raise
if __name__=='__main__':main()
