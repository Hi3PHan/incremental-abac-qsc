from pathlib import Path
import sys,os,cProfile,pstats,json
ROOT=Path(__file__).resolve().parent/'source'
sys.path[:0]=[str(ROOT),str(ROOT/'experiments')]
import run_qreview_pilot as c
from run_revision import write_json
OUT=ROOT.parents[3]/'reviews/log-scope-review-optimization-20261101'
c.TRACE=False;c.activate()
m=c.legacy.manifest(OUT/'profiling_optimized');study=c.legacy.Study(OUT/'profiling_optimized',m)
p=cProfile.Profile();p.enable()
row=c.run_one(study,'profile','edocument',31029,'V','tail')
p.disable();p.dump_stats(str(OUT/'optimized_edocument.prof'))
with (OUT/'optimized_profile.txt').open('w') as f:
 pstats.Stats(p,stream=f).strip_dirs().sort_stats('cumulative').print_stats(45)
 pstats.Stats(p,stream=f).strip_dirs().sort_stats('tottime').print_stats(30)
write_json(OUT/'optimized_profile_run.json',row)
print('PROFILE DONE',flush=True)
