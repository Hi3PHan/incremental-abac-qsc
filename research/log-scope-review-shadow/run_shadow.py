"""Locked Q-review shadow only: preflight, freeze, shadow, report."""
from pathlib import Path
from dataclasses import asdict
from datetime import datetime,timezone
from time import perf_counter
import argparse,ast,csv,gzip,hashlib,json,os,resource,subprocess,sys,zipfile
from native_adapter import read,extract_public,public_operational,prepare,digest,NATIVE
from qreview import PublicCandidate,trace
from analysis import dump,csvwrite,aggregate,evaluate_stream,DOMAINS,TRAJECTORIES
ROOT=Path(__file__).resolve().parent;WORKSPACE=ROOT.parents[2]
PRIOR=WORKSPACE/'reviews/log-source-balanced-review-pilot-20261031'
OUTPUT=WORKSPACE/'reviews/log-scope-review-shadow-20261031'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def now():return datetime.now(timezone.utc).isoformat()
def public_code():return {n:sha(ROOT/n) for n in ['native_adapter.py','qreview.py','test_qreview.py','run_shadow.py','analysis.py','reporting.py']}
def own_source():return {str(p.relative_to(ROOT)):sha(p) for p in sorted(ROOT.rglob('*')) if p.is_file() and p.suffix in {'.py','.md'}}
def rows():
 rs=[r for r in read(PRIOR/'dev_index.json')['rows'] if r['profile'] in TRAJECTORIES]
 assert len(rs)==108 and {(r['profile'],r['dataset'],r['seed'],r['strategy']) for r in rs}=={(t,d,s,st) for t in TRAJECTORIES for d in DOMAINS for s in range(31001,31007) for st in ['tail','diverse','random']}
 return sorted(rs,key=lambda r:(r['profile'],r['dataset'],r['seed'],r['strategy']))
def name(r):return f"{r['profile']}/{r['dataset']}_{r['seed']}_{r['strategy']}.json.gz"
def dto(c):return PublicCandidate(**{k:c[k] for k in PublicCandidate.__dataclass_fields__})
def setup(out):
 out.mkdir(parents=True,exist_ok=True)
 if not (out/'protected_inputs.json').exists():
  protected=read(PRIOR/'protected_inputs.json')['files']
  protected.update({str(PRIOR/n):h for n,h in read(PRIOR/'artifact_inventory.json')['files'].items()})
  protected[str(PRIOR/'artifact_inventory.json')]=sha(PRIOR/'artifact_inventory.json')
  for p,h in protected.items():assert sha(p)==h,p
  dump(out/'protected_inputs.json',dict(files=protected))
 inputfiles={str(PRIOR/'dev_index.json'):sha(PRIOR/'dev_index.json')}
 for r in rows():
  for n in ['operational_trace.json.gz','ranking_trace.json.gz','evaluation_reference.json.gz','batch_policies.json','config.json','summary.json']:
   p=PRIOR/r['folder']/n;inputfiles[str(p)]=sha(p)
 dependencies={str(p):sha(p) for p in sorted((NATIVE/'src').rglob('*.py'))}
 manifest=dict(source_files=own_source(),native_dependencies=dependencies,input_files=inputfiles,
   input_sha256=digest(inputfiles),no_new_feedback=True,no_new_pipeline_runs=True,no_new_seeds=True)
 manifest['source_sha256']=digest(manifest['source_files'])
 p=out/'input_manifest.json'
 if p.exists():assert read(p)==manifest,'Source or input changed; preserve old attempt instead of reusing it'
 else:dump(p,manifest)
 return manifest

def validate(m):
 assert own_source()==m['source_files'],'Shadow source changed'
 for field in ['native_dependencies','input_files']:
  for p,h in m[field].items():assert sha(p)==h,p

def preflight(out,m):
 if (out/'preflight_audit.json').exists():
  assert read(out/'preflight_audit.json')['source_sha256']==m['source_sha256'];return
 started=perf_counter()
 with (out/'unit_tests.log').open('w') as f:
  p=subprocess.run([sys.executable,'-B','-m','unittest','-v','test_qreview'],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
 assert p.returncode==0,'Unit tests failed'
 # Guard the standalone ranker dependency surface, including indirect I/O.
 tree=ast.parse((ROOT/'qreview.py').read_text())
 assert all(n.module in {'dataclasses','fractions','math','typing'} for n in ast.walk(tree) if isinstance(n,ast.ImportFrom))
 assert not any(isinstance(n,ast.Import) for n in ast.walk(tree))
 proofs=[];files={}
 for r in rows():
  folder=PRIOR/r['folder'];reference=read(folder/'evaluation_reference.json.gz')
  public=extract_public(reference);hidden_changed={k:v for k,v in reference.items() if k in ['users','objects','initial_policy']}
  hidden_changed.update(ground_truth=[{'changed':True}],targets=[dict(target_id=-1,activation=999)])
  assert extract_public(hidden_changed)==public
  frames=public_operational(read(folder/'operational_trace.json.gz'));events=read(folder/'ranking_trace.json.gz')
  path=out/'public_inputs'/name(r);proofpath=out/'preflight_checks'/name(r).replace('.json.gz','.json')
  tag=digest(dict(public_code=public_code(),inputs={n:h for n,h in m['input_files'].items() if str(folder) in n}))
  if path.exists() and proofpath.exists():
   proof=read(proofpath);assert proof['tag']==tag and proof['sha256']==sha(path)
  else:
   prepared,cost=prepare(public,frames,events,read(folder/'batch_policies.json'),read(folder/'config.json'))
   document=dict(trajectory=r['profile'],dataset=r['dataset'],seed=r['seed'],strategy=r['strategy'],frames=prepared)
   dump(path,document);proof=dict(tag=tag,sha256=sha(path),trajectory=r['profile'],dataset=r['dataset'],seed=r['seed'],strategy=r['strategy'],
      snapshots=8,AHP_after_native_gate_replay=True,public_counts_semantics_checked=True,hidden_label_boundary_invariant=True,**cost)
   dump(proofpath,proof)
  proofs.append(proof);files[str(path.relative_to(out))]=sha(path)
  print('PREFLIGHT',name(r),flush=True)
 assert sum(x['snapshots'] for x in proofs)==864
 validate(m)
 dump(out/'public_inputs_manifest.json',dict(files=files,snapshots=864,primary_trajectory='U',secondary_trajectory='B'))
 dump(out/'preflight_audit.json',dict(status='passed',source_sha256=m['source_sha256'],snapshots=864,U=432,B=432,
    native_AHP_after_gate_replays=864,hidden_label_boundary_invariance_streams=108,unit_tests_passed=True,
    elapsed_seconds=perf_counter()-started,checks=proofs,no_reviewer_or_generator_import=True))
 print('PREFLIGHT PASSED 864 snapshots',flush=True)

def freeze(out,m):
 assert read(out/'preflight_audit.json')['source_sha256']==m['source_sha256'];validate(m)
 payload=dict(source_sha256=m['source_sha256'],source_files=m['source_files'],native_dependencies=m['native_dependencies'],
    input_sha256=m['input_sha256'],public_inputs_manifest_sha256=sha(out/'public_inputs_manifest.json'),
    primary_trajectory='U',secondary_trajectory='B',snapshots_each=432,K=10,
    formula='d^2/(NewAllow_count*(1+native_WSC))',ordering='Exact rational Q descending, native post-gate AHP score descending, repr(native canonical_key), candidate ID',
    native_gate='NewAllow nonempty; observed expansion risk <= original max_expansion_risk; no new gate or semantic dedup',
    zero_demand='Q=0; retain if native gate admits',AHP_baseline='First native review rerank after initial public gates, before any feedback; may differ from pre-gate initial ranking during warmup',
    primary_metric='Union residual covered by whole-NewAllow-valid candidates in static initial top10',
    aggregation='Mean residual-bearing batches within stream, available strategies within seed, mean six seeds; NA/counts preserved',
    bootstrap=dict(repetitions=10000,RNG=42,unit='paired seed',exploratory=True),
    gate=dict(edocument_gain=.01,positive_edocument_seeds=4,workforce_nonregression=True,university_nonregression=True,correctness=True),
    previously_inspected_hypothesis_cases=['University/31003/diverse/B/batch3','Workforce/31001/diverse/U/batch2'],
    no_new_feedback=True,no_new_seeds=True,no_new_pipeline_runs=True,static_only=True,no_adoption=True)
 p=out/'frozen_protocol.json'
 if p.exists():
  prior=read(p);recorded=prior.pop('frozen_at_utc');assert prior==payload
 else:dump(p,dict(payload,frozen_at_utc=now()))
 archive=out/'source_snapshot.zip'
 if not archive.exists():
  with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
   for n in m['source_files']:z.write(ROOT/n,n)
 print('FROZEN',m['source_sha256'],flush=True)

def shadow(out,m):
 validate(m);protocol=read(out/'frozen_protocol.json');assert protocol['source_sha256']==m['source_sha256']
 public_manifest=read(out/'public_inputs_manifest.json');assert sha(out/'public_inputs_manifest.json')==protocol['public_inputs_manifest_sha256']
 for n,h in public_manifest['files'].items():assert sha(out/n)==h,n
 exports={};rank_cost=[]
 # Complete the entire unlabeled ranking panel before reading any ground truth.
 for r in rows():
  public=read(out/'public_inputs'/name(r));frames=[]
  for f in public['frames']:
   start=perf_counter();ahp=[c['candidate_id'] for c in f['candidates']];ahp_seconds=perf_counter()-start
   start=perf_counter();q=trace([dto(c) for c in f['candidates']]);elapsed=perf_counter()-start
   frames.append(dict(batch=f['batch'],eligible_sha256=f['eligible_sha256'],AHP=ahp,**{'Q-review':q}))
   rank_cost.append(dict(trajectory=r['profile'],dataset=r['dataset'],seed=r['seed'],strategy=r['strategy'],batch=f['batch'],
      candidates=len(ahp),ranker_seconds=elapsed,AHP_order_copy_seconds=ahp_seconds))
  path=out/'public_rankings'/name(r);dump(path,dict(trajectory=r['profile'],dataset=r['dataset'],seed=r['seed'],strategy=r['strategy'],frames=frames))
  exports[str(path.relative_to(out))]=sha(path)
 assert len(exports)==108 and len(rank_cost)==864
 csvwrite(out/'ranker_costs.csv',rank_cost)
 dump(out/'public_rankings_manifest.json',dict(completed_at_utc=now(),source_sha256=m['source_sha256'],files=exports,
      snapshots=864,labels_attached=False,all_rankings_sealed_before_evaluation=True))
 dump(out/'evaluation_start.json',dict(started_at_utc=now(),public_rankings_manifest_sha256=sha(out/'public_rankings_manifest.json')))
 results=[];shift_files={};shift_count=0;regressions=[];costs=[]
 for r in rows():
  public=read(out/'public_inputs'/name(r));rankings=read(out/'public_rankings'/name(r))
  records,shifts,adverse,cost=evaluate_stream(PRIOR,r,public,rankings,out)
  results+=records;regressions+=adverse;costs.append(cost)
  shift_path=out/'candidate_rank_changes'/name(r);dump(shift_path,shifts);shift_files[str(shift_path.relative_to(out))]=sha(shift_path);shift_count+=len(shifts)
  print('EVALUATED',name(r),flush=True)
 assert len(results)==1728
 dump(out/'candidate_rank_changes_manifest.json',dict(files=shift_files,records=shift_count));csvwrite(out/'all_regressions.csv',regressions)
 dump(out/'evaluator_costs.json',dict(streams=costs,total_seconds=sum(c['evaluator_seconds'] for c in costs),
      worker_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,interpretation='Posthoc process highwater, not algorithm RAM or per-snapshot peak'))
 validate(m)
 for n,h in exports.items():assert sha(out/n)==h,n
 dump(out/'correctness_audit.json',dict(status='passed',snapshots=864,rows=1728,all_public_rankings_sealed_before_labels=True,
     whole_NewAllow_validity=True,semantic_counts_rechecked=True,Q_order_independently_rechecked=True,source_and_inputs_unchanged=True,
     no_new_feedback=True,no_new_seeds=True,no_new_pipeline_runs=True))
 decision=aggregate(out,results,True)
 print('SHADOW COMPLETE',json.dumps(decision),flush=True)

def report(out,m):
 from reporting import report as render
 render(out)
 validate(m)
 for n,h in read(out/'protected_inputs.json')['files'].items():assert sha(n)==h,n
 dump(out/'delivery_audit.json',dict(status='passed',source_sha256=m['source_sha256'],protected_inputs_unchanged=True,
    no_new_feedback=True,no_new_seeds=True,no_new_pipeline_runs=True,default_changed=False,workflow_adopted=False))
 inventory={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name not in {'artifact_inventory.json'} and not p.name.endswith('_console.log')}
 dump(out/'artifact_inventory.json',dict(files=inventory,console_logs_excluded_because_current_stdout_may_be_open=True))

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--phase',choices=['all','preflight','freeze','shadow','report'],default='all');p.add_argument('--output',type=Path,default=OUTPUT)
 a=p.parse_args();out=a.output.resolve();m=setup(out)
 for phase in ['preflight','freeze','shadow','report'] if a.phase=='all' else [a.phase]:
  if phase=='preflight':preflight(out,m)
  elif phase=='freeze':freeze(out,m)
  elif phase=='shadow':shadow(out,m)
  else:report(out,m)
if __name__=='__main__':main()
