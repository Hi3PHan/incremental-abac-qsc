"""Frozen QSC native source, predeclared domain eligibility, one fresh all-domain cohort."""
from pathlib import Path
from dataclasses import asdict,replace
from datetime import datetime,timezone
from fractions import Fraction
from math import lcm
import argparse,csv,gzip,json,os,re,sys
import numpy as np
BASE=Path(__file__).resolve().parent;ROOT=BASE/'source';WS=BASE.parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'experiments'),str(BASE/'audit_tools')]
import run_qreview_pilot as c
from run_revision import write_json,write_csv,sha_file
from completion_analysis import aggregate
from multidomain_verify import check_scope_run
OUT=WS/'reviews/log-qreview-compression-multidomain-20261102';PRIOR=WS/'reviews/log-qreview-compression-20261102';COMBINED=WS/'reviews/log-qreview-combined-validation-20261102'
DOMAINS=['university','workforce','edocument'];STRATEGIES=['tail','diverse','random'];PROFILES=['QSW','QSC'];DEV=list(range(31077,31083));ORIGINAL=c.config;STAGE='preflight'
NATIVE='0bdffd9eb82abc9ca804e4fd7c775a94c3d37fa1826b64f659e5fc699571ac1e'
def read(p):
 if p.suffix=='.gz':
  with gzip.open(p,'rt') as h:return json.load(h)
 return json.loads(p.read_text())
def now():return datetime.now(timezone.utc).isoformat()
def enabled():return set(read(OUT/'route_selection.json')['enabled_domains']) if STAGE=='confirmation' else set(DOMAINS)
def config(ds,p,diagnostics=False):
 original=ORIGINAL(ds,'V' if p in PROFILES else p,diagnostics)
 return replace(original,q_single_subject_multi_object=(ds=='workforce' and p in PROFILES),compress_rejection_reviews=(p=='QSC' and ds in enabled()))
c.config=config;c.activate()
def code():return {str(p.relative_to(BASE)):sha_file(p) for p in [Path(__file__),BASE/'audit_tools/multidomain_verify.py']}
def freeze():
 m=c.legacy.manifest(OUT);assert m['source_sha256']==NATIVE
 payload=dict(source_sha256=NATIVE,source_files=m['source_files'],driver_and_audit=code(),design_sha256=sha_file(OUT/'study_design.json'),origin_sha256=sha_file(BASE/'ORIGIN.json'),prior_inventory_sha256=sha_file(PRIOR/'artifact_inventory.json'),combined_inventory_sha256=sha_file(COMBINED/'artifact_inventory.json'))
 p=OUT/'frozen_source.json'
 if p.exists():assert {k:v for k,v in read(p).items() if k!='locked_at_utc'}==payload
 else:write_json(p,dict(payload,locked_at_utc=now()))
 return m

def unchanged(m):
 f=read(OUT/'frozen_source.json');assert m['source_sha256']==NATIVE==f['source_sha256'];assert f['driver_and_audit']==code() and f['design_sha256']==sha_file(OUT/'study_design.json')
 assert all(sha_file(ROOT/n)==h for n,h in f['source_files'].items());origin=read(BASE/'ORIGIN.json');assert all(sha_file(Path(origin['origin'])/n)==h for n,h in origin['files'].items())
 assert f['prior_inventory_sha256']==sha_file(PRIOR/'artifact_inventory.json') and f['combined_inventory_sha256']==sha_file(COMBINED/'artifact_inventory.json')

def run_one(m,stage,ds,seed,p,st):
 global STAGE
 STAGE=stage;row=c.run_one(c.legacy.Study(OUT,m),stage,ds,seed,p,st);row=c.normalize_row(OUT,row);folder=OUT/row['folder'];account=read(folder/'scope_accounting.json');account['intrinsic_Q_trace_built']=True;write_json(folder/'scope_accounting.json',account)
 row.update(profile=p,_output=str(OUT),review_precision=row['total_approved']/row['total_reviewed'] if row['total_reviewed'] else 0.)
 row['artifact_hashes']={p.name:sha_file(p) for p in folder.iterdir() if p.is_file() and p.name not in {'summary.json','failure.json'}};write_json(folder/'summary.json',row);return row

def clean(x):
 if isinstance(x,dict):return {k:clean(v) for k,v in x.items() if k not in {'scope_costs','elapsed_seconds'}}
 if isinstance(x,list):return [clean(v) for v in x]
 return x

def preflight_task(task):
 m,ds,seed=task;row=run_one(m,'preflight',ds,seed,'QSW','tail');old=next(r for r in read(COMBINED/'confirmation_index.json')['rows'] if (r['dataset'],r['seed'],r['strategy'],r['method'])==(ds,seed,'tail','QSW'));a=OUT/row['folder'];b=COMBINED/old['folder']
 for name in ['batch_policies.json','final_policy.json','review_sequence.json','targets.csv']:assert (a/name).read_bytes()==(b/name).read_bytes()
 cfg=read(b/'config.json');cfg['compress_rejection_reviews']=False;assert cfg==read(a/'config.json')
 for name in ['operational_trace.json.gz','ranking_trace.json.gz']:assert clean(read(a/name))==clean(read(b/name))
 result=check_scope_run((str(OUT),row));return dict(dataset=ds,seed=seed,exact_baseline_replay=True,audit=result)

def preflight(m,workers):
 global STAGE
 p=OUT/'preflight_audit.json'
 if p.exists():assert read(p)['status']=='passed';return
 log=(OUT/'unit_tests.log').read_text();assert 'Ran 198 tests' in log and log.rstrip().endswith('OK');previous=STAGE;STAGE='development';contract=[]
 for ds in DOMAINS:
  b=config(ds,'QSW');q=config(ds,'QSC');v=config(ds,'V');assert q==replace(b,compress_rejection_reviews=True);assert b==(replace(v,q_single_subject_multi_object=True) if ds=='workforce' else v);contract.append(dict(dataset=ds,baseline=asdict(b),candidate=asdict(q),only_compression_flag_differs=True))
 STAGE=previous;checks=c.core.parallel(preflight_task,[(m,ds,s) for ds in DOMAINS for s in [31077,31085]],workers);unchanged(m);write_json(p,dict(status='passed',native_source_unchanged=True,repeated_tests=198,new_unique_native_tests=0,replay_cells=6,contract=contract,checks=checks));print('PREFLIGHT PASSED: unchanged native198 tests,6 exact baselines',flush=True)

def historical():
 rows=[dict(r,_output=str(COMBINED),profile='QSW',historical_whole_execution=True) for r in read(COMBINED/'confirmation_index.json')['rows'] if r['method']=='QSW' and r['seed'] in DEV]
 rows += [dict(r,_output=str(PRIOR),profile='QSC',historical_whole_execution=True) for r in read(PRIOR/'development_index.json')['rows'] if r['method']=='QSC' and r['seed'] in DEV]
 assert len(rows)==72 and {r['dataset'] for r in rows if r['method']=='QSC'}=={'workforce'}
 for r in rows:assert all(sha_file(Path(r['_output'])/r['folder']/n)==h for n,h in r['artifact_hashes'].items())
 return rows

def group(task):
 m,stage,ds,s,st,profiles=task;return [run_one(m,stage,ds,s,p,st) for p in profiles]

def verify(task):
 root,row=task;key=c.stable(dict(folder=row['folder'],artifacts=row['artifact_hashes'],auditor=sha_file(BASE/'audit_tools/multidomain_verify.py')));p=OUT/'audit_cells'/(key+'.json')
 if p.exists():assert read(p)['key']==key;return read(p)['result']
 result=check_scope_run(task);write_json(p,dict(key=key,result=result));return result

def pair_equivalence(stage,rows,seeds):
 checks=[];active=set(DOMAINS) if stage=='development' else set(read(OUT/'route_selection.json')['enabled_domains'])
 for ds in DOMAINS:
  for seed in seeds:
   for st in STRATEGIES:
    r={p:next(x for x in rows if (x['dataset'],x['seed'],x['strategy'],x['method'])==(ds,seed,st,p)) for p in PROFILES};a=Path(r['QSW']['_output'])/r['QSW']['folder'];b=Path(r['QSC']['_output'])/r['QSC']['folder'];compressed=ds in active
    for name in ['batch_policies.json','final_policy.json','targets.csv']:assert (a/name).read_bytes()==(b/name).read_bytes(),(ds,seed,st,name)
    cfg=read(a/'config.json');cfg['compress_rejection_reviews']=compressed;assert cfg==read(b/'config.json')
    assert clean(read(a/'ranking_trace.json.gz'))==clean(read(b/'ranking_trace.json.gz'))
    frames=read(a/'operational_trace.json.gz');new=read(b/'operational_trace.json.gz');saved=0
    for x,y in zip(frames,new):
     for key in ['records','active','promoted','graph_permissions','candidates','generation']:assert clean(x[key])==clean(y[key]),(ds,seed,st,key)
     if compressed:
      assert y['nominal_order']==x['review_order'] and y['nominal_review_selection']==x['review_selection'];assert {i:('over_granting' if v=='rejection_implied' else v) for i,v in y['outcomes'].items()}==x['outcomes'];assert y['review_order']==[i for i in x['review_order'] if i not in y['rejection_proofs']];saved+=len(y['rejection_proofs'])
     else:assert x==y or clean(x)==clean(y)
    assert r['QSW']['total_reviewed']-r['QSC']['total_reviewed']==saved>=0 and r['QSW']['total_approved']==r['QSC']['total_approved']
    for metric in ['heldout_recovery_rate','target_coverage_macro','target_coverage_micro','final_policy_wsc','rmst_h3']:assert r['QSW'][metric]==r['QSC'][metric]
    checks.append(dict(dataset=ds,seed=seed,strategy=st,compression_enabled=compressed,exact_policy_targets_nominal_Q_and_ranking=True,actual_reviews_saved=saved,approved=r['QSC']['total_approved']))
 write_json(OUT/f'{stage}_equivalence.json',dict(status='passed',pairs=len(checks),checks=checks));return checks

def paired_rp(rows,ds,seeds):
 lookup={(r['seed'],r['strategy'],r['method']):r for r in rows if r['dataset']==ds};delta=[]
 for seed in seeds:
  d=Fraction(0)
  for st in STRATEGIES:
   values=[]
   for p in PROFILES:
    r=lookup[seed,st,p];values.append(Fraction(r['total_approved'],r['total_reviewed']) if r['total_reviewed'] else Fraction(0))
   d+=values[1]-values[0]
  delta.append(d/3)
 scale=lcm(*(d.denominator for d in delta));units=[int(d*scale) for d in delta];indices=np.random.default_rng(42).integers(0,len(seeds),size=(10000,len(seeds)));sums=sorted(sum(units[int(i)] for i in ids) for ids in indices)
 def quantile(q):
  pos=Fraction(9999)*q;lo=pos.numerator//pos.denominator;t=pos-lo;return ((1-t)*sums[lo]+t*sums[min(lo+1,9999)])/(scale*len(seeds))
 mean=sum(delta)/len(seeds);low=quantile(Fraction(1,40));high=quantile(Fraction(39,40))
 return dict(dataset=ds,profile='QSC',against='QSW',metric='review_precision',mean=float(mean),ci_low=float(low),ci_high=float(high),exact_mean=str(mean),exact_ci_low=str(low),exact_ci_high=str(high),positive=sum(d>0 for d in delta),negative=sum(d<0 for d in delta),ties=sum(d==0 for d in delta),seed_deltas=[dict(seed=s,delta=float(d),exact=str(d)) for s,d in zip(seeds,delta)])

def analyze(stage,rows,seeds):
 expected={(ds,s,st,p) for ds in DOMAINS for s in seeds for st in STRATEGIES for p in PROFILES};assert len(rows)==len(expected) and {(r['dataset'],r['seed'],r['strategy'],r['method']) for r in rows}==expected
 write_json(OUT/f'{stage}_index.json',dict(rows=rows));seedrows,summary=aggregate(rows);write_csv(OUT/f'{stage}_seed_metrics.csv',seedrows);write_csv(OUT/f'{stage}_summary.csv',summary);intervals=[paired_rp(rows,ds,seeds) for ds in DOMAINS];write_json(OUT/f'{stage}_intervals.json',intervals)
 correct=read(OUT/f'{stage}_independent_audit.json')['status']=='passed';eq=read(OUT/f'{stage}_equivalence.json');active=set(DOMAINS) if stage=='development' else set(read(OUT/'route_selection.json')['enabled_domains']);decisions=[]
 for rp in intervals:
  ds=rp['dataset'];exact=all(c['exact_policy_targets_nominal_Q_and_ranking'] and c['actual_reviews_saved']>=0 for c in eq['checks'] if c['dataset']==ds);gate=correct and exact and Fraction(rp['exact_mean'])>=Fraction(1,200) and rp['negative']==0
  if stage=='development' and ds=='workforce':gate=correct and exact and rp['negative']==0
  if stage=='confirmation':gate=(gate and Fraction(rp['exact_ci_low'])>0 and rp['positive']>=9) if ds in active else correct and exact and Fraction(rp['exact_mean'])==0
  decisions.append(dict(dataset=ds,compression_enabled=ds in active,passed=gate,scope='Historical Workforce reference, not a new selection' if stage=='development' and ds=='workforce' else 'Per-domain predeclared gate',review_precision=rp,exact_pairs=sum(c['dataset']==ds for c in eq['checks'])))
 d=dict(status='completed',stage=stage,seeds=seeds,domains=decisions,all_domain_gates_passed=all(x['passed'] for x in decisions),confirmed=stage=='confirmation' and all(x['passed'] for x in decisions),default_changed=False);write_json(OUT/f'{stage}_decision.json',d);print(stage.upper()+' DECISION '+json.dumps({k:v for k,v in d.items() if k!='domains'}),flush=True)
 if stage=='development':
  selected=['workforce']+[x['dataset'] for x in decisions if x['dataset']!='workforce' and x['passed']];selection=dict(selected_at_utc=now(),enabled_domains=sorted(selected),added_domains=sorted(set(selected)-{'workforce'}),rule='Workforce accepted previously; each added domain enabled iff its development gate passed, no fresh inputs yet',development_decision_sha256=sha_file(OUT/'development_decision.json'));p=OUT/'route_selection.json'
  if p.exists():assert {k:v for k,v in read(p).items() if k!='selected_at_utc'}=={k:v for k,v in selection.items() if k!='selected_at_utc'}
  else:write_json(p,selection)
 return d

def reserve():
 p=OUT/'seed_registry.json'
 if p.exists():return read(p)
 occupied=set();scanned=[]
 def extract(x,key=''):
  if isinstance(x,dict):
   for k,v in x.items():extract(v,k)
  elif isinstance(x,list):
   for v in x:extract(v,key)
  elif 'seed' in str(key).lower() and isinstance(x,int) and not isinstance(x,bool):occupied.add(x)
 for root in [WS/'reviews',WS/'policy-mining-ewm-ahp/outputs',WS/'policy-mining-ewm-ahp/docs']:
  for here,dirs,files in os.walk(root):
   dirs[:]=[d for d in dirs if d not in {'.git','node_modules','__pycache__','source_snapshots','source','datasets','.research-venv','.venv','audit_cells'}]
   if Path(here)==OUT or OUT in Path(here).parents:dirs[:]=[];continue
   for name in files:
    path=Path(here)/name;occupied.update(map(int,re.findall(r'(?:_s|seed[_-])(\d+)',name)))
    if name=='run_inventory.csv':occupied.update(int(r['seed']) for r in csv.DictReader(path.open()) if r.get('seed'));scanned.append(str(path))
    elif name.endswith('.json') and (name=='summary.json' or any(t in name.lower() for t in ['manifest','protocol','registry','selection','split','plan','completion'])) and path.stat().st_size<=8_000_000:extract(read(path));scanned.append(str(path))
 selected=[];s=31119
 while len(selected)<12:
  if s not in occupied:selected.append(s)
  s+=1
 payload=dict(reserved_at_utc=now(),confirmation_seeds=selected,used_or_reserved_seeds=sorted(occupied),scanned_files=scanned,inputs_generated=False);write_json(p,payload);return payload

def execute(stage,m,workers):
 global STAGE
 STAGE=stage
 if stage=='development':
  seeds=DEV;cached=historical();tasks=[(m,stage,ds,s,st,['QSC']) for ds in ['university','edocument'] for s in seeds for st in STRATEGIES]
 else:
  route=read(OUT/'route_selection.json');assert route['added_domains'];reg=reserve();seeds=reg['confirmation_seeds'];cached=[];payload=dict(locked_before_inputs=True,seeds=seeds,frozen_source_sha256=sha_file(OUT/'frozen_source.json'),design_sha256=sha_file(OUT/'study_design.json'),registry_sha256=sha_file(OUT/'seed_registry.json'),route_selection_sha256=sha_file(OUT/'route_selection.json'),development_decision_sha256=sha_file(OUT/'development_decision.json'));p=OUT/'confirmation_protocol.json'
  if p.exists():assert {k:v for k,v in read(p).items() if k!='locked_at_utc'}==payload
  else:write_json(p,dict(payload,locked_at_utc=now()))
  tasks=[(m,stage,ds,s,st,PROFILES) for ds in DOMAINS for s in seeds for st in STRATEGIES]
 newrows=[r for group_rows in c.core.parallel(group,tasks,workers) for r in group_rows];rows=cached+newrows;write_json(OUT/f'{stage}_raw_index.json',dict(rows=rows,new_quality_cells=len(newrows),cached_whole_executions=len(cached)));checks=c.core.parallel(verify,[(str(OUT),r) for r in newrows],workers);write_json(OUT/f'{stage}_independent_audit.json',dict(status='passed',new_cells=len(newrows),cached_whole_executions=len(cached),cached_hashes_verified=True,checks=checks));unchanged(m);pair_equivalence(stage,rows,seeds);return analyze(stage,rows,seeds)

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['development','confirmation','all'],default='all');parser.add_argument('--workers',type=int,default=4);args=parser.parse_args();OUT.mkdir(exist_ok=True,parents=True);m=freeze();preflight(m,args.workers)
 if args.phase in {'development','all'}:
  execute('development',m,args.workers)
  if not read(OUT/'route_selection.json')['added_domains']:write_json(OUT/'completion.json',dict(status='completed',stopped_after='development',confirmed=False,reason='No added domain eligible',default_changed=False));return
 if args.phase in {'confirmation','all'}:
  d=execute('confirmation',m,args.workers);write_json(OUT/'completion.json',dict(status='completed',stopped_after='confirmation',confirmed=d['confirmed'],default_changed=False))
if __name__=='__main__':main()
