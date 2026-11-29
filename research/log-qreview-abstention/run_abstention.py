"""One frozen approval-rank mechanism: historical development, conditional fresh confirmation."""
from pathlib import Path
from dataclasses import asdict,replace
from datetime import datetime,timezone
from collections import defaultdict
from fractions import Fraction
from math import lcm
import argparse,csv,gzip,hashlib,json,os,re,statistics,sys
import numpy as np
BASE=Path(__file__).resolve().parent;ROOT=BASE/'source';WS=BASE.parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'experiments'),str(BASE/'audit_tools')]
import run_qreview_pilot as c
from run_revision import write_json,write_csv,sha_file
from completion_analysis import aggregate,METRICS
from abstention_verify import check_scope_run
OUT=WS/'reviews/log-qreview-abstention-20261102';DEV=list(range(31077,31095));STRATEGIES=['tail','diverse','random'];PROFILES=['V','QSW','QA'];ORIGINAL=c.config

def now():return datetime.now(timezone.utc).isoformat()
def read(p):
 if p.suffix=='.gz':
  with gzip.open(p,'rt') as f:return json.load(f)
 return json.loads(p.read_text())
def config(ds,p,diagnostics=False):
 cfg=ORIGINAL(ds,'V' if p in {'QSW','QA'} else p,diagnostics)
 return replace(cfg,q_single_subject_multi_object=(ds=='workforce' and p in {'QSW','QA'}),use_approval_ranker=(ds=='workforce' and p=='QA'),stop_low_approval=(ds=='workforce' and p=='QA'))
c.config=config
c.activate()

def code():return {str(p.relative_to(BASE)):sha_file(p) for p in [Path(__file__),BASE/'audit_tools/abstention_verify.py']}
def freeze():
 m=c.legacy.manifest(OUT);p=OUT/'frozen_source.json';payload=dict(source_sha256=m['source_sha256'],source_files=m['source_files'],driver_and_audit=code(),design_sha256=sha_file(OUT/'study_design.json'),origin_sha256=sha_file(BASE/'ORIGIN.json'),training_manifest_sha256=sha_file(OUT/'training_manifest.json'),training_records_sha256=sha_file(OUT/'training_records.json.gz'))
 if p.exists():assert {k:v for k,v in read(p).items() if k!='locked_at_utc'}==payload
 else:write_json(p,dict(payload,locked_at_utc=now()))
 return m

def unchanged(m):
 f=read(OUT/'frozen_source.json');assert f['training_manifest_sha256']==sha_file(OUT/'training_manifest.json') and f['training_records_sha256']==sha_file(OUT/'training_records.json.gz');assert f['source_sha256']==m['source_sha256'] and f['driver_and_audit']==code() and f['design_sha256']==sha_file(OUT/'study_design.json')
 assert all(sha_file(ROOT/n)==h for n,h in f['source_files'].items())
 origin=read(BASE/'ORIGIN.json');assert all(sha_file(Path(origin['origin'])/n)==h for n,h in origin['files'].items())

def historic():
 rows=[]
 for name,index in [('log-qreview-single-subject-workforce-20261102','pilot_index.json'),('log-qreview-combined-validation-20261102','confirmation_index.json')]:
  out=WS/'reviews'/name
  for r in read(out/index)['rows']:
   if r['dataset']=='workforce' and r['method'] in {'V','QSW'} and r['seed'] in DEV:rows.append(dict(r,_output=str(out),profile=r['method']))
 return rows

def run_one(m,stage,ds,seed,p,st):
 row=c.run_one(c.legacy.Study(OUT,m),stage,ds,seed,p,st);row=c.normalize_row(OUT,row)
 folder=OUT/row['folder'];account=read(folder/'scope_accounting.json');account['intrinsic_Q_trace_built']=config(ds,p).review_selection_mode=='q_global';write_json(folder/'scope_accounting.json',account)
 row.update(profile=p,_output=str(OUT));row['review_precision']=row['total_approved']/row['total_reviewed'] if row['total_reviewed'] else 0.;row['artifact_hashes']={q.name:sha_file(q) for q in folder.iterdir() if q.is_file() and q.name not in {'summary.json','failure.json'}};write_json(folder/'summary.json',row);return row

def preflight_task(task):
 m,ds,seed=task;row=run_one(m,'preflight',ds,seed,'QSW' if ds=='workforce' else 'QA','tail')
 oldout=WS/'reviews/log-qreview-combined-validation-20261102';old=next(r for r in read(oldout/'confirmation_index.json')['rows'] if (r['dataset'],r['seed'],r['method'],r['strategy'])==(ds,seed,'QSW','tail'))
 a=OUT/row['folder'];b=oldout/old['folder']
 for name in ['batch_policies.json','review_sequence.json','targets.csv','final_policy.json']:assert (a/name).read_bytes()==(b/name).read_bytes(),name
 cfg=read(b/'config.json');cfg['use_approval_ranker']=False;cfg['stop_low_approval']=False;assert read(a/'config.json')==cfg
 def clean(x):
  if isinstance(x,dict):return {k:clean(v) for k,v in x.items() if k not in {'scope_costs','elapsed_seconds'}}
  if isinstance(x,list):return [clean(v) for v in x]
  return x
 for n in ['operational_trace.json.gz','ranking_trace.json.gz']:assert clean(read(a/n))==clean(read(b/n)),n
 audit=check_scope_run((str(OUT),row))
 return dict(dataset=ds,seed=seed,exact_old_execution=True,audit=audit)

def preflight(m,workers):
 p=OUT/'preflight_audit.json'
 if p.exists():assert read(p)['status']=='passed';return
 assert 'Ran 199 tests' in (OUT/'unit_tests.log').read_text() and (OUT/'unit_tests.log').read_text().rstrip().endswith('OK')
 contract=[]
 for ds in ['university','workforce','edocument']:
  assert config(ds,'QA')==(replace(config(ds,'QSW'),use_approval_ranker=True,stop_low_approval=True) if ds=='workforce' else config(ds,'V'))
  contract.append(dict(dataset=ds,QA_config=asdict(config(ds,'QA')),QSW_config=asdict(config(ds,'QSW')),V_config=asdict(config(ds,'V'))))
 checks=c.core.parallel(preflight_task,[(m,ds,s) for ds in ['university','workforce','edocument'] for s in [31077,31085]],workers)
 unchanged(m);write_json(p,dict(status='passed',native_tests=194,new_tests=5,replay_cells=6,checks=checks,config_contract=contract));print('PREFLIGHT PASSED 199 tests and6 exact controls',flush=True)

def group(task):
 m,stage,seed,st,profiles=task
 return [run_one(m,stage,'workforce',seed,p,st) for p in profiles]

def verify(task):
 root,row=task;key=c.stable(dict(folder=row['folder'],artifacts=row['artifact_hashes'],auditor=sha_file(BASE/'audit_tools/abstention_verify.py')));p=OUT/'audit_cells'/(key+'.json')
 if p.exists():assert read(p)['key']==key;return read(p)['result']
 r=check_scope_run(task);write_json(p,dict(key=key,result=r));return r

def exact_values(rows,metric,seeds,profile):
 lookup={(r['seed'],r['strategy']):r for r in rows if r['method']==profile};result=[]
 for seed in seeds:
  vals=[]
  for st in STRATEGIES:
   r=lookup[seed,st];folder=Path(r['_output'])/r['folder']
   if metric=='review_precision':v=Fraction(r['total_approved'],r['total_reviewed']) if r['total_reviewed'] else Fraction(0)
   elif metric=='heldout_recovery_rate':
    targets=list(csv.DictReader((folder/'targets.csv').open()));v=Fraction(sum(int(t['event']) for t in targets),len(targets)) if targets else Fraction(0)
   else:v=Fraction(str(r[metric]))
   vals.append(v)
  result.append(sum(vals)/3)
 return result

def paired(rows,metric,seeds,profile='QA',against='QSW'):
 a=exact_values(rows,metric,seeds,profile);b=exact_values(rows,metric,seeds,against);delta=[x-y for x,y in zip(a,b)];scale=lcm(*(d.denominator for d in delta));units=[int(d*scale) for d in delta];indices=np.random.default_rng(42).integers(0,len(seeds),size=(10000,len(seeds)));sums=sorted(sum(units[int(i)] for i in ids) for ids in indices)
 def quantile(q):
  position=Fraction(9999)*q;lo=position.numerator//position.denominator;f=position-lo
  return ((1-f)*sums[lo]+f*sums[min(lo+1,9999)])/(scale*len(seeds))
 low=quantile(Fraction(1,40));high=quantile(Fraction(39,40));mean=sum(delta)/len(seeds)
 return dict(profile=profile,against=against,metric=metric,mean=float(mean),ci_low=float(low),ci_high=float(high),exact_mean=str(mean),exact_ci_low=str(low),exact_ci_high=str(high),positive=sum(d>0 for d in delta),negative=sum(d<0 for d in delta),ties=sum(d==0 for d in delta),seed_deltas=[dict(seed=s,delta=float(d),exact=str(d)) for s,d in zip(seeds,delta)])

def analyze(stage,rows,seeds):
 expected={(s,st,p) for s in seeds for st in STRATEGIES for p in PROFILES};assert len(rows)==len(expected) and {(r['seed'],r['strategy'],r['method']) for r in rows}==expected
 seedrows,summary=aggregate(rows);write_csv(OUT/f'{stage}_summary.csv',summary);write_csv(OUT/f'{stage}_seed_metrics.csv',seedrows)
 intervals=[paired(rows,k,seeds,p,b) for p,b in [('QA','QSW'),('QA','V'),('QSW','V')] for k in ['review_precision','heldout_recovery_rate','target_coverage_micro']];write_json(OUT/f'{stage}_intervals.json',intervals)
 rp=next(r for r in intervals if r['profile']=='QA' and r['against']=='QSW' and r['metric']=='review_precision');full=next(r for r in intervals if r['profile']=='QA' and r['against']=='QSW' and r['metric']=='heldout_recovery_rate');permission=next(r for r in intervals if r['profile']=='QA' and r['against']=='QSW' and r['metric']=='target_coverage_micro')
 correct=read(OUT/f'{stage}_independent_audit.json')['status']=='passed';negative_limit=1 if stage=='development' else 2
 gate=correct and Fraction(rp['exact_mean'])>=Fraction(1,200) and Fraction(full['exact_mean'])>=0 and full['negative']<=negative_limit and Fraction(permission['exact_mean'])>=-Fraction(1,400)
 if stage=='confirmation':gate=gate and Fraction(rp['exact_ci_low'])>0
 decisions=dict(status='completed',eligible_for_confirmation=gate if stage=='development' else None,confirmed=gate if stage=='confirmation' else None,review_precision=rp,full_recovery=full,permission=permission,seeds=seeds,full_negative_seed_limit=negative_limit,correctness=correct,default_changed=False)
 write_json(OUT/f'{stage}_decision.json',decisions);write_json(OUT/f'{stage}_index.json',dict(rows=rows));print(stage.upper()+' DECISION '+json.dumps(decisions),flush=True);return decisions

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
 selected=[];s=31095
 while len(selected)<24:
  if s not in occupied:selected.append(s)
  s+=1
 payload=dict(reserved_at_utc=now(),confirmation_seeds=selected,used_or_reserved_seeds=sorted(occupied),scanned_files=scanned,inputs_generated=False);write_json(p,payload);return payload

def execute(stage,m,workers):
 if stage=='development':
  controls=historic();assert len(controls)==108
  for r in controls:
   f=Path(r['_output'])/r['folder'];assert all(sha_file(f/n)==h for n,h in r['artifact_hashes'].items())
  seeds=DEV;profiles=['QA']
 else:
  assert read(OUT/'development_decision.json')['eligible_for_confirmation'];registry=reserve();seeds=registry['confirmation_seeds'];profiles=PROFILES;controls=[]
  protocol=OUT/'confirmation_protocol.json';payload=dict(locked_before_inputs=True,seeds=seeds,frozen_source_sha256=sha_file(OUT/'frozen_source.json'),design_sha256=sha_file(OUT/'study_design.json'),registry_sha256=sha_file(OUT/'seed_registry.json'),development_decision_sha256=sha_file(OUT/'development_decision.json'))
  if protocol.exists():assert {k:v for k,v in read(protocol).items() if k!='locked_at_utc'}==payload
  else:write_json(protocol,dict(payload,locked_at_utc=now()))
 groups=c.core.parallel(group,[(m,stage,s,st,profiles) for s in seeds for st in STRATEGIES],workers);newrows=[r for g in groups for r in g];rows=controls+newrows;write_json(OUT/f'{stage}_raw_index.json',dict(rows=rows,new_quality_cells=len(newrows),cached_controls=len(controls)))
 checks=c.core.parallel(verify,[(str(OUT),r) for r in newrows],workers);write_json(OUT/f'{stage}_independent_audit.json',dict(status='passed',new_cells=len(newrows),cached_controls=len(controls),cached_controls_hash_verified=True,checks=checks));unchanged(m)
 return analyze(stage,rows,seeds)

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=4);parser.add_argument('--phase',choices=['development','confirmation','all'],default='all');args=parser.parse_args();OUT.mkdir(exist_ok=True,parents=True);m=freeze();preflight(m,args.workers)
 if args.phase in {'development','all'}:
  d=execute('development',m,args.workers)
  if not d['eligible_for_confirmation']:write_json(OUT/'completion.json',dict(status='completed',stopped_after='development',confirmed=False,default_changed=False));return
 if args.phase in {'confirmation','all'}:
  d=execute('confirmation',m,args.workers);write_json(OUT/'completion.json',dict(status='completed',stopped_after='confirmation',confirmed=d['confirmed'],default_changed=False))
if __name__=='__main__':main()
