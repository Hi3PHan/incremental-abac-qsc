"""Prespecified independent request-seed confirmation of frozen optimized Q-review."""
from pathlib import Path
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime,timezone
import argparse,csv,gzip,hashlib,json,os,re,sys,subprocess,statistics,zipfile
import numpy as np
BASE=Path(__file__).resolve().parent;ROOT=BASE/'source';WORKSPACE=ROOT.parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'experiments'),str(BASE/'audit_tools')]
import run_qreview_pilot as c
from run_revision import write_json,write_csv,sha_file,serial
from completion_analysis import aggregate,METRICS
from scope_verify_fixed import check_scope_run
PRIOR=WORKSPACE/'reviews/log-scope-review-pilot-20261101'
OUT=WORKSPACE/'reviews/log-qreview-independent-validation-20261101'
DOMAINS=['university','workforce','edocument'];STRATEGIES=['tail','diverse','random'];PROFILES=['M0','U','V']

def now():return datetime.now(timezone.utc).isoformat()
def read(p):
 if p.suffix=='.gz':
  with gzip.open(p,'rt') as f:return json.load(f)
 return json.loads(p.read_text())
def code():
 return {str(p.relative_to(BASE)):sha_file(p) for p in [Path(__file__),BASE/'audit_tools/scope_verify_fixed.py']}
def design():
 return dict(objective='Independent confirmation on new request seeds, fixed three catalogues; no method tuning or adoption',profiles=PROFILES,primary='V-U eDocument permission',reference='M0',request_seed_count=12,domains=DOMAINS,strategies=STRATEGIES,quality_cells=324,
  events=960,batch=120,K=10,holdouts_requested=2,gate=dict(edocument_V_M0_min_gain=.01,edocument_V_M0_positive_seeds=8,edocument_V_U_mean_positive=True,edocument_V_M0_and_V_U_CI95_lower_positive=True,workforce_V_M0_min_permission_delta=-.01,university_full_permission=1.,correctness=True),
  aggregation='Mean strategies within seed then mean12 seeds; paired seed bootstrap10000 RNG42, pooled separately',no_formula_caps_feature_evidence_compaction_changes=True,accuracy_confirmation_not_catalogue_generalization=True,no_parameter_selection_after_results=True)

def unchanged(out,m):
 frozen=read(out/'frozen_source.json')
 assert frozen['source_sha256']==m['source_sha256']
 assert all(sha_file(ROOT/n)==h for n,h in frozen['source_files'].items())
 assert frozen['driver_and_audit']==code() and frozen['design_sha256']==sha_file(out/'study_design.json')

def freeze_source(out):
 m=c.legacy.manifest(out);assert m['source_sha256']=='97a8c825ac182b9d7b0f515aa73f186124f6461d2c9cb71e51375e891408b168'
 d=design();p=out/'study_design.json'
 if p.exists():assert read(p)==d
 else:write_json(p,d)
 payload=dict(source_sha256=m['source_sha256'],source_files=m['source_files'],driver_and_audit=code(),design_sha256=sha_file(p),locked_before_new_inputs=True)
 path=out/'frozen_source.json'
 if path.exists():assert read(path)==payload
 else:write_json(path,payload)
 return m

def reserve(out,count=12,start=31035):
 path=out/'seed_registry.json'
 if path.exists():return read(path)
 occupied=set();scanned=[];errors=[]
 def extract(x,key=''):
  if isinstance(x,dict):
   for k,v in x.items():extract(v,str(k))
  elif isinstance(x,list):
   for v in x:extract(v,key)
  elif 'seed' in key.lower() and isinstance(x,int) and not isinstance(x,bool):occupied.add(x)
 for root in [WORKSPACE/'reviews',WORKSPACE/'policy-mining-ewm-ahp/outputs',WORKSPACE/'policy-mining-ewm-ahp/docs']:
  for here,dirs,files in os.walk(root):
   dirs[:]=[d for d in dirs if d not in {'.git','node_modules','__pycache__','source_snapshots','source','datasets','.research-venv','.venv'}]
   if Path(here)==out or out in Path(here).parents:dirs[:]=[];continue
   for name in files:
    p=Path(here)/name;occupied.update(map(int,re.findall(r'(?:_s|seed[_-])(\d+)',name)))
    try:
     if name=='run_inventory.csv':
      occupied.update(int(r['seed']) for r in csv.DictReader(p.open()) if r.get('seed'));scanned.append(str(p.relative_to(WORKSPACE)))
     elif name.endswith('.json') and (name=='summary.json' or any(t in name.lower() for t in ['manifest','protocol','registry','selection','split','plan','completion'])) and p.stat().st_size<=8_000_000:
      extract(read(p));scanned.append(str(p.relative_to(WORKSPACE)))
    except (OSError,ValueError,csv.Error) as e:errors.append((str(p),str(e)))
 assert not errors,errors[:3]
 chosen=[];s=start
 while len(chosen)<count:
  if s not in occupied:chosen.append(s)
  s+=1
 payload=dict(reserved_at_utc=now(),confirmation_seeds=chosen,used_or_reserved_seeds=sorted(occupied),scanned_files=scanned,scan_sha256=c.stable(dict(occupied=sorted(occupied),files=sorted(scanned))),fresh_inputs_generated=False)
 write_json(path,payload);return payload

def preflight_group(task):
 output,m,ds=task;out=Path(output);study=c.legacy.Study(out,m)
 previous=read(PRIOR/'pilot_index.json')['rows'];checks=[]
 for profile in PROFILES:
  row=c.run_one(study,'preflight',ds,31029,profile,'tail')
  old=next(r for r in previous if (r['dataset'],r['seed'],r['method'],r['strategy'])==(ds,31029,profile,'tail'))
  folder=out/row['folder'];expected=PRIOR/old['folder']
  for name in ['config.json','batch_policies.json','review_sequence.json','targets.csv']:assert (folder/name).read_bytes()==(expected/name).read_bytes()
  def clean(frames):
   for frame in frames:frame['generation'].pop('scope_costs',None)
   return frames
  assert clean(read(folder/'operational_trace.json.gz'))==clean(read(expected/'operational_trace.json.gz'))
  checks.append(dict(dataset=ds,profile=profile,exact_historical_replay=True))
 return checks

def preflight(out,m,workers):
 path=out/'preflight_audit.json'
 if path.exists():assert read(path)['source_sha256']==m['source_sha256'];return
 with (out/'unit_tests.log').open('w') as f:t=subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','tests','-v'],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
 assert t.returncode==0
 groups=c.core.parallel(preflight_group,[(str(out),m,ds) for ds in DOMAINS],min(workers,3));checks=[r for g in groups for r in g];assert len(checks)==9
 unchanged(out,m);write_json(path,dict(status='passed',source_sha256=m['source_sha256'],historical_cells=9,unit_tests=179,checks=checks))
 print('PREFLIGHT PASSED9 historical cells +179 tests',flush=True)

def quality_group(task):
 output,m,ds,seed,strategy=task;out=Path(output);study=c.legacy.Study(out,m);rows=[]
 for profile in PROFILES:
  row=c.run_one(study,'confirmation',ds,seed,profile,strategy)
  row=c.normalize_row(out,row)
  row['artifact_hashes']={p.name:sha_file(p) for p in (out/row['folder']).iterdir() if p.is_file() and p.name not in {'summary.json','failure.json'}}
  write_json(out/row['folder']/'summary.json',row);rows.append(row)
 assert len({c.stable({k:r[k] for k in ['request_sha256','dataset_sha256','catalogue_sha256','P0_sha256','changes']}) for r in rows})==1
 return rows

def verify(task):return check_scope_run(task)

def analyze(out,rows,seeds):
 expected={(ds,s,st,p) for ds in DOMAINS for s in seeds for st in STRATEGIES for p in PROFILES}
 assert len(rows)==324 and {(r['dataset'],r['seed'],r['strategy'],r['method']) for r in rows}==expected
 normalized=[dict(r,profile=r['method'],_output=str(out)) for r in rows];seed_rows,summary=aggregate(normalized)
 write_csv(out/'confirmation_summary.csv',summary);write_csv(out/'confirmation_seed_metrics.csv',seed_rows)
 intervals=[];regressions=[]
 for ds in DOMAINS:
  for variant,control in [('V','U'),('V','M0'),('U','M0')]:
   for metric in METRICS:
    a={r['seed']:r[metric] for r in seed_rows if r['dataset']==ds and r['profile']==variant};b={r['seed']:r[metric] for r in seed_rows if r['dataset']==ds and r['profile']==control}
    delta=np.asarray([a[s]-b[s] for s in seeds]);rng=np.random.default_rng(42);draws=delta[rng.integers(0,len(seeds),size=(10000,len(seeds)))].mean(axis=1)
    intervals.append(dict(dataset=ds,profile=variant,against=control,metric=metric,mean=float(delta.mean()),ci_low=float(np.quantile(draws,.025)),ci_high=float(np.quantile(draws,.975)),positive=int(sum(delta>1e-12)),negative=int(sum(delta< -1e-12)),primary=ds=='edocument' and variant=='V' and control=='U'))
    for r in normalized:
     if r['dataset']!=ds or r['method']!=variant:continue
     base=next(t for t in normalized if (t['dataset'],t['seed'],t['strategy'],t['method'])==(ds,r['seed'],r['strategy'],control));value=r[metric]-base[metric]
     adverse=value>1e-12 if metric in ['rmst_h3','final_policy_wsc'] else value< -1e-12 if metric in ['review_precision','heldout_recovery_rate','target_coverage_micro','target_coverage_macro'] else False
     if adverse:regressions.append(dict(dataset=ds,seed=r['seed'],strategy=r['strategy'],profile=variant,against=control,metric=metric,delta=value))
 write_csv(out/'confirmation_paired_confidence_intervals.csv',intervals);write_csv(out/'confirmation_all_regressions.csv',regressions)
 lookup={(r['dataset'],r['profile']):r for r in summary}
 primary=next(r for r in intervals if (r['dataset'],r['profile'],r['against'],r['metric'])==('edocument','V','U','target_coverage_micro'))
 reference=next(r for r in intervals if (r['dataset'],r['profile'],r['against'],r['metric'])==('edocument','V','M0','target_coverage_micro'))
 wf=lookup['workforce','V']['target_coverage_micro']-lookup['workforce','M0']['target_coverage_micro']
 uni=all(r['target_coverage_micro']==r['heldout_recovery_rate']==1. for r in normalized if r['dataset']=='university' and r['method']=='V')
 audit=read(out/'confirmation_independent_audit.json');correct=audit['status']=='passed' and audit['cells']==324 and all(r['correctness_passed'] for r in normalized)
 passed=correct and reference['mean']>=.01-1e-12 and reference['positive']>=8 and primary['mean']>1e-12 and primary['ci_low']>0 and reference['ci_low']>0 and wf>=-.01-1e-12 and uni
 decision=dict(status='completed',confirmed=passed,correctness=correct,edocument_V_M0=reference,edocument_V_U=primary,workforce_permission_delta_pp=100*wf,workforce_guard=wf>=-.01-1e-12,university_guard=uni,confirmation_request_seeds=seeds,default_changed=False,catalogue_generalization_proven=False)
 write_json(out/'confirmation_decision.json',decision);write_json(out/'confirmation_index.json',dict(rows=normalized));return decision,summary

def quality(out,m,workers):
 registry=reserve(out);seeds=registry['confirmation_seeds'];assert len(seeds)==12
 payload=dict(source_sha256=m['source_sha256'],source_files=m['source_files'],driver_and_audit=code(),seed_registry_sha256=sha_file(out/'seed_registry.json'),design_sha256=sha_file(out/'study_design.json'),confirmation_seeds=seeds,locked_at_utc=now(),locked_before_new_inputs=True)
 path=out/'confirmation_protocol.json'
 if path.exists():
  previous=read(path);payload['locked_at_utc']=previous['locked_at_utc'];assert previous==payload
 else:write_json(path,payload)
 print('CONFIRMATION FROZEN',seeds,flush=True)
 groups=c.core.parallel(quality_group,[(str(out),m,ds,s,st) for ds in DOMAINS for s in seeds for st in STRATEGIES],workers)
 rows=[r for g in groups for r in g];assert len(rows)==324
 write_json(out/'raw_confirmation_index.json',dict(source_sha256=m['source_sha256'],rows=rows))
 audits=c.core.parallel(verify,[(str(out),r) for r in rows],workers)
 write_json(out/'confirmation_independent_audit.json',dict(status='passed',cells=324,checks=audits))
 unchanged(out,m);decision,summary=analyze(out,rows,seeds)
 print('CONFIRMATION COMPLETE',json.dumps(decision),flush=True)


def report(out,m):
 d=read(out/'confirmation_decision.json');summary=list(csv.DictReader((out/'confirmation_summary.csv').open()))
 lines=['# Kiểm định độc lập Q-review tối ưu trên request seed mới','',f'**Đạt cửa xác nhận đã khóa: {d["confirmed"]}.** Kiểm định12 request seed mới trên ba catalogue cố định; không chỉnh phương pháp theo kết quả cohort này.','',
  '| Domain | Profile | Permission | Full | RP | RMST H3 | WSC |','|---|---|---:|---:|---:|---:|---:|']
 for r in summary:lines.append(f'| {r["dataset"]} | {r["profile"]} | {100*float(r["target_coverage_micro"]):.3f}% | {100*float(r["heldout_recovery_rate"]):.3f}% | {100*float(r["review_precision"]):.3f}% | {float(r["rmst_h3"]):.3f} | {float(r["final_policy_wsc"]):.3f} |')
 for name in ['edocument_V_U','edocument_V_M0']:
  r=d[name];lines+=['',f'eDocument V−{r["against"]}: **{100*r["mean"]:+.3f} pp**, CI95% **[{100*r["ci_low"]:+.3f}; {100*r["ci_high"]:+.3f}] pp**, tăng **{r["positive"]}/12 seed**.']
 lines+=['',f'Workforce V−M0 permission: {d["workforce_permission_delta_pp"]:+.3f} pp; guard: {d["workforce_guard"]}. University100%: {d["university_guard"]}. Correctness: {d["correctness"]}.','',
  'Đây là xác nhận độc lập theo request seed, không phải catalogue/domain mới. Perfect simulated reviewer, grammar/catalogue và chỉ thêm policy được giữ nguyên. '
  'Full/RP/runtime không được suy ra từ permission; giữ mọi regression. Không dùng cohort này để chọn công thức cho biến thể cải tiến.','',
  '[Protocol](confirmation_protocol.json), [registry](seed_registry.json), [từng seed](confirmation_seed_metrics.csv), [CI](confirmation_paired_confidence_intervals.csv), [mọi regression](confirmation_all_regressions.csv), [hậu kiểm](confirmation_independent_audit.json).','']
 (out/'BAO_CAO_KIEM_DINH.md').write_text('\n'.join(lines));unchanged(out,m)
 write_json(out/'completion.json',dict(status='completed',quality_cells=324,request_seed_confirmation=d['confirmed'],default_changed=False,report_sha256=sha_file(out/'BAO_CAO_KIEM_DINH.md'),source_sha256=m['source_sha256']))

def main():
 p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);a=p.parse_args();assert os.environ.get('PYTHONHASHSEED')=='0';OUT.mkdir(exist_ok=True,parents=True)
 m=freeze_source(OUT);c.TRACE=True;c.activate();preflight(OUT,m,a.workers);quality(OUT,m,a.workers);report(OUT,m)
if __name__=='__main__':main()
