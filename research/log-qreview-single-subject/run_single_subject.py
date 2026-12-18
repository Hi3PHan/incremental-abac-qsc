"""One locked singleton-evidence trial; historical dev24, conditional fresh pilot12."""
from pathlib import Path
from dataclasses import replace,asdict
from collections import defaultdict
from datetime import datetime,timezone
import argparse,csv,gzip,json,os,random,re,statistics,subprocess,sys
import numpy as np
BASE=Path(__file__).resolve().parent;ROOT=BASE/'source';WORKSPACE=ROOT.parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'experiments'),str(BASE/'audit_tools')]
import run_qreview_pilot as c
from run_revision import write_json,write_csv,sha_file
from completion_analysis import aggregate,METRICS
from scope_verify_single_subject import check_scope_run
PRIOR=WORKSPACE/'reviews/log-scope-review-pilot-20261101';OUT=WORKSPACE/'reviews/log-qreview-single-subject-20261102'
DOMAINS=['university','workforce','edocument'];STRATEGIES=['tail','diverse','random'];DEV_SEEDS=list(range(31001,31007))+list(range(31029,31047))
BASE_CONFIG=c.config

def config(ds,p,diagnostics=False):
 original=BASE_CONFIG(ds,'V' if p=='QS' else p,diagnostics)
 return replace(original,q_single_subject_multi_object=True) if p=='QS' else original
c.config=config

def read(p):
 if p.suffix=='.gz':
  with gzip.open(p,'rt') as f:return json.load(f)
 return json.loads(p.read_text())
def now():return datetime.now(timezone.utc).isoformat()
def code():return {str(p.relative_to(BASE)):sha_file(p) for p in [Path(__file__),BASE/'audit_tools/scope_verify_single_subject.py']}

def freeze(out):
 m=c.legacy.manifest(out)
 payload=dict(source_sha256=m['source_sha256'],source_files=m['source_files'],driver_and_audit=code(),design_sha256=sha_file(out/'study_design.json'),reference_inventory_sha256=sha_file(PRIOR/'artifact_inventory.json'),confirmation_control_inventory_sha256=sha_file(WORKSPACE/'reviews/log-qreview-independent-validation-20261101/artifact_inventory.json'),locked_before_development=True)
 p=out/'frozen_source.json'
 if p.exists():assert {k:v for k,v in read(p).items() if k!='locked_at_utc'}==payload
 else:write_json(p,dict(payload,locked_at_utc=now()))
 return m

def unchanged(out,m):
 f=read(out/'frozen_source.json');assert f['source_sha256']==m['source_sha256'];assert f['driver_and_audit']==code();assert f['design_sha256']==sha_file(out/'study_design.json')
 assert all(sha_file(ROOT/n)==h for n,h in f['source_files'].items())
 assert f['reference_inventory_sha256']==sha_file(PRIOR/'artifact_inventory.json')
 assert f['confirmation_control_inventory_sha256']==sha_file(WORKSPACE/'reviews/log-qreview-independent-validation-20261101/artifact_inventory.json')

def historical():
 rows=[dict(r,_output=str(PRIOR)) for s in ['dev','pilot'] for r in read(PRIOR/f'{s}_index.json')['rows']]
 other=WORKSPACE/'reviews/log-qreview-independent-validation-20261101'
 rows += [dict(r,_output=str(other)) for r in read(other/'confirmation_index.json')['rows'] if r['method'] in ['M0','V']]
 return rows

def control_preflight(task):
 output,m,ds,seed=task;out=Path(output);study=c.legacy.Study(out,m)
 row=c.run_one(study,'control_preflight',ds,seed,'V','tail')
 old=next(r for r in historical() if (r['dataset'],r['seed'],r['strategy'],r['method'])==(ds,seed,'tail','V'))
 folder=out/row['folder'];before=Path(old['_output'])/old['folder']
 for name in ['batch_policies.json','review_sequence.json','targets.csv']:assert (folder/name).read_bytes()==(before/name).read_bytes()
 cfg=read(folder/'config.json');assert cfg.pop('q_single_subject_multi_object') is False;assert cfg==read(before/'config.json')
 def clean(frames):
  for f in frames:f['generation'].pop('scope_costs',None)
  return frames
 assert clean(read(folder/'operational_trace.json.gz'))==clean(read(before/'operational_trace.json.gz'))
 audit=check_scope_run((str(out),row))
 expected=next(a for stage in ['dev','pilot'] for a in read(PRIOR/f'{stage}_independent_audit.json')['checks'] if tuple(a['row_key'])==(ds,seed,'tail','V'))
 assert c.stable(audit)==c.stable({k:v for k,v in expected.items() if k!='audit_only_amendment'}),'Verifier control assertions/results differ'
 return dict(dataset=ds,seed=seed,V_control_exact=True,frames=8,audit_result_exact_to_archived_cache16=True,excluded_reference_provenance_only='audit_only_amendment')

def preflight(out,m,workers):
 path=out/'preflight_audit.json'
 if path.exists():assert read(path)['source_sha256']==m['source_sha256'];return
 with (out/'unit_tests.log').open('w') as f:t=subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','tests','-v'],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
 assert t.returncode==0
 checks=c.core.parallel(control_preflight,[(str(out),m,ds,s) for ds in DOMAINS for s in [31001,31029]],workers)
 assert len(checks)==6;unchanged(out,m)
 write_json(path,dict(status='passed',source_sha256=m['source_sha256'],unit_tests=189,control_replay_streams=6,control_batches=48,checks=checks))
 print('QS PREFLIGHT PASSED: 189 tests,6 exact V replays and audit-cache equivalence',flush=True)

def run_one(out,m,stage,ds,seed,profile,strategy):
 row=c.run_one(c.legacy.Study(out,m),stage,ds,seed,profile,strategy)
 row=c.normalize_row(out,row)
 folder=out/row['folder'];account=read(folder/'scope_accounting.json');account['intrinsic_Q_trace_built']=True if profile in ['V','QS'] else False;write_json(folder/'scope_accounting.json',account)
 row['artifact_hashes']={p.name:sha_file(p) for p in folder.iterdir() if p.is_file() and p.name not in {'summary.json','failure.json'}}
 write_json(folder/'summary.json',row);return row

def dev_one(task):
 output,m,ds,seed,strategy=task;out=Path(output);row=run_one(out,m,'development',ds,seed,'QS',strategy)
 control=next(r for r in historical() if (r['dataset'],r['seed'],r['strategy'],r['method'])==(ds,seed,strategy,'V'))
 for k in ['request_sha256','dataset_sha256','catalogue_sha256','P0_sha256','changes']:assert c.stable(row[k])==c.stable(control[k])
 return row

def pilot_group(task):
 output,m,ds,seed,strategy=task;out=Path(output);rows=[run_one(out,m,'pilot',ds,seed,p,strategy) for p in ['M0','V','QS']]
 assert len({c.stable({k:r[k] for k in ['request_sha256','dataset_sha256','catalogue_sha256','P0_sha256','changes']}) for r in rows})==1
 return rows

def verify(task):
 output,row=task;out=Path(output);key=c.stable(dict(folder=row['folder'],artifacts=row['artifact_hashes'],audit_sha256=sha_file(BASE/'audit_tools/scope_verify_single_subject.py')))
 import hashlib
 path=out/'audit_cells'/(hashlib.sha256(key.encode()).hexdigest()+'.json');path.parent.mkdir(exist_ok=True)
 if path.exists():return read(path)['result']
 result=check_scope_run(task);write_json(path,dict(key=key,result=result));return result

def analyze(out,new_rows,stage,seeds):
 if stage=='development':
  controls=[r for r in historical() if r['method'] in ['M0','V'] and r['seed'] in seeds]
  rows=[dict(r,profile=r['method']) for r in controls]+[dict(r,profile=r['method'],_output=str(out)) for r in new_rows]
 else:rows=[dict(r,profile=r['method'],_output=str(out)) for r in new_rows]
 expected={(ds,s,st,p) for ds in DOMAINS for s in seeds for st in STRATEGIES for p in ['M0','V','QS']}
 assert {(r['dataset'],r['seed'],r['strategy'],r['method']) for r in rows}==expected and len(rows)==len(expected)
 seed_rows,summary=aggregate(rows);write_csv(out/f'{stage}_summary.csv',summary);write_csv(out/f'{stage}_seed_metrics.csv',seed_rows)
 intervals=[];regressions=[]
 for ds in DOMAINS:
  for variant,control in [('QS','V'),('QS','M0'),('V','M0')]:
   for metric in METRICS:
    a={r['seed']:r[metric] for r in seed_rows if r['dataset']==ds and r['profile']==variant};b={r['seed']:r[metric] for r in seed_rows if r['dataset']==ds and r['profile']==control}
    delta=np.asarray([a[s]-b[s] for s in seeds]);rng=np.random.default_rng(42);draws=delta[rng.integers(0,len(seeds),size=(10000,len(seeds)))].mean(axis=1)
    intervals.append(dict(dataset=ds,profile=variant,against=control,metric=metric,mean=float(delta.mean()),ci_low=float(np.quantile(draws,.025)),ci_high=float(np.quantile(draws,.975)),positive=int(sum(delta>1e-12)),negative=int(sum(delta< -1e-12)),primary=ds=='workforce' and variant=='QS' and control=='V' and metric=='heldout_recovery_rate'))
    for r in rows:
     if r['dataset']!=ds or r['method']!=variant:continue
     base=next(t for t in rows if (t['dataset'],t['seed'],t['strategy'],t['method'])==(ds,r['seed'],r['strategy'],control));d=r[metric]-base[metric]
     adverse=d>1e-12 if metric in ['rmst_h3','final_policy_wsc'] else d< -1e-12 if metric in ['review_precision','heldout_recovery_rate','target_coverage_micro','target_coverage_macro'] else False
     if adverse:regressions.append(dict(dataset=ds,seed=r['seed'],strategy=r['strategy'],profile=variant,against=control,metric=metric,delta=d))
 write_csv(out/f'{stage}_paired_confidence_intervals.csv',intervals);write_csv(out/f'{stage}_all_regressions.csv',regressions)
 lookup={(r['dataset'],r['profile']):r for r in summary}
 primary=next(r for r in intervals if (r['dataset'],r['profile'],r['against'],r['metric'])==('workforce','QS','V','heldout_recovery_rate'))
 wf=lookup['workforce','QS']['target_coverage_micro']-lookup['workforce','V']['target_coverage_micro'];ed=lookup['edocument','QS']['target_coverage_micro']-lookup['edocument','V']['target_coverage_micro'];edfull=lookup['edocument','QS']['heldout_recovery_rate']-lookup['edocument','V']['heldout_recovery_rate']
 uni=all(r['target_coverage_micro']==r['heldout_recovery_rate']==1. for r in rows if r['dataset']=='university' and r['method']=='QS')
 audit=read(out/f'{stage}_independent_audit.json');correct=audit['status']=='passed' and audit['cells']==len(new_rows) and all(r['correctness_passed'] for r in new_rows)
 passed=correct and primary['mean']>=.02-1e-12 and primary['positive']>=(6 if stage=='development' else 3) and wf>=-.0025-1e-12 and ed>=-.0025-1e-12 and edfull>=-.02-1e-12 and uni
 decision=dict(status='completed',stage=stage,passed=passed,primary_workforce_full=primary,workforce_permission_delta_pp=100*wf,edocument_permission_delta_pp=100*ed,edocument_full_delta_pp=100*edfull,university_guard=uni,correctness=correct,default_changed=False,new_statistical_confirmation=stage=='pilot')
 write_json(out/f'{stage}_decision.json',decision);write_json(out/f'{stage}_index.json',dict(rows=rows,new_rows=new_rows));return decision

def development(out,m,workers):
 rows=c.core.parallel(dev_one,[(str(out),m,ds,s,st) for ds in DOMAINS for s in DEV_SEEDS for st in STRATEGIES],workers);assert len(rows)==216
 write_json(out/'raw_development_index.json',dict(source_sha256=m['source_sha256'],rows=rows))
 audits=c.core.parallel(verify,[(str(out),r) for r in rows],workers);write_json(out/'development_independent_audit.json',dict(status='passed',cells=216,checks=audits))
 unchanged(out,m);decision=analyze(out,rows,'development',DEV_SEEDS);print('QS DEVELOPMENT COMPLETE',json.dumps(decision),flush=True)

# Seed scan is copied from the confirmation driver; no dependence on its outcomes.

def reserve(out,count=12,start=31047):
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
 payload=dict(reserved_at_utc=now(),pilot_seeds=chosen,used_or_reserved_seeds=sorted(occupied),scanned_files=scanned,scan_sha256=c.stable(dict(occupied=sorted(occupied),files=sorted(scanned))),fresh_inputs_generated=False)
 write_json(path,payload);return payload

def pilot(out,m,workers):
 if not read(out/'development_decision.json')['passed']:
  write_json(out/'pilot_skipped.json',dict(reason='Development gate failed',new_seeds_reserved=False,new_cells=0));return
 # V confirmation reserves its seeds first. Improvement must use separate fresh IDs.
 other=WORKSPACE/'reviews/log-qreview-independent-validation-20261101/seed_registry.json'
 assert other.exists(),'Independent V seed reservation must finish first'
 registry=reserve(out);seeds=registry['pilot_seeds'];assert not set(seeds)&set(read(other)['confirmation_seeds'])
 payload=dict(source_sha256=m['source_sha256'],source_files=m['source_files'],driver_and_audit=code(),seed_registry_sha256=sha_file(out/'seed_registry.json'),design_sha256=sha_file(out/'study_design.json'),pilot_seeds=seeds,locked_before_new_inputs=True)
 p=out/'pilot_protocol.json'
 if p.exists():assert read(p)==payload
 else:write_json(p,payload)
 print('QS PILOT FROZEN',seeds,flush=True)
 groups=c.core.parallel(pilot_group,[(str(out),m,ds,s,st) for ds in DOMAINS for s in seeds for st in STRATEGIES],workers);rows=[r for g in groups for r in g];assert len(rows)==324
 write_json(out/'raw_pilot_index.json',dict(source_sha256=m['source_sha256'],rows=rows))
 audits=c.core.parallel(verify,[(str(out),r) for r in rows],workers);write_json(out/'pilot_independent_audit.json',dict(status='passed',cells=324,checks=audits))
 unchanged(out,m);decision=analyze(out,rows,'pilot',seeds);print('QS PILOT COMPLETE',json.dumps(decision),flush=True)

def timing(out,m):
 if not (out/'pilot_decision.json').exists() or not read(out/'pilot_decision.json')['passed']:
  write_json(out/'timing_skipped.json',dict(reason='No passing fresh improvement pilot',runs=0));return
 c.TRACE=False;rng=random.Random(42);rows=[];warm=[]
 quality=read(out/'pilot_index.json')['rows'];seeds=read(out/'seed_registry.json')['pilot_seeds'][:3]
 def measured(ds,seed,profile,stage,rep):
  row=c.run_one(c.legacy.Study(out,m),stage,ds,seed,profile,'tail',repetition=rep)
  expected=next(r for r in quality if (r['dataset'],r['seed'],r['strategy'],r['method'])==(ds,seed,'tail',profile))
  for name in ['batch_policies.json','review_sequence.json']:assert (out/row['folder']/name).read_bytes()==(out/expected['folder']/name).read_bytes()
  row['matches_quality']=True;return row
 for ds in DOMAINS:
  for seed in seeds:
   ps=['V','QS'];rng.shuffle(ps)
   for profile in ps:warm.append(measured(ds,seed,profile,'timing_warmup',0))
   for rep in range(3):
    ps=['V','QS'];rng.shuffle(ps)
    for profile in ps:rows.append(measured(ds,seed,profile,'timing',rep))
 assert len(rows)==54 and len(warm)==18;c.TRACE=True
 write_json(out/'timing_index.json',dict(rows=rows,warmups=warm,serial=True))

def report(out,m):
 stages=[stage for stage in ['development','pilot'] if (out/f'{stage}_decision.json').exists()]
 lines=['# Thử Q-search với evidence một subject và nhiều object','',
  'QS cho phép evidence từ một subject nếu có ít nhất hai object khác nhau; rule chỉ dùng thuộc tính, loại id/uid/rid. '
  'Q-review, risk gate và reviewer whole-NewAllow giữ nguyên. '
  'Chỉ điều kiện số subject hỗ trợ của Q-search/adapter thay đổi; K10, feature, calibration, caps và compaction giữ nguyên.','']
 for stage in stages:
  d=read(out/f'{stage}_decision.json');summary=list(csv.DictReader((out/f'{stage}_summary.csv').open()))
  lines += [f'## {stage}','',f'Qua cửa đã khóa: **{d["passed"]}**. Full Workforce QS−V: **{100*d["primary_workforce_full"]["mean"]:+.3f} pp**, tăng {d["primary_workforce_full"]["positive"]}/{len(DEV_SEEDS) if stage=="development" else 12} seed. '
   f'Permission delta Workforce {d["workforce_permission_delta_pp"]:+.3f} pp; eDocument {d["edocument_permission_delta_pp"]:+.3f} pp. University100%: {d["university_guard"]}.','',
   '| Domain | Profile | Permission | Full | RP | RMST H3 | WSC |','|---|---|---:|---:|---:|---:|---:|']
  for r in summary:lines.append(f'| {r["dataset"]} | {r["profile"]} | {100*float(r["target_coverage_micro"]):.3f}% | {100*float(r["heldout_recovery_rate"]):.3f}% | {100*float(r["review_precision"]):.3f}% | {float(r["rmst_h3"]):.3f} | {float(r["final_policy_wsc"]):.3f} |')
  lines += ['',f'[CI]({stage}_paired_confidence_intervals.csv), [mọi regression]({stage}_all_regressions.csv), [hậu kiểm Q/evidence một subject]({stage}_independent_audit.json).','']
 if stages==['development']:lines+=['QS không qua cửa dev, dừng trước khi dành seed mới. Giữ V tối ưu làm ứng viên tốt nhất hiện có; không sweep công thức theo dev.','']
 elif read(out/'pilot_decision.json')['passed']:lines+=['QS qua pilot mới; cần xác nhận độc lập khác trước khi chọn làm flow chính.','']
 else:lines+=['QS qua dev nhưng không qua pilot mới; giữ mọi đánh đổi và không chọn QS làm flow chính.','']
 lines+=['Dev gồm 24 seed đã xem; controls M0/V cached từ pilot cũ và cohort xác nhận V trước đó. Chỉ QS chạy mới 216 stream. '
  'Cohort xác nhận V trước đó đã được xem và nay thuộc dev; không coi việc cải thiện trên nó là xác nhận độc lập. Perfect simulated reviewer và ba catalogue cố định là giới hạn. '
  'Mọi trace source/input được khóa; không thay workflow mặc định.','',
  '[Thiết kế](study_design.json), [mã khóa](frozen_source.json), [preflight](preflight_audit.json), [tests](unit_tests.log).','']
 (out/'BAO_CAO_CAI_THIEN.md').write_text('\n'.join(lines));unchanged(out,m)
 write_json(out/'completion.json',dict(status='completed',stages=stages,new_development_cells=216,new_pilot_cells=324 if 'pilot' in stages else 0,selected_for_further_confirmation='pilot' in stages and read(out/'pilot_decision.json')['passed'],default_changed=False,source_sha256=m['source_sha256'],report_sha256=sha_file(out/'BAO_CAO_CAI_THIEN.md')))

def main():
 p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);a=p.parse_args();assert os.environ.get('PYTHONHASHSEED')=='0';OUT.mkdir(exist_ok=True,parents=True)
 m=freeze(OUT);c.TRACE=True;c.activate();preflight(OUT,m,a.workers);development(OUT,m,a.workers);pilot(OUT,m,a.workers);timing(OUT,m);report(OUT,m)
if __name__=='__main__':main()
