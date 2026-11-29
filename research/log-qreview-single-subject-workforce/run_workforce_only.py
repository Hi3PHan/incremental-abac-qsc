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
from scope_verify_workforce_only import check_scope_run
PRIOR=WORKSPACE/'reviews/log-scope-review-pilot-20261101';OUT=WORKSPACE/'reviews/log-qreview-single-subject-workforce-20261102'
DOMAINS=['university','workforce','edocument'];STRATEGIES=['tail','diverse','random'];DEV_SEEDS=list(range(31001,31007))+list(range(31029,31059))
BASE_CONFIG=c.config

GLOBAL=WORKSPACE/'reviews/log-qreview-single-subject-20261102'

def config(ds,p,diagnostics=False):
 original=BASE_CONFIG(ds,'V' if p=='QSW' else p,diagnostics)
 return replace(original,q_single_subject_multi_object=(ds=='workforce')) if p=='QSW' else original
c.config=config

def read(p):
 if p.suffix=='.gz':
  with gzip.open(p,'rt') as f:return json.load(f)
 return json.loads(p.read_text())
def now():return datetime.now(timezone.utc).isoformat()
def code():return {str(p.relative_to(BASE)):sha_file(p) for p in [Path(__file__),BASE/'audit_tools/scope_verify_workforce_only.py']}

def freeze(out):
 m=c.legacy.manifest(out)
 payload=dict(source_sha256=m['source_sha256'],source_files=m['source_files'],driver_and_audit=code(),design_sha256=sha_file(out/'study_design.json'),reference_inventory_sha256=sha_file(PRIOR/'artifact_inventory.json'),confirmation_control_inventory_sha256=sha_file(WORKSPACE/'reviews/log-qreview-independent-validation-20261101/artifact_inventory.json'),global_trial_inventory_sha256=sha_file(GLOBAL/'artifact_inventory.json'),locked_before_development=True)
 payload['workflow_signature']=c.stable(dict(native_source=m['source_sha256'],controller_and_audit=code(),design_sha256=sha_file(out/'study_design.json')))
 p=out/'frozen_source.json'
 if p.exists():assert {k:v for k,v in read(p).items() if k!='locked_at_utc'}==payload
 else:write_json(p,dict(payload,locked_at_utc=now()))
 return m

def unchanged(out,m):
 f=read(out/'frozen_source.json');assert f['source_sha256']==m['source_sha256'];assert f['driver_and_audit']==code();assert f['design_sha256']==sha_file(out/'study_design.json')
 assert all(sha_file(ROOT/n)==h for n,h in f['source_files'].items())
 assert f['reference_inventory_sha256']==sha_file(PRIOR/'artifact_inventory.json')
 assert f['confirmation_control_inventory_sha256']==sha_file(WORKSPACE/'reviews/log-qreview-independent-validation-20261101/artifact_inventory.json')
 assert f['global_trial_inventory_sha256']==sha_file(GLOBAL/'artifact_inventory.json')



def known_rows():
 return [dict(r,_output=r.get('_output',str(GLOBAL))) for stage in ['development','pilot'] for r in read(GLOBAL/f'{stage}_index.json')['rows']]
def historical():return [r for r in known_rows() if r['method'] in ['M0','V']]
def selected_reference(ds,seed,strategy):
 method='QS' if ds=='workforce' else 'V'
 return next(r for r in known_rows() if (r['dataset'],r['seed'],r['strategy'],r['method'])==(ds,seed,strategy,method))
_AUDITS={}
def reference_audit(row):
 key=(row['_output'],row['stage'])
 if key not in _AUDITS:
  data=read(Path(key[0])/f'{key[1]}_independent_audit.json');assert data['status']=='passed'
  _AUDITS[key]={tuple(c['row_key']):c for c in data['checks']}
 return _AUDITS[key][row['dataset'],row['seed'],row['strategy'],row['method']]
def config_contract():
 previous=c.TRACE;checks=[]
 try:
  for trace in [False,True]:
   c.TRACE=trace
   for ds in DOMAINS:
    v=config(ds,'V');r=config(ds,'QSW')
    assert r==replace(v,q_single_subject_multi_object=True) if ds=='workforce' else r==v
    checks.append(dict(dataset=ds,completion_trace=trace,V_config_sha256=c.stable(asdict(v)),QSW_config_sha256=c.stable(asdict(r)),QS_enabled_only_in_workforce=r.q_single_subject_multi_object==(ds=='workforce')))
 finally:c.TRACE=previous
 return dict(status='passed',other_domains_exact_native_V_config=True,checks=checks)
def control_preflight(task):
 output,m,ds,seed=task;out=Path(output);row=run_one(out,m,'control_preflight',ds,seed,'QSW','tail');old=selected_reference(ds,seed,'tail')
 folder=out/row['folder'];before=Path(old['_output'])/old['folder']
 for name in ['batch_policies.json','review_sequence.json','targets.csv']:assert (folder/name).read_bytes()==(before/name).read_bytes()
 expected_cfg=read(before/'config.json');expected_cfg.setdefault('q_single_subject_multi_object',False);assert read(folder/'config.json')==expected_cfg
 def clean(frames):
  for f in frames:f['generation'].pop('scope_costs',None)
  return frames
 assert clean(read(folder/'operational_trace.json.gz'))==clean(read(before/'operational_trace.json.gz'))
 audit=check_scope_run((str(out),row));expected=reference_audit(old)
 compared=dict(audit,row_key=(ds,seed,'tail',old['method']),mode=old['method'])
 assert c.stable(compared)==c.stable({k:v for k,v in expected.items() if k!='audit_only_amendment'})
 return dict(dataset=ds,seed=seed,selected_execution_profile=old['method'],policy_feedback_targets_trace_exact=True,audit_result_exact_except_profile_tags_and_reference_provenance=True,frames=8)
def preflight(out,m,workers):
 path=out/'preflight_audit.json'
 if path.exists():assert read(path)['source_sha256']==m['source_sha256'];return
 with (out/'unit_tests.log').open('w') as f:tests=subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','tests','-v'],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
 assert tests.returncode==0
 contract=config_contract();write_json(out/'config_contract.json',contract)
 checks=c.core.parallel(control_preflight,[(str(out),m,ds,s) for ds in DOMAINS for s in [31001,31047]],workers)
 assert len(checks)==6;unchanged(out,m)
 write_json(path,dict(status='passed',source_sha256=m['source_sha256'],unit_tests=189,unchanged_native_source_tests_repeated_not_new_unique_tests=True,control_replay_streams=6,control_batches=48,config_contract=contract,checks=checks))
 print('QSW PREFLIGHT PASSED: source189 tests, routing contract,6 exact selected-execution replays',flush=True)
def run_one(out,m,stage,ds,seed,profile,strategy,repetition=0):
 row=c.run_one(c.legacy.Study(out,m),stage,ds,seed,profile,strategy,repetition=repetition)
 row=c.normalize_row(out,row)
 folder=out/row['folder'];account=read(folder/'scope_accounting.json');account['intrinsic_Q_trace_built']=read(folder/'config.json')['review_selection_mode']=='q_global';write_json(folder/'scope_accounting.json',account)
 row['artifact_hashes']={p.name:sha_file(p) for p in folder.iterdir() if p.is_file() and p.name not in {'summary.json','failure.json'}}
 write_json(folder/'summary.json',row);return row

def pilot_group(task):
 output,m,ds,seed,strategy=task;out=Path(output);rows=[run_one(out,m,'pilot',ds,seed,p,strategy) for p in ['M0','V','QSW']]
 assert len({c.stable({k:r[k] for k in ['request_sha256','dataset_sha256','catalogue_sha256','P0_sha256','changes']}) for r in rows})==1
 return rows

def verify(task):
 output,row=task;out=Path(output);key=c.stable(dict(folder=row['folder'],artifacts=row['artifact_hashes'],audit_sha256=sha_file(BASE/'audit_tools/scope_verify_workforce_only.py')))
 import hashlib
 path=out/'audit_cells'/(hashlib.sha256(key.encode()).hexdigest()+'.json');path.parent.mkdir(exist_ok=True)
 if path.exists():return read(path)['result']
 result=check_scope_run(task);write_json(path,dict(key=key,result=result));return result


def analyze(out,new_rows,stage,seeds):
 domains=DOMAINS if stage=='development' else ['workforce']
 if stage=='development':
  controls=[r for r in historical() if r['seed'] in seeds]
  rows=[dict(r,profile=r['method']) for r in controls]+[dict(r,profile='QSW') for r in new_rows]
 else:rows=[dict(r,profile=r['method'],_output=str(out)) for r in new_rows]
 expected={(ds,s,st,p) for ds in domains for s in seeds for st in STRATEGIES for p in ['M0','V','QSW']}
 assert len(rows)==len(expected) and {(r['dataset'],r['seed'],r['strategy'],r['method']) for r in rows}==expected
 seed_rows,summary=aggregate(rows);write_csv(out/f'{stage}_summary.csv',summary);write_csv(out/f'{stage}_seed_metrics.csv',seed_rows)
 intervals=[];regressions=[]
 for ds in domains:
  for variant,control in [('QSW','V'),('QSW','M0'),('V','M0')]:
   for metric in METRICS:
    a={r['seed']:r[metric] for r in seed_rows if r['dataset']==ds and r['profile']==variant};b={r['seed']:r[metric] for r in seed_rows if r['dataset']==ds and r['profile']==control}
    delta=np.asarray([a[s]-b[s] for s in seeds]);rng=np.random.default_rng(42);draws=delta[rng.integers(0,len(seeds),size=(10000,len(seeds)))].mean(axis=1)
    intervals.append(dict(dataset=ds,profile=variant,against=control,metric=metric,mean=float(delta.mean()),ci_low=float(np.quantile(draws,.025)),ci_high=float(np.quantile(draws,.975)),positive=int(sum(delta>1e-12)),negative=int(sum(delta< -1e-12)),primary=ds=='workforce' and variant=='QSW' and control=='V' and metric=='heldout_recovery_rate'))
    for r in rows:
     if r['dataset']!=ds or r['method']!=variant:continue
     base=next(t for t in rows if (t['dataset'],t['seed'],t['strategy'],t['method'])==(ds,r['seed'],r['strategy'],control));d=r[metric]-base[metric]
     adverse=d>1e-12 if metric in ['rmst_h3','final_policy_wsc'] else d< -1e-12 if metric in ['review_precision','heldout_recovery_rate','target_coverage_micro','target_coverage_macro'] else False
     if adverse:regressions.append(dict(dataset=ds,seed=r['seed'],strategy=r['strategy'],profile=variant,against=control,metric=metric,delta=d))
 write_csv(out/f'{stage}_paired_confidence_intervals.csv',intervals);write_csv(out/f'{stage}_all_regressions.csv',regressions)
 lookup={(r['dataset'],r['profile']):r for r in summary};primary=next(r for r in intervals if r['primary'])
 wf=lookup['workforce','QSW']['target_coverage_micro']-lookup['workforce','V']['target_coverage_micro']
 contract=read(out/'config_contract.json');assert contract['status']=='passed' and contract['other_domains_exact_native_V_config']
 audit=read(out/f'{stage}_independent_audit.json');correct=audit['status']=='passed' and audit['cells']==len(new_rows) and all(r['correctness_passed'] for r in new_rows)
 passed=correct and primary['mean']>=.02-1e-12 and primary['positive']>=(9 if stage=='development' else 5) and (stage=='development' or primary['ci_low']>0) and wf>=-.0025-1e-12
 decision=dict(status='completed',stage=stage,passed=passed,primary_workforce_full=primary,workforce_permission_delta_pp=100*wf,other_domains_config_exact_V=True,other_domains_new_metrics_measured=False,correctness=correct,default_changed=False,new_statistical_confirmation=stage=='pilot',new_physical_quality_cells=len(new_rows) if stage=='pilot' else 0,derived_composition_cells=len(new_rows) if stage=='development' else 0)
 write_json(out/f'{stage}_decision.json',decision);write_json(out/f'{stage}_index.json',dict(rows=rows,new_rows=new_rows if stage=='pilot' else [],composed_rows=new_rows if stage=='development' else []));return decision

def development(out,m,workers):
 rows=[];checks=[]
 for ds in DOMAINS:
  for seed in DEV_SEEDS:
   for strategy in STRATEGIES:
    ref=selected_reference(ds,seed,strategy);folder=Path(ref['_output'])/ref['folder']
    for name,digest in ref['artifact_hashes'].items():assert sha_file(folder/name)==digest
    cfg=read(folder/'config.json');cfg.setdefault('q_single_subject_multi_object',False);assert c.stable(cfg)==c.stable(asdict(config(ds,'QSW')))
    alias=dict(ref,method='QSW',profile='QSW',derived_composition=True,execution_profile=ref['method'],execution_stage=ref['stage'],execution_source_sha256=ref['source_sha256'],composition_source_sha256=m['source_sha256'],target_config_sha256=c.stable(asdict(config(ds,'QSW'))))
    rows.append(alias);audit=reference_audit(ref);checks.append(dict(row_key=(ds,seed,strategy,'QSW'),execution_root=ref['_output'],execution_folder=ref['folder'],execution_row_key=audit['row_key'],execution_profile=ref['method'],config_equivalent=True,cached_native_audit_passed=True))
 assert len(rows)==324;unchanged(out,m)
 write_json(out/'raw_development_composition.json',dict(source_sha256=m['source_sha256'],new_physical_quality_cells=0,composed_rows=rows))
 write_json(out/'development_independent_audit.json',dict(status='passed',cells=324,kind='reuse of previously audited executions plus exact route-config equivalence; no new dev execution',checks=checks))
 decision=analyze(out,rows,'development',DEV_SEEDS);print('QSW DEVELOPMENT COMPOSITION COMPLETE',json.dumps(decision),flush=True)
def reserve(out,count=18,start=31059):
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
 other=GLOBAL/'seed_registry.json'
 assert other.exists(),'Independent V seed reservation must finish first'
 registry=reserve(out);seeds=registry['pilot_seeds'];assert not set(seeds)&set(read(other)['pilot_seeds'])
 payload=dict(source_sha256=m['source_sha256'],source_files=m['source_files'],driver_and_audit=code(),workflow_signature=read(out/'frozen_source.json')['workflow_signature'],config_contract_sha256=sha_file(out/'config_contract.json'),seed_registry_sha256=sha_file(out/'seed_registry.json'),design_sha256=sha_file(out/'study_design.json'),pilot_seeds=seeds,locked_before_new_inputs=True)
 p=out/'pilot_protocol.json'
 if p.exists():assert read(p)==payload
 else:write_json(p,payload)
 print('QSW PILOT FROZEN',seeds,flush=True)
 groups=c.core.parallel(pilot_group,[(str(out),m,ds,s,st) for ds in ['workforce'] for s in seeds for st in STRATEGIES],workers);rows=[r for g in groups for r in g];assert len(rows)==162
 write_json(out/'raw_pilot_index.json',dict(source_sha256=m['source_sha256'],rows=rows))
 audits=c.core.parallel(verify,[(str(out),r) for r in rows],workers);write_json(out/'pilot_independent_audit.json',dict(status='passed',cells=162,checks=audits))
 unchanged(out,m);decision=analyze(out,rows,'pilot',seeds);print('QSW PILOT COMPLETE',json.dumps(decision),flush=True)

def timing(out,m):
 if not (out/'pilot_decision.json').exists() or not read(out/'pilot_decision.json')['passed']:
  write_json(out/'timing_skipped.json',dict(reason='No passing fresh improvement pilot',runs=0));return
 c.TRACE=False;rng=random.Random(42);rows=[];warm=[]
 quality=read(out/'pilot_index.json')['rows'];seeds=read(out/'seed_registry.json')['pilot_seeds'][:3]
 def measured(ds,seed,profile,stage,rep):
  row=run_one(out,m,stage,ds,seed,profile,'tail',repetition=rep)
  expected=next(r for r in quality if (r['dataset'],r['seed'],r['strategy'],r['method'])==(ds,seed,'tail',profile))
  for name in ['batch_policies.json','review_sequence.json']:assert (out/row['folder']/name).read_bytes()==(out/expected['folder']/name).read_bytes()
  row['matches_quality']=True;return row
 for ds in ['workforce']:
  for seed in seeds:
   ps=['V','QSW'];rng.shuffle(ps)
   for profile in ps:warm.append(measured(ds,seed,profile,'timing_warmup',0))
   for rep in range(3):
    ps=['V','QSW'];rng.shuffle(ps)
    for profile in ps:rows.append(measured(ds,seed,profile,'timing',rep))
 assert len(rows)==18 and len(warm)==6;c.TRACE=True
 write_json(out/'timing_index.json',dict(rows=rows,warmups=warm,serial=True))


def report(out,m):
 stages=[s for s in ['development','pilot'] if (out/f'{s}_decision.json').exists()]
 old=read(GLOBAL/'pilot_decision.json');lines=['# Cấu hình QSW: QS riêng Workforce, V ở hai domain còn lại','',
 f"QS toàn cục trước đó bị loại theo guard eDocument: Permission delta {old['edocument_permission_delta_pp']:+.3f} pp; không sửa tiêu chí hoặc kết quả đó. Routing này được chọn sau khi đã xem dev24/pilot12, nên cả36 seed đó là dev trong nghiên cứu mới.",'',
 'Native source9f56 giữ nguyên. Chỉ config bật q_single_subject_multi_object khi dataset là workforce và profile QSW. Cấu hình còn lại của V giữ nguyên; University/eDocument QSW có config giống hệt V. Không thay default.','']
 for stage in stages:
  d=read(out/f'{stage}_decision.json');summary=list(csv.DictReader((out/f'{stage}_summary.csv').open()));primary=d['primary_workforce_full']
  lines += [f'## {stage}','',f"Qua cửa: **{d['passed']}**. Full Workforce QSW−V {100*primary['mean']:+.3f} pp, CI95% [{100*primary['ci_low']:+.3f}; {100*primary['ci_high']:+.3f}], tăng {primary['positive']}/{36 if stage=='development' else 18} seed, giảm {primary['negative']}. Permission Workforce delta {d['workforce_permission_delta_pp']:+.3f} pp.",'']
  if stage=='development':lines += ['Dev là composition từ các execution đã audit: chọn toàn bộ QS policy/metrics ở Workforce, toàn bộ V policy/metrics ở domain khác. Không trộn từng chỉ số giữa hai policy. Có324 ô composition,0 quality run dev mới. Controls M0/V cũng tái dùng. Đây là dữ liệu đã xem, không phải replication.','']
  else:lines += ['Pilot mới chỉ đo Workforce:18 seed ×3 strategies ×M0/V/QSW=162 quality run mới. University/eDocument được bảo toàn bằng contract config và replay; không gán metric mới của cohort này cho hai domain đó.','']
  lines += ['| Domain | Profile | Permission | Full | RP | RMST H3 | WSC |','|---|---|---:|---:|---:|---:|---:|']
  for r in summary:lines.append(f"| {r['dataset']} | {r['profile']} | {100*float(r['target_coverage_micro']):.3f}% | {100*float(r['heldout_recovery_rate']):.3f}% | {100*float(r['review_precision']):.3f}% | {float(r['rmst_h3']):.3f} | {float(r['final_policy_wsc']):.3f} |")
  lines += ['',f'[Từng seed]({stage}_seed_metrics.csv), [CI]({stage}_paired_confidence_intervals.csv), [mọi regression]({stage}_all_regressions.csv), [audit]({stage}_independent_audit.json).','']
 lines += ['## Tiêu chí và giới hạn','',
 'Full Workforce gain≥2pp, tăng≥9/36 seed dev hoặc≥5/18 seed pilot, Permission Workforce không giảm quá0,25pp; pilot còn yêu cầu CI95% lower của Full gain>0. Các domain khác phải có config bằng V. Không thay route/cửa theo cohort mới. Bootstrap10000 RNG42, mean strategy trong seed rồi mean seed.','',
 'Perfect simulated reviewer, catalogue cố định và chỉ thêm policy; chưa chứng minh tổng quát sang catalogue hoặc domain mới. Đây là cấu hình chuyên biệt theo domain, không phải một thuật toán QS toàn cục mới được xác nhận. Native189 tests là source giống nghiên cứu QS trước; không tính lần chạy lại thành189 test logic mới.','',
 '[Thiết kế](study_design.json), [source khóa](frozen_source.json), [config contract](config_contract.json), [preflight](preflight_audit.json), [seed mới](seed_registry.json), [protocol](pilot_protocol.json).','']
 (out/'BAO_CAO_CAU_HINH_WF.md').write_text('\n'.join(lines));unchanged(out,m)
 write_json(out/'completion.json',dict(status='completed',stages=stages,new_development_quality_cells=0,derived_development_cells=324,new_pilot_quality_cells=162 if 'pilot' in stages else 0,selected_for_further_confirmation='pilot' in stages and read(out/'pilot_decision.json')['passed'],default_changed=False,source_sha256=m['source_sha256'],report_sha256=sha_file(out/'BAO_CAO_CAU_HINH_WF.md')))
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=4);args=parser.parse_args();assert os.environ.get('PYTHONHASHSEED')=='0'
 assert read(GLOBAL/'completion.json')['status']=='completed' and not read(GLOBAL/'pilot_decision.json')['passed']
 assert read(GLOBAL/'pilot_decision.json')['correctness']
 m=freeze(OUT);assert m['source_sha256']=='9f56aea0c3191ffdc5275f08468fa7d9199f41a4e5a71d95a0f2d154240f730d'
 c.TRACE=True;c.activate();preflight(OUT,m,args.workers);development(OUT,m,args.workers);pilot(OUT,m,args.workers);timing(OUT,m);report(OUT,m)
if __name__=='__main__':main()
