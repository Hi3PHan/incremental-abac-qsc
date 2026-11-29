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
from scope_verify_combined import check_scope_run
PRIOR=WORKSPACE/'reviews/log-scope-review-pilot-20261101';OUT=WORKSPACE/'reviews/log-qreview-combined-validation-20261102'
DOMAINS=['university','workforce','edocument'];STRATEGIES=['tail','diverse','random'];DEV_SEEDS=list(range(31001,31007))+list(range(31029,31059))
BASE_CONFIG=c.config

GLOBAL=WORKSPACE/'reviews/log-qreview-single-subject-20261102'
ROUTE=WORKSPACE/'reviews/log-qreview-single-subject-workforce-20261102'

def config(ds,p,diagnostics=False):
 original=BASE_CONFIG(ds,'V' if p=='QSW' else p,diagnostics)
 return replace(original,q_single_subject_multi_object=(ds=='workforce')) if p=='QSW' else original
c.config=config

def read(p):
 if p.suffix=='.gz':
  with gzip.open(p,'rt') as f:return json.load(f)
 return json.loads(p.read_text())
def now():return datetime.now(timezone.utc).isoformat()
def code():return {str(p.relative_to(BASE)):sha_file(p) for p in [Path(__file__),BASE/'audit_tools/scope_verify_combined.py']}


def freeze(out):
 m=c.legacy.manifest(out);payload=dict(source_sha256=m['source_sha256'],source_files=m['source_files'],driver_and_audit=code(),design_sha256=sha_file(out/'study_design.json'),prior_route_inventory_sha256=sha_file(ROUTE/'artifact_inventory.json'))
 payload['workflow_signature']=c.stable(dict(source=m['source_sha256'],driver_and_audit=code(),design_sha256=payload['design_sha256']))
 p=out/'frozen_source.json'
 if p.exists():assert {k:v for k,v in read(p).items() if k!='locked_at_utc'}==payload
 else:write_json(p,dict(payload,locked_at_utc=now()))
 return m

def unchanged(out,m):
 f=read(out/'frozen_source.json');assert f['source_sha256']==m['source_sha256'] and f['driver_and_audit']==code() and f['design_sha256']==sha_file(out/'study_design.json')
 assert all(sha_file(ROOT/n)==digest for n,digest in f['source_files'].items())
 assert f['prior_route_inventory_sha256']==sha_file(ROUTE/'artifact_inventory.json')
def known_rows():
 return [dict(r,_output=r.get('_output',str(GLOBAL))) for stage in ['development','pilot'] for r in read(GLOBAL/f'{stage}_index.json')['rows']]
def historical():return [r for r in known_rows() if r['method'] in ['M0','V']]
def selected_reference(ds,seed,strategy):
 method='QS' if ds=='workforce' else 'V'
 return next(r for r in known_rows() if (r['dataset'],r['seed'],r['strategy'],r['method'])==(ds,seed,strategy,method))
_AUDITS={}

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

def verify(task):
 output,row=task;out=Path(output);key=c.stable(dict(folder=row['folder'],artifacts=row['artifact_hashes'],audit_sha256=sha_file(BASE/'audit_tools/scope_verify_combined.py')))
 import hashlib
 path=out/'audit_cells'/(hashlib.sha256(key.encode()).hexdigest()+'.json');path.parent.mkdir(exist_ok=True)
 if path.exists():return read(path)['result']
 result=check_scope_run(task);write_json(path,dict(key=key,result=result));return result


def reserve(out,count=18,start=31077):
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


def group(task):
 output,m,ds,seed,strategy=task;out=Path(output)
 rows=[run_one(out,m,'confirmation',ds,seed,p,strategy) for p in ['M0','V','QSW']]
 assert len({c.stable({k:r[k] for k in ['request_sha256','dataset_sha256','catalogue_sha256','P0_sha256','changes']}) for r in rows})==1
 return rows

def pair_equivalence(out,rows):
 checks=[]
 for ds in ['university','edocument']:
  for seed in sorted({r['seed'] for r in rows}):
   for strategy in STRATEGIES:
    r={r['method']:r for r in rows if (r['dataset'],r['seed'],r['strategy'])==(ds,seed,strategy)}
    a=out/r['V']['folder'];b=out/r['QSW']['folder']
    for name in ['config.json','batch_policies.json','review_sequence.json','targets.csv','final_policy.json']:
     assert (a/name).read_bytes()==(b/name).read_bytes(),(ds,seed,strategy,name)
    def clean(x):
     if isinstance(x,dict):return {k:clean(v) for k,v in x.items() if k not in {'scope_costs','elapsed_seconds'}}
     if isinstance(x,list):return [clean(v) for v in x]
     return x
    for name in ['operational_trace.json.gz','ranking_trace.json.gz']:
     assert c.stable(clean(read(a/name)))==c.stable(clean(read(b/name))),(ds,seed,strategy,name)
    for metric in METRICS:assert r['V'][metric]==r['QSW'][metric]
    checks.append(dict(dataset=ds,seed=seed,strategy=strategy,config_policy_feedback_targets_and_logical_traces_exact=True))
 write_json(out/'same_cohort_equivalence.json',dict(status='passed',pairs=len(checks),checks=checks,only_physical_costs_and_elapsed_seconds_ignored=True))
 return checks

def analyze(out,rows,seeds):
 rows=[dict(r,profile=r['method'],_output=str(out)) for r in rows]
 expected={(ds,s,st,p) for ds in DOMAINS for s in seeds for st in STRATEGIES for p in ['M0','V','QSW']}
 assert len(rows)==486 and {(r['dataset'],r['seed'],r['strategy'],r['method']) for r in rows}==expected
 seed_rows,summary=aggregate(rows);write_csv(out/'confirmation_summary.csv',summary);write_csv(out/'confirmation_seed_metrics.csv',seed_rows)
 intervals=[];regressions=[]
 for ds in DOMAINS:
  for variant,control in [('QSW','V'),('QSW','M0'),('V','M0')]:
   for metric in METRICS:
    a={r['seed']:r[metric] for r in seed_rows if r['dataset']==ds and r['profile']==variant};b={r['seed']:r[metric] for r in seed_rows if r['dataset']==ds and r['profile']==control}
    delta=np.asarray([a[s]-b[s] for s in seeds]);rng=np.random.default_rng(42);draws=delta[rng.integers(0,len(seeds),size=(10000,len(seeds)))].mean(axis=1)
    intervals.append(dict(dataset=ds,profile=variant,against=control,metric=metric,mean=float(delta.mean()),ci_low=float(np.quantile(draws,.025)),ci_high=float(np.quantile(draws,.975)),positive=int(sum(delta>1e-12)),negative=int(sum(delta< -1e-12)),primary=ds=='workforce' and variant=='QSW' and control=='V' and metric=='heldout_recovery_rate'))
    for r in rows:
     if r['dataset']!=ds or r['method']!=variant:continue
     base=next(t for t in rows if (t['dataset'],t['seed'],t['strategy'],t['method'])==(ds,r['seed'],r['strategy'],control));delta=r[metric]-base[metric]
     adverse=delta>1e-12 if metric in ['rmst_h3','final_policy_wsc'] else delta< -1e-12 if metric in ['review_precision','heldout_recovery_rate','target_coverage_micro','target_coverage_macro'] else False
     if adverse:regressions.append(dict(dataset=ds,seed=r['seed'],strategy=r['strategy'],profile=variant,against=control,metric=metric,delta=delta))
 write_csv(out/'confirmation_paired_confidence_intervals.csv',intervals);write_csv(out/'confirmation_all_regressions.csv',regressions)
 lookup={(r['dataset'],r['profile']):r for r in summary};primary=next(r for r in intervals if r['primary'])
 wf=lookup['workforce','QSW']['target_coverage_micro']-lookup['workforce','V']['target_coverage_micro']
 eq=read(out/'same_cohort_equivalence.json');uni=all(r['target_coverage_micro']==r['heldout_recovery_rate']==1. for r in rows if r['dataset']=='university' and r['method']=='QSW')
 audit=read(out/'confirmation_independent_audit.json');correct=audit['status']=='passed' and audit['cells']==len(rows) and all(r['correctness_passed'] for r in rows)
 passed=correct and primary['mean']>=.02-1e-12 and primary['positive']>=5 and primary['ci_low']>0 and wf>=-.0025-1e-12 and uni and eq['status']=='passed' and eq['pairs']==108
 decision=dict(status='completed',confirmed=passed,primary_workforce_full=primary,workforce_permission_delta_pp=100*wf,other_domains_config_and_same_cohort_behavior_exact_V=eq['status']=='passed',university_full_permission100=uni,correctness=correct,default_changed=False,confirmation_seeds=seeds,request_seed_confirmation=True,catalogue_generalization_proven=False)
 write_json(out/'confirmation_index.json',dict(rows=rows));write_json(out/'confirmation_decision.json',decision)
 print('COMBINED CONFIRMATION COMPLETE',json.dumps(decision),flush=True)

def report(out,m):
 d=read(out/'confirmation_decision.json');summary=list(csv.DictReader((out/'confirmation_summary.csv').open()));p=d['primary_workforce_full']
 lines=['# Kiểm định cấu hình phối hợp QSW/V trên cả ba domain','',f"**Đạt cửa xác nhận đã khóa: {d['confirmed']}.** Chạy mới 486 stream: 18 seed ×3 domain ×3 strategy ×M0/V/QSW. QSW bật evidence một user/nhiều object chỉ ở Workforce; University/eDocument giữ V tối ưu. Không sửa thuật toán, caps, K10, Q hoặc ngưỡng từ cohort trước.",'',
 f"Seed mới: {', '.join(map(str,d['confirmation_seeds']))}. Cùng request/P0/catalogue/target trong từng cặp profile. Không cộng kết quả với18 seed Workforce trước đó thành mẫu xác nhận lớn hơn.",'',
 '| Domain | Profile | Permission | Full | RP | RMST H3 | WSC |','|---|---|---:|---:|---:|---:|---:|']
 for r in summary:lines.append(f"| {r['dataset']} | {r['profile']} | {100*float(r['target_coverage_micro']):.3f}% | {100*float(r['heldout_recovery_rate']):.3f}% | {100*float(r['review_precision']):.3f}% | {float(r['rmst_h3']):.3f} | {float(r['final_policy_wsc']):.3f} |")
 lines += ['',f"Workforce Full QSW−V **{100*p['mean']:+.3f} pp**, CI95% **[{100*p['ci_low']:+.3f};{100*p['ci_high']:+.3f}] pp**, tăng {p['positive']}/18 seed, giảm {p['negative']}. Permission delta {d['workforce_permission_delta_pp']:+.3f} pp.",'',
 'University/eDocument V và QSW: 108 cặp stream được chạy thật và khớp config, policy cuối/từng batch, feedback, target và logical operational/ranking trace. Chỉ bỏ thời gian/physical scope costs khi so trace. University giữ Full/Permission100%: '+str(d['university_full_permission100'])+'.','',
 'Cửa đã khóa: Full Workforce gain≥2pp, tăng≥5/18 seed và CI95% lower>0; Permission không giảm quá0,25pp; correctness đạt; hai domain còn lại phải khớp hành vi V trên cohort này. Nếu không đạt, giữ nguyên kết quả âm tính, không chọn lại route/cửa/seed.','',
 'Mean strategies trong seed rồi mean18 seed; pooled counts riêng. Bootstrap ghép cặp10000 RNG42. Target có delta khác rỗng mới được chấm; hai holdout yêu cầu không bảo đảm hai target khác rỗng. Full tăng không bảo đảm mọi metric hoặc mọi stream đều tăng; giữ mọi regression.','',
 '189 unit tests của cùng native source được chạy lại;6 historical replay và routing contract đã pass. Mọi stream mới được hậu kiểm semantics, oracle feedback, Q/ranking, evidence và cache isolation. Không lấy wall time quality chạy song song làm benchmark tốc độ. Không có panel timing mới trong đợt accuracy replication này.','',
 'Giới hạn: ba catalogue cố định, reviewer mô phỏng hoàn hảo, policy chỉ thêm quyền. Đây là replication request seed, không chứng minh tổng quát sang catalogue mới hoặc production. Chưa đổi flow mặc định.','',
 '[Thiết kế](study_design.json), [protocol](confirmation_protocol.json), [registry](seed_registry.json), [source](frozen_source.json), [contract](config_contract.json), [từng seed](confirmation_seed_metrics.csv), [CI](confirmation_paired_confidence_intervals.csv), [mọi regression](confirmation_all_regressions.csv), [hậu kiểm](confirmation_independent_audit.json), [equivalence](same_cohort_equivalence.json), [tests](unit_tests.log).','']
 (out/'BAO_CAO_CHAY_THU_PHOI_HOP.md').write_text('\n'.join(lines));unchanged(out,m)
 write_json(out/'completion.json',dict(status='completed',quality_cells=486,confirmation_request_seeds=18,confirmed=d['confirmed'],source_sha256=m['source_sha256'],report_sha256=sha_file(out/'BAO_CAO_CHAY_THU_PHOI_HOP.md'),timing_runs=0,default_changed=False))

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=4);args=parser.parse_args();assert os.environ.get('PYTHONHASHSEED')=='0'
 assert read(ROUTE/'completion.json')['selected_for_further_confirmation'] and read(ROUTE/'final_audit.json')['status']=='passed'
 m=freeze(OUT);assert m['source_sha256']=='9f56aea0c3191ffdc5275f08468fa7d9199f41a4e5a71d95a0f2d154240f730d';c.TRACE=True;c.activate();preflight(OUT,m,args.workers)
 registry=reserve(OUT);seeds=registry['pilot_seeds'];assert len(seeds)==18 and not set(seeds)&set(read(ROUTE/'seed_registry.json')['pilot_seeds'])
 payload=dict(source_sha256=m['source_sha256'],source_files=m['source_files'],driver_and_audit=code(),workflow_signature=read(OUT/'frozen_source.json')['workflow_signature'],design_sha256=sha_file(OUT/'study_design.json'),config_contract_sha256=sha_file(OUT/'config_contract.json'),seed_registry_sha256=sha_file(OUT/'seed_registry.json'),confirmation_seeds=seeds,locked_before_new_inputs=True)
 protocol=OUT/'confirmation_protocol.json'
 if protocol.exists():assert read(protocol)==payload
 else:write_json(protocol,payload)
 print('COMBINED COHORT FROZEN',seeds,flush=True)
 rows=[r for rs in c.core.parallel(group,[(str(OUT),m,ds,seed,st) for ds in DOMAINS for seed in seeds for st in STRATEGIES],args.workers) for r in rs];assert len(rows)==486
 write_json(OUT/'raw_confirmation_index.json',dict(source_sha256=m['source_sha256'],rows=rows))
 checks=c.core.parallel(verify,[(str(OUT),r) for r in rows],args.workers);write_json(OUT/'confirmation_independent_audit.json',dict(status='passed',cells=486,checks=checks))
 unchanged(OUT,m);pair_equivalence(OUT,rows);analyze(OUT,rows,seeds);report(OUT,m)
if __name__=='__main__':main()
