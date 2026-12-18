"""Exact replay and paired serial timing for implementation-only Q optimization."""
from pathlib import Path
from dataclasses import asdict
from copy import deepcopy
from collections import defaultdict
from datetime import datetime,timezone
import argparse,csv,gzip,hashlib,importlib.util,json,os,random,statistics,sys,subprocess,zipfile,shutil,time
BASE=Path(__file__).resolve().parent;ROOT=BASE/'source'
sys.path[:0]=[str(ROOT),str(ROOT/'experiments')]
import run_qreview_pilot as c
from run_revision import sha_file,write_json,write_csv,serial
from src.incremental import pipeline,scope_pool,scope_search
from src.incremental.survival import restricted_mean
PRIOR=ROOT.parents[3]/'reviews/log-scope-review-pilot-20261101'
OUTPUT=ROOT.parents[3]/'reviews/log-scope-review-optimization-20261101'
FROZEN=BASE.parent/'log-scope-review-pilot/source'

def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);result=importlib.util.module_from_spec(spec);sys.modules[name]=result;spec.loader.exec_module(result);return result
old_search=module('frozen_optimization_search',FROZEN/'src/incremental/scope_search.py')
old_pool=module('src.incremental.frozen_optimization_pool',FROZEN/'src/incremental/scope_pool.py');old_pool.generate_q=old_search.generate
old_selection=module('src.incremental.frozen_optimization_selection',FROZEN/'src/incremental/qreview_selection.py')
import src.incremental.qreview_selection as new_selection
PUBLIC_SEARCH=['candidates','proposal_trace','counters','search_trace','parameters','profile','labels_used','trace_columns','parent_definition','evidence_scope']
CAPTURE=False;SEARCH_PROOFS=[]

def read(path):
 if path.suffix=='.gz':
  with gzip.open(path,'rt') as f:return json.load(f)
 return json.loads(path.read_text())

def public_search(*args,**kwargs):
 result=scope_search.generate(*args,**kwargs)
 if CAPTURE:
  previous=old_search.generate(*args,**kwargs)
  for key in PUBLIC_SEARCH:assert c.stable(result[key])==c.stable(previous[key]),('real snapshot search mismatch',key)
  SEARCH_PROOFS.append(dict(batch=len(SEARCH_PROOFS),search_and_proposals_exact=True,sha256=c.stable({k:result[k] for k in PUBLIC_SEARCH})))
 return result

def engine(profile):
 pipeline.generate_pool=old_pool.generate_pool if profile=='reference' else scope_pool.generate_pool
 new_selection.choose_q=old_selection.choose_q if profile=='reference' else OPT_SELECTION
 scope_pool.generate_q=public_search
OPT_SELECTION=new_selection.choose_q

def source_files():
 return {str(p.relative_to(ROOT)):sha_file(p) for pattern in ['src/**/*.py','experiments/*.py','experiments/*.yaml','tests/*.py'] for p in sorted(ROOT.glob(pattern))}

def freeze(out):
 source=source_files();m=c.legacy.manifest(out)
 payload=dict(source_sha256=m['source_sha256'],source_files=source,driver_sha256=sha_file(Path(__file__)),design_sha256=sha_file(out/'study_design.json'),reference_inventory_sha256=sha_file(PRIOR/'artifact_inventory.json'),frozen_before_equivalence=True)
 path=out/'frozen_optimization.json'
 if path.exists():assert read(path)==payload,'Frozen source/config changed'
 else:write_json(path,payload)
 return m

def unchanged(out,m):
 f=read(out/'frozen_optimization.json');assert f['source_sha256']==m['source_sha256'];assert f['source_files']==source_files()
 assert f['driver_sha256']==sha_file(Path(__file__)) and f['design_sha256']==sha_file(out/'study_design.json')
 assert f['reference_inventory_sha256']==sha_file(PRIOR/'artifact_inventory.json')

def references():
 return [r for stage in ['dev','pilot'] for r in read(PRIOR/f'{stage}_index.json')['rows'] if r['method'] in {'U','V'}]

def operational(frames):
 frames=deepcopy(frames)
 for f in frames:f['generation'].pop('scope_costs',None)
 return frames

def ranking(events):return [{k:v for k,v in e.items() if k!='elapsed_seconds'} for e in events]

def compare(out,row,expected):
 folder=out/row['folder'];old=PRIOR/expected['folder']
 for key in ['request_sha256','dataset_sha256','catalogue_sha256','P0_sha256','changes']:
  assert c.stable(row[key])==c.stable(expected[key]),('input mismatch',key)
 for name in ['config.json','batch_policies.json','review_sequence.json','targets.csv']:
  assert sha_file(old/name)==expected['artifact_hashes'][name]
  assert (folder/name).read_bytes()==(old/name).read_bytes(),('exact artifact mismatch',row['dataset'],row['seed'],row['strategy'],row['method'],name)
 a=read(folder/'operational_trace.json.gz');b=read(old/'operational_trace.json.gz')
 assert c.stable(operational(a))==c.stable(operational(b)),('operational candidate/proposal/features/review mismatch',row['folder'])
 assert c.stable(ranking(read(folder/'ranking_trace.json.gz')))==c.stable(ranking(read(old/'ranking_trace.json.gz'))),('AHP ranking mismatch',row['folder'])
 targets=list(csv.DictReader((folder/'targets.csv').open()));rmst=restricted_mean([dict(duration=int(t['duration']),event=int(t['event'])) for t in targets],3)
 assert abs(rmst-expected['rmst_h3'])<1e-12
 for key in ['target_coverage_micro','target_coverage_macro','heldout_recovery_rate','review_precision','total_reviewed','total_approved','final_policy_wsc']:
  assert abs(row[key]-expected[key])<1e-12,('metric mismatch',key,row[key],expected[key])
 return dict(dataset=row['dataset'],seed=row['seed'],strategy=row['strategy'],profile=row['method'],batches=8,
  exact_candidates_proposals_features_ranking_review_policies=True,recovery_full_RP_RMST_WSC_equal=True,
  operational_sha256=c.stable(operational(a)),reference_folder=expected['folder'],folder=row['folder'])

def verify_one(task):
 global CAPTURE,SEARCH_PROOFS
 out,m,expected=task;out=Path(out);engine('optimized');c.TRACE=True;c.activate()
 CAPTURE=expected['method']=='V' and expected['seed'] in [31001,31029] and expected['strategy']=='tail';SEARCH_PROOFS=[]
 folder=c.core.expected_folder(out,m,'equivalence',expected['dataset'],expected['seed'],expected['method'],expected['strategy'],'local',0)
 if CAPTURE and (folder/'summary.json').exists() and not (folder/'search_equality.json').exists():
  archive=out/'incomplete_attempts'/(folder.name+'_'+str(time.time_ns()));archive.parent.mkdir(parents=True,exist_ok=True)
  shutil.move(str(folder),archive)
  write_json(archive/'resume_reason.json',dict(reason='Incomplete full-search proof; repeat same frozen input, not a new sample'))
 row=c.run_one(c.legacy.Study(out,m),'equivalence',expected['dataset'],expected['seed'],expected['method'],expected['strategy'])
 proof=compare(out,row,expected)
 if CAPTURE:
  if not SEARCH_PROOFS:SEARCH_PROOFS=read(out/row['folder']/'search_equality.json')
  assert len(SEARCH_PROOFS)==8
  proof['full_search_replays']=SEARCH_PROOFS
  write_json(out/row['folder']/'search_equality.json',SEARCH_PROOFS)
 write_json(out/row['folder']/'equivalence.json',proof)
 return dict(row=row,proof=proof)

def verify_group(task):
 out,m,rows=task
 return [verify_one((out,m,row)) for row in rows]


def unit_tests(out):
 with (out/'unit_tests.log').open('w') as f:
  result=subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','tests','-v'],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
 assert result.returncode==0


def equivalence(out,m,workers):
 unit_tests(out);rows=references();assert len(rows)==216
 write_json(out/'equivalence_plan.json',dict(source_sha256=m['source_sha256'],cells=216,no_new_seeds=True,reference_profiles=['U','V']))
 # U/V share an exogenous tape path. Keep each pair in the same worker.
 paired=defaultdict(list)
 for row in rows:paired[row['dataset'],row['seed'],row['strategy']].append(row)
 checked=c.core.parallel(verify_group,[(str(out),m,group) for group in paired.values()],workers)
 groups=[item for group in checked for item in group]
 assert len(groups)==216
 search=sum(len(g['proof'].get('full_search_replays',[])) for g in groups);assert search==48
 unchanged(out,m)
 write_json(out/'equivalence_index.json',dict(status='passed',source_sha256=m['source_sha256'],cells=216,batches=1728,full_search_snapshot_replays=48,groups=groups))
 print('EQUIVALENCE PASSED216 cells/1728 batches +48 full search replays',flush=True)


def timing(out,m):
 global CAPTURE
 audit=read(out/'equivalence_index.json');assert audit['status']=='passed' and audit['source_sha256']==m['source_sha256']
 unchanged(out,m);c.TRACE=False;CAPTURE=False;c.activate();rng=random.Random(42);rows=[];warm=[]
 ref={(r['dataset'],r['seed'],r['strategy'],r['method']):r for r in references()}
 def run(profile,ds,seed,repetition,stage):
  engine(profile);row=c.run_one(c.legacy.Study(out,m),stage+'_'+profile,ds,seed,'V','tail',repetition=repetition)
  folder=out/row['folder'];old=PRIOR/ref[ds,seed,'tail','V']['folder']
  for artifact in ['batch_policies.json','review_sequence.json']:
   assert (folder/artifact).read_bytes()==(old/artifact).read_bytes(),('timing changed quality',profile,ds,seed,artifact)
  row['implementation']=profile;row['matches_quality']=True;return row
 for ds in ['university','workforce','edocument']:
  for seed in [31029,31030,31031]:
   profiles=['reference','optimized'];rng.shuffle(profiles)
   for p in profiles:warm.append(run(p,ds,seed,0,'warmup'))
   for rep in range(3):
    profiles=['reference','optimized'];rng.shuffle(profiles)
    for p in profiles:rows.append(run(p,ds,seed,rep,'timing'))
 assert len(rows)==54 and len(warm)==18
 write_json(out/'timing_index.json',dict(serial=True,source_sha256=m['source_sha256'],rows=rows,warmups=warm,measurements=3,paired_same_input=True))
 groups=defaultdict(list)
 for r in rows:groups[r['dataset'],r['seed'],r['implementation']].append(r['algorithm_seconds'])
 ratios=[]
 for ds in ['university','workforce','edocument']:
  for seed in [31029,31030,31031]:
   a=statistics.median(groups[ds,seed,'reference']);b=statistics.median(groups[ds,seed,'optimized'])
   ratios.append(dict(dataset=ds,seed=seed,reference_seconds=a,optimized_seconds=b,optimized_vs_reference=b/a,speedup=a/b,reduction_percent=100*(1-b/a)))
 write_csv(out/'timing_ratios.csv',ratios);unchanged(out,m)
 print('TIMING COMPLETE72 serial runs',flush=True)


def report(out,m):
 audit=read(out/'equivalence_index.json');times=read(out/'timing_index.json');assert audit['status']=='passed'
 ratios=list(csv.DictReader((out/'timing_ratios.csv').open()))
 lines=['# Tối ưu tốc độ Q-search/Q-review — giữ nguyên hành vi','',
  '**Đã đối chiếu chính xác 216 stream U/V, 1.728 batch; không sinh seed mới.** '
  'So với bản Q-review đã đạt pilot, giữ nguyên candidate/proposal order, feature, AHP/Q ranking, feedback, policy và recovery/full/RP/RMST/WSC.','',
  '## Thay đổi','',
  '- Cache scope theo bitset subject/object và action trong từng batch; gộp subject có cùng tập object đã được policy phủ để đếm bằng số nguyên bitset.',
  '- Dùng biểu diễn policy chính xác theo hàng bitset. Policy có constraints vẫn đi qua native semantics. Proposal guard đếm NewAllow/demand chính xác, không dựng Cartesian triples cho từng proposal.',
  '- Đọc evidence từ cạnh graph đang tồn tại; giữ nguyên support theo event và kiểm tra request IDs.',
  '- Khi tắt diagnostic trace, chọn phần tử tốt nhất theo đúng total order Q/AHP/canonical/ID thay vì sắp xếp toàn bộ pool.','',
  '## Timing paired, tuần tự','',
  'Ba seed31029–31031, tail, ba domain; reference V và optimized V: một warm-up +ba lần đo mỗi nhóm, tổng72 lượt. '
  'Bảng là median ratio/speedup của ba seed, mỗi seed dùng median ba lượt. Input, policy và chuỗi review phải khớp quality ở mỗi lượt.','',
  '| Domain | Nhanh hơn | Giảm thời gian |','|---|---:|---:|']
 summary={}
 for ds in ['university','workforce','edocument']:
  items=[r for r in ratios if r['dataset']==ds]
  speed=statistics.median(float(r['speedup']) for r in items);reduction=statistics.median(float(r['reduction_percent']) for r in items)
  summary[ds]=dict(speedup=speed,reduction_percent=reduction)
  lines.append(f'| {ds} | {speed:.2f} × | {reduction:.1f}% |')
 lines+=['','## Kiểm chứng và giới hạn','',
  'Bộ test đầy đủ và sáu test đối chiếu mới đạt. Các fixture ngẫu nhiên so toàn bộ search trace với source đóng băng, '
  'bao gồm multivalue/missing attributes, overlapping policy, constraints, risk gate và budget truncation. '
  '48 snapshot thực so toàn bộ search/proposal trace; 216 stream so artifact với bản đã audit.','',
  'Chỉ bỏ qua các trường chi phí/thời gian và counter vật lý khi so output. Search counters, proposal/rule, feature và mọi quyết định giữ nguyên. '
  'Đây là kiểm chứng tối ưu triển khai trên input đã dùng; không phải xác nhận chất lượng độc lập mới. '
  'Timing panel tail không đại diện mọi strategy/catalogue. Không thay caps/Q/trọng số hoặc workflow mặc định.','',
  '[Protocol](study_design.json), [source khóa](frozen_optimization.json), [đối chiếu216 stream](equivalence_index.json), '
  '[timing từng seed](timing_ratios.csv), [unit tests](unit_tests.log), [profile trước tối ưu](reference_profile.txt).','']
 (out/'BAO_CAO_TOI_UU.md').write_text('\n'.join(lines))
 unchanged(out,m)
 # Native reference remains byte-identical, including previously published evidence.
 origin=read(BASE/'ORIGIN.json')
 assert all(sha_file(Path(origin['origin'])/n)==h for n,h in origin['files'].items())
 write_json(out/'completion.json',dict(status='completed',source_sha256=m['source_sha256'],equivalent_cells=216,equivalent_batches=1728,full_search_replays=48,timing_runs=72,
  summary=summary,reference_unchanged=True,quality_metrics_unchanged=True,no_new_seeds=True,default_changed=False,report_sha256=sha_file(out/'BAO_CAO_TOI_UU.md')))
 print(json.dumps(summary),flush=True)


def main():
 p=argparse.ArgumentParser();p.add_argument('--phase',choices=['all','equivalence','timing','report'],default='all');p.add_argument('--workers',type=int,default=4);p.add_argument('--output',type=Path,default=OUTPUT)
 a=p.parse_args();assert os.environ.get('PYTHONHASHSEED')=='0';out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
 m=freeze(out)
 phases=['equivalence','timing','report'] if a.phase=='all' else [a.phase]
 for phase in phases:
  unchanged(out,m)
  if phase=='equivalence':equivalence(out,m,a.workers)
  elif phase=='timing':timing(out,m)
  else:report(out,m)
if __name__=='__main__':main()
