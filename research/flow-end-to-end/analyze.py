"""Paired summaries; outputs preserve all adverse streams and cost tradeoffs."""
from pathlib import Path
from collections import defaultdict
import hashlib,json,statistics
import numpy as np
BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[2];OUT=ROOT/'reviews/flow-end-to-end-20261102'
def read(p):return json.loads(p.read_text())
def write(p,x):p.write_text(json.dumps(x,indent=2))
def interval(values):
 a=np.asarray(values);rng=np.random.default_rng(42);v=a[rng.integers(0,len(a),size=(10000,len(a)))].mean(axis=1)
 return dict(mean=float(a.mean()),ci_low=float(np.quantile(v,.025)),ci_high=float(np.quantile(v,.975)),positive=int(sum(a>1e-12)),negative=int(sum(a< -1e-12)),tie=int(sum(abs(a)<=1e-12)))
def main():
 assert read(OUT/'execution_complete.json')['passed'];rows=read(OUT/'quality_index.json')['rows'];keys=list(rows[0]['metrics']);groups=defaultdict(list)
 for r in rows:groups[r['dataset'],r['method'],r['seed']].append(r)
 seedrows=[]
 for (d,m,s),v in sorted(groups.items()):
  assert len(v)==3;seedrows.append(dict(dataset=d,method=m,seed=s,**{k:statistics.mean(r['metrics'][k] for r in v) for k in keys}))
 groups=defaultdict(list)
 for r in seedrows:groups[r['dataset'],r['method']].append(r)
 summary=[dict(dataset=d,method=m,seeds=len(v),**{k:statistics.mean(r[k] for r in v) for k in keys}) for (d,m),v in sorted(groups.items())]
 comparisons=[];regressions=[]
 for ds in ['university','workforce','edocument']:
  methods=['M0','V','QSW','QSC'] if ds=='workforce' else ['M0','V','QSC']
  pairs=[(m,'M0') for m in methods[1:]]+[('QSC','QSW' if ds=='workforce' else 'V')]
  for variant,control in pairs:
   aa={r['seed']:r for r in seedrows if (r['dataset'],r['method'])==(ds,variant)};bb={r['seed']:r for r in seedrows if (r['dataset'],r['method'])==(ds,control)}
   for k in keys:comparisons.append(dict(dataset=ds,method=variant,against=control,metric=k,**interval([aa[s][k]-bb[s][k] for s in sorted(aa)])))
  control={(r['seed'],r['strategy']):r for r in rows if (r['dataset'],r['method'])==(ds,'M0')}
  for r in rows:
   if r['dataset']!=ds or r['method']=='M0':continue
   b=control[r['seed'],r['strategy']]
   for k in ['full_recovery','permission_recovery','review_precision','actual_feedback','final_wsc','max_false']:
    delta=r['metrics'][k]-b['metrics'][k];bad=delta>1e-12 if k in ['actual_feedback','final_wsc','max_false'] else delta< -1e-12
    if bad:regressions.append(dict(dataset=ds,seed=r['seed'],strategy=r['strategy'],method=r['method'],against='M0',metric=k,delta=delta))
 write(OUT/'quality_summary.json',summary);write(OUT/'quality_seed_metrics.json',seedrows);write(OUT/'quality_intervals.json',comparisons);write(OUT/'all_adverse_streams.json',regressions)
 timing=read(OUT/'timing_index.json');by=defaultdict(list)
 for r in timing:by[r['dataset'],r['seed'],r['strategy'],r['method']].append(r)
 collapsed=[]
 for (d,s,t,m),v in sorted(by.items()):
  assert len(v)==3;collapsed.append(dict(dataset=d,seed=s,strategy=t,method=m,wall=statistics.median(r['engine_wall_seconds'] for r in v),cpu=statistics.median(r['engine_cpu_seconds'] for r in v),input_wall=statistics.median(r['input_generation_wall_seconds'] for r in v),init_wall=statistics.median(r['engine_init_wall_seconds'] for r in v),feedback=v[0]['metrics']['actual_feedback']))
 # Repetitions and strategies are not independent seed replicates.
 timings=[]
 for ds in ['university','workforce','edocument']:
  pairs=[]
  for seed in [31119,31124,31130]:
   a=[r for r in collapsed if (r['dataset'],r['seed'],r['method'])==(ds,seed,'M0')];b=[r for r in collapsed if (r['dataset'],r['seed'],r['method'])==(ds,seed,'QSC')];assert len(a)==len(b)==3
   pairs.append(dict(seed=seed,M0_wall=statistics.mean(r['wall'] for r in a),QSC_wall=statistics.mean(r['wall'] for r in b),M0_cpu=statistics.mean(r['cpu'] for r in a),QSC_cpu=statistics.mean(r['cpu'] for r in b),M0_feedback=statistics.mean(r['feedback'] for r in a),QSC_feedback=statistics.mean(r['feedback'] for r in b)))
  aw=statistics.mean(p['M0_wall'] for p in pairs);bw=statistics.mean(p['QSC_wall'] for p in pairs);ac=statistics.mean(p['M0_cpu'] for p in pairs);bc=statistics.mean(p['QSC_cpu'] for p in pairs)
  breaks=[max(0,(p['QSC_wall']-p['M0_wall'])/(p['M0_feedback']-p['QSC_feedback'])) if p['M0_feedback']>p['QSC_feedback'] else None for p in pairs]
  timings.append(dict(dataset=ds,seed_count=3,measured_runs=54,M0_wall=aw,QSC_wall=bw,wall_ratio=bw/aw,M0_cpu=ac,QSC_cpu=bc,cpu_ratio=bc/ac,paired_seed_wall_ratios=[p['QSC_wall']/p['M0_wall'] for p in pairs],engine_breakeven_review_seconds=breaks,pairs=pairs))
 write(OUT/'timing_summary.json',timings);write(OUT/'timing_input_metrics.json',collapsed)
 s={(r['dataset'],r['method']):r for r in summary};lines=['# So sánh toàn bộ flow trên cùng cohort','', '**Kết quả được tính từ cùng input, policy chuẩn và targets trong từng cặp. Không đổi flow mặc định.**','', '## 1. Cửa kiểm tra quyền cấp sai','']
 gate=read(OUT/'existing_safety_gate.json');lines+= [f"Output cũ: **{gate['streams']} luồng, {gate['snapshots']} snapshot**, M0/V ở ba domain và M0/V/QSW ở Workforce. Tính lại bằng bộ diễn giải quyền độc lập trên toàn catalogue, không chỉ request trong log. Kết quả chi tiết ở `existing_safety_gate.json`.",'', '| Cohort | Domain | Profile | Luồng | Quyền sai cuối | Sai lớn nhất/batch | Precision thấp nhất |','|---|---|---|---:|---:|---:|---:|']
 for r in gate['groups']:lines.append(f"| {r['cohort']} | {r['dataset']} | {r['method']} | {r['streams']} | {r['final_false_sum']} | {r['maximum_false_any_batch']} | {100*r['minimum_precision']:.3f}% |")
 lines+=['', 'Cửa yêu cầu **0 quyền sai ở mọi batch và giữ P0**, chặt hơn yêu cầu chỉ không cấp dư đáng kể so với M0. Đạt cửa nên mới chạy phần dưới. Reviewer mô phỏng biết policy chuẩn và duyệt toàn NewAllow; kết quả này không xác nhận an toàn khi reviewer thực tế duyệt sai.','', '## 2. Chất lượng end-to-end','', '**12 seed 31119–31130 đã từng được đánh giá, ba strategy/domain, 960 request/8 batch/K10.** Đây là so sánh ghép cặp trên cohort có sẵn, không phải xác nhận độc lập bằng seed mới. 360 execution vật lý: tái kiểm 216 output V/QSW/QSC có sẵn; chạy mới 144 M0/V; 9 replay tiền kiểm khớp policy/thứ tự duyệt với bản lịch sử. QSW = V ở University/eDocument, chỉ khác tại Workforce. F1 không tham gia.','', '| Domain | Profile | Full | Permission | Quyền sai lớn nhất/batch | RP | Approve / feedback trung bình | WSC |','|---|---|---:|---:|---:|---:|---:|---:|']
 for ds in ['university','workforce','edocument']:
  for m in (['M0','V','QSW','QSC'] if ds=='workforce' else ['M0','V','QSC']):
   r=s[ds,m];lines.append(f"| {ds} | {m} | {100*r['full_recovery']:.3f}% | {100*r['permission_recovery']:.3f}% | {r['max_false']:.0f} | {100*r['review_precision']:.3f}% | {r['actual_approved']:.3f} / {r['actual_feedback']:.3f} | {r['final_wsc']:.3f} |")
 lines+=['', 'Mean ba strategy trong seed rồi mean 12 seed. RP là mean tỷ lệ trong luồng; không lấy mean approve chia mean feedback để thay RP. WSC so các policy có độ phủ khác nhau, không coi đây là giảm độ phức tạp tại cùng ngữ nghĩa.','', '| QSC − M0 | Δ Full (pp), CI95% | Seed Full tăng/giảm | Δ Permission (pp), CI95% | Feedback giảm | Δ RP (pp) |','|---|---:|---:|---:|---:|---:|']
 for ds in ['university','workforce','edocument']:
  f=next(r for r in comparisons if (r['dataset'],r['method'],r['against'],r['metric'])==(ds,'QSC','M0','full_recovery'));p=next(r for r in comparisons if (r['dataset'],r['method'],r['against'],r['metric'])==(ds,'QSC','M0','permission_recovery'));a,b=s[ds,'M0'],s[ds,'QSC']
  lines.append(f"| {ds} | {100*f['mean']:+.3f} [{100*f['ci_low']:+.3f}; {100*f['ci_high']:+.3f}] | {f['positive']}/{f['negative']} trên12 | {100*p['mean']:+.3f} [{100*p['ci_low']:+.3f}; {100*p['ci_high']:+.3f}] | {100*(1-b['actual_feedback']/a['actual_feedback']):.2f}% | {100*(b['review_precision']-a['review_precision']):+.3f} |")
 lines+=['', 'CI bootstrap ghép cặp 10.000 lần theo seed, RNG42. Mọi luồng bất lợi được giữ trong `all_adverse_streams.json`; CI không bao hàm biến thiên catalogue mới. Safety cả 360 luồng/2.880 snapshot được tính lại.','', '## 3. Thời gian chạy tuần tự M0 so với QSC','', 'Panel con đã khóa: ba seed 31119/31124/31130, đủ ba strategy và domain, ba lần lặp/input/profile: **162 lượt đo + 6 warmup**. Cùng chế độ tắt completion trace; policy từng batch và số/thứ tự feedback phải khớp lượt quality. Lấy median ba lần lặp rồi mean strategy trong seed, cuối cùng mean ba seed.','', '| Domain | Engine wall M0 → QSC (s) | QSC/M0 wall | CPU M0 → QSC (s) | QSC/M0 CPU |','|---|---:|---:|---:|---:|']
 for r in timings:lines.append(f"| {r['dataset']} | {r['M0_wall']:.4f} → {r['QSC_wall']:.4f} | {r['wall_ratio']:.3f}× | {r['M0_cpu']:.4f} → {r['QSC_cpu']:.4f} | {r['cpu_ratio']:.3f}× |")
 lines+=['', 'Engine gồm triage, mining, search, xếp hạng, reviewer mô phỏng, cập nhật, compaction và evaluation. Tạo input/khởi tạo engine được ghi riêng; đọc/ghi artifact, audit độc lập và khởi động tiến trình ngoài đồng hồ. Đây là thời gian tính toán; **chưa đo thời gian con người duyệt**. Ba seed timing không đủ để tuyên bố chi phí ổn định trên mọi workload. Không gọi giảm feedback là cùng tỷ lệ tăng tốc.','', '| Domain | Reviewer cần tốn ít nhất bao nhiêu giây/lượt để bù compute tăng? |','|---|---:|']
 for r in timings:
  v=r['engine_breakeven_review_seconds'];lines.append(f"| {r['dataset']} | {min(v):.4f}–{max(v):.4f} giây, theo ba seed |" if all(x is not None for x in v) else f"| {r['dataset']} | Không suy ra được cho toàn panel |")
 lines+=['', 'Điểm hòa vốn là mô hình tuần tự `engine wall + feedback × thời gian reviewer/lượt`, không phải thời gian reviewer thực đo.','', '## 4. Điều kiện cho lựa chọn','', 'So kết quả trực tiếp QSC−M0 ở trên để quyết định: safety là điều kiện bắt buộc; recovery/feedback và CPU là các lợi ích, chi phí riêng. Không sửa profile theo cohort này và không tự áp dụng thay flow gốc.','', 'Nguồn kiểm tra: `study_design.json`, `study_lock.json`, `existing_safety_cells.json`, `quality_index.json`, `quality_gate.json`, `quality_seed_metrics.json`, `quality_intervals.json`, `all_adverse_streams.json`, `timing_index.json`, `timing_summary.json`.']
 (OUT/'BAO_CAO_SO_SANH.md').write_text('\n'.join(lines)+'\n')
 write(OUT/'analysis_complete.json',dict(passed=True,quality_cells=len(rows),physical_cached=216,physical_new=144,timing_measured=len(timing),timing_warmups=6,default_changed=False,report_sha256=hashlib.sha256((OUT/'BAO_CAO_SO_SANH.md').read_bytes()).hexdigest()))
 print(json.dumps(dict(summary=summary,timing=timings)),flush=True)
if __name__=='__main__':main()
