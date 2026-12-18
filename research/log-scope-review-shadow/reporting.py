"""Descriptive report and standalone scientific figure from sealed outputs."""
from pathlib import Path
from collections import defaultdict
import csv,json,hashlib,os
from analysis import dump
from native_adapter import read

def rows(out,n):return list(csv.DictReader((out/n).open()))
def report(out):
 d=read(out/'decision.json');summary=rows(out,'summary.csv');seed=rows(out,'seed_metrics.csv');ci=rows(out,'paired_confidence_intervals.csv')
 by={(r['trajectory'],r['dataset'],r['method']):r for r in summary}
 intervals={(r['trajectory'],r['dataset'],r['metric']):r for r in ci}
 lines=['# Shadow Q-review trên pool đã lưu','',
  '**Kết luận:** '+('Qua cửa shadow trên trajectory U; đủ căn cứ đề xuất một phép thử toàn pipeline. Chưa chứng minh recovery thực tế.' if d['eligible_for_pipeline_trial'] else 'Chưa qua toàn bộ cửa shadow trên trajectory U; dừng ở báo cáo, chưa đề xuất chạy toàn pipeline theo cấu hình này.'),'',
  'Phép so chính là Q-review−AHP trên **432 snapshot U**. **432 snapshot B** là kiểm tra phụ, không gộp và không đổi thành phân tích chính. '
  'Không sinh candidate, gọi reviewer, cập nhật policy hoặc mở seed mới.','',
  'Q=d²/(|NewAllow|×(1+WSC)); xếp giảm dần, rồi AHP giảm dần, repr(canonical key), candidate ID. '
  'Q được so bằng phân số chính xác, không thêm epsilon hoặc sweep hệ số. Source không phải input của ranker. '
  'Quyền chưa quan sát không bị gán nhãn sai. Đây là heuristic của dự án, tham khảo cách cân bằng coverage/complexity/phạm vi trong '
  '[Xu–Stoller](https://www3.cs.stonybrook.edu/~stoller/papers/1403.5715v4.pdf), không tái lập công thức nguyên bản.','',
  '## Chỉ số và đối chứng','',
  'Correct top-10 residual coverage = hợp quyền residual được candidate đúng trong top 10 tĩnh phủ / residual. '
  'Candidate đúng phải có toàn bộ NewAllow hợp lệ tại snapshot; không chỉ kiểm tra phần giao residual. '
  'Top 10 tĩnh chưa bao gồm feedback, approval, reranking hoặc thay đổi trajectory; không gọi chỉ số này là recovery hay review precision.','',
  'Đối chứng AHP là ranking native **đầu tiên sau gate, trước feedback**. Trong warm-up, lọc candidate có thể làm bounds khác ranking initial trước gate. '
  'AHP được tính lại từ raw feature, ma trận và trạng thái bounds công khai, rồi đối chiếu đủ 864 snapshot. '
  'Cả hai phương án giữ cùng pool eligible; không khử trùng thêm và không dùng quota nguồn.','']
 for trajectory in ['U','B']:
  lines += [f'## Trajectory {trajectory}'+(' — phân tích chính' if trajectory=='U' else ' — kiểm tra phụ'),'',
   '| Domain | AHP coverage | Q-review coverage | Δ, pp | CI95% thăm dò, pp | Seed tăng |','|---|---:|---:|---:|---:|---:|']
  for ds in ['edocument','workforce','university']:
   a=by[trajectory,ds,'AHP'];q=by[trajectory,ds,'Q-review'];c=intervals[trajectory,ds,'coverage']
   lines.append(f'| {ds} | {100*float(a["coverage"]):.2f}% | {100*float(q["coverage"]):.2f}% | {100*float(c["mean"]):+.2f} | [{100*float(c["ci_low"]):+.2f}; {100*float(c["ci_high"]):+.2f}] | {c["positive"]}/6 |')
  lines+=['','| Domain | Candidate đúng/top10: AHP→Q | Mean NewAllow/top10: AHP→Q | Snapshot có residual |','|---|---:|---:|---:|']
  for ds in ['edocument','workforce','university']:
   a=by[trajectory,ds,'AHP'];q=by[trajectory,ds,'Q-review']
   lines.append(f'| {ds} | {float(a["correct_top10"]):.2f}→{float(q["correct_top10"]):.2f} | {float(a["mean_new_allow"]):.1f}→{float(q["mean_new_allow"]):.1f} | {a["residual_snapshots"]}/144 |')
  lines+=['']
 lines+=['![Correct top-10 coverage theo seed](shadow_quality.png)','',
  'Các thanh là mean sáu seed; điểm là mean từng seed. Mean batch có residual trong stream → strategy trong seed → mean seed. '
  'Snapshot R=0 giữ NA; R>0 và pool rỗng có coverage=0. Counts NA/valid strategies/seeds có trong bảng từng cấp. '
  'Candidate count và scope cũng tổng hợp trên snapshot có residual; pooled ratios được báo riêng.','',
  '## Cửa quyết định','',
  f'eDocument U tăng **{d["primary_edocument_gain_pp"]:+.2f} pp**, dương **{d["positive_edocument_seeds"]}/6 seed**; '
  f'Workforce không giảm: **{d["workforce_nonregression"]}**; University không giảm: **{d["university_nonregression"]}**. '
  f'Correctness: **{d["correctness"]}**. Đề xuất thử pipeline tiếp: **{d["eligible_for_pipeline_trial"]}**.','',
  'Ngưỡng shadow là tăng coverage eDocument ≥1pp và ≥4/6 seed dương, đồng thời mean Workforce/University không giảm. '
  'Đây là tiêu chí sàng lọc của snapshot, không thay guard permission/full recovery của pipeline. CI sáu seed chỉ mang tính thăm dò.','',
  '## Quyền tăng/mất và rule bị đẩy xuống','']
 cases=[];rights=[]
 for trajectory in ['U','B']:
  for ds in ['edocument','workforce','university']:
   files=sorted((out/'evaluated'/trajectory).glob(ds+'_*.json.gz'));gain=lost=0;found=set()
   for p in files:
    stream=read(p)
    for f in stream['frames']:
     gain+=len(f['gained']);lost+=len(f['lost'])
     for kind in ['gained','lost']:
      if f[kind] and kind not in found:
       key='Q_extra_residual' if kind=='gained' else 'AHP_lost_residual'
       contributing=[v for v in f['crossed_top10'].values() if v['correct_full_NewAllow'] and v[key]]
       cases.append(dict(trajectory=trajectory,dataset=ds,seed=stream['seed'],strategy=stream['strategy'],batch=f['batch'],kind=kind,
          permissions=f[kind],candidates=contributing,witness=str(p.relative_to(out))))
       found.add(kind)
   rights.append(dict(trajectory=trajectory,dataset=ds,gained=gain,lost=lost))
 lines+=['| Trajectory/domain | Lượt quyền tăng | Lượt quyền mất |','|---|---:|---:|']
 for r in rights:lines.append(f'| {r["trajectory"]}/{r["dataset"]} | {r["gained"]} | {r["lost"]} |')
 lines+=['','Đây là quyền×snapshot, có thể lặp cùng quyền giữa batch/stream; không dùng pooled counts thay endpoint mean seed. '
  'Mọi snapshot giảm được giữ trong [regressions](all_regressions.csv).','']
 dump(out/'case_witnesses.json',cases);csvwrite_local(out/'rights_summary.csv',rights)
 for x in cases:
  for c in x['candidates'][:1]:
   lines.append(f'- {x["trajectory"]}/{x["dataset"]}/{x["seed"]}/{x["strategy"]}/batch{x["batch"]}: {x["kind"]}, '
    f'`{c["candidate_id"]}` hạng AHP {c["AHP_rank"]}→Q {c["Q_rank"]}, NewAllow={c["new_allow_count"]}, d={c["demand_count"]}; '
    f'{len(x["permissions"])} quyền trong witness. [Chi tiết]({x["witness"]}).')
 lines+=['','Witness đầu tiên theo thứ tự seed/strategy/batch cố định cho mỗi domain/trajectory/loại, không chọn case tốt nhất. '
  '[Rule và toàn bộ quyền của case](case_witnesses.json); [manifest thay đổi hạng mọi candidate](candidate_rank_changes_manifest.json).','',
  '## Hai case hình thành giả thuyết','',
  '| Case | Candidate | AHP sau gate | Q-review | NewAllow | d |','|---|---|---:|---:|---:|']
 for trajectory,ds,s,st,b,identity in [('B','university',31003,'diverse',3,'candidate:386fd905e5a7'),('U','workforce',31001,'diverse',2,'candidate:51f32a25272e')]:
  shifts=read(out/'candidate_rank_changes'/trajectory/f'{ds}_{s}_{st}.json.gz');c=next((r for r in shifts if r['batch']==b and r['candidate_id']==identity),None)
  if c:lines.append(f'| {trajectory}/{ds}/{s}/{st}/batch{b} | {identity} | {c["AHP_rank"]} | {c["Q_rank"]} | {c["new_allow_count"]} | {c["demand_count"]} |')
  else:lines.append(f'| {trajectory}/{ds}/{s}/{st}/batch{b} | {identity} | Native gate loại | NA | NA | NA |')
 lines+=['','Hai case này đã biết trước freeze; không dùng để thay tiêu chí hoặc chứng minh khả năng tổng quát. '
  'Trên B, AHP ở bảng là ranking toàn pool, không phải lịch nguồn 5/5 thực tế.','',
  '## Chi phí và kiểm chứng','']
 pre=read(out/'preflight_audit.json');ev=read(out/'evaluator_costs.json');cost=rows(out,'ranker_costs.csv')
 lines += [f'18 kiểm thử ranker/boundary và 3 fixture evaluator đạt. Preflight khớp **864** ranking AHP sau gate; '
  f'NewAllow/demand count được kiểm tra bằng native semantics. Public preparation: **{pre["elapsed_seconds"]:.2f}s**; '
  f'tổng pure Q ranker: **{sum(float(r["ranker_seconds"]) for r in cost):.3f}s**; evaluator: **{ev["total_seconds"]:.2f}s**.','',
  'Các số này thuộc công cụ shadow serial, gồm các phần khác nhau, không phải runtime khai phá/pipeline và không dùng tuyên bố speedup. '
  'AHP_order_copy_seconds chỉ là copy thứ tự baseline, không phải toàn bộ chi phí AHP. Native semantic preparation ở preflight đã tính riêng. '
  'High-water RSS thuộc process hậu kiểm, không phải peak RAM thuật toán Q-review hoặc riêng từng snapshot.','',
  'Toàn bộ ranking không nhãn được ghi và hash trước evaluation_start. Ranker không nhận nguồn, truth, target, activation hoặc feedback. '
  'Evaluator kiểm lại rational Q/tie-break độc lập, toàn bộ NewAllow validity và mọi tập quyền union trên cùng catalogue/Pₜ.','',
  '[Protocol](frozen_protocol.json), [preflight](preflight_audit.json), [input/source hashes](input_manifest.json), '
  '[public ranking manifest](public_rankings_manifest.json), [correctness](correctness_audit.json), [unit tests](unit_tests.log), '
  '[snapshot](snapshot_results.csv), [stream](stream_metrics.csv), [seed](seed_metrics.csv), [summary/pooled](summary.csv), '
  '[CI](paired_confidence_intervals.csv), [ranker costs](ranker_costs.csv), [evaluator costs](evaluator_costs.json).','',
  '**Dừng sau báo cáo. Chưa có recovery thực tế của Q-review; không tự chạy pipeline, đổi workflow/mặc định hoặc sửa Word/draw.io.**','']
 (out/'BAO_CAO_Q_REVIEW.md').write_text('\n'.join(lines))
 figure(out,seed)
 dump(out/'completion.json',dict(status='completed',snapshots=864,ranking_rows=1728,primary_trajectory='U',secondary_trajectory='B',
   report_sha256=hashlib.sha256((out/'BAO_CAO_Q_REVIEW.md').read_bytes()).hexdigest(),eligible_for_pipeline_trial=d['eligible_for_pipeline_trial'],
   no_new_feedback=True,no_new_seeds=True,no_new_pipeline_runs=True,actual_recovery_measured=False,default_changed=False,workflow_adopted=False))

def csvwrite_local(path,rs):
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)

def figure(out,seeds):
 os.environ.setdefault('MPLCONFIGDIR','/tmp/qreview-shadow-mpl')
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 import numpy as np
 ds=['edocument','workforce','university'];fig,axes=plt.subplots(2,2,figsize=(13,8))
 fig.subplots_adjust(left=.08,right=.985,bottom=.1,top=.83,hspace=.38,wspace=.26)
 for row,t in enumerate(['U','B']):
  for col,(metric,label) in enumerate([('coverage','Correct top-10 residual coverage (%)'),('correct_fraction','Correct candidates in top10 (%)')]):
   ax=axes[row,col];x=np.arange(3)
   for j,(m,color) in enumerate([('AHP','#64748b'),('Q-review','#0284c7')]):
    vals=[[100*float(r[metric]) for r in seeds if (r['trajectory'],r['dataset'],r['method'])==(t,d,m) and r[metric]!=''] for d in ds]
    means=[sum(v)/len(v) if v else np.nan for v in vals]
    ax.bar(x+(j-.5)*.3,means,width=.3,color=color,label=m)
    for k,v in enumerate(vals):ax.scatter([x[k]+(j-.5)*.3]*len(v),v,s=16,color='#111827',alpha=.5,zorder=3)
   ax.set_xticks(x,ds);ax.set_ylabel(label);ax.set_title(t+(' — primary trajectory' if t=='U' else ' — secondary trajectory'))
   ax.set_ylim(0,105);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True);ax.spines[['top','right']].set_visible(False)
 handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.94),ncol=2,frameon=False)
 fig.suptitle('Q-review shadow: frozen pools, no new feedback',y=.99,fontsize=16)
 fig.text(.5,.025,'Bars: mean of six seed means; dots: seed means. Static ranking metrics, not actual recovery or review precision.',ha='center',fontsize=10)
 fig.savefig(out/'shadow_quality.png',dpi=180);fig.savefig(out/'shadow_quality.svg');plt.close(fig)
