"""Build the three Vietnamese reports from saved, audited experiment artifacts."""
from collections import Counter,defaultdict
from pathlib import Path
from dataclasses import asdict
from datetime import datetime,timezone
import csv,gzip,hashlib,json,statistics
import numpy as np
from run_revision import write_json,write_csv,sha_file


def read(path):return list(csv.DictReader(path.open()))
def f(x,d=2):return 'NA' if x in ('',None) else f'{float(x):.{d}f}'
def percent(x):return 'NA' if x in ('',None) else f'{100*float(x):.2f}%'


def report(output,m,registry):
    from completion_analysis import logical_rows,analyze_stage,METRICS
    frozen=json.loads((output/'frozen_protocol.json').read_text())
    assert frozen['source_sha256']==m['source_sha256']
    for stage in ['dev','queue','confirmation']:
        if (output/f'{stage}_index.json').exists():analyze_stage(output,stage)
    final=read(output/'confirmation_summary.csv');ci=read(output/'paired_confidence_intervals.csv')
    dev=read(output/'dev_summary.csv')
    if (output/'queue_summary.csv').exists():dev+=read(output/'queue_summary.csv')
    header='| Dataset | Profile | Full | Partial macro | Permission micro | Review precision | Approved / reviewed | WSC | RMST H=3 |\n|---|---|---:|---:|---:|---:|---:|---:|---:|\n'
    def table(rows):
        return header+''.join(f"| {r['dataset']} | {r['profile']} | {percent(r['heldout_recovery_rate'])} | {percent(r['target_coverage_macro'])} | {percent(r['target_coverage_micro'])} | {percent(r['review_precision'])} | {r['pooled_approved']}/{r['pooled_reviewed']} | {f(r['final_policy_wsc'])} | {f(r['rmst_h3'],3)} |\n" for r in rows)
    baseline={(r['dataset'],r['profile']):r for r in final}
    candidates=frozen['selected_methods'];decisions=[]
    for ds in ['university','workforce','edocument']:
        b=baseline[ds,'M0']
        for method in candidates:
            r=baseline[ds,method];keys=['review_precision','heldout_recovery_rate','target_coverage_micro']
            eligible=all(float(r[k])>=float(b[k])-1e-12 for k in keys) and any(float(r[k])>float(b[k])+1e-12 for k in keys)
            decisions.append(dict(dataset=ds,profile=method,eligible_for_consideration=eligible,
                default_changed=False,criterion='All three primary mean metrics nondecreasing and at least one increasing; CI/regressions still required'))
    write_json(output/'default_decision.json',dict(decisions=decisions,defaults_unchanged=True))
    paired='| Dataset | Profile | Metric | Δ | CI95% | Gain/loss/tie seed |\n|---|---|---|---:|---|---|\n'
    for r in ci:
        if r['profile'] not in candidates or r['metric'] not in ['review_precision','heldout_recovery_rate','target_coverage_micro','rmst_h3']:continue
        scale=1 if r['metric']=='rmst_h3' else 100
        paired+=f"| {r['dataset']} | {r['profile']} | {r['metric']} | {float(r['delta'])*scale:.3f} | [{float(r['ci_low'])*scale:.3f}; {float(r['ci_high'])*scale:.3f}] | {r['positive']}/{r['negative']}/{r['ties']} |\n"
    timing_note='Chưa có panel timing serial; wall time của quality runs đồng thời chỉ là chi phí thực thi, không phải benchmark speedup.'
    if (output/'timing_index.json').exists():
        timing=json.loads((output/'timing_index.json').read_text());groups=defaultdict(list)
        for r in timing['rows']:groups[r['dataset'],r['seed'],r['method']].append(r['wall_seconds'])
        medians=[dict(dataset=ds,seed=seed,method=method,median_seconds=statistics.median(v),repetitions=len(v)) for (ds,seed,method),v in sorted(groups.items())]
        write_csv(output/'timing_seed_medians.csv',medians)
        ratios=[]
        for ds,(physical,aliases) in timing['physical'].items():
            for method in candidates:
                a=aliases[method];b=aliases['M0']
                vals=[statistics.median(groups[ds,s,a])/statistics.median(groups[ds,s,b]) for s in frozen['timing_protocol']['dev_seeds']]
                arr=np.log(vals);rng=np.random.default_rng(42);boot=np.exp(arr[rng.integers(0,len(arr),size=(10000,len(arr)))].mean(axis=1))
                ratios.append(dict(dataset=ds,profile=method,new_over_M0=float(np.exp(arr.mean())),ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975)),seeds=len(vals)))
        write_csv(output/'timing_ratios.csv',ratios)
        timing_note='Panel serial riêng: ba dev seed đầu, tail, một warm-up và bảy lần lặp; trace tắt. Ratio new/M0 <1 nghĩa nhanh hơn. Không ghép quality confirmation vào điểm Pareto runtime của dev.'
        timing_note+='\n\n| Dataset | Profile | Time new/M0 | CI95% |\n|---|---|---:|---|\n'+''.join(f"| {r['dataset']} | {r['profile']} | {r['new_over_M0']:.3f} | [{r['ci_low']:.3f}; {r['ci_high']:.3f}] |\n" for r in ratios)
    protocol=f"Dev={registry['dev_seeds']}; confirmation={registry['confirmation_seeds']}. Ba domain cố định, tail/diverse/random, 960 event, batch120,K10,N2 yêu cầu; weighting AHP. Source `{m['source_sha256']}` khóa lúc {frozen['frozen_at_utc']}. Confirmation không dùng để chọn cấu hình."
    ablation='# So sánh cải tiến và ablation — log completion\n\n'+protocol+'\n\n## Kết quả xác nhận\n\n'+table(final)+'\nRP là mean cân bằng strategy/seed; cột approved/reviewed là số gộp nên tỷ số của nó có thể khác RP. Partial macro và permission micro là hai estimand. P0 không review có RP=NA.\n\n## Chênh lệch ghép cặp so M0\n\n'+paired+'\nΔ của ba tỷ lệ có đơn vị điểm phần trăm, RMST là batch. CI bootstrap10.000 lần theo request seed, RNG42; không phải simultaneous intervals. Tất cả loss ở [all_regressions.csv](all_regressions.csv).\n\n## Ablation trên dev\n\n'+table(dev)+'\nCác điểm Pareto và tiêu chí chọn ở [frozen_protocol.json](frozen_protocol.json). Chỉ các cấu hình được khóa mới đi xác nhận; queue không bật cho domain thiếu bằng chứng bỏ lỡ.\n\n## Chi phí và mặc định\n\n'+timing_note+'\n\nMặc định không đổi. [default_decision.json](default_decision.json) chỉ đánh dấu cấu hình đủ điều kiện cân nhắc theo ba mean metrics, không khẳng định thắng thống kê hay mọi stream. Không tuning tiếp bằng confirmation.\n'
    (output/'SO_SANH_CAI_TIEN_ABLATION.md').write_text(ablation)
    diags=json.loads((output/'dev_diagnostics.json').read_text());counts=defaultdict(Counter)
    for d in diags['diagnostics']:counts[d['dataset'],d['method']].update(d['union_residual_counts'])
    diagtable='| Dataset | Physical profile | Valid unreviewed | Invalid only | Unseen/no pool | Observed/not promoted | Promoted/no graph | Graph/no pool |\n|---|---|---:|---:|---:|---:|---:|---:|\n'
    categories=['valid_unreviewed','invalid_only','unseen_no_pool','observed_not_promoted','promoted_not_graph','graph_no_pool']
    for (ds,method),ct in sorted(counts.items()):diagtable+=f'| {ds} | {method} | '+' | '.join(str(ct[k]) for k in categories)+' |\n'
    diagnosis='# Chẩn đoán điểm nghẽn — log completion\n\n'+protocol+'\n\n## Residual trên dev\n\n'+diagtable+'\nMỗi run khử trùng permission giữa target theo thứ tự ưu tiên nhóm; tổng qua run vẫn là permission×stream, không phải số quyền nghiệp vụ độc lập. Đánh giá pool dùng chuẩn tại batch đề xuất, không dùng chuẩn cuối để hợp thức hóa candidate trước activation.\n\n## Cơ chế đã triển khai\n\n- A tính support/stability/diversity từ original promoted event IDs thuộc NewAllow; không nhân support do replay.\n- B giữ hai root cùng Sem, xen kẽ child và chia chung8/source,128/batch; semantic dedup ở child không loại hai root trước khi search.\n- C chỉ giữ candidate chưa review, cập nhật theo policy mới và dành một slot trong10 cho candidate chờ lâu nhất.\n\nQueue đủ điều kiện theo dev ở các domain: '+str(diags['queue_eligible_domains'])+'. Quyết định này là lựa chọn từ dev, không phải oracle feature của runtime.\n\n## Giới hạn truy vết\n\nOperational trace không chứa target/oracle labels. Nhãn đúng/sai và residual ghép riêng trong offline_diagnostic.json. Từng run có phân rã đủ residual và kiểm tra P0/safety/budget. Generation counters ghi lỗi nguồn, nhưng chưa thể gán mọi counter tổng hợp thành một nguyên nhân nhân quả riêng cho từng permission; nhóm graph/no-pool cần đọc cùng ancestry/source trace. Không điền0 cho số liệu chưa đo.\n'
    (output/'CHAN_DOAN_DIEM_NGHEN.md').write_text(diagnosis)
    efficiency='| Dataset | Profile | Pooled full | Pooled RP | Pooled permission | Target rights/review | New valid rights/approval |\n|---|---|---:|---:|---:|---:|---:|\n'
    for r in final:
        efficiency+=f"| {r['dataset']} | {r['profile']} | {r['pooled_full_targets']}/{r['pooled_targets']} | {r['pooled_approved']}/{r['pooled_reviewed']} | {r['pooled_permission_recovered']}/{r['pooled_permission_total']} | {f(r['pooled_target_permissions_per_review'])} | {f(r['pooled_new_valid_permissions_per_approval'])} |\n"
    survival='# Review precision và recovery/survival — log completion\n\n'+protocol+'\n\n## Định nghĩa và kết quả\n\nReview precision=approved/reviewed thực tế; skip không nằm trong mẫu số. Chính sách cuối đúng dưới perfect oracle không có nghĩa proposal precision cao hoặc reviewer người sẽ hoàn hảo.\n\n'+table(final)+'\nPermission recovery dùng union delta, full recovery đòi phủ hết delta từng target. Delta=quyền rule target trừ ground truth ngay trước activation; delta rỗng không tính là thành công.\n\n## Recovery time và censoring\n\nTính từ activation tới batch đầu có full recovery. Target chưa đủ cuối kỳ giữ event=0 và duration=follow-up; full đúng batch cuối vẫn event=1. Lag0 là cuối activation batch. Kaplan–Meier ở [kaplan_meier_h3.csv](kaplan_meier_h3.csv) là mô tả gộp; RMST chính là mean cân bằng strategy/seed ở H=3. Median chưa qua0,5 ghi chưa đạt. Không lấy mean của target thành công thay survival.\n\n'+paired+'\nRisk set/KM và event ledger nằm trong targets.csv từng run. Paired CI lấy seed làm cluster; không xem target hoặc bảy technical repeat như mẫu độc lập. Các curve phản ánh ba catalogue cố định và log mô phỏng, chưa chứng minh hiệu quả trên production logs hay entity mới.\n'
    (output/'REVIEW_PRECISION_RECOVERY_SURVIVAL.md').write_text(survival+'\n## Pooled và hiệu quả ngân sách review\n\n'+efficiency+'\nQuyền được khử trùng trong mỗi stream trước khi cộng; tổng qua stream không phải số quyền nghiệp vụ độc lập. Các tỷ số pooled khác mean cân bằng theo seed.\n')
    # Exclusive phase costs from native batch timers; separate offline verification.
    phases=[]
    for r in logical_rows(output,'confirmation'):
        batches=read(output/r['folder']/'batch_metrics.csv')
        phases.append(dict(dataset=r['dataset'],profile=r['profile'],seed=r['seed'],strategy=r['strategy'],
            **{k:sum(float(b[k]) for b in batches) for k in ['preparation_seconds','triage_seconds','mining_seconds','scoring_seconds','review_seconds','compaction_seconds','evaluation_seconds','diagnostic_seconds']},
            offline_verification_seconds=json.loads((output/r['folder']/'offline_diagnostic.json').read_text())['offline_verification_seconds']))
    write_csv(output/'phase_costs.csv',phases)
    audit=json.loads((output/'confirmation_audit.json').read_text())
    assert audit['status']=='passed'
    reports=['CHAN_DOAN_DIEM_NGHEN.md','SO_SANH_CAI_TIEN_ABLATION.md','REVIEW_PRECISION_RECOVERY_SURVIVAL.md']
    write_json(output/'completion.json',dict(status='complete',completed_at_utc=datetime.now(timezone.utc).isoformat(),
       source_sha256=m['source_sha256'],frozen_at_utc=frozen['frozen_at_utc'],
       selected_methods=candidates,logical_confirmation_runs=audit['logical_runs'],physical_confirmation_runs=audit['physical_runs'],
       defaults_changed=False,confirmation_used_for_selection=False,reports={n:sha_file(output/n) for n in reports},
       limitations=['fixed domains and finite catalogues','perfect simulated reviewer','request-stream seed uncertainty','all regressions retained','concurrent quality timing is not benchmark timing']))
    print('REPORTS COMPLETE',candidates,flush=True)
