"""Generate reviewable development results from immutable experiment receipts."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.research.log_adapter import file_hash
from experiments.run_relational_log_ab import write_json


def read(folder,name):return json.loads((folder/name).read_text())
def percent(value):return '—' if value is None else f'{100*value:.2f}'


def table(cells,budget=False):
    lines=['| Miền/split | Learner | Cấu hình | TP/FP/TN/FN | Recovery % | Precision % | FPR % | Jaccard % | WSC TB |',
        '|---|---|---|---|---|---|---|---|---|']
    for c in cells:
        variant=f'{c["strategy"]}/{c["budget"]}' if budget else c['variant']
        counts='/'.join(str(c[k]) for k in ['tp','fp','tn','fn'])
        lines.append(f'| {c["family"]}/{c["split"]} | {c["method"]} | {variant} | {counts} | '+
            ' | '.join(percent(c[k]) for k in ['recovery','precision','fpr','jaccard'])+f' | {c["wsc_mean"]:.1f} |')
    return '\n'.join(lines)


def export_csv(path,cells):
    keys=['family','split','method','variant','strategy','budget','completed','tp','fp','tn','fn','recovery','precision','fpr','jaccard','wsc_mean',
        'permits_received','denies_received','partitions_supplemented','new_partitions_seen',
        'wsc_guard_mean','rules_mean','literals_mean','identity_constants_mean','identity_guard_constants_mean','negated_literals_mean']
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=keys,extrasaction='ignore');writer.writeheader()
        for c in cells:writer.writerow(dict(c,**{k+'_mean':v for k,v in c.get('complexity',{}).items()}))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,default=ROOT/'docs/RELATIONAL_RECOVERY_RESULTS_2026-10-08.md')
    args=ap.parse_args();args.output=args.output.resolve();args.output.parent.mkdir(parents=True,exist_ok=True)
    folder=ROOT/'outputs/research'
    a=folder/'relational_recovery_A_2026-10-08_v2';b=folder/'relational_recovery_B_2026-10-08_v3'
    reg=folder/'relational_recovery_regression_2026-10-08_v2';multi=folder/'relational_recovery_multi_population_2026-10-08_v3'
    a2=folder/'relational_recovery_A2_transfer_2026-10-08_v2';audit=folder/'relational_recovery_population_audit_2026-10-08.json'
    sa=read(a,'summary.json');sb=read(b,'summary.json');sr=read(reg,'summary.json');sm=read(multi,'results.json');s2=read(a2,'results.json')
    bgroups=defaultdict(list)
    for r in read(b,'results.json'):bgroups[(r['family'],r['split'],r['method'],r['strategy'],r['budget'])].append(r)
    for c in sb['cells']:
        group=bgroups[(c['family'],c['split'],c['method'],c['strategy'],c['budget'])]
        c['complexity']={k:sum(r['learning'][k] for r in group)/len(group)
            for k in ['wsc_guard','rules','literals','identity_constants','identity_guard_constants','negated_literals']}
    qa=read(b,'query_audit.json');pool_diagnosis=read(b,'query_pool_diagnosis.json')
    distinctness=read(multi,'population_distinctness.json')
    native={name:read(path,'native_checks.json') for name,path in [('A',a),('B',b),('regression',reg)]}
    if any(v['matched']!=v['total'] for v in native.values()):raise ValueError('native verification incomplete or mismatched')
    suite=ET.parse(a/'tests.xml').getroot().find('testsuite')
    tests=dict(tests=int(suite.attrib['tests']),failures=int(suite.attrib['failures']),errors=int(suite.attrib['errors']))
    if tests['failures'] or tests['errors']:raise ValueError('test suite failed')
    evidence=dict(track_A=sa,track_B=sb,regression=sr,multi_population=sm,simplification_transfer=s2,
        query_audit={k:v for k,v in qa.items() if k!='checks'},native_checks={k:dict(total=v['total'],matched=v['matched']) for k,v in native.items()},
        population_audit=json.loads(audit.read_text()),query_pool_diagnosis=pool_diagnosis,tests=tests,
        population_distinctness=distinctness,milestones=dict(M1='protocol_metadata_coverage_completed',
            M2='verified_simplifier_and_150_fixed_log_jobs_completed',M3='budget_study_completed_DENY_only_no_joint_winner',
            M4='development_transfer_completed_independent_confirmation_unavailable'),
        scope='development only; independent confirmation unavailable',reporting_code_sha256=file_hash(Path(__file__)),
        artifact_hashes={str(p.relative_to(ROOT)):file_hash(p) for p in [a/'manifest.json',a/'summary.json',b/'manifest.json',b/'summary.json',
            b/'query_audit.json',b/'query_pool_diagnosis.json',reg/'summary.json',multi/'manifest.json',multi/'results.json',
            multi/'population_distinctness.json',a2/'manifest.json',a2/'results.json',audit]})
    write_json(ROOT/'docs/evidence/relational_recovery_summary_2026-10-08.json',evidence)
    export_csv(args.output.with_name(args.output.stem+'_A.csv'),sa['cells']);export_csv(args.output.with_name(args.output.stem+'_B.csv'),sb['cells'])
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'outputs/research/.matplotlib-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    metrics=[('recovery','Recovery (%)'),('precision','Precision (%)'),('fpr','FPR (%)'),('jaccard','Jaccard (%)'),('wsc_mean','WSC')]
    tasks=[('eWorkforce','request'),('e-doc','subject'),('e-doc','entity')];fig,axes=plt.subplots(5,3,figsize=(14,13),squeeze=False)
    for col,(family,split) in enumerate(tasks):
        for row,(key,label) in enumerate(metrics):
            ax=axes[row,col]
            for method,color in [('A','#2463a8'),('B','#c35e19')]:
                for strategy,style in [('random','--'),('directed','-')]:
                    cells=sorted([c for c in sb['cells'] if (c['family'],c['split'],c['method'],c['strategy'])==(family,split,method,strategy)],key=lambda c:c['budget'])
                    ax.plot([c['budget'] for c in cells],[c[key]*(1 if key=='wsc_mean' else 100) for c in cells],
                        linestyle=style,color=color,marker='o',markersize=3,label=f'{method} / {strategy}')
            ax.set_xticks([0,50,100,200]);ax.grid(alpha=.2);ax.set_ylabel(label)
            if row==0:ax.set_title(f'{family} / {split}')
            if row==4:ax.set_xlabel('Additional labels per fold')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.961),ncol=4,frameon=False,fontsize=10)
    fig.suptitle('Development validation: shared A/B queries, five overlapping folds',y=.987,fontsize=12)
    fig.tight_layout(rect=(0,0,1,.95));plot=args.output.with_name(args.output.stem+'_budget.png');fig.savefig(plot,dpi=150);plt.close(fig)
    lines=['# Cải thiện recovery và giảm WSC từ log ReBAC — kết quả 08/10/2026',
        '', '**Kết luận:** chưa đạt mục tiêu kép trên từng learner/task. Giữ baseline mặc định. Guard A1 thu hẹp quyền quá mạnh và làm tăng FN; A2 giảm WSC ở một số model mà giữ quyết định graph train. Bổ sung nhãn có thể giảm FP nhưng các phương án phải qua gate recovery/precision/FPR/Jaccard riêng. Không có test độc lập mới đủ điều kiện.',
        '', '## 1. Protocol và phạm vi',
        '', '[Protocol đã khóa](RELATIONAL_RECOVERY_PROTOCOL_2026-10-08.md). A: 150 lượt, hai learner × ba task × năm cấu hình × năm seed. B: 30 lịch query × 4 mức ngân sách × 2 learner = 240 phép đánh giá; model được cập nhật ở cả các batch trung gian. Hồi quy ba miền khác: 150 lượt. Graph và log đã được xem thuộc development; `test_metrics` của runner A là trường kế thừa cho **development validation**, không phải test độc lập.',
        '', 'Cùng grammar, dictionary và budget tìm kiếm. Metadata pre-filter được lưu trực tiếp, không sinh lại theo nhãn đánh giá. Worker có audit chỉ cho graph/train/config và artifact riêng. Audit Python là kiểm tra ranh giới truy cập của dự án, không phải sandbox bảo mật OS.',
        '', '## 2. Tuyến A: log cố định', '', table(sa['cells']),
        '', 'A1 chọn một literal không chứa hằng ID làm giảm quyền nhiều nhất trên graph train, bảo toàn mọi request train kể cả UNKNOWN. So với baseline, eWorkforce A: FP 15→5 nhưng FN 0→9; B: FP 10→5 nhưng FN 0→9. e-doc/subject A: FN 66→100; B: 72→106. Vì vậy A1 và A1+A2 không đạt gate. Đây là bằng chứng rủi ro của heuristic, không phải chứng cứ request bị loại là DENY.',
        '', 'Alias hiện tại tái lập đúng kết quả trước: eWorkforce A/B giảm 5 FP, FN giữ nguyên; e-doc/entity A giảm 1 FP. WSC tăng. A2 riêng: CART/e-doc subject WSC TB 52,8→46,8; entity 46,8→42,0; các confusion count validation giữ nguyên. Hai kết quả cải thiện chất lượng và giảm độ phức tạp được báo riêng; chưa có một cấu hình đạt cả hai.',
        '', 'Mọi phép sửa A2 được nhận đều giảm WSC nghiêm ngặt và có hash tập quyền trước/sau bằng nhau trên toàn Cartesian universe graph train. Type guard được giữ. Bộ rút gọn báo fixed_point hoặc budget_exhausted và chỉ trả policy cuối đã kiểm chứng. Tất cả 15 fold × 10 model có dictionary/matrix khớp; artifact gồm pre_filter_metadata, transformation_trace và coverage_report.',
        '', '### Coverage supervision và FN',
        '', '| Miền/split | Learner | FN partition chưa thấy | FN partition đã thấy | FN subject class vắng train |',
        '|---|---|---|---|---|']
    for c in sa['cells']:
        if c['variant']=='baseline':
            coverage=c['coverage_fn'];lines.append(f'| {c["family"]}/{c["split"]} | {c["method"]} | {coverage["fn_unseen_partition"]} | {coverage["fn_seen_partition"]} | {coverage["fn_absent_subject_class"]} |')
    lines += ['', 'FN do lớp subject vắng là tập con của FN partition chưa thấy, không cộng hai cột này. e-doc/subject seed 5609 thiếu ApplicationAdmin, seed 2609 thiếu Tenant; query giữ đúng endpoint split. Báo cáo từng job liệt kê đầy đủ partition unseen/one_label/two_labels trên Cartesian type/action công khai, gồm cả tổ hợp không có PERMIT chuẩn.',
        '', '### Độ phức tạp riêng từng cấu hình A',
        '', '| Miền/split | Learner/cấu hình | WSC tổng | WSC guard | Rule | Literal | Hằng ID học | Hằng ID guard | Negation |',
        '|---|---|---|---|---|---|---|---|---|']
    for c in sa['cells']:
        complexity=c['complexity'];lines.append(f'| {c["family"]}/{c["split"]} | {c["method"]}/{c["variant"]} | {c["wsc_mean"]:.1f} | '+
            ' | '.join(f'{complexity[k]:.1f}' for k in ['wsc_guard','rules','literals','identity_constants','identity_guard_constants','negated_literals'])+' |')
    lines += ['', 'Các số là trung bình năm fold, không làm tròn số rule thành integer. Bảng CSV B có cùng các cột độ phức tạp theo budget. Literal gồm guard ID nhưng không gồm type declaration `isa`; số type declaration nằm trong report từng model. Hằng ID được đếm theo số lần xuất hiện constant, quan hệ path–path không bị tính thành constant ID.',
        '', '## 3. Tuyến B: ngân sách nhãn',
        '', 'Lựa chọn A đã được khóa bằng hash trước B: baseline cho cả sáu cặp task/learner, vì chưa đạt mục tiêu kép. Pool được chọn từ graph công khai, loại toàn bộ request có nhãn trong corpus và các endpoint heldout. Random lấy đều từ pool; directed luân phiên partition ít bằng chứng và request thuộc hợp dự đoán A/B có vector pre-filter mới, thiếu thì fallback random. Bao gồm các tổ hợp type/action chưa có nhãn; không dùng policy chuẩn để lọc tổ hợp nào “có ích”.',
        '', table(sb['cells'],budget=True),
        '', f'Đã nhận **{qa["query_labels"]} nhãn** trong {qa["timelines"]} lịch query, mỗi lịch 200; các mức 50/100/200 chung tiền tố. Hai learner dùng chung query và nhãn ở **{qa["paired_batch_matrix_checks"]} batch**, không tính cùng nhãn hai lần cho A/B. Kiểm tra budget, trùng, vùng heldout, provenance và tiền tố đều khớp. Không đưa label của subject/resource heldout vào train.',
        '', '| Miền/split | Chiến lược/budget | PERMIT nhận (5 fold) | DENY nhận (5 fold) | Partition bổ sung (tổng fold) | Partition mới (tổng fold) |',
        '|---|---|---|---|---|---|']
    for c in sb['cells']:
        if c['method']=='A':lines.append(f'| {c["family"]}/{c["split"]} | {c["strategy"]}/{c["budget"]} | {c["permits_received"]} | {c["denies_received"]} | {c["partitions_supplemented"]} | {c["new_partitions_seen"]} |')
    lines += ['', '**Giới hạn quyết định của tuyến B:** sau khi khóa mọi model và lựa chọn ngân sách, evaluator mới kiểm tra pool: corpus đã lưu phủ toàn bộ PERMIT nguồn, nên cả 30 pool hợp lệ đều có **0 PERMIT chưa có nhãn**. Thực nhận 6.000 DENY/0 PERMIT. Tuyến B này chỉ kiểm tra bổ sung supervision âm, không kiểm tra khả năng thu thêm PERMIT cho partition thiếu. Không dùng chẩn đoán truth sau khóa này để chọn query hay chạy lại sampling. Các tổng partition cộng theo fold, không gọi là số partition độc lập. Partition vắng subject class tiếp tục được ghi missing_supervision; không query ApplicationAdmin heldout để sửa task.',
        '', f'![Đường ngân sách–chất lượng–WSC]({plot.name})',
        '', 'Lựa chọn ngân sách chỉ dùng các mức đã định trước và validation; không dùng test chọn lại. Các lựa chọn khóa:', '']
    for c in sb['locked_budget_choices']:lines.append(f'- {c["family"]}/{c["split"]}/{c["method"]}: {c["strategy"]}, budget={c["budget"]}, mục tiêu kép={c["dual_goal"]}.')
    lines += ['', '## 4. Nhiều population train và ID không trùng',
        '', 'So một population train (replica 0) với hai (replica 0+1), đánh giá riêng replica 2. Cả ba là dữ liệu đã xem; đây là development population transfer, không thay thế subject-heldout trong một graph. Nhãn train lấy từ các log đã lưu, không từ toàn ACL. Namespace theo type, chỉ đổi ID và reference, giữ primitive. Target có ID subject/resource không trùng train, và graph tác giả có topology/thuộc tính khác; namespace không được diễn giải thành một population mới.',
        '', 'Fingerprint bỏ tên ID nhưng giữ type, primitive và bậc reference khác nhau ở cả ba population của mỗi miền: chứng minh chúng không chỉ khác bởi đổi tên ID. Kích thước được báo riêng:',
        '', '| Miền | Replica | Node | Subject | Resource | Universe | Vai trò development |', '|---|---|---|---|---|---|---|']
    for check in distinctness:
        for p in check['populations']:lines.append(f'| {check["family"]} | {p["replica"]} | {p["nodes"]} | {p["subjects"]} | {p["resources"]} | {p["universe"]} | '+('train' if p['replica']<2 else 'evaluation')+' |')
    lines += ['', '| Miền | Population train | Learner | TP/FP/TN/FN toàn U | Recovery % | Precision % | FPR % | Jaccard % | WSC train |',
        '|---|---|---|---|---|---|---|---|---|']
    for r in sm:
        c=r['full_universe'];lines.append(f'| {r["family"]} | {r["train_populations"]} | {r["method"]} | '+
            '/'.join(str(c[k]) for k in ['tp','fp','tn','fn'])+' | '+' | '.join(percent(c[k]) for k in ['recovery','precision','fpr','jaccard'])+f' | {r["training_complexity"]["wsc"]} |')
    lines += ['', 'eWorkforce: hai population train cải thiện cả recovery và precision trên graph đích này, nhưng WSC tăng. e-doc: B cải thiện recovery; A giảm recovery (FN 26→35) dù FP giảm. Precision toàn U vẫn thấp; không gọi recovery cao riêng lẻ là khôi phục tốt. Hai ApplicationAdmin train được báo qua subject_class_counts; không trộn kết quả này với lớp Admin vắng train trong heldout.',
        '', '## 5. Rút gọn A2 rồi chuyển population',
        '', 'Tám policy nguồn ở thí nghiệm trên được rút gọn trước khi mở truth đích, giữ đúng quyền trên graph nguồn. Sau chuyển population, cả tám có **0 quyền thêm và 0 quyền mất** so với baseline trên graph đích development này. Đây là kết quả hữu hạn, không chứng minh tương đương trên mọi graph.',
        '', '| Miền | Population train | Learner | WSC trước → sau | Quyền đích thêm/mất |', '|---|---|---|---|---|']
    for r in s2:lines.append(f'| {r["family"]} | {r["train_populations"]} | {r["method"]} | {r["training_complexity_before"]["wsc"]} → {r["training_complexity_after"]["wsc"]} | {r["target_grants_added"]}/{r["target_grants_removed"]} |')
    lines += ['', '## 6. Hồi quy và kiểm chứng', '', table(sr['cells']),
        '', 'Hồi quy chạy sau shortlist chất lượng: alias không làm xấu các chỉ số pooled ở ba miền còn lại. A1 có cải thiện ở healthcare/project-management nhưng không được lấy bù cho suy giảm eWorkforce/e-doc. Baseline mặc định được giữ.',
        '', f'Native Java khớp toàn U của policy xuất: A **{native["A"]["matched"]}/{native["A"]["total"]}**, B **{native["B"]["matched"]}/{native["B"]["total"]}**, hồi quy **{native["regression"]["matched"]}/{native["regression"]["total"]}**. Ngoài ra 6 reference sau namespace, 8 policy học multi-population và 8 policy A2 transfer đều khớp. Kiểm chứng native tách biệt với độ khớp reference policy.',
        '', f'Full suite **{tests["tests"]} passed**. Kiểm tra bao gồm guard/UNKNOWN, constant PERMIT-only, lựa chọn thu hẹp lớn nhất, overlap/multi-action, inheritance, quan hệ rỗng/phủ định, merge giá trị, budget rút gọn, supervision và query budget/trùng/heldout; dịch vụ nhãn chỉ trả request được yêu cầu và từ chối graph không đúng nguồn. Có regression native cho conjunction Boolean với nhiều giá trị và WSC của các điều kiện đơn. JUnit được lưu cùng campaign A; các cảnh báo matplotlib/pyparsing đã tồn tại.',
        '', '## 7. Xác nhận độc lập chưa đủ dữ liệu',
        '', 'Audit lịch sử: **30/30 graph eWorkforce và 25/25 graph e-doc** có receipt kiểm chứng graph/reference/native từ trước. Không chứng minh được chúng chưa từng được xem hoặc dùng chọn cấu hình. Theo quy tắc fail-closed, **0 population đủ điều kiện chứng nhận untouched**; mục tiêu 2 train + 1 validation + 5 test mỗi miền chưa thực hiện. Không đổi tên replica/ID để gọi thành test mới. Không suy ra mọi graph đã train một miner; audit loại vì lịch sử kết quả đã có và thiếu ledger chứng minh chưa dùng.',
        '', 'Kết luận áp dụng giới hạn ở benchmark sạch, graph tĩnh và schema/grammar hiện tại. Chưa xác nhận independent test, population IID, log thực/nhiễu hoặc schema mới. Giữ baseline; bộ guard/rút gọn và runner bổ sung nhãn là tùy chọn có artifact kiểm tra, không promote từ kết quả development này.',
        '', '## 8. Truy xuất và tái chạy',
        '', '- [Evidence snapshot](evidence/relational_recovery_summary_2026-10-08.json), bảng CSV A/B và ảnh đường ngân sách nằm cạnh báo cáo.',
        '- [Tuyến A](../outputs/research/relational_recovery_A_2026-10-08_v2/manifest.json), [B](../outputs/research/relational_recovery_B_2026-10-08_v3/manifest.json), [query audit](../outputs/research/relational_recovery_B_2026-10-08_v3/query_audit.json).',
        '- [Multi-population](../outputs/research/relational_recovery_multi_population_2026-10-08_v3/manifest.json), [A2 transfer](../outputs/research/relational_recovery_A2_transfer_2026-10-08_v2/manifest.json), [audit population](../outputs/research/relational_recovery_population_audit_2026-10-08.json).',
        '- B/v1 dừng do adapter LogEvent/Observation; multi-population/v1 dừng do schema log cũ. B/v2 có 238/240 native checks khớp: hai policy gộp `contains {false, true}` gặp native Boolean CONTAINS chỉ kiểm tra phần tử đầu. Đã sửa canonical rule để giữ conjunction bằng hai condition đơn và tính đúng WSC thực xuất; không sửa Java hoặc truth. Chạy lại A/B/hồi quy/multi-population/A2 với source hash mới, giữ nguyên thiết kế và gate. Kết quả chính dùng A/v2, B/v3, regression/v2, multi/v3, A2-transfer/v2. Receipt preparation_issue/native_validation_issue và frozen_source bảo toàn các lần cũ; không trộn các phiên bản thuật toán.',
        '- Sinh lại báo cáo bằng `experiments/report_relational_recovery.py`. Các runner yêu cầu thư mục output mới và khóa source/hash trước thực thi; không reuse model khi thuật toán thay đổi.',
        '', 'Mỗi bảng đánh giá chất lượng phải đọc cùng WSC tổng, guard, số rule/literal/hằng ID/negation trong evidence. `isa` có chi phí 0 theo WSC ORAL2 đã chốt; ID clamp của exact type được tính vào chỉ số chính.']
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text('\n'.join(lines)+'\n')
    print(str(args.output))


if __name__=='__main__':main()
