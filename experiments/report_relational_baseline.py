"""Produce a source-linked baseline report, CSV tables and descriptive figures."""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
import csv
import json
import os
from pathlib import Path
import statistics
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.research.log_adapter import load_catalogue,file_hash


def fmt(value,percent=False,digits=2):
    return '—' if value is None else f'{value*(100 if percent else 1):.{digits}f}'


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('campaign',type=Path)
    ap.add_argument('--summary',type=Path,required=True)
    ap.add_argument('--runtime',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--previous',type=Path,default=ROOT/'outputs/research/relational_log_ab_2026-10-08_eval_v2')
    args=ap.parse_args();campaign=args.campaign.resolve();output=args.output.resolve()
    summary=json.loads(args.summary.read_text());runtime=json.loads((args.runtime/'summary.json').read_text())
    measurements=json.loads((args.runtime/'measurements.json').read_text())
    runtime_manifest=json.loads((args.runtime/'manifest.json').read_text())
    manifest=json.loads((campaign/'manifest.json').read_text());rows=json.loads((campaign/'results.json').read_text())
    cells={(c['family'],c['split'],c['arm']):c for c in summary['cells']}
    times={(c['family'],c['split'],c['arm']):c for c in runtime['cells']}
    mean=lambda c,k:c[k]['mean']
    families=[d['family'] for d in manifest['datasets']]
    output.parent.mkdir(parents=True,exist_ok=True)
    # Rows remain distinct runs; downstream readers must not treat repeated folds as independent populations.
    csv_path=output.with_suffix('.csv');fields=['family','split','seed','arm','status','learner_status',
        'tp','fp','tn','fn','permits','denies','recall','precision','fpr','f1','balanced_accuracy',
        'wsc','wsc_guard','rules','feature_seconds','learning_seconds','total_seconds','export_seconds','export_verify_seconds','peak_rss_bytes']
    with csv_path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for row in sorted(rows,key=lambda r:r['key']):
            item={k:row[k] for k in ['family','split','seed','arm','status']}
            if row['status']=='completed':
                item.update({k:row['test_metrics'][k] for k in fields if k in row['test_metrics']})
                item.update({k:row['learning'][k] for k in fields if k in row['learning'] and k not in item})
                item['learner_status']=row['learning']['status'];item['peak_rss_bytes']=row['process']['peak_rss_bytes']
            writer.writerow(item)
    runtime_csv=output.with_name(output.stem+'_runtime.csv')
    runtime_fields=['family','split','arm','repetition','warmup','status','end_to_end_seconds','peak_rss_bytes',
        'load_prepare_seconds','feature_seconds','learning_seconds','postprocess_train_check_seconds',
        'total_seconds','export_seconds','export_verify_seconds','worker_seconds','policy_matches_baseline']
    with runtime_csv.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=runtime_fields);writer.writeheader()
        for row in measurements:
            item={k:row[k] for k in runtime_fields if k in row}
            item.update({k:v for k,v in row.get('timings',{}).items() if k in runtime_fields})
            writer.writerow(item)
    # Verify repeated baseline predictions against the previous artifacts, not only their rounded means.
    reproduction=[]
    if (args.previous/'results.json').exists():
        previous={r['key']:r for r in json.loads((args.previous/'results.json').read_text())}
        for row in rows:
            old=previous.get(row['key'])
            if old and old['status']==row['status']=='completed':
                policy=Path(row['worker']).parent/'learned/policy.json'
                old_policy=Path(old['worker']).parent/'learned/policy.json'
                reproduction.append(dict(key=row['key'],policy_matched=file_hash(policy)==file_hash(old_policy),
                    counts_matched=all(old['test_metrics'][k]==row['test_metrics'][k] for k in ['tp','fp','tn','fn']),
                    wsc_matched=old['learning']['wsc']==row['learning']['wsc']))
    reproduction_path=campaign/'baseline_reproduction.json'
    reproduction_path.write_text(json.dumps(dict(checks=reproduction,total=len(reproduction),
        matched=sum(all(r[k] for k in ['policy_matched','counts_matched','wsc_matched']) for r in reproduction)),indent=2)+'\n')
    error_counts=Counter();error_examples=[]
    graphs={f:load_catalogue(next(j['graph'] for j in manifest['jobs'] if j['family']==f)) for f in families}
    for row in rows:
        if row['status']!='completed' or row['arm'] not in {'A_all','B_all'}:continue
        graph=graphs[row['family']]
        classes={tuple(p['partition']):p for p in row['learning']['partitions']}
        for error in json.loads((Path(row['worker']).parent/'errors.json').read_text()):
            s,r,a=error['permission'];key=(graph.users[s]['__type__'],graph.resources[r]['__type__'],a)
            p=classes.get(key)
            supervision='unseen_partition' if p is None else ('single_class' if p['single_class'] else 'mixed_class')
            kind='FP' if error['predicted']=='PERMIT' else 'FN'
            error_counts[(row['family'],row['split'],row['arm'],kind,supervision)]+=1
            error_examples.append(dict(family=row['family'],split=row['split'],arm=row['arm'],seed=row['seed'],
                partition=key,error=kind,supervision=supervision,**error))
    (campaign/'error_ledger.json').write_text(json.dumps(dict(
        counts=[dict(family=k[0],split=k[1],arm=k[2],error=k[3],supervision=k[4],count=v) for k,v in sorted(error_counts.items())],
        examples=error_examples,scope='observed error context; supervision flags are not causal diagnoses'),indent=2)+'\n')
    lines=['# Baseline khai phá relational: recovery, WSC và thời gian',
        '', 'Ngày: 08/10/2026. Trạng thái: **đã chạy thực nghiệm baseline**.', '',
        f"Campaign có **{summary['run']['completed']}/{summary['run']['jobs']} lượt hoàn thành** trên năm miền, "
        'năm split seed, bốn kiểu chia dữ liệu và sáu arm. Cấu hình được giữ cố định; không tuning theo kết quả test.', '',
        '## 1. Phạm vi bằng chứng', '',
        'Đã học được các rule ReBAC và đánh giá khả năng khôi phục quyết định cấp quyền trên log test. '
        'Chưa kiểm chứng mức tương đương ngữ nghĩa với chính sách ReBAC gốc trên toàn bộ không gian request, '
        'hoặc khả năng áp dụng sang population mới.', '',
        'Phát biểu trên giới hạn ở campaign baseline này. Vòng tiếp theo đã phân tích 441 lượt lỗi, '
        'chạy 90 lượt validation và pilot 32 phép chấm trên tám graph khác; xem '
        '[báo cáo phân tích và xác nhận](RELATIONAL_ERROR_ANALYSIS_AND_VALIDATION_2026-10-08.md). '
        'Pilot không đạt exact semantic equivalence và còn giới hạn ID trùng giữa các replica.', '',
        'Các kết quả test đã xem được chuyển thành dữ liệu phát triển cho phân tích lỗi và thiết kế biến thể. '
        'Chọn cải tiến bằng recovery cùng precision/FPR trên validation; WSC và thời gian chỉ chọn giữa các phương án '
        'đạt chất lượng tương đương. Xác nhận tổng quát hóa cần population/log mới và test giữ riêng.', '',
        'Dữ liệu là saved log mô phỏng đã có: một population/miền, graph đầy đủ công khai khi học. '
        'Các split seeds dùng lại cùng corpus; đây là baseline mở rộng và kiểm tra hồi quy, '
        'chưa phải xác nhận trên population/log độc lập hoặc graph mới. Learner không đọc test log, policy gốc hoặc ACL đầy đủ. '
        'Không coi request chưa quan sát là DENY. Candidate vẫn pending review.', '',
        f"Hash implementation: `{summary['implementation_sha256']}`. Mã nguồn làm việc đã lưu trong `{campaign}/frozen_source/`.", '',
        '## 2. Baseline và protocol', '',
        '| Arm | Vai trò |', '|---|---|',
        '| A_all | CART trên unary paths và relational constraints; nhánh chính |',
        '| B_all | Beam search trên cùng ma trận với A_all; đối chứng |',
        '| A_unary | Chỉ thuộc tính primitive ngay trên subject/resource |',
        '| A_unary_paths | Điều kiện một phía, cho phép path; không cross-object constraints |',
        '| A_relational / B_relational | Chỉ cross-object constraints |', '',
        'Request split: 80/20 theo type/action/label; singleton giữ ở train. Subject/resource split: '
        '20% endpoint được giữ khỏi nhãn train, endpoint kia không hạn chế. Entity split: 20% subject và resource, '
        'train chỉ có cả hai endpoint không giữ, test chỉ có cả hai endpoint giữ; vùng một endpoint giữ bị loại. '
        'Tất cả graph vẫn được biết trước. Seeds: '+', '.join(map(str,sorted({r['seed'] for r in rows})))+'.', '',
        'Recovery = TP/(TP+FN) trên PERMIT log test; FPR = FP/(FP+TN). Mẫu số bằng 0 ghi null/“—”. '
        'WSC tổng tính cả guard ID và negation. Mỗi ô chất lượng dưới đây là mean qua năm split seeds; '
        'SD/min và số lượt xác định có trong JSON. Không có khoảng tin cậy độc lập population từ dữ liệu này.', '']
    data_table=['| Miền | Nodes | Subject / resource | Request distinct | PERMIT / DENY |',
                '|---|---:|---:|---:|---:|']
    for dataset in manifest['datasets']:
        graph=graphs[dataset['family']]
        data_table.append(f"| {dataset['family']} | {len(graph.nodes)} | {len(graph.users)} / {len(graph.resources)} | "
                          f"{dataset['unique_requests']} | {dataset['labels'].get('PERMIT',0)} / {dataset['labels'].get('DENY',0)} |")
    index=lines.index('## 2. Baseline và protocol')
    lines[index:index]=data_table+['']
    for split in ['request','subject','resource','entity']:
        lines += [f'## Chất lượng: {split} split','',
            '| Miền | Recovery % A/B | Precision % A/B | FPR % A/B | WSC A/B | PERMIT/DENY test TB |',
            '|---|---:|---:|---:|---:|---:|']
        for family in families:
            a=cells[(family,split,'A_all')];b=cells[(family,split,'B_all')]
            pair=lambda k,percent=False:f'{fmt(mean(a,k),percent)} / {fmt(mean(b,k),percent)}'
            lines.append(f'| {family} | {pair("recall",True)} | {pair("precision",True)} | {pair("fpr",True)} | {pair("wsc")} | '
                         f'{fmt(mean(a,"permits"),digits=1)} / {fmt(mean(a,"denies"),digits=1)} |')
        lines.append('')
    lines += ['## 3. Đóng góp feature và baseline đơn giản','',
        '| Miền / request split | A primitive F1 | A unary paths F1 | A all F1 | B all F1 | A relational F1 | B relational F1 | Permit-all F1 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for family in families:
        values=[fmt(mean(cells[(family,'request',arm)],'f1'),digits=4) for arm in
                ['A_unary','A_unary_paths','A_all','B_all','A_relational','B_relational']]
        diag=cells[(family,'request','A_all')]['diagnostic_baselines']['permit_all']['f1']['mean']
        lines.append('| '+family+' | '+' | '.join(values+[fmt(diag,digits=4)])+' |')
    lines += ['', 'Permit-all và deny-all là mốc chẩn đoán, không phải policy ReBAC được khai phá; '
        'không gán WSC cho chúng. Observed-PERMIT-only trả DENY cho request chưa thấy, '
        'nên recovery test bằng 0 khi split không trùng request; các chỉ số này cũng được lưu trong JSON. '
        'Permit-all có thể có F1 cao khi log lệch về PERMIT, nhưng FPR=100% ở test có DENY.', '',
        '## 4. Thời gian tuần tự độc lập','',
        f"Đã chạy {runtime['completed']}/{runtime['attempted']} subprocess runtime: {runtime['warmup']} warm-up "
        f"không tính và {runtime['measured']} lượt đo. Mỗi cell có 10 repetition ở seed 1103, request/entity split. "
        'A/B chạy theo thứ tự xáo trộn, một job tại một thời điểm, thread thư viện giới hạn bằng 1. '
        'Mỗi lần mở Python mới; filesystem cache của OS không bị xóa. Repetition đo biến động time, không tăng số mẫu chất lượng độc lập.', '',
        f"CPU: {runtime_manifest['hardware']['cpu']}; OS: {runtime_manifest['hardware']['platform']}. Interpreter và thread limits lưu trong runtime manifest.", '',
        '| Miền / split | Fit median s A/B | Learn median s A/B | Export+verify median s A/B | End-to-end median s A/B | Peak RSS MiB median A/B |',
        '|---|---:|---:|---:|---:|---:|']
    for split in ['request','entity']:
        for family in families:
            a=times[(family,split,'A_all')];b=times[(family,split,'B_all')]
            pair=lambda k:f'{fmt(a[k]["median"],digits=3)} / {fmt(b[k]["median"],digits=3)}'
            # Median of component sums is obtained from raw repetitions below.
            exp=[]
            for arm in ['A_all','B_all']:
                vals=[r['timings']['export_seconds']+r['timings']['export_verify_seconds'] for r in measurements
                      if r['family']==family and r['split']==split and r['arm']==arm and not r['warmup'] and r['status']=='completed']
                exp.append(fmt(statistics.median(vals) if vals else None,digits=3))
            rss=' / '.join(fmt(c['peak_rss_bytes']['median']/1024**2 if c['peak_rss_bytes']['median'] is not None else None,digits=1) for c in [a,b])
            lines.append(f'| {family} / {split} | {pair("total_seconds")} | {pair("learning_seconds")} | {" / ".join(exp)} | {pair("end_to_end_seconds")} | {rss} |')
    lines += ['', 'Fit gồm input normalization, feature generation, học và kiểm tra train; '
        'export/kiểm tra export đo riêng. End-to-end gồm process startup và ghi artifact, '
        'không gồm đánh giá test hoặc Java. Parent theo dõi process mỗi 50 ms nên wall time có độ phân giải tương ứng. '
        'Không dùng fit trong campaign tám process để kết luận tốc độ.', '', '## 5. Kiểm chứng và lỗi','',
        f"- A/B dictionary/matrix checks: {sum(c['matched'] for c in summary['run']['matrix_checks'])}/{len(summary['run']['matrix_checks'])} khớp.",
        f"- Native Java learned-export checks: {summary['native_checks']['matched']}/{summary['native_checks']['total']} khớp; đây là kiểm chứng evaluator/export, không phải đúng với policy chuẩn.",
        f"- Baseline cũ: {sum(all(r[k] for k in ['policy_matched','counts_matched','wsc_matched']) for r in reproduction)}/{len(reproduction)} lượt có cùng policy hash, confusion counts và WSC.",
        f"- Process failures: {len(summary['failures'])}; runtime failures: {len(runtime['failures'])}.",
        f"- Learner status theo arm: `{json.dumps({arm:v['training_status'] for arm,v in summary['arms'].items()},ensure_ascii=False)}`.", '',
        'Các lượt incomplete của ablation vẫn được giữ; process hoàn thành không có nghĩa learner phủ hết PERMIT train. '
        'Error ledger ghi FP/FN cùng rule kích hoạt và partition one-class/mixed/unseen. Các cờ này mô tả bối cảnh lỗi, chưa chứng minh nguyên nhân.', '',
        '## 6. Nhận định từ baseline','']
    if (campaign/'tests.xml').exists():
        import xml.etree.ElementTree as ET
        suites=ET.parse(campaign/'tests.xml').findall('.//testsuite')
        totals={k:sum(int(s.get(k,0)) for s in suites) for k in ['tests','failures','errors','skipped']}
        passed=totals['tests']-totals['failures']-totals['errors']-totals['skipped']
        index=lines.index('## 6. Nhận định từ baseline')
        lines[index:index]=[f"Bộ kiểm thử: **{passed} passed**, {totals['failures']} failures, {totals['errors']} errors; JUnit lưu tại `{campaign}/tests.xml`.",'']
    for family in ['eWorkforce','e-doc']:
        a=cells[(family,'entity','A_all')];b=cells[(family,'entity','B_all')]
        lines.append(f'- {family} entity split: recovery A/B = {fmt(mean(a,"recall"),True)}% / {fmt(mean(b,"recall"),True)}%; '
                     f'SD = {fmt(a["recall"]["sd"],True)} / {fmt(b["recall"]["sd"],True)} điểm phần trăm; '
                     f'FPR có mẫu số hợp lệ ở {a["fpr"]["n"]}/5 seed. Cần đọc cùng số test DENY và không suy độ an toàn từ recovery.')
    lines += ['- Giữ A_all làm nhánh chính và B_all làm đối chứng. WSC thấp hơn chỉ có ý nghĩa khi chất lượng tương đương; '
        'baseline này không chọn lại cấu hình hoặc learner theo test.',
        '- eWorkforce request split: recovery A/B đều khoảng 99,43%, nhưng FPR = 13,64% / 9,09%. '
        'F1 cao cần được đọc cùng lỗi cấp quyền trên DENY.',
        '- e-doc subject split: recovery A/B = 88,19% / 87,25%, so với resource split = 98,59% / 96,19%. '
        'Đây là tín hiệu ưu tiên kiểm tra dependence on subject evidence; chưa chứng minh nguyên nhân là ID hoặc alias.',
        '- Ở các lượt timing cố định, A có median fit thấp hơn B ở năm miền, cả request/entity split. '
        'Chi phí feature chiếm phần lớn fit ở nhiều cell; kết quả không suy rộng thành speedup ở quy mô chưa đo.',
        '- Thứ tự tiếp theo: phân tích FP eWorkforce trước, FN subject/entity của e-doc sau; kiểm tra giả thuyết '
        'bằng ví dụ cụ thể; thử từng thay đổi nhỏ trên validation; cuối cùng xác nhận bằng population/log độc lập. '
        'Benchmark ReBAC mới có thể dùng policy ReBAC chuẩn để sinh nhãn và chấm trong evaluator biệt lập; '
        'learner chỉ nhận train log và graph được phép.', '',
        '## 7. Artifact và tái lập','',
        f'- Campaign/raw artifacts: `{campaign}`.',
        f'- JSON summary: `{args.summary.resolve()}`; bảng từng lượt: `{csv_path}`.',
        f'- Timing measurements: `{args.runtime.resolve()}`.',
        f'- Timing CSV: `{runtime_csv}`.',
        f'- Error ledger: `{campaign}/error_ledger.json`.',
        f'- Reproduction checks: `{reproduction_path}`.', '',
        '```sh',
        '.research-venv/bin/python experiments/run_relational_log_ab.py --output outputs/research/NEW_BASELINE --splits request subject resource entity --arms A_all B_all A_unary A_unary_paths A_relational B_relational --workers 8',
        '.research-venv/bin/python experiments/verify_relational_log_ab.py outputs/research/NEW_BASELINE --seed 1103 --workers 3',
        '.research-venv/bin/python experiments/summarize_relational_log_ab.py outputs/research/NEW_BASELINE --output docs/evidence/NEW_SUMMARY.json',
        '.research-venv/bin/python experiments/benchmark_relational_log_runtime.py outputs/research/NEW_BASELINE --output outputs/research/NEW_RUNTIME --repetitions 10',
        '.research-venv/bin/python experiments/report_relational_baseline.py outputs/research/NEW_BASELINE --summary docs/evidence/NEW_SUMMARY.json --runtime outputs/research/NEW_RUNTIME --output docs/NEW_REPORT.md',
        '```', '', '## 8. Nguồn phương pháp','',
        'Object graph và path expressions tham khảo Bui, Stoller, Li, '
        '[SACMAT 2017](https://www3.cs.stonybrook.edu/~stoller/papers/sacmat2017.pdf). '
        'A kế thừa pipeline feature → tree → permit paths; WSC/negation đối chiếu '
        '[Bui & Stoller, SACMAT 2020](https://www3.cs.stonybrook.edu/~stoller/papers/sacmat2020.pdf). '
        'B tham khảo nguyên lý covering trong [Bui, Stoller, Li](https://arxiv.org/abs/1708.04749). '
        'Học từ operation log là related work của [Xu & Stoller](https://arxiv.org/abs/1403.5715). '
        'A/B là biến thể dự án; split, instrumentation và các số liệu trong báo cáo là kết quả dự án, không phải tái lập nguyên bản bài báo.', '']
    output.write_text('\n'.join(lines)+'\n')
    # Publication-style standalone figures using only recorded measurements.
    os.environ.setdefault('MPLCONFIGDIR',str(campaign/'plot_cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    matrix=np.array([[mean(cells[(f,s,a)],'recall')*100 for s in ['request','subject','resource','entity']
                     for a in ['A_all','B_all']] for f in families])
    fig,ax=plt.subplots(figsize=(11,4.2));im=ax.imshow(matrix,vmin=70,vmax=100,cmap='YlGnBu')
    ax.set_yticks(range(len(families)),families)
    ax.set_xticks(range(8),[s+'\n'+a for s in ['request','subject','resource','entity'] for a in ['A','B']])
    for (i,j),v in np.ndenumerate(matrix):ax.text(j,i,f'{v:.2f}',ha='center',va='center',color='white' if v>93 else 'black',fontsize=9)
    ax.set_title('PERMIT recovery on held-out labelled logs (%)\nMean of 5 split seeds; one known graph per domain')
    fig.colorbar(im,ax=ax,label='Recovery (%)');fig.tight_layout()
    recovery_plot=output.with_name(output.stem+'_recovery.png');fig.savefig(recovery_plot,dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.4),sharex=True)
    for ax,split in zip(axes,['request','entity']):
        y=np.arange(len(families))
        for arm,offset,color in [('A_all',-.18,'#2463a6'),('B_all',.18,'#d27928')]:
            vals=[times[(f,split,arm)]['total_seconds']['median'] for f in families]
            lower=[v-times[(f,split,arm)]['total_seconds']['q1'] for f,v in zip(families,vals)]
            upper=[times[(f,split,arm)]['total_seconds']['q3']-v for f,v in zip(families,vals)]
            ax.barh(y+offset,vals,height=.34,label=arm[0],color=color,xerr=[lower,upper],capsize=2)
        ax.set_yticks(y,families);ax.invert_yaxis();ax.set_xlabel('Serial fit time median (seconds)')
        ax.set_title(split+' split — 10 measured repetitions');ax.legend();ax.grid(axis='x',alpha=.2)
    fig.suptitle('Serial runtime; fresh process, fixed seed 1103; bars = median, whiskers = IQR');fig.tight_layout()
    runtime_plot=output.with_name(output.stem+'_runtime.png');fig.savefig(runtime_plot,dpi=180);plt.close(fig)
    with output.open('a') as stream:
        stream.write('\n## Hình kết quả\n\n'+f'![Recovery]({recovery_plot.name})\n\n![Runtime]({runtime_plot.name})\n')
    print(json.dumps(dict(report=str(output),csv=str(csv_path),runtime_csv=str(runtime_csv),plots=[str(recovery_plot),str(runtime_plot)],
        reproduction_checks=len(reproduction)),ensure_ascii=False))


if __name__=='__main__':main()
