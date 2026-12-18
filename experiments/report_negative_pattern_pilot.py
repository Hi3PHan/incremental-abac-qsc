"""Post-lock audit, paired descriptive analysis and report; never selects models."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.run_negative_pattern_pilot import OUT,source_hash
from src.research.log_adapter import file_hash,load_catalogue,read_log
from src.research.generalization_protocol import stats
from src.research.population_generator_v1 import write_json


def read(name):return json.loads((OUT/name).read_text())


def audit():
    protocol=read('protocol.lock.json');models=read('models.lock.json');rows=read('results.json');entries=read('holdout_manifest.lock.json')
    if source_hash()!=protocol['source_sha256']:raise ValueError('source changed after freeze')
    for m in models:
        for key in ['policy','report','train_log']:
            if file_hash(m[key])!=m[key+'_sha256']:raise ValueError('model input/output changed')
    fingerprints=defaultdict(set);graph_hashes=defaultdict(set)
    for entry in entries:
        folder=OUT/'fresh_test'/entry['id']
        for name,digest in entry['artifacts'].items():
            if file_hash(folder/name)!=digest:raise ValueError('target changed')
        dist=json.loads((folder/'distribution.json').read_text());family=entry['family']
        fingerprints[family].add(dist['id_invariant_fingerprint']);graph_hashes[family].add(entry['artifacts']['graph.json'])
    if any(len(fingerprints[f])!=3 or len(graph_hashes[f])!=3 for f in protocol['families']):raise ValueError('targets duplicate')
    query_audits=[];initial_cache={};pool_cache={};oracle_calls=0
    for config in read('jobs.lock.json'):
        spec=json.loads(Path(config).read_text());folder=Path(spec['output'])
        for key in ['graph','train','pool','truth']:
            if file_hash(spec[key])!=spec[key+'_sha256']:raise ValueError('source input changed')
        initial={o.permission for o in read_log(spec['train'])};pool=set(map(tuple,json.loads(Path(spec['pool']).read_text())))
        if initial&pool:raise ValueError('source initial/pool overlap')
        trace=json.loads((folder/'queries.json').read_text());requests=[tuple(t['request']) for t in trace]
        if len(requests)!=len(set(requests)):raise ValueError('duplicate query')
        if len(requests)!=200 or initial&set(requests) or not set(requests)<=pool:raise ValueError('invalid query domain')
        for b in [50,100,150,200]:
            stage=folder/f'budget_{b:03d}';cfg=json.loads((stage/'oracle_config.json').read_text())
            answers=json.loads((stage/'oracle/labels.json').read_text());audit=json.loads((stage/'oracle/access_audit.json').read_text())
            expected=[r for r in trace if r['budget']==b]
            if answers!=[dict(request=r['request'],label=r['label']) for r in expected]:raise ValueError('trace/answers differ')
            if cfg['requests']!=[a['request'] for a in answers] or audit['blocked_reads']:raise ValueError('oracle boundary failed')
            oracle_calls+=1
        query_audits.append(dict(family=spec['family'],seed=spec['seed'],strategy=spec['strategy'],queries=200,
            labels=dict(Counter(t['label'] for t in trace)),unique=True,initial_disjoint=True,in_pool=True))
    error_totals=Counter()
    keynames=['family','scenario','seed','method','strategy','budget','population']
    for error in read('error_partitions.json'):error_totals[tuple(error[k] for k in keynames)+(error['error'],)]+=error['count']
    for r in rows:
        if r['scope']=='universe':
            key=tuple(r[k] for k in keynames)
            if error_totals[key+('fp',)]!=r['fp'] or error_totals[key+('fn',)]!=r['fn']:raise ValueError('error ledger mismatch')
        if r['tp']+r['fp']+r['tn']+r['fn']!=r['universe']:raise ValueError('confusion matrix mismatch')
    frozen=OUT/'frozen_source'
    from experiments.run_negative_pattern_pilot import source_files
    if any(p.read_bytes()!=(frozen/p.relative_to(ROOT)).read_bytes() for p in source_files()):raise ValueError('frozen source differs')
    matched=read('matched_input_audit.json')
    if not all(m['matched'] for m in matched):raise ValueError('input mismatch')
    processes=[json.loads(Path(config).parent.joinpath(json.loads(Path(config).read_text())['strategy']+'_process/process.json').read_text()) for config in read('jobs.lock.json')]
    if not all(p['status']=='completed' for p in processes):raise ValueError('worker incomplete')
    report=dict(models=len(models),fresh_populations=len(entries),distinct_id_invariant_populations=True,
        evaluation_rows=len(rows),query_timelines=len(query_audits),query_count=sum(q['queries'] for q in query_audits),
        oracle_calls=oracle_calls,forbidden_reads=0,matched_control_checks=len(matched),model_input_hashes_matched=True,
        source_sha256=source_hash(),frozen_source_matched=True,confusion_matrices_and_error_ledgers_matched=True,
        native_components=len(read('native_checks.json')),native_compositions=len(read('deny_effects.json')),
        native_all_matched=all(n['matched'] for n in read('native_checks.json')) and all(n['native_combined_matched'] for n in read('deny_effects.json')),
        worker_wall_seconds=stats([p['wall_seconds'] for p in processes]),worker_peak_rss_bytes=stats([p['peak_rss_bytes'] for p in processes]))
    write_json(OUT/'final_integrity_audit.json',report)
    return report,query_audits


def pct(value):return 'NA' if value is None else f'{100*value:.2f}'
def cell(record,key):
    s=record[key];return f"{pct(s['mean'])} ± {pct(s['sd'])}"


def make_plot(summary):
    import os
    os.environ.setdefault('MPLCONFIGDIR',str(OUT/'plot_cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    fig,axes=plt.subplots(2,2,figsize=(11,7),sharey=True)
    methods=['A','B','Patterns_P','Patterns_PD'];labels=['CART','Beam','Patterns P','Patterns P+D']
    styles=[('none',0,'No queries','#777777'),('random',200,'Random 200','#2368ac'),('challenge',200,'Challenge 200','#c75b19')]
    for col,family in enumerate(['eWorkforce','e-doc']):
        for row,metric in enumerate(['precision','recall']):
            ax=axes[row,col]
            for strategy,budget,label,color in styles:
                selected=[next(s for s in summary if s['family']==family and s['method']==m and s['strategy']==strategy and s['budget']==budget and s['scope']=='universe' and s['population'].endswith('_standard')) for m in methods]
                ax.errorbar(np.arange(4),[100*s[metric]['mean'] for s in selected],yerr=[100*(s[metric]['sd'] or 0) for s in selected],fmt='o-',capsize=3,label=label,color=color,linewidth=1.3)
            ax.axhline(90,color='#9c2727',linestyle='--',alpha=.6,linewidth=1)
            ax.set_ylim(0,105);ax.set_xticks(range(4),labels);ax.grid(axis='y',alpha=.2)
            ax.set_title(f'{family}: {metric}');ax.set_ylabel(f'{metric.capitalize()} (%)')
    axes[0,0].legend(loc='lower left',fontsize=9)
    fig.suptitle('Fresh standard populations; mean ± sample SD across 5 log seeds')
    fig.tight_layout();fig.savefig(OUT/'transfer_quality.png',dpi=180);fig.savefig(OUT/'transfer_quality.pdf');plt.close(fig)


def main():
    integrity,queries=audit();summary=read('summary.json');models=read('models.lock.json');gates=read('quality_gate.json')
    def headline(family,method):
        return next(s for s in summary if s['family']==family and s['method']==method and s['strategy']=='challenge' and s['budget']==200 and s['scope']=='universe' and s['population'].endswith('_standard'))
    edoc_p=headline('e-doc','Patterns_P');edoc_pd=headline('e-doc','Patterns_PD')
    paired=[];row_index={}
    for r in read('results.json'):
        if r['scope']=='universe':row_index[tuple(r[k] for k in ['family','seed','strategy','budget','population','method'])]=r
    for key,p in row_index.items():
        if p['method']!='Patterns_P':continue
        d=row_index[(*key[:-1],'Patterns_PD')]
        paired.append(dict(family=p['family'],seed=p['seed'],strategy=p['strategy'],budget=p['budget'],population=p['population'],
            delta_precision=d['precision']-p['precision'] if d['precision'] is not None and p['precision'] is not None else None,
            delta_recall=d['recall']-p['recall'] if d['recall'] is not None and p['recall'] is not None else None,
            delta_fp=d['fp']-p['fp'],delta_fn=d['fn']-p['fn'],delta_wsc=d['wsc']-p['wsc']))
    write_json(OUT/'paired_permit_deny_deltas.json',paired)
    lines=['# Kết quả pilot khai phá mẫu quan hệ và ngoại lệ DENY — 09/10/2026','',
        f"Đã chạy {integrity['models']} model cố định, 5 seed log, 2 miền dữ liệu, {integrity['fresh_populations']} population mới. Hai cách query, ngân sách 200 nhãn. Pilot chỉ dùng random_05; không chọn cấu hình trên validation và không chỉnh learner sau khi xem target.",'',
        'Baseline của dự án thích nghi ý tưởng từ [Demirkiran & Masoumzadeh, CODASPY 2025](https://www.cs.albany.edu/~amir/papers/demirkiran2025codaspy.pdf). Candidate là conjunction của join/thuộc tính ORAL2, không phải tái lập thuật toán path-sequence trong bài.','',
        f"Kết luận: {sum(g['quality_passed'] for g in gates)}/{len(gates)} nhóm/ngưỡng đạt yêu cầu đã chốt. Trên e-doc chuẩn với challenge 200, DENY nâng recall từ {pct(edoc_p['recall']['mean'])}% lên {pct(edoc_pd['recall']['mean'])}%, precision tương ứng {pct(edoc_p['precision']['mean'])}% và {pct(edoc_pd['precision']['mean'])}%. Đây là lợi ích trong ablation P/PD; chưa đủ để kết luận vượt các đối chứng hoặc đạt mục tiêu khái quát hóa.",'',
        'A/CART và B/beam được chạy lại trên cùng raw dictionary, matrix và nhãn query. Patterns_P/Patterns_PD dùng chung candidate catalogue; effect DENY là khác biệt giữa hai bản. Đây là đối chiếu công bằng trong pilot, không phải số A/B dùng đầy đủ ID ở đợt trước.','',
        '## Bảng chính trên population chuẩn','',
        'Precision/recall theo %, mean ± SD mẫu qua năm seed; mỗi ô là một population, không coi seed log là population độc lập.','',
        '| Miền | Query | Phương pháp | Precision | Recall | WSC trung bình |','|---|---|---|---:|---:|---:|']
    for family in ['eWorkforce','e-doc']:
        for strategy,budget in [('none',0),('random',200),('challenge',200)]:
            for method in ['A','B','Patterns_P','Patterns_PD']:
                s=next(s for s in summary if s['family']==family and s['method']==method and s['strategy']==strategy and s['budget']==budget and s['scope']=='universe' and s['population'].endswith('_standard'))
                lines.append(f"| {family} | {strategy} {budget} | {method} | {cell(s,'precision')} | {cell(s,'recall')} | {s['wsc']['mean']:.1f} |")
    lines.extend(['','## Chuyển sang graph thưa/dày','','| Miền | Population | Phương pháp, challenge 200 | Precision | Recall |','|---|---|---|---:|---:|'])
    for family in ['eWorkforce','e-doc']:
        for shift in ['standard','sparse_low','dense_high']:
            for method in ['A','B','Patterns_P','Patterns_PD']:
                s=next(s for s in summary if s['family']==family and s['method']==method and s['strategy']=='challenge' and s['budget']==200 and s['scope']=='universe' and s['population'].endswith('_'+shift))
                lines.append(f"| {family} | {shift} | {method} | {cell(s,'precision')} | {cell(s,'recall')} |")
    lines.extend(['','## Ngưỡng chất lượng','','Ngưỡng được kiểm tra trên từng seed và cả ba population của mỗi miền, không lấy trung bình để xét đạt. Precision NA không đạt; recall yêu cầu ≥90%.','',
        '| Precision yêu cầu | Số nhóm đạt / tổng nhóm |','|---|---:|'])
    for threshold in [.9,.95,.99]:
        chosen=[g for g in gates if g['precision_threshold']==threshold];lines.append(f"| {100*threshold:.0f}% | {sum(g['quality_passed'] for g in chosen)} / {len(chosen)} |")
    lines.extend(['','## Nhãn query thực nhận','','| Miền | Strategy | PERMIT trong 200 query, mean ± SD |','|---|---|---:|'])
    for family in ['eWorkforce','e-doc']:
        for strategy in ['random','challenge']:
            s=stats([q['labels'].get('PERMIT',0) for q in queries if q['family']==family and q['strategy']==strategy])
            lines.append(f"| {family} | {strategy} | {s['mean']:.1f} ± {s['sd']:.2f} |")
    lines.extend(['','## Tác động riêng của ngoại lệ trên target','','Trong chính policy PD, so ACL PERMIT trước và sau áp dụng DENY. Đây là chẩn đoán phép ghép, không phải chênh lệch giữa model P và PD.','',
        '| Miền, population chuẩn, challenge 200 | False grants bị loại, mean | True grants bị loại, mean |','|---|---:|---:|'])
    effects=read('deny_effects.json')
    for family in ['eWorkforce','e-doc']:
        items=[r for r in effects if r['family']==family and r['method']=='Patterns_PD' and r['strategy']=='challenge' and r['population'].endswith('_standard')]
        lines.append(f"| {family} | {stats([r['false_grants_removed'] for r in items])['mean']:.1f} | {stats([r['true_grants_removed'] for r in items])['mean']:.1f} |")
    lines.extend(['','## Khả năng phân biệt nhãn và giới hạn tìm kiếm','','| Miền, challenge 200 | Train FN, mean | Collision positive, mean | Deny rules, mean | Partition chạm cap, mean |','|---|---:|---:|---:|---:|'])
    for family in ['eWorkforce','e-doc']:
        reports=[json.loads(Path(m['report']).read_text()) for m in models if m['family']==family and m['method']=='Patterns_PD' and m['strategy']=='challenge']
        values=[stats([r['training']['fn'] for r in reports])['mean'],stats([r['collision_positive_rows'] for r in reports])['mean'],stats([r['deny_rules'] for r in reports])['mean'],stats([r['search_truncated_partitions'] for r in reports])['mean']]
        lines.append('| '+family+' | '+' | '.join(f'{v:.1f}' for v in values)+' |')
    lines.extend(['',
        'Collision nghĩa là hai nhãn trái nhau có cùng toàn bộ feature vector trong partition. DENY không thể sửa sự mất thông tin này. FN vượt collision còn có thể do body-depth, cap và bias đại diện support; pilot không tách hết các nguyên nhân.',
        '', 'Schema không có mã/tên công khai cho nhiều lớp phân loại; không bổ sung anchors bằng cách đọc reference hay giải mã ID. Các reference policy được instantiate theo từng population; kết luận chỉ áp dụng cho họ generator này, chưa chứng minh cùng policy độc lập với mọi categorical ID.',
        '', 'Không so tốc độ giữa phương pháp: candidate extraction và cache được tái sử dụng, worker chạy đồng thời. Các giới hạn thực tế: 1200 giây và 4 GiB/worker; process receipts chứa wall time/RSS.',
        '', '## Kiểm chứng và tái lập','',
        f"- {integrity['matched_control_checks']} đối chiếu raw dictionary/matrix/nhãn khớp; {integrity['query_count']} lượt query trong {integrity['query_timelines']} timeline, mỗi timeline 200 request không lặp; {integrity['oracle_calls']} lần gọi oracle chỉ trả nhãn đã hỏi.",
        '- Không có lượt đọc bị chặn trong worker/oracle; target được sinh sau models.lock và holdout_open.lock. Allowlist Python kiểm tra phạm vi đọc dữ liệu trong suốt lượt chạy.',
        f"- {integrity['native_components']} tập luật có nội dung khớp Java native; {integrity['native_compositions']} phép ghép deny-overrides khớp. Native chấm hai tập ORAL riêng rồi lấy hiệu ACL; không tuyên bố engine ORAL tự hỗ trợ DENY effect.",
        '- 37 kiểm thử liên quan qua: ngoại lệ, nhiều bước, UNKNOWN, collision, cap, query, transfer và native/JSON.',
        '- Hash code/model/input/target khớp; fingerprint không phụ thuộc ID phân biệt ba population mỗi miền; FP/FN ledger khớp toàn bộ universe.',
        '',f"Source SHA256: `{integrity['source_sha256']}`",'',
        f"![Precision và recall]({OUT/'transfer_quality.png'})",'',
        f"[CSV đầy đủ]({OUT/'results.csv'}) · [Summary]({OUT/'summary.json'}) · [Ngưỡng]({OUT/'quality_gate.json'}) · [Kiểm toán]({OUT/'final_integrity_audit.json'}) · [Protocol]({ROOT/'docs/NEGATIVE_PATTERN_PROTOCOL_2026-10-09.md'})",''])
    make_plot(summary)
    text='\n'.join(lines);(OUT/'report.md').write_text(text);(ROOT/'docs/NEGATIVE_PATTERN_RESULTS_2026-10-09.md').write_text(text)
    write_json(ROOT/'docs/evidence/negative_pattern_summary_2026-10-09_v1.json',dict(integrity=integrity,
        quality_gate_passed=sum(g['quality_passed'] for g in gates),quality_gate_cells=len(gates),report=str(ROOT/'docs/NEGATIVE_PATTERN_RESULTS_2026-10-09.md')))
    write_json(OUT/'postprocessing_provenance.json',dict(script_sha256=file_hash(Path(__file__)),selection='none; descriptive post-lock analysis only'))
    print(json.dumps(integrity,indent=2))


if __name__=='__main__':main()
