"""Compare frozen three-arm pilot, retaining all failures and regressions."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def fmt(v):
    return 'N/R' if v is None else f'{v:.3f}' if isinstance(v, float) else str(v)


def main(folder):
    m = json.loads((folder / 'manifest.json').read_text())
    rows = json.loads((folder / 'results.json').read_text())
    assert len(rows) == len(m['jobs']) and len({r['job_id'] for r in rows}) == len(rows)
    families = [s['family'] for s in m['pilot_sources']]
    backends = m['plan']['backends']
    by = {(r['family'], r['backend'], r['track'], r.get('arm')): r for r in rows}
    fields = ['job_id','dataset','family','backend','track','arm','status','tp','fp','fn','precision','recall','f1','jaccard',
              'positive_test_support','feature_count','unique_partition_feature_count','shared_global_candidates',
              'shared_reference_candidates','shared_index_sources_rebuilt','shared_index_seconds','feature_seconds',
              'tree_fit_seconds','merge_simplify_seconds','negation_seconds','fit_seconds','miner_preparation_seconds',
              'evaluation_seconds','total_update_seconds','cumulative_cost_seconds','rule_count','wsc','wsc_language',
              'id_dependent_rules','shared_rule_count','error']
    flat = [dict({k:r.get(k) for k in fields},wall_seconds=r['process']['wall_seconds'],
                 sampled_peak_rss_mib=r['process']['peak_rss_bytes']/1024**2,
                 edge_delta_f1=(r.get('edge_delta') or {}).get('f1')) for r in rows]
    with (folder / 'summary.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(flat[0])); w.writeheader(); w.writerows(flat)
    paired = []
    for family in families:
        for backend in backends:
            a = by[family, backend, 'edge_update', 'incremental']
            b = by[family, backend, 'edge_update', 'recompute']
            completed = a['status'] == b['status'] == 'completed'
            agreement = completed and len(a['snapshots']) == len(b['snapshots']) == 3 and all(
                x['prediction_sha256'] == y['prediction_sha256'] and
                x['coverage_fingerprint'] == y['coverage_fingerprint'] and
                x['graph_sha256'] == y['graph_sha256'] for x,y in zip(a['snapshots'],b['snapshots']))
            paired.append(dict(family=family,backend=backend,completed=completed,agreement=agreement,
                index_available=backend!='dtrm',edits_nonempty=completed and a['all_edits_nonempty'] and b['all_edits_nonempty'],
                incremental_seconds=a.get('total_update_seconds'),recompute_seconds=b.get('total_update_seconds'),
                incremental_cumulative_seconds=a.get('cumulative_cost_seconds'),recompute_cumulative_seconds=b.get('cumulative_cost_seconds'),
                sources_rebuilt=[s.get('shared_index_sources_rebuilt') for s in a.get('snapshots',[])[1:]]))
    decisions = {}
    for backend in backends[1:]:
        issues = []; gains = []
        for family in families:
            for track in m['plan']['tracks']:
                a = by[family, backend, track, None]; b = by[family, 'dtrm', track, None]
                if a['status'] != 'completed' or b['status'] != 'completed':
                    issues.append(dict(family=family,track=track,reason='missing/failed comparable static run'))
                    continue
                if track=='full_acl' and (a['fp'] or a['fn']):
                    issues.append(dict(family=family,track=track,reason='full ACL mismatch'))
                if a['fp']>b['fp'] or a['fn']>b['fn']:
                    issues.append(dict(family=family,track=track,reason='FP/FN regression',candidate=[a['fp'],a['fn']],baseline=[b['fp'],b['fn']]))
                if a['fp']<b['fp'] or a['fn']<b['fn']:
                    gains.append(dict(family=family,track=track,reason='FP/FN improvement',candidate=[a['fp'],a['fn']],baseline=[b['fp'],b['fn']]))
                if track=='edge_unseen':
                    x,y=a['edge_delta'],b['edge_delta']
                    if x['fp']>y['fp'] or x['fn']>y['fn']:
                        issues.append(dict(family=family,track=track,reason='edge-induced delta FP/FN regression'))
            pair = next(p for p in paired if p['family']==family and p['backend']==backend)
            if not pair['agreement'] or not pair['edits_nonempty']:
                issues.append(dict(family=family,track='edge_update',reason='failed/missing/disagreeing dynamic pair'))
            for arm in m['plan']['dynamic_arms']:
                a = by[family, backend, 'edge_update', arm]
                if a['status']=='completed' and any(s['fp'] or s['fn'] for s in a['snapshots']):
                    issues.append(dict(family=family,track='edge_update',arm=arm,reason='dynamic ACL mismatch'))
            if backend=='dtrm_shared3_schema':
                x = by[family,backend,'full_acl',None]; y = by[family,'dtrm_shared3','full_acl',None]
                if x['status']==y['status']=='completed' and y.get('shared_global_candidates',0)>0:
                    reduction=1-x['shared_global_candidates']/y['shared_global_candidates']
                    if reduction>=.20:
                        gains.append(dict(family=family,reason='shared candidate reduction vs unpruned arm',fraction=reduction))
        if not gains: issues.append(dict(reason='no prespecified measurable gain'))
        decisions[backend]=dict(decision='keep_experimental_no_default_promotion' if issues else 'eligible_for_new_population_confirmation',
                               issues=issues,gains=gains)
    decision = dict(variants=decisions,default_backend='dtrm',expand_70_sources=False,
                    limitation='one reused development population and seed per family; no confidence interval or SOTA/speedup stability claim')
    (folder/'decision.json').write_text(json.dumps(decision,ensure_ascii=False,indent=2)+'\n')
    (folder/'paired_updates.json').write_text(json.dumps(paired,ensure_ascii=False,indent=2)+'\n')
    report = ['# DTRM + shared-witness: pilot nhỏ 05/10/2026', '',
        '**Phạm vi:** cùng năm nguồn tác giả, seed101/splits/edge tape của graph V4. Path unary=3, constraint total=6, shared body=3; không tăng bound, không chạy70nguồn, không log/review/EWM–AHP.', '',
        f"Ghi nhận **{len(rows)}/{len(m['jobs'])} jobs**, trạng thái `{dict(Counter(r['status'] for r in rows))}`. Bộ kiểm tra **{m['regression_gate']['passed']}passed**, năm nguồn đối chiếu evaluator Java trước freeze.", '',
        'DTRM giữ thuật toán mặc định. Hai nhánh mới dùng grammar `ORAL2_SHARED3`, chưa xuất được cho implementation ORAL2 tác giả. '
        'Schema arm còn tách metadata thành guard và dùng bán kính phụ thuộc đúng của fragment, nên đây là ablation gộp hai thay đổi về sinh feature/index.', '',
        '## Phân tích FN của graph path cũ', '',
        '| Miền | FN | Có thể dùng conjunction dương | Cần phủ định feature | Trùng chữ ký ngay cả với Boolean đầy đủ |',
        '|---|---:|---:|---:|---:|']
    for d in json.loads((folder/'fn_diagnosis.json').read_text()):
        c=d['classifications']
        report.append(f"| {d['family']} | {d['fn']} | {c.get('positive_conjunction_expressible',0)} | {c.get('needs_negative_feature',0)} | {c.get('feature_signature_collision',0)} |")
    report += ['', 'Cả109FN không thể được cấp an toàn bằng positive conjunction trong dictionary path đã khóa, kể cả bỏ bound số conjunction. '
               '44quyền có chữ ký Boolean phân biệt được nếu cho phép phủ định; chưa chứng minh số literal≤6 hoặc khái quát. '
               '65quyền còn trùng chữ ký với DENY. Đây là lỗi sức biểu đạt/dictionary, không đơn thuần greedy chọn sai.', '',
               '81FN healthcare cùng thuộc rule có `specialties.id superset topics.id` và `teams.id contains record.patient.treatingTeam.id`. '
               'eWorkforce:16FN thuộc nhóm constants employer/position/tenant;7FN cần superset;3FN kết hợp superset, elem_of và unary paths;2FN kết hợp elem_of. '
               'Reference rules chỉ dùng chẩn đoán, không đưa vào feature generator. DTRM hiện tại đã phục hồi những quyền này; shared3 không được mặc định là cách sửa FN.', '',
               '## Full ACL, feature/rule và chi phí', '',
               '| Miền | Backend | Status | FP/FN | F1 | Jaccard | Unique partition features | Shared/ref candidates | Rules/WSC | ID/shared rules | Wall s | RSS MiB |',
               '|---|---|---|---|---:|---:|---:|---|---|---|---:|---:|']
    for family in families:
        for backend in backends:
            r=by[family,backend,'full_acl',None]
            report.append('| '+' | '.join([family,backend,r['status'],fmt(r.get('fp'))+'/'+fmt(r.get('fn')),fmt(r.get('f1')),fmt(r.get('jaccard')),
                fmt(r.get('unique_partition_feature_count')),fmt(r.get('shared_global_candidates'))+'/'+fmt(r.get('shared_reference_candidates')),
                fmt(r.get('rule_count'))+'/'+fmt(r.get('wsc')),fmt(r.get('id_dependent_rules'))+'/'+fmt(r.get('shared_rule_count')),
                fmt(r['process']['wall_seconds']),fmt(r['process']['peak_rss_bytes']/1024**2)])+' |')
    report += ['', 'Feature count weighted theo type/action có trong summary.csv; unique count là pool được cache theo type pair. '
               'WSC native/extended grammar không so trực tiếp để tuyên bố cải thiện. Hai shared arms có cùng grammar, nhưng chỉ so WSC khi chất lượng tương đương. '
               'RSS lấy mẫu50ms gồm worker/children; wall gồm chuẩn bị và lưu artifacts, phases miner ghi riêng.', '',
               '## Policy giữ cố định trên dữ liệu chưa thấy', '',
               '| Miền | Backend | Subject F1 | Resource F1 | Cả hai F1 | Cạnh F1 | Delta cạnh F1 |',
               '|---|---|---:|---:|---:|---:|---:|']
    for family in families:
        for backend in backends:
            rr=[by[family,backend,t,None] for t in ['new_subject','new_resource','both_new','edge_unseen']]
            report.append('| '+' | '.join([family,backend]+[fmt(r.get('f1')) for r in rr]+[fmt((rr[-1].get('edge_delta') or {}).get('f1'))])+' |')
    report += ['', 'Không sinh lại candidate/refit ở test. Subject/resource bị loại cùng incident references khỏi train; intermediate context được giữ. '
               'Nhãn sinh riêng mỗi snapshot. Raw/CSV giữ FP/FN/precision/support để không dùng F1 che cấp sai quyền.', '',
               '## Cập nhật thêm/xóa cạnh', '',
               '| Miền | Backend | Pair khớp | Shared index sources rebuilt add/remove | Update inc/full s | Cumulative inc/full s |',
               '|---|---|---|---|---|---|']
    for p in paired:
        report.append('| '+' | '.join([p['family'],p['backend'],str(p['agreement']) if p['completed'] else 'N/R',str(p['sources_rebuilt']) if p['index_available'] and p['completed'] else 'N/R',
            fmt(p['incremental_seconds'])+'/'+fmt(p['recompute_seconds']),fmt(p['incremental_cumulative_seconds'])+'/'+fmt(p['recompute_cumulative_seconds'])])+' |')
    report += ['', 'Pair so graph, permission và shared-index fingerprints mỗi snapshot. Native arm không expose graph/shared index, nên None không chứng minh index agreement. '
               'Tất cả dynamic snapshots vẫn phải FP=FN=0; khớp recompute không thay điều kiện này. Lỗi và partial snapshots được giữ.', '',
               '## Schema audit trước timing', '',
               '| Miền | Full shared | Reference shared giữ lại | Metadata columns có factorization exact theo partition |',
               '|---|---:|---:|---:|']
    for a in m['schema_preservation']:
        report.append(f"| {a['family']} | {a['full_shared_candidates']} | {a['reference_shared_candidates']} | {a['nonempty_partition_metadata_columns_verified']} |")
    report += ['', 'Reference columns giữ coverage bit-for-bit. Mỗi metadata column không rỗng trong partition được kiểm tra bằng AND các unary guards có sẵn; '
               'không phải bỏ metadata rồi mặc định tương đương. Function space tương đương không bảo đảm CART chọn cùng tree: fused feature có thể tạo split khác và ảnh hưởng khái quát.', '',
               '## Quyết định theo tiêu chí khóa trước', '']
    for backend,d in decisions.items():
        report.append(f"- **{backend}: `{d['decision']}`**, {len(d['issues'])}issues, {len(d['gains'])}measured gains. Xem decision.json, gồm mọi regression.")
    report += ['', '**Không đổi default hoặc mở rộng70nguồn tự động.** Một seed/population đã dùng phát triển chưa đủ CI, human-effort hoặc SOTA claim. '
               'Lợi ích giảm pool shared metadata cần phân biệt với tăng chất lượng hoặc giảm toàn bộ feature pool/time của DTRM.', '',
               '## Artifact', '',
               '[Manifest](manifest.json), [FN diagnostic](fn_diagnosis.json), [schema preservation](schema_preservation.json), '
               '[summary.csv](summary.csv), [paired updates](paired_updates.json), [decision](decision.json), [results](results.json). '
               'Mỗi job giữ rules, split, trees, snapshots, process/RSS và trace lỗi. Log UNKNOWN/review-budget sẽ là nhánh sau, không có kết quả trong lượt này.', '',
               'Mã đo được lưu trong [code_snapshot.json](code_snapshot.json). Sau pilot có bản vá invalidation khi kiểu resource root đổi; '
               'các snapshot pilot chỉ sửa reference edges. Coverage và số source xét lại trước/sau vá đã được đối chiếu trên mọi static track và graph update của năm nguồn; '
               '222tests sau vá đạt. Timings ở đây giữ nguyên từ kernel đã khóa. '
               '[Post-pilot correctness check](postpilot_correctness_check.json), [artifact validation](artifact_validation.json).', '']
    (folder/'REPORT.md').write_text('\n'.join(report))
    print('Report and decisions saved.', {k:v['decision'] for k,v in decisions.items()})


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder',type=Path)
    args=ap.parse_args()
    main(args.folder.resolve())
