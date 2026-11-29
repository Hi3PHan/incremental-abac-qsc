"""Describe the frozen pilot, including missing outcomes and unavailable counters."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def fmt(value, digits=3):
    if value is None:
        return 'N/R'
    if isinstance(value, float):
        return f'{value:.{digits}f}'
    return str(value)


def identity_counts(folder, spec, row):
    if row['track'] == 'edge_update' or row['status'] != 'completed':
        return {}
    from src.research.parser import parse
    c = parse(ROOT / spec['dataset']['path'], allow_source_repairs=True).catalogue
    root_ids = set(c.users) | set(c.resources)
    rules = json.loads((folder / 'jobs' / row['job_id'] / 'rules.json').read_text())
    if row['backend'] == 'dtrm':
        return dict(id_dependent_rules=sum(r['uses_identity'] for r in rules),
                    pure_reference_shared_rules=None, shared_rules=None)
    def root_identity(rule):
        return any(label.lstrip('-').startswith('id:') and label.lstrip('-')[3:] in root_ids
                   for _, labels in rule['features'] for label in labels)
    def pure_shared(rule):
        return any(kind == 'shared3' and all(label.lstrip('-').startswith('ref:') for label in labels)
                   for kind, labels in rule['features'])
    return dict(id_dependent_rules=sum(root_identity(r) for r in rules),
                pure_reference_shared_rules=sum(pure_shared(r) for r in rules),
                shared_rules=sum(any(kind == 'shared3' for kind, _ in r['features']) for r in rules))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder', type=Path)
    args = ap.parse_args()
    folder = args.folder.resolve()
    manifest = json.loads((folder / 'manifest.json').read_text())
    rows = json.loads((folder / 'results.json').read_text())
    decision = json.loads((folder / 'decision.json').read_text())
    specs = {j['job_id']: j for j in manifest['jobs']}
    for r in rows:
        r.update(identity_counts(folder, specs[r['job_id']], r))
    by = {(r['family'], r['backend'], r['track'], r.get('arm')): r for r in rows}
    flat = []
    for r in rows:
        flat.append({k: r.get(k) for k in ['job_id', 'family', 'dataset', 'backend', 'track', 'arm',
                     'status', 'tp', 'fp', 'fn', 'precision', 'recall', 'f1', 'jaccard',
                     'positive_test_support', 'training_positive', 'training_negative', 'training_unknown',
                     'candidate_count', 'feature_count', 'path_candidates', 'shared_candidates',
                     'rule_count', 'wsc', 'wsc_language', 'miner_status', 'id_dependent_rules',
                     'pure_reference_shared_rules', 'shared_rules', 'fit_seconds', 'miner_preparation_seconds',
                     'evaluation_seconds', 'total_update_seconds', 'cumulative_cost_seconds', 'error']} |
                    dict(wall_seconds=r['process']['wall_seconds'],
                         peak_rss_mib=r['process']['peak_rss_bytes'] / 1024**2,
                         edge_delta_f1=(r.get('edge_delta') or {}).get('f1'),
                         edge_delta_jaccard=(r.get('edge_delta') or {}).get('jaccard'),
                         edge_delta_positive_support=r.get('edge_delta_positive_support')))
    with (folder / 'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    complexities = []
    for row in rows:
        job = folder / 'jobs' / row['job_id']
        files = sorted(job.glob('rules_*.json')) if row['track'] == 'edge_update' else [job / 'rules.json']
        for rules_file in files:
            if not rules_file.exists():
                continue
            for n, rule in enumerate(json.loads(rules_file.read_text())):
                graph = row['backend'] != 'dtrm'
                complexities.append(dict(job_id=row['job_id'], status=row['status'], family=row['family'],
                    backend=row['backend'], track=row['track'], arm=row.get('arm'),
                    snapshot=rules_file.stem, rule_number=n,
                    language='PATH_SHARED3' if graph else rule['language'],
                    wsc=len(rule['actions']) + sum(len(labels) for _, labels in rule['features']) if graph else rule['wsc'],
                    action_count=len(rule['actions'])))
    with (folder / 'rule_complexity.csv').open('w', newline='') as f:
        fields = ['job_id', 'status', 'family', 'backend', 'track', 'arm', 'snapshot', 'rule_number', 'language', 'wsc', 'action_count']
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(complexities)
    report = [
        '# Pilot ReBAC graph path — kết quả 05/10/2026', '',
        '**Cohort phát triển; một population và seed101 mỗi miền, không có CI confirmation.**', '',
        f"Manifest chính: **{manifest['primary_count']} phiên bản ORAL2** trong năm miền; chạy **{len(rows)}/{len(manifest['jobs'])} jobs pilot**. "
        'Ba graph tự dựng chỉ làm regression, không tham gia bảng benchmark chính.', '',
        f"Trạng thái: `{dict(Counter(r['status'] for r in rows))}`. **Quyết định: `{decision['decision']}`.**", '',
        'Code/source/config đã khóa trong manifest. V1 có lỗi logger status và phát hiện mất phân biệt null/empty khi roundtrip; '
        'giữ nguyên artifacts. V2 chỉ freeze, không chạy. V3 có null-field sidecar và edge-delta gate nhưng bị ảnh hưởng bởi '
        'chi phí chuẩn bị dense bitsets. V4 tối ưu bitset, kiểm tra giữ nguyên thứ tự lấy mẫu và tập quyền; '
        'non-log tracks khai báo đầy đủ ACL của chính snapshot train. V4 chạy lại toàn bộ, giữ nguyên ngưỡng số. '
        'Không gộp các cohort này.', '',
        'Path là greedy conjunction tự triển khai, không Iyer nguyên bản. Path_shared3 thêm fragment '
        '`edge(s,l1,t) ∧ edge(t,l2,r) ∧ edge(t,l3,r)`, bắt buộc cùng `t`; không phải CQ/AMIE tổng quát. '
        'DTRM là integration variant. Tất cả dùng dữ liệu tác giả; graph vẫn là derivative có type/literal/scope encoding.', '',
        '## Full ACL', '',
        '| Miền | Backend | Status | FP | FN | F1 | Jaccard | Candidates / features DTRM | Wall s | Peak RSS MiB |',
        '|---|---|---|---:|---:|---:|---:|---|---:|---:|']
    for family in manifest['plan']['families']:
        for backend in manifest['plan']['backends']:
            r = by[(family, backend, 'full_acl', None)]
            counter = fmt(r.get('candidate_count')) if backend != 'dtrm' else f"N/R / {fmt(r.get('feature_count'))}"
            report.append('| ' + ' | '.join([family, backend, r['status'], fmt(r.get('fp')), fmt(r.get('fn')),
                fmt(r.get('f1')), fmt(r.get('jaccard')), counter, fmt(r['process']['wall_seconds']),
                fmt(r['process']['peak_rss_bytes'] / 1024**2)]) + ' |')
    report += ['', '### Rule và WSC trên Full ACL', '',
               '| Miền | Backend | Rules | WSC | ID-dependent rules | Rules dùng shared3 / shared3 toàn reference |',
               '|---|---|---:|---:|---:|---|']
    for family in manifest['plan']['families']:
        for backend in manifest['plan']['backends']:
            r = by[(family, backend, 'full_acl', None)]
            report.append('| ' + ' | '.join([family, backend, fmt(r.get('rule_count')), fmt(r.get('wsc')),
                fmt(r.get('id_dependent_rules')), fmt(r.get('shared_rules')) + ' / ' + fmt(r.get('pure_reference_shared_rules'))]) + ' |')
    report += ['', 'WSC chỉ so trong cùng grammar và mức chất lượng tương đương. ID-dependence tính trên rule đã xuất: '
               'DTRM dùng metadata uses_identity; graph phát hiện id: của root. Đây không là phép đo mọi dạng ghi nhớ. '
               'Không có rule shared3 toàn reference trong các Full ACL đã hoàn tất; shared3 có metadata '
               'không được coi là bằng chứng khám phá một business join. WSC mỗi rule ở rule_complexity.csv.', '',
               '## Khái quát: policy cố định, không sinh candidate ở test', '',
               '| Miền | Backend | Subject mới F1 | Resource mới F1 | Cả hai mới F1 | Cạnh chưa thấy: toàn snapshot F1 | Cạnh chưa thấy: delta F1 |',
               '|---|---|---:|---:|---:|---:|---:|']
    for family in manifest['plan']['families']:
        for backend in manifest['plan']['backends']:
            rr = [by[(family, backend, t, None)] for t in ['new_subject', 'new_resource', 'both_new', 'edge_unseen']]
            report.append('| ' + ' | '.join([family, backend] + [fmt(r.get('f1')) for r in rr] +
                           [fmt((rr[-1].get('edge_delta') or {}).get('f1'))]) + ' |')
    report += ['', 'Subject/resource giữ ngoài graph train, cùng các cạnh tới chúng. Intermediate context còn lại được công khai. '
               'Cạnh withheld chỉ lấy references có thể xóa hợp lệ theo schema. Labels sinh theo từng snapshot riêng. '
               'Delta F1 tránh việc quyền không đổi che lấp thất bại ở quyền do cạnh mới. Test không có positive support được ghi trong raw/gates, '
               'không coi mặc định F1=1 của tập rỗng là thành công.', '',
               '`budget_exceeded` ghi lỗi cụ thể trong results.json: cap áp dụng cả walk states mỗi source, '
               'coverage candidates toàn index và shared candidates. Counter của job dừng trước khi hoàn tất index là N/R; '
               'không mặc định bằng cap hoặc bằng0. N/R trong bảng luôn cần đọc cùng status của raw/summary.csv.', '',
               '## Log thiếu, quyền vắng là UNKNOWN', '',
               '| Miền | Backend | 60% positive-only F1 | 80% positive-only F1 | 80% positive +1% confirmed negatives F1 |',
               '|---|---|---:|---:|---:|']
    for family in manifest['plan']['families']:
        for backend in manifest['plan']['backends']:
            rr = [by[(family, backend, t, None)] for t in
                  ['log_60_positive', 'log_80_positive', 'log_80_negative_01']]
            report.append('| ' + ' | '.join([family, backend] + [fmt(r.get('f1')) for r in rr]) + ' |')
    report += ['', 'F1 log đo trên quyền chưa dùng làm nhãn lúc fit; whole-domain metrics có trong raw. '
               '1% negative là oracle-labelled benchmark sampling, không DENY suy từ absence. '
               'Không có review trong track này; số review0 không là tiết kiệm review. '
               'Đồ thị đầy đủ có sẵn ở track log: đây là transductive, không inductive.', '',
               '## Thêm/xóa cạnh: incremental vs recompute', '',
               '| Miền | Backend | Pred/index agreement mọi snapshot | Edits có hiệu lực | Update inc s | Update full s | Cumulative inc/full s |',
               '|---|---|---|---|---:|---:|---|']
    paired = []
    for family in manifest['plan']['families']:
        for backend in manifest['plan']['backends']:
            a = by[(family, backend, 'edge_update', 'incremental')]
            b = by[(family, backend, 'edge_update', 'recompute')]
            ok = a['status'] == b['status'] == 'completed'
            agree = ok and len(a['snapshots']) == len(b['snapshots']) == 3 and all(
                x['prediction_sha256'] == y['prediction_sha256'] and
                x['coverage_fingerprint'] == y['coverage_fingerprint'] and x['graph_sha256'] == y['graph_sha256']
                for x, y in zip(a['snapshots'], b['snapshots']))
            edits = ok and a['all_edits_nonempty'] and b['all_edits_nonempty']
            paired.append(dict(family=family, backend=backend, completed=ok, agreement=agree,
                               graph_candidate_index_available=backend != 'dtrm', edits_nonempty=edits,
                               incremental_update_seconds=a.get('total_update_seconds'),
                               recompute_update_seconds=b.get('total_update_seconds')))
            report.append('| ' + ' | '.join([family, backend, str(agree) if ok else 'N/R',
                str(edits) if ok else 'N/R', fmt(a.get('total_update_seconds')), fmt(b.get('total_update_seconds')),
                fmt(a.get('cumulative_cost_seconds')) + ' / ' + fmt(b.get('cumulative_cost_seconds'))]) + ' |')
    report += ['', '### Chất lượng sau cập nhật, nhánh incremental', '',
               '| Miền | Backend | Initial FP/FN | Sau thêm cạnh FP/FN | Sau xóa cạnh FP/FN |',
               '|---|---|---|---|---|']
    for family in manifest['plan']['families']:
        for backend in manifest['plan']['backends']:
            r = by[(family, backend, 'edge_update', 'incremental')]
            values = [f"{s['fp']}/{s['fn']}" for s in r['snapshots']] if r['status'] == 'completed' else ['N/R'] * 3
            report.append('| ' + ' | '.join([family, backend] + values) + ' |')
    report += ['', 'Fingerprint khớp recompute chỉ chứng minh hai cách cập nhật cho cùng dự đoán; FP/FN vẫn phải kiểm tra riêng. '
               'DTRM e-document dừng do explicit negative-constraint combination queue budget exceeded ở cả hai arm; '
               'không phải thiếu RAM hay timeout. Partial snapshots được giữ trong job artifacts.', '',
               'DTRM so permission fingerprints, không có graph-candidate index fingerprint; không suy None là một index đã khớp. '
               'Cumulative cost gồm initial build/fit. Labelled-update track nhận ACL mới đầy đủ; không suy kết quả này sang log thiếu. '
               'Một cặp/miền không đủ CI speedup. Sources rebuilt và phase timings nằm ở snapshots.json.', '',
               '## Quyết định theo ngưỡng đã khóa, giữ nguyên ở V4', '',
               'Full ACL FP=FN=0; khái quát F1≥0,95/Jaccard≥0,90/precision≥0,999; log F1≥0,80/precision≥0,99; '
               'test có positive support và edit không rỗng; incremental phải khớp recompute mọi snapshot; '
               'candidate≤20.000, timeout120s/job, RSS≤16GiB. Ngưỡng áp dụng path_shared3; các backend khác là đối chứng.', '',
               f"Gates chưa đạt: **{len(decision['issues'])}**; xem [decision.json](decision.json). "
               'Không tăng bounds/đổi split hoặc nới threshold sau khi biết kết quả để tạo pass.', '',
               '## Đối chiếu bài báo', '',
               'DTRM2020 khai phá từ object model và tập quyền; bài báo để xử lý thông tin quyền thiếu/nhiễu '
               'cho hướng phát triển tiếp theo. Vì vậy kết quả integration variant ở track UNKNOWN không phải '
               'tái lập một claim log-mining của tác giả. '
               '[Bui–Stoller, SACMAT2020, §2.1](https://www3.cs.stonybrook.edu/~stoller/papers/sacmat2020.pdf).', '',
               'Iyer–Masoumzadeh2022 chỉ ra rằng graph và policy tham chiếu cần có các tính chất phù hợp để '
               'việc phục hồi đúng policy thực sự được thử thách. Pilot này kiểm tra tập quyền và motif shared witness, '
               'chưa kiểm chứng toàn bộ các tính chất hình thức trong bài; F1=1 chưa chứng minh tìm lại đúng cấu trúc policy. '
               '[Effective Evaluation, SACMAT2022](https://par.nsf.gov/servlets/purl/10349717).', '',
               '## Giới hạn và bước tiếp theo', '',
               '- Ngôn ngữ path/shared3 không bao trùm ORAL2, nhất là universal set conditions, negation hoặc paths vượt bound. '
               'Chất lượng thấp không chứng minh mọi graph miner đều thất bại.',
               '- Shared-witness regression kiểm tra cả discovery và evaluator; không lấy motif tự dựng làm bằng chứng phục hồi native corpus.',
               '- Chỉ một population đã từng dùng phát triển trong nhiều miền và một seed. Chưa chứng minh khái quát nhiều population, human-review savings hoặc SOTA.',
               '- Phân tích ID-dependent rules và pure-reference shared rules trong summary.csv; shared patterns qua @scope là metadata encoding, không business joins.',
               '- Tách sửa semantics/representation khỏi tăng path bound; xử lý positive-only bằng evidence acquisition có budget hoặc miner phù hợp; '
               'chạy multi-population confirmation sau khi vượt pilot gates.', '',
               '## Artifact và nguồn', '',
               '[manifest.json](manifest.json), [summary.csv](summary.csv), [rule_complexity.csv](rule_complexity.csv), [results.json](results.json), '
               '[decision.json](decision.json), [regression_gate.json](regression_gate.json), '
               '[regression_gate_erratum.json](regression_gate_erratum.json); jobs giữ split, rules, snapshots, graph_conversion và process/RSS. '
               'RSS lấy mẫu mỗi50ms, gồm worker và tiến trình con.', '',
               '[ORAL2 source](https://www3.cs.stonybrook.edu/~stoller/software/ReBAC-Policies-for-DTRM-and_DTRMU.zip), '
               '[DTRM paper](https://doi.org/10.1145/3381991.3395619), '
               '[ReBAC evaluation](https://doi.org/10.1145/3532105.3535022). Không so runtime của pilot trực tiếp với số bài báo khác máy/grammar.', '']
    (folder / 'REPORT.md').write_text('\n'.join(report))
    (folder / 'paired_updates.json').write_text(json.dumps(paired, ensure_ascii=False, indent=2) + '\n')
    print('Wrote report, summary.csv and paired_updates.json;', decision['decision'])


if __name__ == '__main__':
    main()
