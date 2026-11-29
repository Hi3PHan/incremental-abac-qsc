"""Summarize the frozen diagnosis, development ablations and population pilot."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'outputs/research'
DIAG = OUTPUT / 'relational_error_diagnosis_2026-10-08_v1'
VALID = OUTPUT / 'relational_local_ablation_2026-10-08_v1'
TRANSFER = OUTPUT / 'relational_population_transfer_2026-10-08_v2'
BASE = OUTPUT / 'relational_baseline_2026-10-08_v1'
REPORT = ROOT / 'docs/RELATIONAL_ERROR_ANALYSIS_AND_VALIDATION_2026-10-08.md'


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def pct(value):
    return '—' if value is None else f'{100 * value:.2f}'


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                      '|' + '|'.join('---' for _ in headers) + '|',
                      *['| ' + ' | '.join(map(str, row)) + ' |' for row in rows]])


def link(path, label):
    return f'[{label}](../{path.relative_to(ROOT)})'


def main():
    diagnosis = read(DIAG / 'diagnosis.json')
    cases = diagnosis['cases']
    validation = read(VALID / 'summary.json')
    rows = read(TRANSFER / 'results.json')
    checks = read(TRANSFER / 'source_checks.json')
    models = read(TRANSFER / 'frozen_models.json')
    assert len(rows) == 32 and len(checks) == 8 and len(models) == 8
    assert all(r['native_learned_matched'] for r in rows)
    assert all(r['native_reference_matched'] for r in checks)
    assert all(not r['audit']['blocked_reads'] for r in models)
    assert all(not r['audit']['test_log_available_to_worker'] and
               not r['audit']['reference_policy_available_to_worker'] for r in models)
    assert sum(r['completed'] for r in validation['cells']) == 90

    pooled = []
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row['family'], row['method'], row['variant'])].append(row)
    for (family, method, variant), group in sorted(grouped.items()):
        counts = {k: sum(r['full_universe'][k] for r in group)
                  for k in ['tp', 'fp', 'tn', 'fn', 'universe']}
        tp, fp, tn, fn = (counts[k] for k in ['tp', 'fp', 'tn', 'fn'])
        pooled.append(dict(family=family, method=method, variant=variant, populations=len(group),
                           **counts, recovery=tp/(tp+fn), precision=tp/(tp+fp),
                           fpr=fp/(fp+tn), jaccard=tp/(tp+fp+fn),
                           exact_semantic_equivalence_count=sum(r['full_universe']['exact_semantic_equivalence'] for r in group)))
    provenance = []
    for check in checks:
        family = next(r['family'] for r in rows if r['population'] == check['id'])
        source = read(BASE / 'data' / family / 'graph.json')
        target = read(TRANSFER / 'evaluation' / check['id'] / 'public_graph.json')
        overlap = {side: dict(shared_ids=len(set(source[side]) & set(target[side])),
                              target_ids=len(target[side])) for side in ['subjects', 'resources']}
        provenance.append(dict(population=check['id'], family=family,
                               universe=check['universe'], permits=check['permits'],
                               graph_sha256=check['graph_sha256'], source_sha256=check['source_sha256'],
                               id_overlap=overlap, source_repairs=check['repairs']))
    summary = dict(scope='frozen-model transfer to other published graphs, overlapping identifiers; not unseen-ID generalization',
                   pooled=pooled, populations=provenance, native_reference_matched=8, native_learned_matched=32,
                   source_models=8, target_training_jobs=0, blocked_worker_reads=0,
                   target_test_status='now viewed; no further tuning may claim these as untouched confirmation',
                   log_sampling='three seeds per graph: 20% true PERMIT plus 100 random true DENY; artificial class prior')
    write(TRANSFER / 'summary.json', summary)
    with (TRANSFER / 'full_universe_metrics.csv').open('w', newline='') as stream:
        flat = [dict(population=r['population'], family=r['family'], method=r['method'], variant=r['variant'],
                     **r['full_universe'], wsc=r['wsc'], rules=r['rules']) for r in rows]
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader(); writer.writerows(flat)

    partitions = []
    for family, split, arm in sorted(set((c['family'], c['split'], c['arm']) for c in cases)):
        group = [c for c in cases if (c['family'], c['split'], c['arm']) == (family, split, arm)]
        partitions.append([family, split, arm[0], group[0]['error'], len(group),
                           sum(c['supervision'] == 'unseen_partition' for c in group),
                           sum(c['train_permits'] > 0 and c['train_denies'] == 0 for c in group),
                           sum(c['train_permits'] > 0 and c['train_denies'] > 0 for c in group)])
    partition_table = table(['Miền', 'Split', 'Learner', 'Lỗi', 'Số lượt', 'Partition chưa thấy', 'Chỉ PERMIT', 'Hai nhãn'], partitions)
    validation_table = table(['Miền / split', 'Learner', 'Biến thể', 'TP / FP / TN / FN', 'Recovery %', 'Precision %', 'FPR %', 'WSC TB', 'Đạt gate'],
        [[f"{r['family']} / {r['split']}", r['method'], r['variant'],
          ' / '.join(str(r[k]) for k in ['tp', 'fp', 'tn', 'fn']), pct(r['recovery']), pct(r['precision']), pct(r['fpr']),
          f"{r['wsc_mean']:.1f}", 'Có' if r['eligible_for_confirmation'] else '—']
         for r in sorted(validation['cells'], key=lambda r:(r['family'] != 'eWorkforce', r['split'], r['method'],
                                                             ['baseline', 'alias_guard', 'no_id_conditions'].index(r['variant'])))])
    transfer_table = table(['Miền', 'Learner', 'Biến thể', 'TP / FP / TN / FN', 'Recovery %', 'Precision %', 'FPR %', 'Jaccard %'],
        [[r['family'], r['method'], r['variant'], ' / '.join(str(r[k]) for k in ['tp','fp','tn','fn']),
          *[pct(r[k]) for k in ['recovery','precision','fpr','jaccard']]]
         for r in sorted(pooled, key=lambda r:(r['family'] != 'eWorkforce', r['method'], r['variant'] != 'baseline'))])
    population_table = table(['Population', '|U|', 'PERMIT chuẩn', 'Subject ID trùng / đích', 'Resource ID trùng / đích'],
        [[r['population'].replace('rebac_oral_full_', ''), r['universe'], r['permits'],
          *[f"{r['id_overlap'][side]['shared_ids']} / {r['id_overlap'][side]['target_ids']}" for side in ['subjects','resources']]]
         for r in provenance])
    selected = [r for r in validation['cells'] if r['eligible_for_confirmation']]
    evidence = dict(diagnosed_error_occurrences=len(cases), unique_family_requests=len(set((c['family'],tuple(c['permission'])) for c in cases)),
                    jobs=len(set(c['job'] for c in cases)), eWorkforce_fp=sum(c['family']=='eWorkforce' for c in cases),
                    e_doc_fn=sum(c['family']=='e-doc' for c in cases),
                    e_doc_unseen_partition_fn=sum(c['family']=='e-doc' and c['supervision']=='unseen_partition' for c in cases),
                    validation_jobs=90, validation_native_checks=read(VALID/'native_checks.json')['matched'],
                    validation_shortlist=selected, transfer=summary,
                    tests=dict(full_suite_passed=263, targeted_after_schema_normalization_passed=8),
                    source_report=str(REPORT.relative_to(ROOT)))
    write(ROOT / 'docs/evidence/relational_followup_summary_2026-10-08_v1.json', evidence)
    report = f'''# Phân tích lỗi, ablation và pilot chuyển population — 08/10/2026

**Kết quả chính:** thêm một alias làm điều kiện đồng thời giảm FP eWorkforce trên validation và bốn graph khác, giữ nguyên FN trong các phép so này. Mức cải thiện chưa đủ: precision trên toàn universe của graph đích chỉ đạt 9,11% với A và 13,91% với B. Không có policy nào trong 32 phép chấm tương đương ngữ nghĩa với policy chuẩn trên universe được khai báo. Ở e-doc subject/entity, thiếu partition trong train giải thích trực tiếp 328/392 lượt FN được chẩn đoán; hai biến thể đã thử chưa xử lý được nút thắt này.

## 1. Sửa phạm vi kết luận của baseline

> Đã học được các rule ReBAC và đánh giá khả năng khôi phục quyết định cấp quyền trên log test. Chưa kiểm chứng mức tương đương ngữ nghĩa với chính sách ReBAC gốc trên toàn bộ không gian request, hoặc khả năng áp dụng sang population mới.

Câu này mô tả đúng **campaign baseline 600 lượt**, trước pilot mới trong mục 4. Baseline, test cũ và các split mới trên cùng corpus đều là dữ liệu phát triển sau khi đã xem. Pilot mới bổ sung phép chấm hữu hạn trên tám graph tác giả cung cấp, có giới hạn ID trùng và cùng schema. Pilot không chứng minh tương đương trên graph tùy ý hay tổng quát sang tổ chức mới. [Báo cáo baseline](RELATIONAL_BASELINE_RESULTS_2026-10-08.md).

A là biến thể CART → rule của dự án; B là beam covering của dự án. Cả hai dùng cùng biểu diễn; không tuyên bố tái hiện nguyên bản thuật toán trong bài báo. Phân biệt recovery quyết định và giống cấu trúc rule theo bài toán ReBAC mining trong [SACMAT 2017](https://www3.cs.stonybrook.edu/~stoller/papers/sacmat2017.pdf), biểu diễn/rule mining và WSC đối chiếu [SACMAT 2020](https://www3.cs.stonybrook.edu/~stoller/papers/sacmat2020.pdf). Các biến thể và gate ở đây là thiết kế của dự án.

## 2. Phân tích FP/FN từ ledger

Đã truy vết **441 lượt lỗi từ 37 job**, tương ứng **184 cặp (miền, request) khác nhau**; lỗi lặp qua seed/learner không phải mẫu độc lập. Phạm vi: toàn bộ FP eWorkforce của A_all/B_all ở bốn split; toàn bộ FN e-doc ở subject/entity của hai learner. Không gọi đây là toàn bộ lỗi của 600 job.

Mỗi trường hợp ghi rule gây FP hoặc tối đa ba rule gần nhất bị chặn đối với FN; giá trị từng literal; toàn bộ bằng chứng train trong partition; trạng thái dictionary trước/sau lọc; đối chứng alias cục bộ; trạng thái tìm kiếm. Type guard được tách khỏi hằng ID học được. Chi tiết tại {link(DIAG/'diagnosis.json', 'diagnosis.json')}; bảng {link(DIAG/'partition_errors.csv', 'partition')}, {link(DIAG/'rule_errors.csv', 'rule')} và {link(DIAG/'feature_errors.csv', 'feature')}.

{partition_table}

### 2.1. eWorkforce: FP không chỉ do train có PERMIT

Trong 49 FP, 12 lượt thuộc partition chỉ có PERMIT và 37 lượt có cả hai nhãn. Riêng request split có 25 FP; cả 25 đều thuộc partition có hai nhãn nhưng **chỉ một DENY trong train**. Vì vậy giả thuyết “toàn bộ lỗi do train chỉ có PERMIT” bị bác bỏ; thiếu bằng chứng âm đủ đa dạng vẫn là giả thuyết phù hợp, chưa được kiểm tra bằng can thiệp bổ sung nhãn trong vòng này.

| Partition gây FP | Số lượt |
|---|---:|
| Technician / Task / complete | 16 |
| Technician / Task / view | 14 |
| Employee / Contract / createRecurrentWorkOrder | 8 |
| WorkforceManager / Task / complete | 7 |
| WorkforceManager / Task / view | 4 |

Ba ví dụ có thể kiểm tra lại bằng `case_id` trong diagnosis:

- **case_0396**, A/request/1103: `(t-0-1-0-0, tsk-0-1-1, complete)` là DENY. Rule `d5d3bc9783fc99ef` cho phép Task khi `assigned.id` không chứa ID `t-3-1-0-1`. Train của partition có 34 PERMIT/1 DENY. Task lỗi có `assigned` rỗng nên literal phủ định đúng và rule cấp quyền sai. Đây là chứng cứ trực tiếp của rule quá rộng dựa vào một hằng ID; từ vựng vẫn phân biệt được request này với PERMIT train. Chưa chứng minh bỏ mọi ID sẽ giải quyết toàn bộ lỗi.
- **case_0397**, A/request/1103: `(t-7-1-0-0, tsk-1-3-2, view)` là DENY nhưng rule `74fef887db16f669` thỏa `subject.id in resource.assigned.id`; train có 18 PERMIT/1 DENY. Alias `resource.workOrder.contract.active in {{true}}` có cùng cột chân trị trên train nhưng sai trên request lỗi. Thay riêng literal bằng alias này sửa đúng trường hợp đó và giữ train. Đây là đối chứng cục bộ dùng nhãn development, không được dùng chọn alias theo nhãn validation/test.
- **case_0438/case_0440**, subject/5501, cùng request `(Telco-esm--6, ct-1-0, createRecurrentWorkOrder)` qua A/B: train 30 PERMIT/0 DENY; rule chỉ còn type/action. Sau lọc, request lỗi đụng vector feature với PERMIT train; trước lọc thì phân biệt được. Có 30 alias và 8 feature constant bị loại có thể phân biệt. Đây là **một request, hai lượt lỗi**, và không thể quy toàn bộ mất thông tin riêng cho alias.

31/49 FP có literal hằng ID trong các rule được kiểm tra; 14/49 có một phép thay alias cục bộ sửa lỗi mà giữ train. Quan hệ giữa hai path `.id` không bị tính nhầm thành hằng ID.

### 2.2. e-doc: phần lớn FN do chưa có partition để học

328/392 lượt FN (83,67%) nằm ở type/action chưa có request train; 154/328 còn thuộc cả lớp subject vắng trong train. Theo split: subject A/B đều có 131 FN ở partition chưa thấy; entity A/B đều có 33. Với các trường hợp này, không có rule của partition gây chặn; cơ chế default DENY quyết định kết quả. Không gán lỗi cho feature selection khi chưa có dictionary được học.

Các partition chưa thấy đóng góp: ResellerOperator/Document/read 164; ApplicationAdmin/Document/read 132; ApplicationAdmin/Tenant/manageConfig 20; Customer/Recipient/createUser 6; Employee/Tenant/createUser 4; ApplicationAdmin/eDocApp/createTenant 2.

Ví dụ `admin → EuropeRegion → manageConfig` ở subject/1103 là PERMIT nhưng không có partition train tương ứng. Tăng path hoặc search budget không tự tạo bằng chứng nhãn cho partition này. Trong 64 FN có partition train, từ vựng trước/sau lọc đều phân biệt được với DENY train; 18 có đối chứng thay alias cục bộ. Điều đó chưa chứng minh learner tìm được policy tốt hơn trong budget hiện tại.

### 2.3. Kết luận từng giả thuyết

| Giả thuyết | Bằng chứng và trạng thái |
|---|---|
| Rule rộng do train chỉ có PERMIT | Có ở 12/49 FP eWorkforce; không giải thích 37 FP còn lại. Request split có hai nhãn nhưng rất ít DENY. |
| Thiếu đường đi | Không thấy va chạm với nhãn đối lập khi dùng toàn từ vựng hiện tại ở các partition đã thấy. Chưa có bằng chứng buộc tăng path; không chạy tăng path. Đây chỉ là kiểm tra phân biệt trên các request quan sát với conjunction có phủ định không giới hạn, không chứng minh đủ ngữ nghĩa toàn U hoặc đủ trong max_atoms=8. |
| Feature mất do alias/constant | Xác nhận mất khả năng phân biệt ở một request eWorkforce qua hai learner; có thêm đối chứng alias cục bộ. |
| Phụ thuộc hằng ID | Có ví dụ rule cụ thể; ablation bỏ ID bên dưới gây FN, nên không thể kết luận cấm ID toàn cục là giải pháp. |
| B hết ngân sách tìm kiếm | Không có cờ hết budget ở các lỗi kiểm tra. Điều này không loại trừ ảnh hưởng beam/depth/tie-breaking. |
| Thiếu partition train | Xác nhận trực tiếp ở 328 FN e-doc; là ưu tiên trước khi mở rộng tìm kiếm. |

## 3. Hai cải tiến nhỏ, chạy riêng từng yếu tố

Khóa trước seed `1601,2609,3607,4603,5609`, ba task eWorkforce/request, e-doc/subject, e-doc/entity; hai learner × ba biến thể × năm seed = **90/90 job thành công**. Cùng cấu hình path=3, constraint=6, cap=20.000 feature, beam=24, max_atoms=8, max_expansions=200.000. Tất cả dùng corpus cũ: đây là **validation phát triển**, không phải test độc lập. Field `test_metrics` trong artifact kế thừa định dạng runner nhưng mang vai trò validation trong campaign này.

1. `no_id_conditions`: bỏ condition với hằng trên path kết thúc id/uid/rid trước gộp alias; vẫn giữ constraint quan hệ `.id` và type guard.
2. `alias_guard`: giữ rule baseline, thêm tối đa một literal alias không dùng hằng ID có cột train bằng literal đang có. Chọn theo WSC rồi thứ tự canonical, chỉ dùng train. Mỗi rule được kiểm tra giữ nguyên mọi quyết định train; conjunction chỉ có thể thu hẹp tập PERMIT nên vẫn có rủi ro FN ở dữ liệu mới.

Gate đã khóa: pooled recovery và precision không thấp hơn baseline, FPR không cao hơn, có ít nhất một cải thiện nghiêm ngặt; chỉ dùng WSC/time để phân xử khi chất lượng tương đương. Mẫu số thiếu lớp thì không promote. Bảng gộp confusion counts năm fold; các fold chồng lấn không phải năm population độc lập.

{validation_table}

**Chọn đi xác nhận:** alias A/B cho eWorkforce/request; alias A cho e-doc/entity. Không biến thể nào cải thiện e-doc/subject. Bỏ ID làm giảm recovery, kể cả phát sinh train FN, nên bị loại theo gate. Không đổi mặc định của learner A/B chính. WSC tăng ở alias được báo đầy đủ; overhead tái dựng dictionary của prototype được tính vào fit, không dùng để tuyên bố cải thiện thời gian. {link(VALID/'manifest.json', 'Manifest')}, {link(VALID/'summary.json', 'kết quả validation')}; đối chiếu native policy học **18/18 khớp** ở seed 1601.

## 4. Xác nhận hữu hạn trên các graph khác

### 4.1. Thiết kế đã khóa trước khi chấm

Nguồn là [bộ dữ liệu ReBAC của tác giả DTRM/DTRMU](https://www3.cs.stonybrook.edu/~stoller/software/ReBAC-Policies-for-DTRM-and_DTRMU.zip), đã có tại {link(ROOT/'datasets/benchmark_sources/research_registry.json', 'registry kèm hash')}. Chọn bốn replica 1–4 ở kích thước nhỏ nhất mỗi miền (eWorkforce=5; e-doc=75); development dùng replica 0. Tám graph đích khác graph nguồn và khác nhau theo hash. Đây là object model của tác giả có topology/thuộc tính khác, không phải chỉ đổi tên graph nguồn; không tuyên bố các replica là mẫu IID hoặc chưa từng được dùng trong mọi thí nghiệm lịch sử của dự án.

Huấn luyện lại **tám model nguồn** (hai miền × A/B × baseline/alias) trên graph nguồn và toàn bộ saved log phát triển. Chạy worker biệt lập chỉ nhận graph/log nguồn; khóa hash tất cả model trước khi evaluator mở policy chuẩn của đích. **Không fit trên đích**. Alias B/e-doc được giữ làm đối chứng bổ sung đã khai báo trong manifest, không phải lựa chọn thắng gate.

Khi đánh giá, chỉ biên dịch lại exact-type guard bằng graph công khai của đích; giữ nguyên các literal học được, hằng ID và action. Do export type có thể liệt kê ID, đây là giữ **logical rule**, không phải giữ từng byte policy xuất từ nguồn. Type model phải giống nhau. Kiểm tra native Java gồm 8 policy chuẩn và 32 policy học đã biên dịch: **40/40 khớp**. Đây là kiểm chứng bộ đánh giá/export, tách biệt hoàn toàn với câu hỏi policy học có khớp policy chuẩn hay không.

**Giới hạn quan trọng:** tên ID vẫn trùng nhiều giữa các replica; e-doc có toàn bộ subject ID trùng. Vì vậy gọi đúng là transfer sang graph/object population khác của cùng bộ benchmark, chưa chứng minh tổng quát sang subject có ID hoàn toàn mới. Không có target graph/label vào learner; ID trùng vẫn có thể giúp condition hằng ID chuyển được.

{population_table}

Universe U đã khai báo trước là `catalogue.subjects × catalogue.resources × catalogue.actions`, gồm cả tổ hợp type/action không được policy chuẩn cấp quyền. Policy chuẩn của mỗi graph sinh truth trong evaluator. Kết quả toàn U không phải lấy mẫu. FPR có nhiều DENY dễ, vì vậy phải đọc cùng FP, precision và Jaccard. Gộp bốn U theo cặp (population, request) mỗi miền; không gộp ID trùng thành cùng request.

### 4.2. Quyết định trên toàn universe

{transfer_table}

eWorkforce: alias giảm tổng FP **320** với từng learner (80 ở mỗi replica), FN giữ nguyên ở cả bốn graph. Tỷ lệ giảm FP chỉ **2,40% A / 3,78% B**, thấp hơn mức 33,33%/50,00% thấy ở validation. Precision vẫn thấp; không đạt mức chất lượng đủ để coi đã khôi phục tốt chính sách chuẩn.

e-doc: alias giảm FP nhưng thêm **3 FN** ở cả A/B, vì vậy không đạt tiêu chí giữ recovery. Kết quả transfer này cũng không thay thế mục tiêu FN subject split: fit nguồn ở đây dùng toàn bộ log, không giữ subject khỏi train. Không dùng kết quả đích để sửa lại alias hoặc chọn biến thể khác.

**0/32** phép chấm đạt FP=FN=0: đã kiểm chứng và bác bỏ exact semantic equivalence trên từng U đích trong pilot này. Không suy ra bất khả thi của phương pháp, hoặc equivalence trên mọi graph có thể có. Chi tiết từng population tại {link(TRANSFER/'full_universe_metrics.csv', 'bảng toàn U')} và {link(TRANSFER/'results.json', 'kết quả đầy đủ')}.

### 4.3. Log mới và ảnh hưởng phân bố nhãn

Evaluator tạo ba log mới cho mỗi graph bằng seed 7101/7103/7109: lấy 20% PERMIT chuẩn và 100 DENY ngẫu nhiên không hoàn lại trong từng log. Tổng 24 log, 96 phép chấm log; cùng graph nên không coi là 24 population độc lập. Những log này chỉ dùng đánh giá, không đưa vào learner.

Ví dụ eWorkforce_5_1/A baseline: log seed 7101 có TP=59, FP=2, TN=98, FN=1, precision **96,72%**; cùng policy trên toàn U có TP=300, FP=3374, TN=63861, FN=1, precision **8,17%**. Hai precision khác nhau do phân bố lấy mẫu PERMIT/DENY, không phải hai bộ thực thi bất đồng. Không dùng precision từ log mô phỏng này làm ước lượng precision triển khai. Các log lưu cùng từng thư mục population.

## 5. Kiểm tra, truy xuất và giới hạn nghiệm thu

- Full suite **263 passed**, có 14 cảnh báo matplotlib/pyparsing đã tồn tại; JUnit tại {link(DIAG/'tests.xml', 'tests.xml')}. Sau chỉnh chuẩn hóa schema JSON list/tuple, chạy lại **8/8** kiểm tra liên quan. Các kiểm tra mới bao gồm mất distinction do filtering, giữ quan hệ ID khi bỏ hằng ID, alias giữ train và thực sự thu hẹp quyền, recompile type guard và công thức confusion trên domain.
- Validation có 90 job và 18 native checks thành công. Transfer có 8 source fits, 32 lần chấm toàn U, 8 reference native + 32 learned native checks. Audit worker không có forbidden read; evaluator được phép đọc source policy. Đây là ranh giới truy cập ở mức runner/audit của dự án, không phải chứng nhận sandbox bảo mật.
- Transfer v1 dừng ở bước chuẩn bị trước mọi prediction đích: schema tương đương được biểu diễn list trong JSON và tuple trong parser. V2 chỉ sửa phép so canonical schema, giữ cấu hình/target/thuật toán; lưu {link(OUTPUT/'relational_population_transfer_2026-10-08_v1/preparation_issue.json', 'biên bản lần dừng')}. Các source file đích không cần sửa cú pháp.
- Manifest, model đã khóa, graph/log và source checks nằm tại {link(TRANSFER/'manifest.json', 'manifest transfer')}, {link(TRANSFER/'frozen_models.json', 'frozen models')}, {link(TRANSFER/'summary.json', 'summary')}. Các bảng trong báo cáo được sinh lại từ artifact bằng `experiments/report_relational_followup.py`; snapshot mã và receipt hash giữ trong các thư mục campaign.
- Không báo significance hoặc confidence interval từ năm fold chồng lấn hay bốn graph cùng template. Không ngoại suy sang schema mới, log thực hoặc nhiễu nhãn.

## 6. Việc tiếp theo theo bằng chứng

**Ưu tiên FP eWorkforce vẫn giữ nguyên.** Alias là một cải thiện nhỏ đã có đối chứng, chưa đủ để thay baseline mặc định. Vòng tiếp theo nên kiểm tra riêng cơ chế cung cấp DENY theo partition, nhất là Technician/Task, với ngân sách nhãn cố định và so random sampling; không coi request vắng là DENY. Nhãn benchmark phải đi qua evaluator/query protocol được khai báo, không mở policy chuẩn cho learner.

**Tiếp theo là FN phía subject e-doc.** Báo tỷ lệ partition/subject class có supervision trước khi học; thử riêng quy trình bổ sung log cho partition thiếu, hoặc đánh dấu không đủ bằng chứng. Giữ nguyên subject-heldout task: không đưa log của subject đích vào train rồi gọi là kết quả cùng bài toán. Partition chỉ có một subject như ApplicationAdmin cần một thiết kế khác (nhiều subject/population train hoặc prior được công khai); không thể tạo chứng cứ phân biệt từ train rỗng bằng tăng budget.

Các graph xác nhận và nhãn trong báo cáo này **đã được xem**. Nếu dùng chúng cho vòng sửa tiếp theo, phải chuyển thành development; khóa cấu hình trước khi chấm thêm graph/log chưa dùng, ưu tiên thiết kế ID không chồng lấn cùng topology thực sự khác. Scale/time và tích hợp static/log chưa được thực hiện trong vòng này. WSC/thời gian tiếp tục chỉ là tiêu chí phụ sau chất lượng.
'''
    REPORT.write_text(report)
    print(json.dumps(dict(report=str(REPORT), diagnosed=len(cases), validation_jobs=90,
                          transfer_populations=8, transfer_evaluations=32), ensure_ascii=False))


if __name__ == '__main__':
    main()
