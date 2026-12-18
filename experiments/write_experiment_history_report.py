import json
from collections import Counter
from pathlib import Path

ROOT=Path('/home/hi3phan/Data/NCKH/dtrm-integration/policy-mining-ewm-ahp')
OUT=ROOT/'outputs/experiment_history_20261005'
x=json.loads((OUT/'history.json').read_text())
v=json.loads((OUT/'validation.json').read_text())

def fmt(a):
    if a is None or a=='':return '—'
    if isinstance(a,float):return f'{a:.4f}'.rstrip('0').rstrip('.')
    return str(a).replace('|','/').replace('\n',' ')

def stat(g,k):
    s=g.get(k)
    if not s:return '—'
    return fmt(s['mean'])+((' ± '+fmt(s['std'])) if s['n']>1 else '')

def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+
                     ['| '+' | '.join(fmt(c) for c in row)+' |' for row in rows])+'\n'

main=[f'''# Thống kê toàn bộ thực nghiệm đã lưu — 05/10/2026

Đối chiếu hai checkout, nhận diện bản sao bằng đường dẫn tương đối và SHA-256; ưu tiên kết quả từng job, dùng file tổng hợp để bổ sung job chưa có ở cấp lá. Đây là **thống kê lại artifact lịch sử**, không chạy thêm benchmark.

Có **{v['record_count']:,} bản ghi kết quả** thuộc **{v['cohort_count']} nhóm thư mục/cohort**, trong đó **{v['statuses']['completed']:,} hoàn tất**, **180 lỗi**, **13 timeout**, **24 vượt ngân sách**. Tổng này bao gồm audit, smoke, control, thử nghiệm phát triển và các lần chạy lại; **không phải số phép lặp khoa học độc lập**. Đã loại {v['mirrored_copies_removed']} bản sao của artifact liên quan giữa hai checkout.

## 1. Cách đọc và phạm vi

- **Flow:** loại pipeline; **cohort:** một đợt/phiên bản lưu kết quả; **run:** một kết quả job hoặc summary ở cấp run. Các cấu hình khác nhau không được trộn khi tính chất lượng.
- **Completed** chỉ nói job chạy xong; F1 thấp, FP/FN lớn hoặc không thích nghi vẫn được giữ nguyên. Chỉ số trung bình dùng các run completed có phép đo; mỗi metric ghi số mẫu riêng trong dữ liệu chi tiết. Lỗi và timeout nằm trong mẫu số trạng thái.
- Quyền chưa quan sát là UNKNOWN ở nhánh log thiếu; kết quả full ACL không chứng minh chất lượng trên log thiếu. Oracle review là mô phỏng, không phải review bởi con người.
- Target recovery/holdout recovery của flow cũ khác recall/F1 trên toàn ACL. No-change không có target thì phục hồi để trống. Chất lượng cuối sau review không thay cho chất lượng đề xuất trước review.
- WSC chỉ so trực tiếp trong cùng ngôn ngữ. `local_seconds`, `batch_seconds`, `worker wall`, `process wall` là các phạm vi khác nhau. RSS tiến trình và bộ nhớ Python đo bằng tracemalloc được giữ ở hai cột riêng, đơn vị MiB.
- Scaling/population, seed, phiên bản code, track, scenario, ngân sách và tham số biểu diễn được giữ trong nhóm thống kê. Mean/std dùng SD mẫu; median/IQR có trong JSON. Một run không có SD ước lượng; ô trống là thiếu/không áp dụng, không phải 0.
- Có artifact profiling, kiểm chứng parser/evaluator, inventory và kế hoạch chưa chạy. Chúng được lưu trong inventory/manifest, không tính thành kết quả mining. Không khẳng định đã chạy hết bộ 70 ORAL2 hay toàn bộ ma trận kế hoạch.

## 2. Toàn bộ flow và cấu hình

| Flow | Đầu vào / dataset | Cấu hình và ý nghĩa |
|---|---|---|
| Static incremental / EWM–AHP | University, workforce, e-document; các run D6, RQ4, sensitivity, holdout và control | Triage → biclique/candidate tĩnh → scoring → review → cập nhật/semantic subsumption. Thử EWM, AHP, EWM–AHP, CRITIC–AHP; mặc định λ=0.5, CR≤0.1; có run đối chứng local/global, D6 on/off, offline. Tham số từng run lấy từ config lưu cùng kết quả. |
| ABAC relational pilot / Pareto | Ownership–membership–tenant, university, healthcare; Pareto chủ yếu ownership | `eq`, `contains`, `elem_of`; historical cap 2 relational + 2 static; support/diversity và budget/witness threshold là biến thực nghiệm. Pilot có delta holdout rỗng; không gộp với v2/v3. |
| ABAC relational v2 | Ba bộ ban đầu | 105 run chính = 3 dataset × 5 seed × 7 method; seed 19/73/211/503/2027; 8×120 requests, K=10, TTL=2. Static/recompute/incremental/Pareto/marginal/feedback-score/feedback-marginal. Fresh-seed 71 run là đợt khác, chưa đủ ma trận. |
| ABAC relational v3 | Ba bộ ban đầu | 60 = 3×5×4; seed 37/101/307/809/4093; baseline v2, reuse, compact, v3. So sánh tác dụng review reuse và compaction trên cùng scenario. |
| ORAL path synthetic | Project-teams, clinical-records, department-chain, graph tự dựng | Mỗi đợt chính 90 online +15 full-ACL greedy; path L2/L3, direct/static/no-feedback/recompute; 8×120, K=10 TTL=2, tổng path ≤4, cap 2+2. Đợt 03/10 xác nhận đợt 23/09 trên cùng bộ seed, không thành hai bộ mẫu độc lập. |
| Research baselines tác giả / tự triển khai | Legacy 3 bộ; ABAC-Lab project/workforce/e-document; ORAL tác giả và eWorkforce so sánh Iyer | Full ACL, incomplete logs 60–100%, dynamic supervised/review; đối chứng author-Xu, bottom-up, Iyer/FS-SEA và các arm incremental/recompute/ranking. Có nhiều lượt sửa adapter, heap/parser và tiếp tục campaign; xem code hash từng job. |
| Native DTRM audit | 5 source tác giả, gồm eWorkforce của bộ so sánh Iyer | 5 job sinh feature/ACL audit +60 tree job; biến criterion/tie-breaker/seed; audit feature/native learner, không đồng nhất với chất lượng bản tích hợp Python. |
| DTRM integration v1/v2 | ABAC và ORAL trong pilot | Feature → Boolean matrix → decision tree → permit rules → xử lý negation/merge/simplify. V2 quality 22 job; dynamic 161 kết quả /384 job kế hoạch; K=10 TTL=2, 1000 yêu cầu/batch ở review. |
| Graph path/shared3 pilot | Healthcare, project-management, university, eWorkforce, e-document ORAL2 tác giả | 3 backend, full ACL / entity hoặc edge holdout / log thưa / edge update; seed101, path≤3, shared3. V1/v3 là thử sửa lỗi/hiệu năng, V2 mới có manifest; V4 đóng băng 150 job. |
| DTRM + shared-witness/schema | Cùng 5 source/population với graph V4 | 3 variant ×5 dataset ×(5 static tracks +2 update arms)=105. Path≤3, tổng constraint path≤6, shared body3 atom, max candidates20000, postprocess budget200000; timeout120s, RAM16GiB, 1 thread; entity holdout20%, edge holdout5%, seed101. Không có log/review/EWM–AHP trong cohort này. |

## 3. Sổ các đợt chạy

`planned` là số job trong manifest gần nhất/có số jobs lớn nhất của nhóm thư mục, không cộng vào số run đã có. Một nhóm có nhiều manifest chưa chắc có một ma trận thống nhất; bảng Plans trong Excel giữ riêng từng manifest. Dấu —: không có danh sách jobs ở manifest, không suy từ số kết quả.
''']
main.append('### Tổng số bản ghi theo flow\n\n')
flow_rows=[]
for flow in sorted({r['flow'] for r in x['records']}):
    rs=[r for r in x['records'] if r['flow']==flow];counts=Counter(r['status'] for r in rs)
    flow_rows.append([flow,len(rs),counts['completed'],counts['failed'],counts['timeout'],counts['budget_exceeded']])
main.append(table(['Flow','Bản ghi','Hoàn tất','Lỗi','Timeout','Budget'],flow_rows))
main.append('\n### Chi tiết từng cohort\n\n')
main.append(table(['Cohort','Run lưu','Hoàn tất','Lỗi','Timeout','Budget','Planned'],[
    [c['cohort'],c['records'],c['statuses'].get('completed',0),c['statuses'].get('failed',0),
     c['statuses'].get('timeout',0),c['statuses'].get('budget_exceeded',0),c['planned_jobs']] for c in x['cohorts']]))
main.append('''
### Các phát hiện khi đối chiếu lịch sử

- `verified_campaign/pilot_quality`: file `results.json` có 43 dòng, **job leaf có 182 kết quả** (173 completed, 7 failed, 2 timeout), 11 dataset ID, 6 code hash. Vì vậy không dùng 43 dòng làm tổng cuối; cũng không xem 182 là một cohort đồng nhất về phiên bản.
- `verified_campaign/pilot_dynamic`: tìm được **156 kết quả completed** trong job leaf; file results tổng chưa có. Manifest đặt 324 job, nên đây vẫn là đợt chưa đủ kế hoạch.
- `pilot_dynamic` ban đầu: 55/156 completed, 101 lỗi; không thay thế hoặc xoá bằng lần sửa chạy lại.
- DTRM native audit có 65 job; 60 là tree, 5 là feature/ACL audit. Không tính năm feature audit như năm kết quả phục hồi policy.
- Các manifest `full_campaign_plan`, DTRM dynamic v1 và graph V2 chưa có kết quả không được ghi là đã chạy. Profiling và validation không được đổi thành mining jobs.
- Bốn summary `isolation_d6` không ghi dataset/seed/config đầy đủ; giữ nhãn `not_recorded`, không suy dataset từ kết quả hoặc tên cấu hình old/pkg.

## 4. Kết quả chính có thể dùng trình bày

### 4.1 Static / EWM–AHP trước nhánh relational

Bảng dưới lấy riêng đợt `rq4_rerun_20260831`; không ghép với đợt multiseed trước đó hay smoke seed42. F1 cuối là chất lượng policy sau toàn flow, có review. Phụ lục chứa toàn bộ holdout sweep, batch sensitivity, D6 on/off và offline baseline, kể cả các cohort tail.
''')
main.append(table(['Dataset','Scoring','n','F1 cuối','Holdout recovery','Review','WSC','Local s','Global s','Speedup'],
    [[g['dataset'],g['method'],g['completed'],stat(g,'f1'),stat(g,'holdout_recovery'),stat(g,'review_calls'),stat(g,'wsc'),stat(g,'local_seconds'),stat(g,'global_seconds'),stat(g,'speedup')]
     for g in x['groups'] if g['cohort']=='rq4_rerun_20260831']))
main.append('''
### 4.2 Relational v2/v3

Trong v2, feedback-score phục hồi 100% target và 100% quyền target trong 15 scenario; incremental/recompute phục hồi target trung bình 76.67%. Cải thiện đi kèm WSC tăng từ 22.33 lên 27.40; không được diễn giải WSC thấp của baseline thiếu quyền là tốt hơn.

Trong v3, cả bốn arm đều phục hồi target 100%. Tái sử dụng review và compaction làm reviews trung bình **66.87→43.40 (−35.10%)**, review lặp **14.47→9.00**, WSC **28.87→21.93 (−24.02%)**. Đây là kết quả trên ba benchmark nhỏ và oracle review. CI thời gian có chứa 0; chưa chứng minh v3 nhanh hơn v2.
''')
for cohort in ['relational/flow_v2_final','relational/flow_v3_final']:
    main.append('#### '+cohort+'\n\n')
    main.append(table(['Dataset','Method','n','Target recovery','Review','Review lặp','WSC','Batch time (s)'],
       [[g['dataset'],g['method'],g['completed'],stat(g,'holdout_recovery'),stat(g,'review_calls'),stat(g,'review_repeats'),stat(g,'wsc'),stat(g,'batch_seconds')]
        for g in x['groups'] if g['cohort']==cohort]))
main.append('''
### 4.3 Path nhiều bước trên graph tự dựng

Đợt xác nhận 03/10: L3/no-feedback/recompute phục hồi toàn bộ quyền target; L2 trung bình 77.47%, direct25%, static0%. L2 không biểu diễn đủ department-chain; L3 khắc phục trên graph này. Full-ACL greedy khớp quyền trong 15/15 run, ba rule/policy, WSC9/10/10, không cần ID fallback. Đây là regression và kiểm tra biểu diễn, **không phải bằng chứng chính trên graph thực**.
''')
main.append(table(['Dataset','Method','Track','n','Quyền target','Review','WSC','Wall s'],
    [[g['dataset'],g['method'],g['track'],g['completed'],stat(g,'target_recovery'),stat(g,'review_calls'),stat(g,'wsc'),stat(g,'wall_seconds')]
    for g in x['groups'] if g['cohort']=='oral_paths/main_20261003']))
main.append('''
### 4.4 Graph pilot V4 so với DTRM/shared-witness

Graph V4: **134/150 completed, 16 budget-exceeded**. Trên full ACL, graph path vẫn bỏ sót healthcare81 quyền, eWorkforce28, e-document2; university bị giới hạn ngân sách. DTRM có feature/decision-tree biểu diễn tốt hơn trong cùng pilot. Chưa đủ điều kiện mở rộng graph path.

DTRM/shared/schema: **99/105 completed, 6 budget-exceeded**, tất cả lỗi ngân sách là e-document edge-update. **15/15 job full ACL khớp quyền, FP=FN=0**. Shared-witness chưa cải thiện prediction trong 25 thiết lập static/holdout: ba variant có cùng tập quyền dự đoán. WSC e-document277 thay cho280 chỉ xuất hiện ở bản shared không schema; không suy thành cải thiện chất lượng khái quát.
''')
for cohort in ['research/rebac_graph_pilot_20261005_v4','research/dtrm_shared_pilot_20261005']:
    main.append('#### '+cohort+' — full ACL\n\n')
    main.append(table(['Dataset','Backend','Trạng thái','TP','FP','FN','F1','WSC','Features','Wall s','RSS MiB'],
        [[r['dataset'],r['method'],r['status'],r['tp'],r['fp'],r['fn'],r['f1'],r['wsc'],r['features'],r['wall_seconds'],r['rss_mib']]
         for r in x['records'] if r['cohort']==cohort and r['track']=='full_acl']))
main.append('''
#### Khái quát trên entity/cạnh chưa thấy — DTRM baseline ở pilot shared

Các số dưới đây là **một seed/population**, không có cơ sở tính CI theo nhiều quần thể. F1 edge-unseen trên toàn miền có thể cao dù F1 riêng delta thấp; cần đọc cả hai.
''')
main.append(table(['Dataset','Track','F1 test','F1 delta','FP','FN','WSC'],[
    [r['dataset'],r['track'],r['f1'],r['edge_delta_f1'],r['fp'],r['fn'],r['wsc']]
    for r in x['records'] if r['cohort']=='research/dtrm_shared_pilot_20261005' and r['method']=='dtrm' and r['track'] in ['new_subject','new_resource','both_new','edge_unseen']]))
main.append('''
### 4.5 Cập nhật và log thiếu

DTRM dynamic v2: 160 completed +1 timeout /161 kết quả lưu, còn thiếu so với manifest384. Nhánh supervised của DTRM có 18 run hoàn tất, trong 12 run có thay đổi đạt F1 cuối1 trên university/healthcare/project-management. Nhánh review của DTRM có54 run nhưng chưa khôi phục đầy đủ ở các scenario thay đổi; số review0 không tự chứng minh tiết kiệm review nếu miner không đề xuất được chỉnh sửa.

Pilot shared có 12 cặp incremental/recompute hoàn tất trên bốn domain ngoài e-document; các snapshot khớp quyền. Chưa kết luận lợi thế tốc độ từ một seed; e-document vượt ngân sách ở cả hai arm. Graph path và DTRM phải được đọc riêng về tính đúng của chỉ mục và khả năng phục hồi policy.

Log thiếu/positive-only được giữ riêng. Graph pilot cho thấy nhiều FP khi thiếu DENY, còn DTRM có partition không đủ giám sát. Không lấy F1=1 ở full ACL để công bố nhánh log thiếu khả thi.

## 5. Đọc các kết quả baseline quốc tế

Nền feature–Boolean matrix–decision tree–policy tham khảo [DTRM, Bui–Stoller, SACMAT2020](https://www3.cs.stonybrook.edu/~stoller/papers/sacmat2020.pdf); generalize/merge/simplify ABAC tham khảo [Xu–Stoller](https://www3.cs.stonybrook.edu/~stoller/policy-mining/). Tên `author_xu` và native audit trong sổ kết quả là lượt gọi/đối chiếu mã tác giả với adapter; DTRM Python, graph path/shared3, review và cập nhật là implementation/tích hợp của hệ thống. Không gọi toàn bộ pipeline là thuật toán tự phát minh, cũng chưa gọi bản Python là tái lập chính xác mọi bước mã tác giả.

Các lượt FS-SEA/Iyer ít, có lỗi adapter/heap và khác ngôn ngữ; một run completed không đủ làm ranking SOTA. So sánh chất lượng chỉ trên cùng nguồn quyền, supervision và evaluator; so WSC thêm điều kiện cùng ngôn ngữ. Chi tiết từng job quốc tế có trong phụ lục và Excel, kể cả các lần lỗi.

## 6. File chi tiết và giới hạn thống kê

- [Phụ lục theo toàn bộ dataset/cấu hình](EXPERIMENT_HISTORY_DETAILS_2026-10-05.md): từng nhóm cấu hình, mean±SD, số completed/total, FP/FN/F1, phục hồi, WSC, review, thời gian/RSS.
- [Dữ liệu hợp nhất](../outputs/experiment_history_20261005/history.json): cấu hình nguyên bản, nhóm metric kèm n/mean/std/median/IQR/min/max, sổ artifact và bản sao.
- [Từng run CSV](../outputs/experiment_history_20261005/runs.csv) và [kiểm tra tổng số](../outputs/experiment_history_20261005/validation.json).
- Excel gồm hướng dẫn, cohort, nhóm cấu hình, từng run, config nguyên bản và từng manifest. Cột source + SHA cho phép truy ngược kết quả. Config dài hơn giới hạn ô Excel được dẫn về JSON nguyên bản.

Không tính một F1/WSC/thời gian trung bình cho tất cả flow. Bộ lưu hiện tại không bảo đảm giữ mọi lần chạy đã từng thực hiện rồi xoá hoặc không ghi log; bản thống kê này bao phủ **toàn bộ kết quả có thể tìm được trong hai checkout tại thời điểm rà soát**. Các giá trị thiếu chưa được tái đo. Quyết định tiếp theo vẫn là phân tích feature/rule và kiểm chứng pilot độc lập, chưa mở toàn bộ70 ORAL2.
''')
(ROOT/'docs/EXPERIMENT_HISTORY_2026-10-05.md').write_text('\n'.join(main))
details=['# Phụ lục: toàn bộ nhóm cấu hình thực nghiệm\n\nNgày 05/10/2026. Mean ± SD mẫu của completed có phép đo. — là thiếu/không áp dụng. Không gộp code hash, population, budget hay track khác nhau. Xem Excel/JSON để lấy median, IQR và n riêng từng metric.\n']
for c in x['cohorts']:
    details.append('## '+c['cohort']+'\n\n')
    gs=[g for g in x['groups'] if g['cohort']==c['cohort']]
    if not gs:
        details.append('Chỉ có kế hoạch/manifest, chưa tìm được kết quả run.\n');continue
    rows=[]
    for i,g in enumerate(gs,1):
        conf='; '.join(k+'='+fmt(g[k]) for k in ['completeness','path_length','top_k','ttl','witness_threshold','criterion','variant','tie_breaker','batches','requests','constraint_limit','static_limit','max_candidates','entity_fraction','edge_fraction','timeout','size','population','holdout_count','holdout_strategy','holdout_scope','weighting_mode','weight_lambda','semantic_subsumption','min_support','d6'] if g.get(k) is not None and g.get(k)!='')
        conf+='; code='+str(g.get('code_hash',''))[:10]+'; seeds='+','.join(g['seeds'])
        rows.append([g['dataset'],g['method'],g['track'],g['scenario'],g['arm'],conf,
                     str(g['completed'])+'/'+str(g['runs']),stat(g,'fp'),stat(g,'fn'),stat(g,'f1'),stat(g,'jaccard'),
                     stat(g,'holdout_recovery'),stat(g,'target_recovery'),stat(g,'review_calls'),stat(g,'wsc'),g['language'],
                     stat(g,'wall_seconds'),stat(g,'batch_seconds'),stat(g,'rss_mib'),stat(g,'tracemalloc_mib')])
    details.append(table(['Dataset','Method','Track','Scenario','Arm','Cấu hình','Done/total','FP','FN','F1','Jaccard','Holdout','Quyền target','Review','WSC','Ngôn ngữ','Wall s','Batch s','RSS MiB','Python MiB'],rows))
(ROOT/'docs/EXPERIMENT_HISTORY_DETAILS_2026-10-05.md').write_text('\n'.join(details))
print('Wrote reports;',len(x['records']),'records;',len(x['groups']),'config groups')
