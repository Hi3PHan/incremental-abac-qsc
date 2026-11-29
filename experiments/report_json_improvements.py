"""Create a paired confirmation report without selecting or dropping seeds."""
from pathlib import Path
import argparse
import csv
import json
import sys
from os.path import relpath

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.incremental.json_mining import read_document,write_json
from src.incremental.json_survival import kaplan_meier

SEEDS=[7,11,23,47,101]


def pct(value):
    return 'N/A' if value is None else f'{100*value:.2f}%'


def aggregate(rows):
    total=lambda name:sum(r[name] for r in rows)
    return dict(seeds=len(rows),reviewed=total('reviewed'),approved=total('approved'),
        review_precision=total('approved')/total('reviewed') if total('reviewed') else None,
        recovered=total('recovered'),targets=total('targets'),
        recovery_rate=total('recovered')/total('targets') if total('targets') else None,
        recovered_permissions=total('recovered_permissions'),target_permissions=total('target_permissions'),
        permission_recovery_rate=total('recovered_permissions')/total('target_permissions') if total('target_permissions') else None,
        known_deny_records=total('known_deny_records'),known_deny_screened=total('known_deny_screened'),
        filtered_by_feedback=total('filtered_by_feedback'),seconds=total('seconds'),
        final_wsc=total('final_wsc'),final_rules=total('final_rules'))


def report(development,confirmation,output):
    development,confirmation,output=map(Path,[development,confirmation,output]);output.mkdir(parents=True,exist_ok=True)
    dev=read_document(development/'results.json');rows=read_document(confirmation/'results.json')
    if {(r['seed'],r['profile']) for r in rows}!={(s,p) for s in SEEDS for p in ['baseline','evidence-v2']} or len(rows)!=10:
        raise ValueError('confirmation must include exactly both profiles on all five predeclared seeds')
    by={(r['seed'],r['profile']):r for r in rows};pooled={}
    for profile in ['baseline','evidence-v2']:
        pooled[profile]=aggregate([by[(s,profile)] for s in SEEDS])
        events=[event for seed in SEEDS for event in read_document(confirmation/f'seed_{seed}/{profile}/local/survival.json')]
        pooled[profile]['survival']=kaplan_meier(events,5)
    pairs=[]
    for seed in SEEDS:
        a,b=by[(seed,'baseline')],by[(seed,'evidence-v2')]
        pairs.append(dict(seed=seed,precision_delta=b['review_precision']-a['review_precision'] if a['review_precision'] is not None and b['review_precision'] is not None else None,
             recovery_delta=b['recovery_rate']-a['recovery_rate'],permission_delta=b['permission_recovery_rate']-a['permission_recovery_rate'],
             review_calls_delta=b['reviewed']-a['reviewed'],rmst_delta=b['rmst']-a['rmst']))
    verification=[]
    for study,seeds in [(development,[42]),(confirmation,SEEDS)]:
        for seed in seeds:
            entries=read_document(study/f'seed_{seed}/equivalence.json')
            if not all(e['equal'] for e in entries):raise ValueError('local/global mismatch')
            verification.extend(entries)
    write_json(output/'comparison.json',dict(development=dev,confirmation=rows,paired_differences=pairs,
        pooled_confirmation=pooled,local_global_comparisons=len(verification),all_equivalent=True))
    with (output/'paired_results.csv').open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    with (output/'paired_differences.csv').open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(pairs[0]));writer.writeheader();writer.writerows(pairs)
    # Standard scientific plotting; raw data remain available beside the figure.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(13,4),sharey=True)
    for ax,metric,title in zip(axes,['recovery_rate','permission_recovery_rate','review_precision'],
                            ['Complete target recovery','Missing permission recovery','Review precision']):
        for y,seed in enumerate(SEEDS):
            a=by[(seed,'baseline')][metric];b=by[(seed,'evidence-v2')][metric]
            if a is None or b is None:continue
            color='#94a3b8' if b>=a else '#d97706'
            ax.plot([100*a,100*b],[y,y],color=color,linewidth=1.8)
            ax.scatter([100*a],[y],c='#64748b',label='Baseline' if y==0 else None,s=40,zorder=3)
            ax.scatter([100*b],[y],c='#2563eb',label='Evidence v2' if y==0 else None,s=40,zorder=3)
        ax.set_xlim(-2,102);ax.set_xlabel('Percent');ax.set_title(title);ax.grid(axis='x',alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_yticks(range(len(SEEDS)),[f'Seed {s}' for s in SEEDS]);axes[0].invert_yaxis();axes[0].legend(loc='lower right',fontsize=8)
    fig.suptitle('Paired confirmation: same requests, targets, horizon and review budget',fontsize=12)
    fig.tight_layout();fig.savefig(output/'paired_confirmation.png',dpi=200);fig.savefig(output/'paired_confirmation.svg');plt.close(fig)
    a,b=pooled['baseline'],pooled['evidence-v2'];d={r['profile']:r for r in dev}
    text=f'''# Cải thiện thực nghiệm JSON — 24/10/2026

Đã thêm cấu hình tùy chọn `evidence-v2`, giữ nguyên evaluator, catalogue, policy chuẩn, cách chia target, số yêu cầu, thời hạn theo dõi và Top-K review. Cấu hình được chọn trên seed phát triển 42 rồi đóng băng trước năm seed xác nhận 7, 11, 23, 47, 101.

## Thay đổi thuật toán

1. Chọn bằng chứng theo nhóm role/department × resource type. Các thuộc tính hằng hoặc quá chung không đủ để tự đẩy một request vào graph. ID, timestamp và số lượt truy cập thật trong tape được giữ nguyên; không dùng nhãn oracle trong bước chọn bằng chứng.
2. Giữ miner graph cũ, bổ sung các giả thuyết tối đa hai điều kiện tĩnh, có cả phía subject và object, từ bộ máy pattern hiện có. Giả thuyết cần ít nhất 4 quyền quan sát, 2 batch, 2 subject và 2 object.
3. Mỗi Top-10 ưu tiên tối đa 9 vị trí cho nguồn graph và dành 1 vị trí cho giả thuyết ngắn khi hai nguồn đều có đủ ứng viên; nguồn còn trống được nguồn kia dùng. Ngân sách review không tăng.
4. Dùng phản ví dụ đã được reviewer xác nhận với TTL cố định 2 batch. Kiểm tra các Deny đã có trong P0 trước review; không dùng các Permit target chưa biết để sàng lọc.

Các mẫu không có quan hệ được bật bằng `include_static_patterns`; mặc định cũ vẫn tắt. Hai điểm mở rộng trong pipeline mặc định trả nguyên dữ liệu/thứ tự. Chế độ `baseline` tiếp tục có thể chạy để đối chiếu.

## Kết quả phát triển — seed 42

| Chỉ số | Baseline | Evidence v2 |
|---|---:|---:|
| Review precision | {pct(d['baseline']['review_precision'])} | {pct(d['evidence-v2']['review_precision'])} |
| Phục hồi quyền còn thiếu | {pct(d['baseline']['permission_recovery_rate'])} | {pct(d['evidence-v2']['permission_recovery_rate'])} |
| Target phục hồi đủ | {d['baseline']['recovered']}/{d['baseline']['targets']} | {d['evidence-v2']['recovered']}/{d['evidence-v2']['targets']} |
| Lượt review | {d['baseline']['reviewed']} | {d['evidence-v2']['reviewed']} |

Đây là tập phát triển, không dùng để chứng minh khả năng tổng quát của cấu hình được chọn.

## Xác nhận trên năm seed chưa dùng chọn cấu hình

| Seed | Precision cũ → mới | Phục hồi quyền cũ → mới | Target đủ cũ → mới |
|---|---:|---:|---:|
'''
    for seed in SEEDS:
        old,new=by[(seed,'baseline')],by[(seed,'evidence-v2')]
        text+=f"| {seed} | {pct(old['review_precision'])} → {pct(new['review_precision'])} | {pct(old['permission_recovery_rate'])} → {pct(new['permission_recovery_rate'])} | {old['recovered']}/{old['targets']} → {new['recovered']}/{new['targets']} |\n"
    text+=f'''
![So sánh từng seed xác nhận](paired_confirmation.png)

Gộp các lượt chạy xác nhận: precision {pct(a['review_precision'])} → **{pct(b['review_precision'])}**; phục hồi quyền {pct(a['permission_recovery_rate'])} → **{pct(b['permission_recovery_rate'])}**; target phục hồi đủ {a['recovered']}/{a['targets']} → **{b['recovered']}/{b['targets']}**. Đây là tỷ lệ gộp theo tổng mẫu số, không phải trung bình không trọng số của các tỷ lệ từng seed. Các target ở đây là các lần xuất hiện trong thí nghiệm, không phải số rule nghiệp vụ khác nhau.

Review giảm từ {a['reviewed']} xuống {b['reviewed']} lượt. Ngoài review, cấu hình mới đã sàng lọc {b['known_deny_records']} record theo Deny công khai và {b['known_deny_screened']} lượt ứng viên vi phạm Deny; {b['filtered_by_feedback']} lượt ứng viên bị chặn bởi phản ví dụ còn hiệu lực. Review precision là độ chính xác trong hàng đợi thực sự được review, không phải độ chính xác trên toàn bộ đề xuất thô. Reviewer là oracle mô phỏng kiểm tra tập quyền; số lượt gọi không quy đổi thành thời gian chuyên gia.

'''
    for key,label in [('precision_delta','Precision'),('recovery_delta','Tỷ lệ target phục hồi đủ'),('permission_delta','Tỷ lệ quyền phục hồi')]:
        regress=[p for p in pairs if p[key] is not None and p[key]<0]
        text+=f"{label} giảm ở {len(regress)}/5 seed: {', '.join(str(p['seed']) for p in regress) or 'không có'}. "
    text+="Không loại các trường hợp giảm khỏi báo cáo.\n\n"
    text+=f'''## Recovery và kiểm chứng

Các target chưa phục hồi ở batch 7 được kiểm duyệt phải, thời lượng 7−2=5 batch. RMST tại H=5: {a['survival']['rmst']:.3f} → {b['survival']['rmst']:.3f} batch. Phục hồi đủ yêu cầu mọi quyền delta trên mọi ngữ cảnh liên quan; không thay bằng tỷ lệ quyền phục hồi một phần.

Cả {len(verification)} cặp đối chiếu local/global trên phát triển và xác nhận đều trùng quyết định. Mỗi batch vẫn có 120 request raw, cùng tape giữa hai phương pháp. Sau mọi cập nhật phải thỏa policy tham chiếu đang có hiệu lực và không cấp quyền bị Deny cấm.

Số liệu chi tiết: [comparison.json](comparison.json), [paired_results.csv](paired_results.csv), [paired_differences.csv](paired_differences.csv). Protocol, cấu hình, tape, ledger sàng lọc, batch metrics, policy và survival từng target nằm trong các thư mục chạy gốc. Hash mã nguồn, nguồn JSON và catalogue được lưu trong protocol; tham số đã chọn nằm trong `reviews/json-mining-improvement-20261024/selected_profile.json`.

Thử nghiệm trên catalogue và request mô phỏng từ 100 câu đã diễn giải. Catalogue được dựng từ toàn nguồn; năm seed không phải năm miền dữ liệu độc lập. Không có tuyên bố kiểm định ý nghĩa thống kê hoặc chứng nhận ý định nghiệp vụ. Thời gian thực thi chỉ mô tả lượt chạy; nhánh local vẫn tính đối chứng global nên không coi đó là speedup thuần.

## Chạy cấu hình mới

```bash
.research-venv/bin/python experiments/run_incremental.py \\
  --input-mode json-mine --mining-profile evidence-v2 \\
  --input-json docs/examples/json_mining/source.json \\
  --repairs-json docs/examples/json_mining/repairs.json \\
  --catalogue-json docs/examples/json_mining/catalogue.json \\
  --output outputs/json_mining_evidence_v2
```

Dùng `--mining-profile baseline` để chạy lại cấu hình trước. Nghiên cứu đối chiếu có thể chạy bằng `experiments/evaluate_json_improvements.py`; `experiments/report_json_improvements.py` yêu cầu đủ cả năm seed trước khi xuất báo cáo xác nhận.
'''
    (output/'BAO_CAO_CAI_THIEN.md').write_text(text,encoding='utf-8')
    protocol=ROOT.parent/'reviews/json-mining-improvement-20261024'
    with (output/'BAO_CAO_CAI_THIEN.md').open('a',encoding='utf-8') as file:
        file.write(f"\nDẫn chứng chạy: [protocol xác nhận]({relpath(confirmation/'protocol.json',output)}), "
                   f"[cấu hình đã khóa]({relpath(protocol/'selected_profile.json',output)}), "
                   f"[kiểm tra chất lượng]({relpath(protocol/'quality_checks.json',output)}), "
                   f"[bản mã và dữ liệu đã đánh giá]({relpath(protocol/'evaluated_source',output)}).\n")
    (output/'REVIEW_PRECISION_RECOVERY_V2.md').write_text(f'''# Review precision và recovery sau cải tiến — 24/10/2026

Đây là kết quả gộp năm seed xác nhận 7, 11, 23, 47, 101; seed 42 chỉ dùng phát triển và được loại khỏi các mẫu số dưới đây.

## Review precision

Precision cũ = {a['approved']}/{a['reviewed']} = **{pct(a['review_precision'])}**. Precision mới = {b['approved']}/{b['reviewed']} = **{pct(b['review_precision'])}**.
Mỗi quan sát là một lượt đề xuất thực sự được oracle review. Chỉ chấp nhận khi có quyền mới và mọi quyền tăng thêm thuộc policy tham chiếu đang có hiệu lực. Mẫu số không gồm đề xuất chưa đến lượt, bị sàng lọc trước review hoặc bỏ qua do dư thừa. Đây không phải precision của bộ trích xuất ngôn ngữ tự nhiên.

Cấu hình mới chọn bằng chứng theo thuộc tính có ý nghĩa và dùng Deny/feedback đã biết để loại các trường hợp rõ ràng không phù hợp trước review. Vì vậy cần đọc precision cùng số review và tỷ lệ phục hồi; không diễn giải riêng tỷ lệ này như độ đúng của toàn bộ đề xuất thô. Không tăng ngân sách: mỗi ngữ cảnh/batch vẫn Top-10.

## Target và phục hồi

Target là nhóm nguồn có cùng tập quyền trên catalogue/ngữ cảnh đã đóng băng. Tách nhóm trùng nghĩa trước khi chia P0; chỉ target có delta chưa được P0 bao phủ mới được tính. Phục hồi đủ yêu cầu bao phủ toàn bộ delta trên mọi ngữ cảnh liên quan.

Tổng cộng có {a['targets']} lần xuất hiện target qua năm seed, không phải {a['targets']} rule nghiệp vụ độc lập. Phục hồi đủ tăng **{a['recovered']}/{a['targets']} → {b['recovered']}/{b['targets']}**. Phục hồi quyền còn thiếu tăng **{pct(a['permission_recovery_rate'])} → {pct(b['permission_recovery_rate'])}**; không dùng tỷ lệ quyền để thay cho phục hồi đủ target.

## Survival và kiểm duyệt phải

Recovery is evaluated using survival analysis, treating rules not yet recovered in the final batch as right-censored observations.

Target kích hoạt ở batch 2. Nếu phục hồi lần đầu ở batch r, event=true và duration=r−2. Nếu chưa phục hồi ở batch 7, event=false, first_recovery_batch=null và duration=5. Không coi thời điểm kiểm duyệt là thời điểm phục hồi.

| Chỉ số | Baseline | Evidence v2 |
|---|---:|---:|
| Sự kiện phục hồi đủ | {a['recovered']} | {b['recovered']} |
| Kiểm duyệt phải | {a['targets']-a['recovered']} | {b['targets']-b['recovered']} |
| RMST tại H=5 batch | {a['survival']['rmst']:.3f} | {b['survival']['rmst']:.3f} |
| Trung vị thời gian phục hồi | Chưa xác định | Chưa xác định |

Kaplan–Meier dùng S(t) là xác suất chưa phục hồi. Khi event và censor cùng thời điểm, các event dùng risk set trước khi loại censor. RMST là thời gian chờ bị giới hạn bởi H; số target phục hồi đủ tăng nhưng cải thiện RMST còn nhỏ, nên chưa kết luận phục hồi sớm vượt trội.

[comparison.json](comparison.json) có đường KM gộp, dữ liệu từng seed và chênh lệch ghép cặp. File survival từng target nằm trong thư mục xác nhận. Các seed dùng cùng catalogue giả lập và có thể lặp lại rule nguồn; không có kiểm định ý nghĩa thống kê hay khoảng tin cậy dựa trên giả định các target độc lập.

Precision giảm ở seed 7 và phục hồi đủ giảm ở seed 11. Xem toàn bộ trường hợp và biểu đồ trong [báo cáo cải tiến](BAO_CAO_CAI_THIEN.md).

Tham khảo định nghĩa: [NIST về censoring](https://itl.nist.gov/div898/handbook/apr/section1/apr131.htm), [NIST về Kaplan–Meier](https://www.itl.nist.gov/div898/handbook/apr/section2/apr215.htm).
''',encoding='utf-8')
    print(json.dumps(pooled,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--development',type=Path,required=True)
    parser.add_argument('--confirmation',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();report(args.development,args.confirmation,args.output)


if __name__=='__main__':main()
