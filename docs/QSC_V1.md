# QSC v1: cấu hình thực nghiệm đã được kiểm định

QSC v1 giảm số lượt hỏi reviewer ở cùng policy/Full/Permission của đối chứng. Chỉ dùng phản hồi từ chối thực trước đó trong cùng batch và quan hệ chứa toàn bộ phạm vi NewAllow còn lại. Không gán nhãn sai cho từng quyền, không dùng nhãn oracle của proposal chưa duyệt để suy diễn, không xét thêm proposal ngoài chuỗi danh nghĩa K10 để dùng chỗ trống.

Bộ chạy này tích hợp phiên bản đã xác nhận vào dự án với cấu hình có thể gọi trực tiếp. `vendor/qsc_v1` chứa bản sao byte của native runtime đã khóa; `src/qsc` cung cấp API, CLI, xuất kết quả và hậu kiểm. Engine chạy trong tiến trình riêng để không trộn với `src/incremental` hoặc `src/research` đang có. Đây là cấu hình benchmark log tổng hợp có reviewer mô phỏng hoàn hảo, không phải dịch vụ cấp quyền production hoặc API cho reviewer con người.

## Chạy một lần thực nghiệm

Từ thư mục gốc dự án:

```sh
.research-venv/bin/python experiments/run_qsc.py describe
.research-venv/bin/python experiments/run_qsc.py run \
  --dataset workforce --seed 31119 --strategy diverse \
  --output outputs/qsc/workforce_31119_diverse
.research-venv/bin/python experiments/run_qsc.py verify outputs/qsc/workforce_31119_diverse
```

Lệnh tương đương: `.research-venv/bin/python -m src.qsc run ...`. Output phải là đường dẫn mới; kể cả thư mục cũ rỗng cũng bị từ chối, không tự ghi đè hoặc giả làm resume. Lỗi/timeout giữ kết quả chưa hoàn tất, không có completed receipt. Dùng đường dẫn khác để thử lại và không đếm retry là mẫu độc lập.

`--dataset`: `university`, `workforce`, `edocument`. `--strategy`: `tail`, `diverse`, `random`. Seed bắt buộc truyền rõ. Lệnh chỉ chạy một seed/strategy, không tự mở một campaign hay tuyên bố xác nhận mới. Dùng lại seed đã công bố là replay, không phải seed độc lập mới.

Đối chứng cùng seed/strategy:

```sh
.research-venv/bin/python experiments/run_qsc.py run \
  --dataset workforce --seed 31119 --strategy diverse --profile baseline \
  --output outputs/qsc/workforce_31119_diverse_baseline
```

`qsc` là mặc định của bộ chạy chuyên dụng này. `baseline` giữ V ở University/eDocument và QSW ở Workforce, chỉ tắt compression. Các runner/pipeline khác của dự án giữ cấu hình của chúng. Không bật QSC ngầm trong các flow JSON, relational hay real-log.

## API Python

```python
from src.qsc import profile_config, run_experiment, verify_result

config = profile_config("workforce", "qsc")  # bản sao dict, không sửa registry
summary = run_experiment(
    dataset="workforce", seed=31119, strategy="diverse",
    output="outputs/qsc/python_workforce_31119_diverse",
)
print(summary["actual_feedback"], summary["inferred_rejections"])
verify_result(summary["output"])
```

API chỉ nhận dataset đã kiểm định và protocol cố định: 960 events, 8 batch ×120, 2 holdout được yêu cầu, K10. Nó kiểm checksum catalogue, source bundle và config trước khi chạy. Muốn sửa data/config/core cần phiên bản và nghiên cứu mới, không bỏ kiểm tra hash rồi tiếp tục gọi là qsc-v1.

## Kết quả xuất ra

- `protocol.json`: spec/config, source/runtime/integration hashes và thời điểm khóa trước sinh input.
- `config.json`, `requests.json`: cấu hình cố định và tape đã sinh, có hash trong summary/receipt.
- `final_policy.json`, `batch_policies.json`: policy cuối và từng batch.
- `review_sequence.json`: feedback thực. `actual_feedback` và `total_reviewed` chỉ đếm các lượt hỏi reviewer; `total_approved` chỉ đếm actual approvals.
- `operational_trace.json.gz`: `nominal_order`, `nominal_review_selection`, `rejection_implied`, `rejection_proofs` tách khỏi actual `review_order`/`review_selection`. Mỗi suy diễn chiếm vị trí danh nghĩa nhưng không tốn feedback thực và không nhường chỗ cho proposal thứ11.
- `ranking_trace.json.gz`: tính toán Q/AHP ở từng vị trí danh nghĩa. Một ranking event không nhất thiết là actual feedback.
- `targets.csv`, `batch_metrics.csv`, `summary.json`: phục hồi target và số đo theo stream. Stream không có target đo được giữ Full/RMST là NA, không đổi thành 100%; RP của stream không actual review là 0.
- `evaluation_reference.json.gz`: dữ liệu đánh giá/oracle mô phỏng; không dùng như input predictor hoặc memory suy diễn. Ba cache algorithm/reviewer/evaluation tách biệt.
- `audit.json`: dựng lại NewAllow/Q/AHP, whole-scope proof, actual/nominal budget, approve validity, policy P₀, compaction semantics và target metrics từ lượt chạy.
- `receipt.json`: biên nhận cuối sau audit đạt, checksum của mọi artifact và phiên bản integration. `verify` chỉ kiểm toàn vẹn/phiên bản của biên nhận, không chạy lại semantic audit; đây không phải chữ ký mật mã chống sửa có chủ đích cả receipt và artifacts.

Source/config/runtime sửa sau một lần chạy làm `verify` báo khác phiên bản. Giữ phiên bản cũ cùng outputs khi tái lập. Các trường thời gian của native engine là thông tin chẩn đoán, không dùng làm chứng cứ speedup trong bộ này.

## Căn cứ và phạm vi

Native source nghiên cứu đầy đủ: `0bdffd9eb82abc9ca804e4fd7c775a94c3d37fa1826b64f659e5fc699571ac1e`. Hash này gồm cả experiment/tests của study; runtime subset có bundle hash riêng trong `vendor/qsc_v1/manifest.json`. Các file native trong subset giữ nguyên byte, không phải port thuật toán sang pipeline chính khác.

Workforce trước: 24 seed mới 31095–31118, 144 stream, RP 4,17% →8,60%, giảm actual feedback 50,71%, 72/72 cặp exact policy. Xác nhận cả ba domain: 12 seed mới 31119–31130, 216 stream, 108/108 cặp exact policy; RP tăng ở12/12 seed từng domain:

| Domain | RP đối chứng →QSC | Giảm actual feedback | CI95% RP gain (pp) |
|---|---:|---:|---:|
| University | 5,54% →7,86% | 29,45% | [2,05; 2,63] |
| Workforce | 4,25% →8,64% | 49,76% | [3,47; 5,37] |
| eDocument | 10,32% →15,70% | 37,18% | [4,38; 6,45] |

Mean ba strategy trong mỗi seed rồi mean seed; không gộp hai cohort. Full/Permission/approve/WSC/RMST giữ đúng đối chứng cùng input, không tăng thêm accuracy. Báo cáo nguồn nằm ở `../reviews/log-qreview-compression-multidomain-20261102/KET_QUA_MO_RONG_QSC.md`; tích hợp không sửa các artifacts đã khóa đó.

Lập luận nén giả định một rejection nghĩa là NewAllow có ít nhất một quyền không hợp lệ và truth không đổi trong batch. Chưa chứng minh với reviewer sai hoặc từ chối vì lý do khác, catalogue mới, production, hay giảm thời gian thuật toán. Tăng RP nhờ bớt feedback thừa không có nghĩa tìm được thêm target hoặc tăng tổng số approve.
