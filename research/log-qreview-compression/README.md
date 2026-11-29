# QSC: nén feedback từ chối, bảo toàn đúng quỹ đạo QSW

Mục tiêu là giảm công duyệt thực khi coverage đã cao. QF tái phân bổ lượt duyệt và QP/QA học thứ tự/dừng sớm đã được lưu riêng; QSC không bật ML, không chọn threshold, không tái phân bổ lượt tiết kiệm.

Giữ nguyên pool/risk/Q/AHP và tối đa10 vị trí lựa chọn danh nghĩa của QSW trong mỗi batch. Đến đúng lượt một đề xuất, chỉ bỏ feedback thực nếu NewAllow của nó chứa toàn bộ phần còn lại của một NewAllow đã bị actual reviewer từ chối trong cùng batch. Phạm vi bị từ chối chứa ít nhất một quyền không hợp lệ; những approve sau đó chỉ thêm quyền hợp lệ, nên phần còn lại vẫn chứa quyền không hợp lệ. Không gán nhãn sai cho từng quyền riêng lẻ, không infer từ việc chỉ giao một phần, không dùng oracle/targets trong suy diễn. Không giữ lịch sử qua batch.

Một lượt suy ra từ chối vẫn chiếm vị trí danh nghĩa cũ. Nó không chiếm feedback thực và không nhường vị trí danh nghĩa cho đề xuất thứ11 trở đi. Vì vậy policy/approve sequence được kỳ vọng giữ nguyên QSW, khác QF (QF tiếp tục tìm cho đủ10 actual feedback). Native rerank vẫn chạy cho mọi vị trí danh nghĩa để giữ nguyên cả calibration và tie-break. K10 là trần actual feedback, còn nominal K10 là bound mô phỏng trajectory cũ.

`nominal_order` và `nominal_review_selection` ghi mọi vị trí tính toán. `review_order`, `review_selection`, sidecar review_sequence và batch reviewed/rejected chỉ ghi actual feedback. `rejection_implied`/`rejection_proofs` ghi suy diễn, không giả làm actual reject/approve. Observer ranking events theo nominal positions, không phải tất cả đều là feedback thực.

198 tests (189 gốc+9 mới),6 historical disabled-path replay trên3domain. Development18 seed31077–31094:54 QSC mới,54 QSW controls lịch sử. Từng cặp phải khớp policy mỗi batch/final,targets,nominal Q selection và ranking trace; số approve giống hệt, actual review không tăng và RP seed không giảm. Chỉ khi RP mean gain≥0,5pp và mọi audit/equivalence đạt mới reserve24 seed chưa dùng từ31095. Confirmation chạy144 Workforce streams mới cho QSW/QSC,72 cặp; thêmCI95% RP lower>0,ít nhất18/24 seed tăng và không seed nào giảm. Exact Fraction bootstrap10000 RNG42; không gộp các tập, không thêm seed sau kết quả.

University/eDocument config QSC bằngV, không bật compression;6 replay xác minh đường tắt giữ nguyên kết quả. Không có số đo mới trên toàn bộ24seed cho hai domain đó. Đây là cải thiện review effort ở cùng chất lượng QSW, không tuyên bố tăng Full vượt QSW. Cần phản hồi từ chối đáng tin và ground truth cố định trong batch. Chưa chứng minh noisy-human/production/catalogue mới/tăng tốc hoặc phương sai population giảm. Default dự án giữ nguyên.

```sh
PYTHONHASHSEED=0 policy-mining-ewm-ahp/.research-venv/bin/python -B policy-mining-ewm-ahp/research/log-qreview-compression/run_compression.py --phase all --workers 4
```

Study design, stage indexes/equivalence và confirmation protocol là metadata hiện hành. Helper manifests cũ là provenance. Source gốc9f56 và artifacts các nghiên cứu trước được giữ nguyên checksum.
