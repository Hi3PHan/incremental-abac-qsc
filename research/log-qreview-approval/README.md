# QP: chọn đề xuất bằng dự đoán khả năng được chấp thuận

Nghiên cứu mới sau QF. QF suy diễn từ chối an toàn nhưng development chỉ tăng RP0,013pp, không đạt ngưỡng. QP được thử riêng, không bật suy diễn QF.

QP thay thứ tự QSW trên Workforce bằng logit của mô hình logistic cố định, lượng tử 1e-8 rồi tie-break bằng Q chính xác, AHP, canonical và ID. Mô hình nhận 11 đặc trưng số công khai: log NewAllow/demand/WSC/support, tỷ lệ demand/NewAllow, stability/diversity, số điều kiện hai phía, điểm AHP và log phần NewAllow chưa có demand. ID/seed/target/nhãn oracle của proposal chưa được duyệt/giá trị thuộc tính catalogue không phải đặc trưng dự đoán. Oracle vẫn chỉ quyết định feedback và approve; dự đoán không tự cấp quyền.

Một lần huấn luyện duy nhất từ 3.780 feedback QSW thực của18 seed31059–31076 (146 approve), không dùng dữ liệu QF hoặc phản hồi từ seed development/confirmation. Standardization từ train; logistic loss không class weights, tổng loss cộng0,5 L2² trên hệ số ngoài intercept; L-BFGS-B max500,ftol1e-12. Không hyperparameter search hoặc refit sau development. Coefficients là module source tĩnh, source hash và manifest/records được khóa trước chạy.

Development:18 seed31077–31094,54 QP stream mới,108 V/QSW controls lịch sử xác minh checksum. Chỉ khi RP gain≥0,5pp, Full mean không giảm và tối đa1/18 seed Full giảm, Permission mean không giảm quá0,25pp và correctness đạt thì mở24 seed chưa dùng đầu tiên từ31095. Confirmation chạy thật toàn bộ V/QSW/QP,216 stream Workforce; thêm điều kiện CI95% RP lower>0 và tối đa2/24 seed Full giảm. Bootstrap10000 RNG42 tính phân số/số nguyên. Không gộp các tập, không mở thêm tập sau kết quả.

University/eDocument config QP bằngV, sáu preflight replay trên ba domain khớp kết quả cũ khi ranker tắt. Không có số đo mới trên toàn bộ24 seed cho hai domain đó. Q/AHP/generator/evidence/caps/risk/K10/compaction không đổi. Chỉ thứ tự selection ở Workforce thay đổi.

189 tests gốc và5 tests mới, kiểm tra predictor boundary, thứ tự xác định, trace, giới hạn và policy soundness. Auditor dựng lại features và logit từ raw trace cùng weights cố định, không gọi ranker; kiểm tra cả NewAllow, feedback, target và semantics. Train readback dựng lại3780 labels/features từ actual feedback và kiểm tra gradient/loss mà không refit.

Chạy từ workspace:

```sh
PYTHONHASHSEED=0 policy-mining-ewm-ahp/.research-venv/bin/python -B policy-mining-ewm-ahp/research/log-qreview-approval/run_approval.py --phase all --workers 4
```

Study design / stage indexes / confirmation protocol là metadata hiện hành. Các cohort trong inherited helper manifests là provenance, không xác định nghiên cứu này. Catalogue cố định, perfect simulated reviewer, dữ liệu chọn lọc theo policy review lịch sử; chưa chứng minh noisy-human, catalogue mới hay production. Không benchmark thời gian, không tự đổi mặc định.
