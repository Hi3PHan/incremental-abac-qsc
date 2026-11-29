# QA: mô hình chọn đề xuất với quyền dừng duyệt sớm

QA dùng nguyên mô hình QP đã khóa, không fit lại. QP tăng Full development nhưng RP chưa đạt0,5pp, nên chưa mở seed xác nhận cho QP. QA là nghiên cứu riêng với thiết kế mới khóa trước thực thi, không sửa kết quả hay ngưỡng QP.

Chỉ Workforce bật ranker và dừng sớm: sau ít nhất một feedback thực trong batch, nếu logit lượng tử cao nhất trong toàn bộ native-eligible pool<0 (xác suất mô hình dưới0,5), hoãn tất cả proposal còn lại. Ngưỡng0,5 và floor1 cố định, không search. K10 là tối đa actual feedback, không buộc dùng hết. Không suy diễn các proposal này chắc chắn sai. `model_deferred` không phải approve, reject hoặc feedback; sang batch mới có thể được đề xuất lại. Policy chỉ đổi qua actual reviewer approvals.

Model vẫn từ3.780 feedback QSW actual trên18 seed31059–31076, parameters/source/training metadata copy nguyên từ QP. File train_model.py là exact training code đã dùng trước, không chạy fit mới. Training_check dựng lại labels/features/loss/gradient mà không refit. ID/seed/target/unreviewed oracle labels/catalogue attribute values không vào predictor; ID/canonical chỉ tie-break.

Development18 seed31077–31094:54 QA mới,108 V/QSW historical controls hash-verified. Chỉ khi RP gain QA−QSW≥0,5pp, Full mean≥0 và tối đa1/18 seed Full giảm, Permission mean≥−0,25pp và correctness đạt thì reserve24 seed chưa dùng từ31095. Confirmation216 Workforce streams mới choV/QSW/QA; thêmCI95% RP lower>0, tối đa2/24 seed Full giảm. Không gộp các tập, không đổi ngưỡng/floor/model hay mở thêm seed sau kết quả. Stream không review đóng góp RP0, không bị loại khỏi mean.

199 tests (194 từ QP chạy lại,5 stopping tests),6 disabled-path replays3domain. University/eDocument config bằngV, không có cơ chế mới; không giả làm số đo mới toàn bộ24seed ở hai domain này.

Auditor dựng lại mọi scoring event. Mỗi event là actual selection hoặc một terminal stop được chứng minh từ public model scores sau>=1feedback, cùng đúng eligible pool được hoãn. Bước score cuối trước stop có thể thêm một event `stage=review`/`review_ordinal` trong observer cũ; đây là ranking tính toán, không thêm actual feedback. Review_sequence, batch metrics và RP chỉ đếm actual review_order. Kiểm model logit/Q/AHP, P₀/semantics/compaction, target và K10. Hai tamper probes sửathreshold hoặc số feedback trong stop phải bị từ chối dù đổi checksum.

```sh
PYTHONHASHSEED=0 policy-mining-ewm-ahp/.research-venv/bin/python -B policy-mining-ewm-ahp/research/log-qreview-abstention/run_abstention.py --phase all --workers 4
```

Catalogue cố định, perfect simulated reviewer; dự đoán có thể hoãn proposal hợp lệ nên cần guard chất lượng, không giả định bảo toàn Full. Không chứng minh catalogue mới/production/noisy-human/tốc độ hay phương sai tổng thể. Không đổi default. Study_design/study_manifest/stage indexes/protocol là metadata hiện hành; helper manifests cũ chỉ là provenance.
