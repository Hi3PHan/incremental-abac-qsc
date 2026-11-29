# Chọn đề xuất bằng phản hồi từ chối trong cùng batch

Nghiên cứu mới, tách khỏi lần xác nhận QSW/V đã kết thúc. Mục tiêu chuyển sang hiệu quả duyệt và ổn định Full vì độ phủ quyền gần bão hòa. Không sửa kết quả hay tiêu chí của nghiên cứu trước.

QF = QSW ở Workforce + bỏ qua đề xuất chắc chắn bị từ chối theo phản hồi đã nhận. Giữ nguyên Q, AHP, generator, evidence, caps, K10, compaction. University/eDocument giữ cấu hình V; đợt xác nhận mới chỉ đo Workforce, không suy ra số đo mới cho hai domain còn lại.

Nếu phạm vi NewAllow R vừa bị từ chối thì R có ít nhất một quyền không hợp lệ. Những quyền được approve sau đó đều hợp lệ, nên R trừ policy hiện tại vẫn chứa một quyền không hợp lệ. Bất kỳ NewAllow mới nào chứa toàn bộ phần còn lại này đều không hợp lệ và được bỏ qua. Không giả định từng quyền của R đều sai, không suy từ việc chỉ giao một phần với R. Lịch sử chứng cứ bị xóa mỗi batch vì ground truth có thể thay đổi. Cơ chế chỉ nhận scope công khai và phản hồi thực; không nhận nhãn từng quyền, target hay ground truth.

108 stream lịch sử QSW/Workforce có 3.799 trong 7.560 lượt duyệt thỏa điều kiện suy ra từ chối; tất cả là quan hệ chứa nghiêm ngặt trong cùng batch. Đây là chẩn đoán từ dữ liệu đã thấy, không phải kết quả prospective của QF.

Một cơ chế duy nhất. Development: 36 seed 31059–31094 ×3 strategy, thực thi 108 QF mới; 216 V/QSW controls là các execution cũ có xác minh checksum, không giả làm chạy mới. Sáu preflight replay trên ba domain phải khớp execution cũ và 197 tests phải đạt. Chỉ nếu development đạt thì reserve 24 seed chưa dùng đầu tiên từ 31095; thực thi đủ V/QSW/QF trên 3 strategy, tổng216 stream Workforce mới.

Tiêu chí confirmation khóa trước inputs: RP QF−QSW trung bình ít nhất0,5 điểm phần trăm và CI95% ghép cặp theo seed có cận dưới>0; Full trung bình không giảm, không quá2/24 seed giảm; Permission trung bình không giảm quá0,25 điểm phần trăm; mọi hậu kiểm đạt. Development dùng cùng ràng buộc point, không yêu cầu CI, không quá2/36 seed giảm Full. Dùng cùng10.000 bootstrap samples RNG42, tính phân số/số nguyên để tránh cận0 bị làm tròn thành số rất nhỏ dương. Không gộp hai tập và không mở thêm tập sau kết quả.

Bỏ qua suy diễn được ghi riêng `rejection_implied`, không tăng actual reviewed, approved hoặc rejected. Mọi skip phải có chứng cứ từ feedback trước đó trong cùng batch và được auditor dựng lại độc lập; hậu kiểm còn kiểm tra không skip proposal hợp lệ. Báo cả số review, số approve, RP, Full, Permission, WSC, RMST và mọi ca giảm. Đây là cải thiện quy trình dùng phản hồi, chưa chứng minh mô hình dự báo chất lượng đề xuất hay reviewer production có lỗi.

Chạy từ workspace:

```sh
PYTHONHASHSEED=0 policy-mining-ewm-ahp/.research-venv/bin/python -B policy-mining-ewm-ahp/research/log-qreview-feedback/run_feedback.py --phase all --workers 4
```

Source gốc lưu trong ORIGIN.json, mọi sửa đổi chỉ ở bản sao nghiên cứu mới. Native nguồn gốc, các báo cáo và artifacts đã niêm phong trước giữ nguyên. Không benchmark tốc độ, không đổi mặc định của dự án.
