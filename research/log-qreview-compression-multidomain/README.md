# Mở rộng QSC theo domain, giữ nguyên native source đã xác nhận

Native source byte-identical QSC `0bdffd9eb82abc9ca804e4fd7c775a94c3d37fa1826b64f659e5fc699571ac1e`. Không sửa thuật toán, model, threshold, generator, Q/AHP, risk/caps, nominalK10 hoặc compaction. Baseline QSW là QSW ở Workforce và V ở University/eDocument; tên profile baseline chỉ là nhãn controller.

Development6 seed31077–31082:36 QSC executions mới cho University/eDocument;54 baseline executions từ combined-validation và18 QSC Workforce executions từ nghiên cứu trước là whole executions cached có hash verification. Không giả làm mẫu mới. Lấy mean3 strategy RP mỗi seed rồi mean6 seed. Mỗi added domain cần RP mean gain>=0,5pp, không seed giảm RP và18/18 cặp exact policy/targets/nominal Q/ranking/approve, actual feedback không tăng. Workforce đã được xác nhận trước và chỉ làm reference ở development.198 tests cũ chạy lại, không có test native mới;6 historical disabled baseline replay phải khớp.

Route selection giữ Workforce và thêm đúng domain qua development. Khóa route trước input mới. Nếu không domain mới nào đạt thì dừng, không mở confirmation. Nếu có, reserve12 seed chưa dùng đầu tiên từ31119, chạy mới cả3 domain x3 strategy xQSW/QSC=216 stream,108 cặp. Active domain cần RP gain>=0,5pp, exact CI95 lower>0,>=9/12 seed tăng, không seed giảm và36/36 cặp exact quality/nominal trajectory. Inactive domain giữ config và behavior baseline, không claim efficiency gain. Không lấy trung bình các domain để bù cho một domain trượt. Không đổi route hoặc mở thêm seed sau dữ liệu mới.

QSC chỉ bỏ actual feedback khi suy ra chắc chắn từ actual rejection trước đó trong cùng batch; không refill vị trí tiết kiệm ngoài nominal10 cũ và không giữ rejection memory qua batch. `nominal_order`/`nominal_review_selection` là các vị trí tính toán; actual `review_order`/`review_selection`/RP không tính inferred negatives. Native evaluator/reviewer/algorithm caches tách biệt. Mỗi inferred negative được auditor dựng lại whole-scope witness và actual/nominal positions.

Exact Fraction integer-bootstrap10000 RNG42 cho RP. Không gộp cohort, pooled ratios báo riêng. Empty target delta không nằm trong mẫu số native; quality guard là exact policies/targets ngay cả khi một stream không có target đo được. Không tăng Full vượt đối chứng, chỉ giảm actual feedback ở cùng quality. Three fixed catalogues, perfect simulated reviewer/batch-static truth. Chưa chứng minh production/noisy-human/catalogue mới/tăng tốc wall time hoặc phương sai population. Default dự án chưa đổi.

```sh
PYTHONHASHSEED=0 policy-mining-ewm-ahp/.research-venv/bin/python -B policy-mining-ewm-ahp/research/log-qreview-compression-multidomain/run_multidomain.py --phase all --workers 4
```

Study_design/study_manifest, stage indexes, route_selection và confirmation protocol là metadata hiện hành. Các seed trong inherited helper manifests/docstrings là provenance cũ. Registry `inputs_generated=false` là snapshot tại lúc reserve và được giữ nguyên checksum; raw indexes/completion mô tả execution đã hoàn tất.
