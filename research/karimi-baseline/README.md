# K-LOG trong protocol gia tăng

Nghiên cứu tái triển khai Karimi et al., *An automatic ABAC policy extraction from access logs*, IEEE TDSC 19(4), 2304–2317, 2022. Miner chạy lại ở mỗi batch với log tích lũy đã quan sát. Hai arm dùng cùng miner và số lượt duyệt tối đa K = 10 mỗi batch. **KLOG-S** duyệt danh sách tĩnh theo điểm chất lượng của miner. **KLOG-Q** dùng Q-review và skipping của QSC. [Bài báo](https://doi.org/10.1109/TDSC.2021.3054331)

Thiết kế **2.0.1** dùng ngữ nghĩa gốc của K-LOG để giữ nguyên quyền của luật chứa điều kiện phủ định hoặc quan hệ không bằng nhau. Cả bốn ngưỡng trích xuất vẫn cố định ở 0,25. Khóa SHA-256 `d194e67e9ccfeb4c5cd3cdba356028e2ba03d58f77288805bad08d0eeef66289` được tạo trước các lượt chạy của phiên bản này. [Thiết kế](design.json) · [Khóa v2](study_lock_v2.json)

## Tham số và các lựa chọn triển khai

| Thành phần | Giá trị và cách áp dụng |
|---|---|
| Phân cụm, §4.2–4.3 và §5.2 | K-modes với khoảng cách simple matching của Huang. Dùng Cao như thí nghiệm §5.2, một lần fit xác định cho mỗi k. Chọn silhouette lớn nhất với k nguyên từ 10 đến 20, ưu tiên k nhỏ hơn khi hòa. Với log quá nhỏ, dùng một cụm cho mỗi mẫu phân biệt. |
| Khởi tạo và cập nhật mode | Tự cài đặt bằng NumPy sẵn có. Gộp các vector trùng với trọng số tần suất. Bỏ các cột hằng trong tập đang phân cụm, nên mật độ Cao được tính trên các cột biến thiên. Cập nhật mode theo nhóm sau mỗi vòng gán, dùng tối đa 100 vòng, hòa theo thứ tự xác định. Nếu cụm rỗng, chuyển điểm xa mode nhất từ cụm còn dư điểm. Có khởi tạo Huang theo tần suất với seed 0 để kiểm thử. Pilot dùng Cao. |
| Trích xuất, §4.4 | Mỗi cụm sinh một luật kết hợp bộ lọc thuộc tính và quan hệ dương/âm. Dùng chênh lệch tần suất nghiêm ngặt `> 0,25` cho cả bốn ngưỡng. §5.2 báo khoảng 0,2–0,3; pilot khóa trước trung điểm và bỏ tinh chỉnh theo từng domain bằng cross-validation. |
| Cải thiện policy, §4.5.1–4.5.2 | Jaccard `> 0,5`. Pruning đánh giá cả hai phép bỏ luật so với chất lượng policy hiện tại, mỗi bước bỏ tối đa một luật. Với pFN, lấy giao điều kiện của luật tương tự cùng operation hoặc thêm luật thiếu. Với pFP, lấy hợp điều kiện và quan hệ của luật tương tự cùng operation như Algorithm 4. Chấp nhận một vòng FN/FP kèm pruning khi chất lượng tăng nghiêm ngặt. Cách hiệu chỉnh pFP của bài báo có thể giữ lại chính mẫu lỗi đã tạo ra luật pFP, nên bước này không bảo đảm loại hết FP. |
| Chất lượng, §3.3 | Dùng F-score tương đối theo tỷ lệ TP và FP trên từng lớp, kết hợp điều hòa với ΔWSC theo trọng số bằng nhau. WSC đếm điều kiện và quan hệ với trọng số 1, theo công thức không có thành phần operation. `WSCmax` đếm điều kiện của các mẫu dương phân biệt đã chỉ rõ toàn bộ thuộc tính. Mẫu số tối thiểu 1, ΔWSC tối thiểu 0 và tỷ lệ của lớp rỗng bằng 0. Bài báo chấm policy; KLOG-S áp cùng công thức cho policy một luật trên toàn bộ log huấn luyện quan sát được ở batch đó. |

### Adapter và các khác biệt với thí nghiệm gốc

- Bài báo dùng log quyết định truy cập offline. Pilot mô phỏng log permit bằng quyền demand đã được promote tính đến batch hiện tại. Log deny gồm quyền từng bị từ chối tính đến batch đó, sau khi bỏ quyền đã promote và quyền đã được policy đầu batch cho phép. Các nhãn này phản ánh quyết định vận hành và triage. Chúng có thể khác nhãn oracle. Mỗi quyền xuất hiện tối đa một lần trong mỗi lớp.
- Chạy extraction theo operation như template. Tần suất nền cho cụm permit, FN và FP lấy từ cùng log quan sát dương và âm của operation đó. Pruning, chấp nhận vòng refinement và xếp hạng tính trên toàn bộ log của batch. Mỗi luật gắn với một operation dương; dữ liệu pilot chỉ có thuộc tính chủ thể và đối tượng.
- Dùng các bit giá trị `s.*` và `o.*` như template, bỏ `id`, `uid`, `rid`. Bitset có độ rộng tùy ý. Giải mã thuộc tính đơn trị về một cột categorical cho khoảng cách Huang, giữ một cột dummy cho mỗi giá trị đa trị và mã hóa thiếu bằng `UNK`. Chỉ xét cặp thuộc tính có cùng miền giá trị quan sát trong catalogue công khai. Với dummy, còn yêu cầu cùng giá trị được mã hóa để tránh quan hệ giữa các bit thuộc các miền khác nhau. `UNK` dùng cho phân cụm và lọc thuộc tính. Giá trị thiếu không thỏa quan hệ dương hay âm, theo ngữ nghĩa của engine.
- Adapter đánh giá mọi luật bằng bộ đánh giá của K-LOG trên catalogue cố định. Mỗi luật có một định danh chứa cú pháp native và trỏ tới đúng tập quyền đã tính. Reviewer nhận `NewAllow` bằng tập này trừ quyền policy hiện tại. Sau khi duyệt, cùng tập quyền được dùng trong authorization replay, policy snapshots và tính OGP, CTR, PR. WSC của luật native được dùng khi xếp hạng. WSC tổng của engine trong artifact đếm biểu diễn của định danh nên bảng kết quả chỉ dùng các chỉ số quyền và duyệt.
- Các cổng về demand, số chủ thể/đối tượng, bằng chứng graph, ngưỡng risk và giới hạn pool 128 tiếp tục dùng profile đối chứng. KLOG-Q cho phép bằng chứng một chủ thể/nhiều đối tượng ở Workforce. KLOG-S lấy cấu hình S0 và giữ thứ tự miner. Compaction giữ nguyên hợp quyền trên catalogue.
- Audit dựng lại log miner từ trace của các quyết định đã xảy ra và policy đầu batch, rồi đối chiếu số lượng và SHA-256 hai lớp. Miner nhận dữ liệu đã mã hóa, operation, lớp quan sát, schema quan hệ công khai và tham số cố định. Audit độc lập đọc lại cú pháp từng luật đã duyệt, tính quyền trên các hàng Cartesian, đối chiếu với quyền trong policy và tái dựng cả quyết định vận hành. Các cache của miner, reviewer và evaluator giữ riêng kết quả đối chứng, chỉ chia sẻ tập quyền native tính từ catalogue công khai.

## Pilot-v2 và kiểm kê luật

Pilot-v2 hoàn tất **54/54 cell** trên 27 tape của ba seed đầu. Lượt chạy chính hoàn tất **216/216 cell** trên 108 tape từ seed 31138 đến 31149. Mỗi cell khớp SHA-256 request với cả S0, M0 và QSC. Cả hai lượt có 0 timeout và 0 lỗi.

Số đếm cộng qua hai arm và mọi batch, kể cả khi một luật xuất hiện lại. Ba cổng demand, số chủ thể/đối tượng và bằng chứng graph được đếm riêng.

| Lượt chạy | Domain | Luật sinh ra | Lỗi chuyển đổi | NewAllow rỗng | Demand | Số chủ thể/đối tượng | Bằng chứng graph | Vượt cap | Vào pool |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pilot-v2 | University | 2736 | 0 | 225 | 34 | 532 | 0 | 0 | 1945 |
| Pilot-v2 | Workforce | 3852 | 0 | 475 | 13 | 712 | 0 | 0 | 2652 |
| Pilot-v2 | eDocument | 15255 | 0 | 5774 | 326 | 7672 | 10 | 0 | 1473 |
| Đầy đủ | University | 11041 | 0 | 923 | 183 | 2076 | 0 | 0 | 7859 |
| Đầy đủ | Workforce | 15736 | 0 | 1897 | 84 | 3314 | 6 | 0 | 10435 |
| Đầy đủ | eDocument | 61211 | 0 | 23067 | 1370 | 30355 | 22 | 0 | 6397 |

Audit xác minh lại 222 luật đã duyệt qua 432 snapshot policy ở pilot-v2 và 1035 luật qua 1728 snapshot ở lượt đầy đủ. Số quyết định vận hành được đối chiếu lần lượt là 51840 và 207360. OGP bằng 0 ở mọi batch. Kết quả JSON có số đếm theo từng arm. [Biên nhận pilot-v2](output/pilot-v2/execution_complete.json) · [Biên nhận lượt đầy đủ](output/full/execution_complete.json) · [Phân tích pilot-v2](analysis/pilot-v2_summary.json)

## Kết quả đầy đủ

Mỗi hàng dùng 36 cell. Tính trung bình ba chiến lược trong từng seed rồi tính trung bình 12 seed. CTR là tỷ lệ mục tiêu phục hồi hoàn toàn. PR là tỷ lệ quyền mục tiêu phục hồi. QAR là tỷ lệ lượt hỏi được duyệt. OGP đếm quyền cấp thừa cuối stream. Cột thời gian engine đo phần chạy engine. Cột worker K-LOG bao gồm cả ghi artifact và audit, với 16 worker chạy song song. [Kết quả đầy đủ và chênh lệch theo seed](analysis/full_summary.json)

| Domain | Arm | CTR | PR | Queries | QAR | OGP | Engine (s) | Worker (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| University | S0 | 100,00% | 100,00% | 59,56 | 6,15% | 0 | 0,15 | — |
| University | M0 | 100,00% | 100,00% | 62,61 | 5,85% | 0 | 0,73 | — |
| University | QSC | 100,00% | 100,00% | 49,47 | 7,82% | 0 | 2,38 | — |
| University | KLOG-S | 31,94% | 52,11% | 51,17 | 6,98% | 0 | 3,02 | 3,19 |
| University | KLOG-Q | 31,94% | 57,59% | 55,03 | 10,94% | 0 | 2,97 | 3,21 |
| Workforce | S0 | 81,94% | 95,44% | 63,58 | 7,91% | 0 | 1,50 | — |
| Workforce | M0 | 79,17% | 95,39% | 63,58 | 8,06% | 0 | 3,77 | — |
| Workforce | QSC | 90,28% | 99,81% | 34,94 | 7,85% | 0 | 19,39 | — |
| Workforce | KLOG-S | 18,06% | 29,88% | 68,61 | 2,74% | 0 | 25,89 | 40,10 |
| Workforce | KLOG-Q | 20,83% | 40,42% | 68,56 | 8,44% | 0 | 25,36 | 44,61 |
| eDocument | S0 | 19,44% | 65,05% | 68,33 | 12,43% | 0 | 4,21 | — |
| eDocument | M0 | 19,44% | 65,34% | 68,33 | 12,35% | 0 | 11,67 | — |
| eDocument | QSC | 81,94% | 99,19% | 46,17 | 16,48% | 0 | 55,18 | — |
| eDocument | KLOG-S | 8,33% | 23,97% | 60,25 | 7,12% | 0 | 58,26 | 70,05 |
| eDocument | KLOG-Q | 8,33% | 25,11% | 60,31 | 11,95% | 0 | 59,86 | 73,67 |

### Bootstrap ghép cặp

Mỗi ô là trung bình QSC trừ K-LOG, kèm CI bootstrap percentile 95% và số seed dương/âm/hòa. Lấy trung bình ba chênh lệch theo strategy trong từng seed, rồi lấy mẫu lại 12 seed 10.000 lần với RNG seed 42. CTR và PR tính bằng điểm phần trăm. Queries tính bằng lượt hỏi mỗi stream.

| Domain | So sánh | CTR, CI 95%, +/−/= | PR, CI 95%, +/−/= | Queries, CI 95%, +/−/= |
|---|---|---:|---:|---:|
| University | QSC − KLOG-S | 68,06 [59,72 đến 75,00] · 12/0/0 | 47,89 [42,90 đến 53,66] · 12/0/0 | -1,69 [-4,11 đến 0,47] · 4/7/1 |
| University | QSC − KLOG-Q | 68,06 [59,72 đến 75,00] · 12/0/0 | 42,41 [36,24 đến 48,84] · 12/0/0 | -5,56 [-7,97 đến -3,25] · 1/10/1 |
| Workforce | QSC − KLOG-S | 72,22 [59,72 đến 81,94] · 12/0/0 | 69,93 [61,47 đến 76,91] · 12/0/0 | -33,67 [-35,53 đến -31,75] · 0/12/0 |
| Workforce | QSC − KLOG-Q | 69,44 [58,33 đến 77,78] · 12/0/0 | 59,39 [47,52 đến 68,71] · 12/0/0 | -33,61 [-35,44 đến -31,72] · 0/12/0 |
| eDocument | QSC − KLOG-S | 73,61 [65,28 đến 81,94] · 12/0/0 | 75,22 [66,20 đến 83,57] · 12/0/0 | -14,08 [-16,81 đến -11,03] · 0/12/0 |
| eDocument | QSC − KLOG-Q | 73,61 [65,28 đến 81,94] · 12/0/0 | 74,08 [65,11 đến 82,36] · 12/0/0 | -14,14 [-16,83 đến -11,06] · 0/12/0 |

## Pilot v1 lưu trữ

Các số sau ghi lại lần chạy trước khi triển khai adapter native. Chúng dùng để đối chiếu lỗi mất luật của adapter v1.

Hoàn tất **54/54 cell**, gồm ba domain × ba seed (`31138`, `31139`, `31140`) × ba chiến lược hold-out (`tail`, `diverse`, `random`) × hai arm K-LOG. Cả 54 cell có request SHA-256 trùng với từng đối chứng S0, M0 và QSC tương ứng trên **27 tape theo bộ khóa domain/seed/strategy**. Giới hạn 1.800 giây/cell. Cả ba domain đều chạy được, với **0 timeout và 0 lỗi** trong lần chạy báo cáo. [Biên nhận pilot](output/pilot/execution_complete.json) · [Chỉ mục cell](output/pilot/external_index.json) · [Đối chứng](output/pilot/paired_baselines.json)

Mỗi hàng là trung bình của chín cell, lấy trung bình ba strategy trong từng seed trước. CTR là tỷ lệ mục tiêu hold-out được phục hồi hoàn toàn. PR là tỷ lệ quyền mục tiêu được phục hồi. Queries là lượt hỏi thực tế mỗi stream. QAR là tỷ lệ lượt hỏi được duyệt. OGP đếm quyền cấp thừa ở cuối stream. Thời gian engine của S0, M0 và QSC lấy từ index lưu sẵn. Thời gian worker K-LOG bao gồm engine, ghi trace và audit. [Số liệu và chênh lệch theo cặp](output/pilot/external_summary.json)

| Domain | Arm | CTR | PR | Queries | QAR | OGP | Engine (s) | Worker (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| University | S0 | 100,00% | 100,00% | 60,44 | 5,73% | 0 | 0,15 | — |
| University | M0 | 100,00% | 100,00% | 63,00 | 5,52% | 0 | 0,82 | — |
| University | QSC | 100,00% | 100,00% | 52,00 | 7,76% | 0 | 2,57 | — |
| University | KLOG-S | 33,33% | 57,40% | 33,44 | 14,84% | 0 | 0,99 | 1,05 |
| University | KLOG-Q | 33,33% | 57,40% | 33,78 | 15,00% | 0 | 1,00 | 1,07 |
| Workforce | S0 | 77,78% | 99,36% | 60,22 | 6,65% | 0 | 1,59 | — |
| Workforce | M0 | 72,22% | 99,27% | 60,22 | 7,11% | 0 | 3,97 | — |
| Workforce | QSC | 100,00% | 100,00% | 35,33 | 6,41% | 0 | 18,81 | — |
| Workforce | KLOG-S | 22,22% | 34,53% | 36,00 | 8,36% | 0 | 7,25 | 11,44 |
| Workforce | KLOG-Q | 27,78% | 40,51% | 37,11 | 14,00% | 0 | 7,14 | 11,47 |
| eDocument | S0 | 11,11% | 73,15% | 67,78 | 13,24% | 0 | 4,09 | — |
| eDocument | M0 | 11,11% | 73,42% | 67,78 | 12,70% | 0 | 10,95 | — |
| eDocument | QSC | 77,78% | 99,13% | 45,56 | 15,98% | 0 | 55,35 | — |
| eDocument | KLOG-S | 11,11% | 23,75% | 45,78 | 8,14% | 0 | 18,68 | 22,19 |
| eDocument | KLOG-Q | 11,11% | 23,88% | 45,78 | 9,26% | 0 | 18,83 | 22,90 |

Workforce có chênh lệch CTR lớn nhất giữa KLOG-Q và KLOG-S trong pilot, 5,56 điểm phần trăm. Hai arm K-LOG đều có PR thấp hơn cả ba đối chứng ở từng domain. Trong hai arm gộp lại, adapter gặp 1.472/2.736 luật rỗng hoặc không chuyển được ở University, 2.354/3.841 ở Workforce và 6.508/15.366 ở eDocument. Các số đếm này cộng theo batch, kể cả luật xuất hiện lại. Chỉ có một lượt bỏ qua do suy ra từ từ chối, ở University. Đây là số liệu mô tả trên ba seed.

### Audit rò rỉ và reviewer

Audit tái dựng phép phân hoạch log từ quyết định vận hành, danh sách promote và policy đầu batch. Số lượng cùng fingerprint SHA-256 của cả hai lớp khớp ở **432/432 batch**. Miner nhận vector categorical, operation, phân lớp quan sát, schema quan hệ từ catalogue và tham số cố định. Truth labels, luật hold-out và quyền tương lai nằm ngoài giao diện miner. Config từng cell trùng với S0 cho KLOG-S và QSC cho KLOG-Q. Kiểm thứ tự tĩnh đạt **216/216 batch**. Reviewer readback đạt **54/54 cell** và kiểm tra động Q-review/skipping đạt **27/27 cell KLOG-Q**. OGP bằng 0 ở mọi batch trong lần chạy với reviewer clean. [Ví dụ audit đầu vào](output/pilot/university_31138_tail_KLOG-S/leakage_audit.json) · [Ví dụ reviewer readback](output/pilot/university_31138_tail_KLOG-Q/readback.json)

### Ghi nhận lượt chạy v1

Lần đầu chạy thử phát hiện `observe()` cài lại AHP sau khi worker đặt thứ tự tĩnh. Audit cũng đòi thứ tự đầu vào của KLOG-Q dù engine được phép xếp lại ứng viên cho Q-review. Có 40 cell chạy engine rồi lỗi ở audit và 14 worker còn chờ từ chối khởi động khi phát hiện mã đã đổi. Mã và output lần đầu được lưu trong `output/pilot/attempt-01/`. Lần chạy báo cáo đặt hook giữ thứ tự bên trong `observe()`, kiểm tập ứng viên với KLOG-Q và kiểm thứ tự với KLOG-S. `design.json` và `klog.py` giữ nguyên SHA-256 qua hai lần khóa. Việc sửa dựa vào trace thứ tự ứng viên và kiểm thử hồi quy.

```text
Ran 6 tests in 0.009s
OK
LOCK CREATED fe35cb36d69fa67a204e3ac89f0ef8ea6277b6ea4e210e8e88be0c56a9d70c3e
PILOT COMPLETE {'completed': 54, 'timeout': 0, 'failed': 0}, paired cell hashes=54
ANALYSIS COMPLETE: 54 completed, 0 timeouts, 54 paired request hashes
```

## Tái lập nghiên cứu

Chạy từ thư mục `/home/hi3phan/Data/NCKH/policy-mining-ewm-ahp`. Mỗi process dùng một luồng BLAS/OMP và hash seed 0. Runner kiểm lại SHA-256 của mã đã khóa, request tape và cấu hình hiệu lực của đối chứng cho từng cell.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 .research-venv/bin/python -P -s -B -m unittest discover -s research/karimi-baseline/tests -v
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 .research-venv/bin/python -P -s -B research/karimi-baseline/run_study.py --phase lock
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 .research-venv/bin/python -P -s -B research/karimi-baseline/run_study.py --phase pilot-v2 --workers 16 > research/karimi-baseline/output/pilot-v2.log 2>&1
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 .research-venv/bin/python -P -s -B research/karimi-baseline/run_study.py --phase full --workers 16 > research/karimi-baseline/output/full.log 2>&1
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 .research-venv/bin/python -P -s -B research/karimi-baseline/analysis/analyze.py --phase pilot-v2
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 .research-venv/bin/python -P -s -B research/karimi-baseline/analysis/analyze.py --phase full
```

```text
Ran 7 tests in 0.009s
OK
LOCK CREATED d194e67e9ccfeb4c5cd3cdba356028e2ba03d58f77288805bad08d0eeef66289
PILOT-V2 COMPLETE {'completed': 54, 'timeout': 0, 'failed': 0}, paired cell hashes=54, conversion drops=0
FULL COMPLETE {'completed': 216, 'timeout': 0, 'failed': 0}, paired cell hashes=216, conversion drops=0
ANALYSIS COMPLETE pilot-v2: 54 completed, 0 timeouts, 0 failures, 54 paired request hashes
ANALYSIS COMPLETE full: 216 completed, 0 timeouts, 0 failures, 216 paired request hashes
```

Lần chạy native đầu tiên (thiết kế 2.0.0) có 54 lỗi readback. Khi kiểm lại policy bằng cache của engine, thuộc tính đa trị được lấy từ JSON dưới dạng danh sách, khiến toán tử quan hệ `contains` gặp `TypeError: unhashable type: 'list'`. Phiên bản 2.0.1 tính lại quyền native từ JSON và dùng catalogue gốc có kiểu tập hợp cho phía engine của phép đối chiếu. Miner, reviewer, ngưỡng và bootstrap giữ nguyên qua hai bản khóa. [Biên nhận lần lỗi](output/pilot-v2-attempt-01/execution_complete.json) · [Khóa lần lỗi](output/pilot-v2-attempt-01/study_lock_v2.json)
