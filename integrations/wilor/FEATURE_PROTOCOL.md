# Giao thức: tối ưu đặc trưng đầu vào (Bước 4) trên `wilor__baseline`

Ngày khóa: 17/12/2026. Giữ cố định toàn bộ extractor (WiLoR 212 video đã audit),
chính sách nội suy (`baseline`, độ phủ 99,4% test), kiến trúc `PaperCNN` và lịch
huấn luyện bài báo; chỉ thay đổi **biểu diễn đặc trưng đầu vào** để tách riêng đóng
góp của từng nhóm đặc trưng.

Mã đánh giá đọc file này và ghi SHA-256 vào mọi kết quả; sửa file nghĩa là đổi giao
thức và phải ghi rõ trong báo cáo.

## Câu hỏi

1. Bổ sung **động học (vận tốc bậc 1 $\Delta x$)** và/hoặc **đặc trưng tương tác 2 bàn tay**
   (từ `keypoints_2d_pixels`, `bbox_xyxy` và cờ quan sát/nội suy có sẵn trong cache WiLoR)
   có cải thiện Macro-F1 so với `norm_loc` (126 chiều) gốc không?
2. Khi kết hợp biến thể đặc trưng tốt nhất với hậu xử lý chuỗi thời gian (Bước 7:
   Online `causal_hmm_train` và Offline `viterbi_train`, chọn trên validation), tổng
   mức cải thiện trên tập test chung `U` là bao nhiêu?

## Thiết kế ablation 5 biến thể × 5 seed (25 lượt train)

Mọi biến thể đều dùng cùng cache WiLoR 212 video, cùng nội suy `baseline` (nội suy
tuyến tính từng tay ở mọi khoảng trống giữa hai mốc thật — áp dụng đồng bộ cho
`coords`, `keypoints_2d_pixels` và `bbox_xyxy` để giữ nguyên 100% độ phủ cửa sổ),
`StandardScaler` fit chỉ trên tập train, `PaperCNN` (2 Conv1D, 64 filters, kernel 3,
average pooling, dropout 0,2), Adam `lr=0,001`, batch 256, 100 epoch, FP32, 5 seed
(`42, 100, 2026, 7, 1234`).

| Ký hiệu | Thành phần đặc trưng | Số chiều | Mục tiêu kiểm chứng |
|---|---|---:|---|
| `base` | `norm_loc` (126d, giữ nguyên 6 chiều cổ tay = 0) | 126 | Đối chứng tái lập `wilor__baseline` (~76,33% test F1) |
| `base_vel` | `norm_loc` bỏ cổ tay (120d) + vận tốc bậc 1 `Δnorm_loc` (120d) | 240 | Tách riêng tác dụng của động học bàn tay |
| `base_inter` | `norm_loc` bỏ cổ tay (120d) + tương tác 2 tay 2D (22d) + cờ quan sát/nội suy/confidence (6d) | 148 | Tách riêng tác dụng của quan hệ không gian 2 tay + chất lượng detection |
| `base_vel_inter` | `norm_loc` bỏ cổ tay (120d) + `Δnorm_loc` (120d) + tương tác 2 tay (22d) + `Δtương tác` (22d) + cờ (6d) | 290 | Kết hợp đầy đủ tư thế + động học + tương tác 2 tay + cờ |
| `geom_full` | `norm_loc` bỏ cổ tay (120d) + `bones` (120d) + `distances` (30d) + `Δnorm_loc` (120d) + tương tác 2 tay (22d) + cờ (6d) | 418 | Kiểm tra thêm vectơ xương & khoảng cách nội bàn tay có cải thiện hay gây overfit |

### Chi tiết 22 chiều tương tác 2 tay (từ `keypoints_2d_pixels` chuẩn hóa theo `image_size_wh` và `bbox_xyxy`)

Chỉ khác 0 khi **cả hai tay đều hiện diện** sau nội suy; nếu thiếu 1 tay thì toàn bộ 22 chiều bằng 0:
- Vector & khoảng cách Euclidean giữa 2 tâm lòng bàn tay (`[0, 5, 9, 13, 17]`): 3 chiều (`dx, dy, dist`).
- Vector & khoảng cách Euclidean giữa 2 cổ tay (`khớp 0`): 3 chiều (`dx, dy, dist`).
- Khoảng cách từ 5 đầu ngón tay trái (`[4, 8, 12, 16, 20]`) tới tâm lòng bàn tay phải: 5 chiều.
- Khoảng cách từ 5 đầu ngón tay phải tới tâm lòng bàn tay trái: 5 chiều.
- Khoảng cách giữa 5 cặp đầu ngón cùng tên (cái–cái, trỏ–trỏ, giữa–giữa, áp út–áp út, út–út): 5 chiều.
- Chỉ số chồng lấn `bbox_iou` giữa hai khung bàn tay: 1 chiều.

### Chi tiết 6 chiều cờ quan sát & chất lượng

- `observed` (2 chiều: Left/Right quan sát thật từ WiLoR, 0/1)
- `imputed` (2 chiều: Left/Right là khung nội suy, 0/1)
- `confidence` (2 chiều: điểm detector WiLoR, 0 ở khung vắng hoặc nội suy)

### Quy tắc vận tốc `Δx`

- `Δx[0] = 0`; `Δx[t] = x[t] - x[t-1]` chỉ khi cả khung `t` và `t-1` đều có tay tương ứng
  (với `Δinter_hand`: cả hai khung đều có đủ 2 tay), ngược lại bằng 0 để tránh xung giả
  khi tay mới xuất hiện.

## Tập đánh giá chung `U` và chọn cấu hình

- Tập `U`: giống hệt `POLICY_PROTOCOL.md` (21.034 cửa sổ validation, 42.138 cửa sổ test).
- Quy tắc chấm chính: **Nghiêm** (không phủ = sai), thước đo chính **Macro-F1** trung bình 5 seed.
- **Chọn biến thể đặc trưng tốt nhất (`best_feature`)**: chọn theo Macro-F1 Nghiêm trung bình
  5 seed cao nhất trên **validation**; ghi `selection.json` **trước** khi tính bất kỳ metric test nào.
- Với `base` và `best_feature`, đồng thời chạy quy trình hậu xử lý Bước 7 (`POSTPROCESS_PROTOCOL.md`:
  chọn Online & Offline chỉ trên validation rồi chấm test).

## So sánh khẳng định trên test (bootstrap 10.000 lần theo video, seed 2026)

| Mã | So sánh (B − A) | Quy tắc |
|---|---|---|
| F1 | `best_feature` (Raw CNN) − `base` (Raw CNN) | Nghiêm |
| F2 | `best_feature` + Offline hậu xử lý − `base` + Offline hậu xử lý | Nghiêm |
| F3 | `best_feature` + Offline hậu xử lý − `base` (Raw CNN) | Nghiêm |

**Ủng hộ** khi: chênh lệch test > 0, CI95 test không chứa 0, và chênh lệch validation cùng dấu.
