# Kiểm tra cache WiLoR trước huấn luyện CNN

> Bản này dùng nội suy baseline cũ. Xem [báo cáo mới theo quy tắc 1 tay](../cnn_cache_single_hand/REPORT.md)
> và [video đã sửa](../imputation_single_hand/index.html). Cache quan sát thật không thay đổi.

Đã kiểm tra ba video pilot: hai train, một validation, thuộc ba góc quay.
Chọn hai video train có tỷ lệ MediaPipe có đầu ra ở trung vị của từng góc 1 và 3;
video validation là ca khó góc 2 đã phân tích. Không dùng kết quả WiLoR để chọn video.
Đây là kiểm tra kỹ thuật, chưa phải đánh giá đại diện toàn bộ dữ liệu.

## Hợp đồng dữ liệu

- `coords`: float32 `(N, 126)`, thứ tự Left rồi Right, mỗi tay 21 khớp XYZ.
- `presence`: uint8 `(N, 2)`, chỉ đánh dấu detection thật được giữ; tay thiếu có tọa độ/confidence 0.
- `confidence`: float32 `(N, 2)`; `labels`: int64 `(N,)`, giữ đúng nhãn khung gốc; `fps` lưu riêng.
- Thứ tự khớp: 0 cổ tay, 1–4 ngón cái, 5–8 trỏ, 9–12 giữa, 13–16 áp út, 17–20 út.
- Lưu `joints_3d_model`, không thêm camera translation, không lật X lần nữa, không nội suy/làm mượt.
- Tiền xử lý CNN dùng `norm_loc` trừ khớp 0; scaler chỉ fit video train.
- Ô Left/Right dựa nhãn detector gốc sau lọc v4, không lấy `slot_side` của tracking.

## Mức có đầu ra và cửa sổ CNN

T=48, stride=1, nhãn khung cuối; mỗi khung trong cửa sổ phải có ít nhất một tay sau xử lý.

| Video | Tập | Khung | WiLoR có ≥1 | MediaPipe có ≥1 | Cửa sổ không nội suy | Cửa sổ có nội suy baseline | Lượt tay/khung nội suy |
|---|---|---:|---:|---:|---:|---:|---:|
| 2021-06-30_12-44-02-9-1 | train | 1483 | 96.70% | 86.24% | 1260 | 1436 | 816 |
| 2021-06-30_09-50-42-13 | train | 609 | 87.36% | 81.12% | 390 | 526 | 301 |
| 2021-08-12_13-45-31-66-2 | val | 601 | 89.18% | 36.94% | 211 | 522 | 458 |

## Nhận xét sau khi rà pilot

- Đã xuất đủ **2.693 khung**, không nội suy trong cache; tổng số cửa sổ train/val
  là **1.650/211** khi không nội suy, **1.962/522** khi dùng nội suy baseline.
- Thời gian suy luận mới: góc 3 **164,74 giây** (270,51 ms/khung), góc 1
  **408,89 giây** (275,72 ms/khung). Nạp model một lần, **37,49 giây**.
  Video validation tái dùng kết quả cũ (suy luận cũ 98,53 giây), xuất cache trong 2,79 giây.
- Sai số chiếu lại 3D so với 2D đã lưu nhỏ hơn **0,001 pixel** trên cả ba video.
  Đây là kiểm tra tính nhất quán tọa độ, không đo độ chính xác so với tay thật.
- Khoảng nội suy dài nhất của video góc 1 là **44 khung = 2,75 giây** ở tay Left;
  cần xem chính sách nội suy trước khi huấn luyện chính thức.
  Đã dựng [video trước/sau của khoảng này](../imputation_long_gap/index.html):
  khung 107 không thấy bàn tay trong ảnh nhưng baseline vẫn điền hai bộ khớp.
- Cặp [khung 302](2021-08-12_13-45-31-66-2_frame_000302.jpg) và
  [khung 303](2021-08-12_13-45-31-66-2_frame_000303.jpg) của video validation
  bị đánh dấu nghi đổi nhãn. Khi xem ảnh, detection phía trên mang Left ở khung 302
  rồi Right ở khung 303; danh tính giải phẫu chưa được xác nhận. Không tự sửa nhãn/cache.
- Ảnh pilot vẫn có tư thế/ngón tay suy ra lệch; bộ xuất giữ nguyên đầu ra WiLoR.

## Kiểm tra đã thực hiện

Khớp hash video/nhãn/pixel từng khung; đọc lại NPZ với `allow_pickle=False`;
kiểm tra shape, dtype, NaN/Inf, thứ tự khung, nhãn, ô tay thiếu và tọa độ cổ tay sau `norm_loc`.
Chiếu lại 3D qua camera ước lượng để đối chiếu tọa độ 2D đã lưu, kiểm tra tính nhất quán trục.
Bộ đọc `reproduction.data.load_dataset` chạy được cả hai chế độ nội suy;
scaler được đối chiếu trực tiếp với trung bình trên riêng video train.
CNN hiện tại nhận batch `(4, 48, 126)` và trả logits hữu hạn `(4, 7)`; không chạy optimizer.

## Giới hạn và bước tiếp theo

Nhãn Left/Right vẫn có thể sai giải phẫu. Việc gán đúng ô theo nhãn detector không chứng minh
theo dõi đúng danh tính tay; các ảnh dưới đây hỗ trợ rà thủ công, chưa có ground truth khớp.
Đã rà thêm các cặp khung liên tiếp có hai tay: nếu ghép chéo tâm lòng bàn tay gần hơn
ghép theo nhãn một cách rõ rệt, ghi ứng viên nghi đổi nhãn trong `summary.json` và lưu
ảnh để kiểm tra. Đây là heuristic (tay giao nhau cũng có thể bị đánh dấu), không sửa cache.
Nội suy baseline nối mọi khoảng thiếu nằm giữa hai lần có tay, kể cả khoảng dài;
xem độ dài lớn nhất trong `summary.json` trước khi quyết định chính sách huấn luyện.
Chưa trích xuất 212 video, chưa huấn luyện CNN, chưa đánh giá độ chính xác động tác.

## Ảnh kiểm tra thứ tự khớp

Sáu thời điểm cách đều trong vùng có nhãn WHO, chọn trước khi xem kết quả model.
Xanh dương: Left; xanh lá: Right; các số 0–20 là chỉ số khớp trong cache.

### 2021-06-30_12-44-02-9-1

![Ảnh kiểm tra 2021-06-30_12-44-02-9-1](2021-06-30_12-44-02-9-1_review.jpg)

Ứng viên nghi đổi nhãn: 0 cặp khung. 

### 2021-06-30_09-50-42-13

![Ảnh kiểm tra 2021-06-30_09-50-42-13](2021-06-30_09-50-42-13_review.jpg)

Ứng viên nghi đổi nhãn: 0 cặp khung. 

### 2021-08-12_13-45-31-66-2

![Ảnh kiểm tra 2021-08-12_13-45-31-66-2](2021-08-12_13-45-31-66-2_review.jpg)

Ứng viên nghi đổi nhãn: 1 cặp khung. [Khung 302](2021-08-12_13-45-31-66-2_frame_000302.jpg) · [Khung 303](2021-08-12_13-45-31-66-2_frame_000303.jpg)
