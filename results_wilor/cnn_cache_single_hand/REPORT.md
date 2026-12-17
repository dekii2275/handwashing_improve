# Kiểm tra cache WiLoR trước huấn luyện CNN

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
- Nội suy WiLoR: khung gốc có đúng 1 tay thì chỉ bù tay thiếu khi có đủ hai mốc;
  khung gốc 0 tay giữ trống, khung 2 tay giữ nguyên. Điều kiện dựa quan sát thật trước nội suy.

## Mức có đầu ra và cửa sổ CNN

T=48, stride=1, nhãn khung cuối; mỗi khung trong cửa sổ phải có ít nhất một tay sau xử lý.

| Video | Tập | Khung | WiLoR có ≥1 | MediaPipe có ≥1 | Cửa sổ không nội suy | Cửa sổ quy tắc 1 tay | Cửa sổ baseline cũ | Lượt tay/khung nội suy mới |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2021-06-30_12-44-02-9-1 | train | 1483 | 96.70% | 86.24% | 1260 | 1260 | 1436 | 718 |
| 2021-06-30_09-50-42-13 | train | 609 | 87.36% | 81.12% | 390 | 390 | 526 | 219 |
| 2021-08-12_13-45-31-66-2 | val | 601 | 89.18% | 36.94% | 211 | 211 | 522 | 392 |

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
được giữ làm số liệu đối chiếu. WiLoR dùng quy tắc 1 tay: không tạo cửa sổ mới đi qua
khung 0 tay, chỉ bổ sung đặc trưng tay còn thiếu trong cửa sổ vốn đã hợp lệ.
Chưa giới hạn độ xa hai mốc quan sát; nếu khoảng chứa khung 0 tay, các khung đó vẫn giữ trống.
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
