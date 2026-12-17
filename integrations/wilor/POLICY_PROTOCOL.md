# Giao thức: chính sách nội suy × extractor, đánh giá trên cùng tập cửa sổ

Ngày khóa: 17/12/2026. Viết **sau** khi đã xem test của notebook 02 (WiLoR,
chỉ bù khi còn một tay) và baseline MediaPipe, **trước** khi chạy notebook 03.
Vì vậy đây là phân tích tiếp theo, không phải kiểm định hoàn toàn độc lập. Mã
đánh giá đọc file này và ghi SHA-256 của nó vào mọi kết quả; sửa file nghĩa là
đổi giao thức và phải nói rõ trong báo cáo.

## Câu hỏi

1. Khi mọi phương pháp được chấm trên **cùng một tập cửa sổ** (toàn bộ cửa sổ có
   nhãn), WiLoR có tốt hơn MediaPipe không?
2. Phần cải thiện thấy ở notebook 02 đến từ extractor hay từ việc bỏ bớt cửa sổ khó?
3. Chính sách nội suy nào hợp nhất cho mỗi extractor?

## Thiết kế 2 × 3

| Ký hiệu | Chính sách nội suy (từng tay, chỉ khoảng trống **giữa** hai lần quan sát) |
|---|---|
| `baseline` | Nội suy tuyến tính mọi khoảng trống, kể cả khung 0 tay (cách đã tái lập từ bài gốc) |
| `single_observed_hand` | Chỉ bù tay thiếu ở khung gốc có đúng 1 tay quan sát; khung 0 tay giữ trống |
| `short_gap` | Chỉ nội suy khoảng trống **≤ 8 khung** (= 0,5 giây; mọi video 16 fps), kể cả khung 0 tay; thêm 2 cờ "tay này là nội suy" vào đầu vào (128 chiều) |

Extractor: MediaPipe (`data/landmarks_repro`) và WiLoR (cache 212 video gộp từ
notebook 01). Không nội suy ngoài khoảng đầu/cuối video.

Bộ phân loại giữ nguyên cho cả 6 ô: CNN cấu hình tốt nhất bài báo (norm_loc, T=48,
2 Conv1D, 64 filters, kernel 3, average pooling, dropout 0,2), Adam 0,001, batch 256,
100 epoch, FP32, StandardScaler fit trên train. Chọn checkpoint theo macro-F1 trên
các cửa sổ validation **của chính ô đó** (như mọi lượt trước). Seed: 42, 100, 2026,
7, 1234. Cả 6 ô (gồm hai ô đã có) được train lại trong cùng một phiên Kaggle để
cùng môi trường; số cũ chỉ dùng kiểm tra tái lập.

## Tập đánh giá chung `U`

Với mỗi video thuộc tập val hoặc test: mọi khung cuối `t ≥ T − 1 = 47` có nhãn
hợp lệ (0–6), **không phụ thuộc** có thấy tay hay không. Nhãn lấy từ cache; nhãn
MediaPipe và WiLoR phải trùng từng khung, nếu không thì dừng trước khi train.
Một phương pháp **phủ** cửa sổ `(video, t)` nếu nó tạo được cửa sổ đó theo quy tắc
cũ (mọi khung trong 48 khung có ít nhất một tay sau nội suy).

## Quy tắc chấm (định trước)

| Quy tắc | Cửa sổ không phủ được |
|---|---|
| **Nghiêm (chính)** | Tính là sai: dự đoán "bỏ trống", không trùng lớp nào (FN cho lớp thật, không FP) |
| Dự phòng | Lấy dự đoán của MediaPipe-`baseline` **cùng seed**; nếu cũng không phủ → lớp đa số của cửa sổ train |
| Chỉ phần phủ | Chỉ chấm cửa sổ phương pháp tạo được (mô tả, không dùng để kết luận) |
| Giao chung 6 ô | Chỉ chấm cửa sổ cả 6 ô đều phủ (so chất lượng bộ phân loại, mô tả) |

Luôn báo **tỉ lệ phủ** (cửa sổ phủ / |U|) cho val và test.

Thước đo chính: **macro-F1** (7 lớp) theo quy tắc Nghiêm. Phụ: accuracy.
Mỗi ô báo trung bình ± độ lệch chuẩn mẫu qua 5 seed.

## Chọn chính sách (chỉ dùng validation)

Với mỗi extractor, chọn chính sách có **macro-F1 Nghiêm trung bình 5 seed cao nhất
trên validation**. Lựa chọn được ghi vào `selection.json` trước khi tính bất kỳ
metric test nào. Không đổi lựa chọn sau khi xem test.

## So sánh khẳng định trên test

| Mã | So sánh (B − A) | Quy tắc |
|---|---|---|
| H1 | WiLoR[chọn] − MediaPipe[chọn] | Nghiêm |
| H2 | WiLoR[chọn] − MediaPipe[`baseline`] (pipeline bài gốc) | Nghiêm |
| H3 | WiLoR[chọn] có dự phòng MediaPipe-`baseline` − MediaPipe[`baseline`] | Dự phòng |

Khoảng tin cậy 95%: bootstrap theo **video** (43 video test, 10.000 lần, seed 2026),
gộp ma trận nhầm lẫn của 5 seed; tính cho chênh lệch macro-F1 và accuracy.
**Ủng hộ** khi: chênh lệch test > 0, CI95 test không chứa 0, và chênh lệch
validation cùng dấu. CI có điều kiện theo các model đã train; không tính đến
biến thiên do cách chia video. CI chứa 0 không chứng minh hai bên tương đương.

Mọi ô và quy tắc khác là mô tả. Không thêm so sánh khẳng định sau khi xem test.

## Kiểm tra tái lập (không dừng chạy)

- MediaPipe-`baseline`: số cửa sổ test phải là 41.276 như baseline trên laptop.
- WiLoR-`single_observed_hand`: số cửa sổ test phải là 32.394 như notebook 02.
- Metric hai ô này được đặt cạnh số cũ; lệch nhỏ do GPU/phiên bản là bình thường.

## Giới hạn đã biết

- Test đã được xem một lần (notebook 02). Kết quả là bằng chứng tiếp theo trên
  cùng chia video, không thay được kiểm định trên dữ liệu mới.
- `short_gap` đổi hai thứ cùng lúc (giới hạn 8 khung và thêm cờ nội suy).
- Tọa độ WiLoR (3D model) và MediaPipe (ảnh) khác hệ; so sánh là pipeline hoàn chỉnh.
- Checkpoint chọn trên cửa sổ validation của từng ô, không trên `U`. Đây là cách
  huấn luyện cũ, giữ nguyên để không đổi hai thứ một lúc.
