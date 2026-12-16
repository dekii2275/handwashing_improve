# Bộ lọc hai tay WiLoR — 2021-08-12_13-45-31-66-2

> **Bản cũ đã được thay thế:** v3 bỏ qua khung có hai detection cùng nhãn.
> Bản v4 giữ confidence cao nhất cho mỗi nhãn Left/Right, kể cả khung chỉ có hai detection.
> Xem [báo cáo v4](../filtered_hard_validation_v4/REPORT.md) và
> [video/ảnh v4](../filtered_hard_validation_v4/index.html).

Đã xử lý 601 khung từ kết quả lưu; không chạy lại WiLoR.
**Chỉ lọc các khung ban đầu có hơn 2 detection. Khung có 0–2 detection giữ nguyên.**
Thời gian lọc: 2.051 giây, 3.413 ms/khung (chưa gồm render).

- Đã xác minh 591/591 khung có 0–2 detection giữ nguyên toàn bộ detection, thứ tự, nhãn và tọa độ.
- Detection gốc: 713; được chọn: 701.
- Loại trùng: 12; không gán được: 0.
- Số khung sau lọc: 0 tay = 65, 1 tay = 371, 2 tay = 165.
- Không đổi nhãn detector. Tracking chỉ cung cấp thông tin để chọn trên khung >2.
- Gán slot nội bộ có biên chi phí thấp, riêng khung >2: 4.

## Những khung ban đầu có hơn hai detection

| Khung (từ 0) | Trước | Giữ (ID detection gốc từ 1) | Loại |
|---|---:|---|---|
| 59 | 4 | #1 (Right) | #2: duplicate, #3: duplicate, #4: duplicate |
| 298 | 3 | #1 (Left), #2 (Left) | #3: duplicate |
| 304 | 3 | #1 (Left), #3 (Right) | #2: duplicate |
| 331 | 3 | #1 (Left), #3 (Right) | #2: duplicate |
| 346 | 3 | #1 (Left), #2 (Left) | #3: duplicate |
| 444 | 3 | #1 (Left), #2 (Right) | #3: duplicate |
| 540 | 3 | #1 (Right), #2 (Left) | #3: duplicate |
| 545 | 3 | #1 (Left), #3 (Right) | #2: duplicate |
| 546 | 3 | #1 (Left), #2 (Right) | #3: duplicate |
| 565 | 3 | #1 (Left), #2 (Right) | #3: duplicate |

## Cách đọc và giới hạn

Giữ nguyên bbox, điểm detector và toàn bộ tọa độ của detection được chọn.
`hands` giữ nguyên từng dict detection gốc và thứ tự; `source_indices` chỉ vị trí gốc từ 0.
`side` luôn là nhãn detector gốc, kể cả khi hai detection cùng nhãn.
`slots` là metadata tracking riêng: `slot_side` là ước lượng, không sửa `hands`.
Số # trong ảnh/CSV bắt đầu từ 1. Track ID đổi khi khởi tạo lại.
Slot thiếu là null với presence=0, không sao chép tay kia hoặc xuất khớp dự đoán.
Mỗi video cần một tracker mới. Tham số không sử dụng nhãn động tác hoặc test set.

Chỉ với khung >2, đây là bộ lọc heuristic: hai tay thật che nhau vẫn có nguy cơ
bị gộp; khớp WiLoR sai có thể làm sót trùng hoặc sai danh tính. Nhánh hộp gần trùng
khác nhãn có lý do riêng trong JSON để rà soát. `identity_ambiguous` phản ánh biên quyết định thấp,
không phải xác suất đã hiệu chuẩn. Slot trái/phải ban đầu dựa vào detector, chưa có
ground truth xác nhận danh tính giải phẫu. Số tay giảm về ≤2 không chứng minh chọn đúng.

Các ngưỡng mặc định là điểm khởi đầu kỹ thuật, chưa được xác nhận trên tập có nhãn
tay vật lý. Không kết luận cải thiện Macro-F1 trước khi đánh giá mô hình downstream.

Xem index.html, comparison.mp4, contact_sheet.jpg, filtered.json và decisions.csv.
