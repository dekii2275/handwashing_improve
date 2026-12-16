# Bộ lọc hai tay WiLoR — 2021-08-12_13-45-31-66-2

Đã xử lý 601 khung từ kết quả lưu; không chạy lại WiLoR.
**Mỗi nhãn Left/Right chỉ giữ detection có confidence cao nhất, kể cả khung chỉ có 2 detection.**
Nếu confidence bằng nhau, giữ detection xuất hiện trước trong đầu ra gốc.
Khung 0–1 detection hoặc 2 detection khác nhãn giữ nguyên. Chỉ khung >2 dùng thêm lọc trùng hình học.
Thời gian lọc: 0.617 giây, 1.027 ms/khung (chưa gồm render).

- Đã xác minh 568/568 khung không cần lọc giữ nguyên toàn bộ detection, thứ tự, nhãn và tọa độ.
- Đã xử lý 23 khung có đúng 2 detection cùng nhãn; sau lọc không còn khung trùng nhãn.
- Detection gốc: 713; được chọn: 676.
- Loại trùng: 37; không gán được: 0.
- Số khung sau lọc: 0 tay = 65, 1 tay = 396, 2 tay = 140.
- Không đổi nhãn detector. Tracking chỉ tạo metadata, không thay quyết định giữ confidence cao nhất mỗi nhãn.
- Gán slot nội bộ có biên chi phí thấp, riêng các khung được lọc: 3.

## Những khung được lọc (gồm hai detection cùng nhãn)

Xem [biểu đồ detection theo từng khung](detection_timeline.png),
[ảnh vector](detection_timeline.svg) và [CSV đủ 601 khung](detection_timeline.csv).
Biểu đồ so sánh MediaPipe, WiLoR gốc và WiLoR sau lọc v4 trên cùng pixel đầu vào.
MediaPipe có ít nhất một detection ở 222/601 khung (36,94%); WiLoR gốc và v4
cùng có đầu ra ở 536/601 khung (89,18%). Vạch cam chỉ 33 khung giảm detection sau lọc.

| Khung (từ 0) | Trước | Giữ (ID detection gốc từ 1) | Loại |
|---|---:|---|---|
| 59 | 4 | #1 (Right, 0.6912) | #3 (0.4904): same_side_lower_confidence, #4 (0.4581): same_side_lower_confidence, #2 (0.5020): overlap_and_matching_joints |
| 107 | 2 | #1 (Right, 0.6836) | #2 (0.4240): same_side_lower_confidence |
| 166 | 2 | #1 (Left, 0.5628) | #2 (0.5002): same_side_lower_confidence |
| 177 | 2 | #1 (Left, 0.6654) | #2 (0.5588): same_side_lower_confidence |
| 211 | 2 | #1 (Right, 0.4978) | #2 (0.3199): same_side_lower_confidence |
| 264 | 2 | #1 (Left, 0.4973) | #2 (0.4534): same_side_lower_confidence |
| 298 | 3 | #1 (Left, 0.5298) | #2 (0.5085): same_side_lower_confidence, #3 (0.3116): near_identical_box_conflicting_side |
| 301 | 2 | #1 (Left, 0.8416) | #2 (0.5039): same_side_lower_confidence |
| 304 | 3 | #1 (Left, 0.5998), #3 (Right, 0.5318) | #2 (0.5439): same_side_lower_confidence |
| 312 | 2 | #1 (Left, 0.5964) | #2 (0.4910): same_side_lower_confidence |
| 316 | 2 | #1 (Left, 0.8092) | #2 (0.7451): same_side_lower_confidence |
| 320 | 2 | #1 (Left, 0.8089) | #2 (0.7454): same_side_lower_confidence |
| 323 | 2 | #1 (Left, 0.8339) | #2 (0.5951): same_side_lower_confidence |
| 327 | 2 | #1 (Left, 0.7678) | #2 (0.6873): same_side_lower_confidence |
| 331 | 3 | #1 (Left, 0.7417) | #3 (0.3585): same_side_lower_confidence, #2 (0.4838): near_identical_box_conflicting_side |
| 332 | 2 | #1 (Left, 0.7624) | #2 (0.5417): same_side_lower_confidence |
| 333 | 2 | #1 (Left, 0.8078) | #2 (0.7366): same_side_lower_confidence |
| 346 | 3 | #1 (Left, 0.6181), #3 (Right, 0.5030) | #2 (0.5888): same_side_lower_confidence |
| 428 | 2 | #1 (Right, 0.7176) | #2 (0.4709): same_side_lower_confidence |
| 434 | 2 | #1 (Left, 0.7463) | #2 (0.7354): same_side_lower_confidence |
| 444 | 3 | #1 (Left, 0.7529), #2 (Right, 0.6248) | #3 (0.3089): same_side_lower_confidence |
| 453 | 2 | #1 (Left, 0.6430) | #2 (0.4195): same_side_lower_confidence |
| 511 | 2 | #1 (Left, 0.6140) | #2 (0.3921): same_side_lower_confidence |
| 531 | 2 | #1 (Left, 0.5321) | #2 (0.4164): same_side_lower_confidence |
| 534 | 2 | #1 (Left, 0.5850) | #2 (0.3689): same_side_lower_confidence |
| 535 | 2 | #1 (Left, 0.5801) | #2 (0.5090): same_side_lower_confidence |
| 538 | 2 | #1 (Left, 0.5760) | #2 (0.4981): same_side_lower_confidence |
| 539 | 2 | #1 (Left, 0.4594) | #2 (0.4454): same_side_lower_confidence |
| 540 | 3 | #1 (Right, 0.3748), #2 (Left, 0.3440) | #3 (0.3226): same_side_lower_confidence |
| 545 | 3 | #1 (Left, 0.6543), #3 (Right, 0.3081) | #2 (0.3131): same_side_lower_confidence |
| 546 | 3 | #1 (Left, 0.7405), #2 (Right, 0.6361) | #3 (0.3767): same_side_lower_confidence |
| 547 | 2 | #1 (Left, 0.7216) | #2 (0.4875): same_side_lower_confidence |
| 565 | 3 | #1 (Left, 0.6065), #2 (Right, 0.5125) | #3 (0.3411): same_side_lower_confidence |

## Cách đọc và giới hạn

Giữ nguyên bbox, điểm detector và toàn bộ tọa độ của detection được chọn.
`hands` giữ nguyên từng dict detection gốc và thứ tự; `source_indices` chỉ vị trí gốc từ 0.
`side` luôn là nhãn detector gốc. Mỗi nhãn xuất hiện tối đa một lần sau lọc.
`slots` là metadata tracking riêng: `slot_side` là ước lượng, không sửa `hands`.
Số # trong ảnh/CSV bắt đầu từ 1. Track ID đổi khi khởi tạo lại.
Slot thiếu là null với presence=0, không sao chép tay kia hoặc xuất khớp dự đoán.
Mỗi video cần một tracker mới. Tham số không sử dụng nhãn động tác hoặc test set.

Quy tắc mỗi nhãn giữ một detection dựa trên nhãn detector: nếu hai tay thật bị gán
cùng nhãn, detection có confidence thấp hơn vẫn bị loại. Đây không phải xác nhận
hai detection thuộc cùng một tay vật lý. Riêng khung >2 dùng thêm lọc hình học:
hai tay thật che nhau có nguy cơ bị gộp; khớp WiLoR sai có thể làm sót trùng hoặc sai danh tính. Nhánh hộp gần trùng
khác nhãn có lý do riêng trong JSON để rà soát. `identity_ambiguous` phản ánh biên quyết định thấp,
không phải xác suất đã hiệu chuẩn. Slot trái/phải ban đầu dựa vào detector, chưa có
ground truth xác nhận danh tính giải phẫu. Số tay giảm về ≤2 không chứng minh chọn đúng.

Các ngưỡng mặc định là điểm khởi đầu kỹ thuật, chưa được xác nhận trên tập có nhãn
tay vật lý. Không kết luận cải thiện Macro-F1 trước khi đánh giá mô hình downstream.

Xem index.html, comparison.mp4, contact_sheet.jpg, filtered.json và decisions.csv.
