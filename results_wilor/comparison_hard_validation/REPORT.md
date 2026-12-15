# MediaPipe và WiLoR trên cùng video khó

Video: `2021-08-12_13-45-31-66-2.mp4`, tập validation, 601 khung ở 16 FPS
(37,5625 giây). Video có bọt xà phòng, tay che nhau, nhòe chuyển động và tay
ra khỏi vùng ảnh. Chọn trước khi chạy WiLoR, theo tiêu chí tỷ lệ có ít nhất
một tay thấp nhất của MediaPipe trong 21 video validation. Đây là ca khó cho
MediaPipe, không phải phép so sánh trên mẫu ngẫu nhiên đại diện toàn METC.

## Xem trực quan

- [Trình xem có nút tiến/lùi từng khung](index.html).
- [Video H.264 ghép cạnh nhau](comparison.mp4): trái MediaPipe, phải WiLoR.
- [Sáu cặp ảnh](contact_sheet.jpg): các thời điểm cách đều trong khoảng từ
  nhãn WHO đầu tiên đến cuối cùng, không chọn theo kết quả model nào thắng.
- [Số detection theo thời gian](hand_count_timeline.png).

Trong mỗi panel, Left màu xanh dương và Right màu xanh lá. Dấu `*` ở
MediaPipe là slot được sửa khi hai detection cùng nhãn trái/phải, giống
baseline. Không hiện điểm confidence để tránh so sánh sai: điểm handedness
của MediaPipe khác điểm detector WiLoR.

## Điều kiện kiểm tra

- Giải mã video một lần bằng OpenCV 5.1.0, lưu lossless vào một mảng uint8.
  Cả hai model đọc đúng 601 ảnh BGR này; SHA-256 pixel từng khung được kiểm
  tra và trùng hoàn toàn giữa hai kết quả.
- MediaPipe 1.2.0, VIDEO có tracking, CPU, tối đa 2 tay, các ngưỡng 0,5,
  sửa trùng nhãn tay như baseline. Các cờ hiện diện khớp 100% cache baseline.
- WiLoR commit `fcb911312a38fa8badd30d9656a167485d61b8f9`, detector ngưỡng
  0,3, model đầy đủ FP32, batch 1, RTX 3050 6 GB; từng khung độc lập. Không
  giới hạn về hai detection, không lọc trùng sau detector.
- Không nội suy hoặc làm mượt ở cả hai phía. Đây là so sánh đầu ra bộ trích
  xuất trước bước tiền xử lý và CNN.
- Thời gian gồm chuẩn bị đầu vào model, suy luận và xuất khớp; không gồm đọc
  ảnh lossless, nạp model, vẽ hoặc encode video. Giữ cả chi phí khởi động
  lần đầu trong thống kê. WiLoR đồng bộ CUDA trước và sau mỗi lần đo.
- Video phát theo 16 FPS gốc vì được dựng offline; không biểu thị tốc độ
  suy luận thời gian thực. File H.264 đã được giải mã lại, xác nhận đủ 601
  khung, 16 FPS, kích thước 1280 × 612.

## Toàn bộ 601 khung

| Chỉ số | MediaPipe | WiLoR |
|---|---:|---:|
| Khung không trả detection | 379 | 65 |
| Khung trả đúng 1 detection | 205 | 370 |
| Khung trả đúng 2 detection | 17 | 156 |
| Khung trả hơn 2 detection | 0 | 10 |
| Khung có ít nhất 1 detection | 36,94% | 89,18% |
| Khung có ít nhất 2 detection | 2,83% | 27,62% |
| Thời gian trung bình / khung | 16,63 ms (CPU) | 163,95 ms (GPU) |
| Thời gian trung vị / khung | 17,71 ms | 141,00 ms |

Thời gian nạp model: MediaPipe 0,21 giây; WiLoR 14,69 giây, gồm kiểm tra
trọng số. Đỉnh bộ nhớ tensor GPU WiLoR: 2.687,30 MiB (~2,62 GiB). Hai bên có
phần cứng và cơ chế tracking khác nhau; thời gian trên là chi phí triển khai
cụ thể này, không phải benchmark hai kiến trúc dưới điều kiện tính toán bằng nhau.

## Riêng 303 khung có nhãn động tác WHO (lớp 1–6)

| Chỉ số | MediaPipe | WiLoR |
|---|---:|---:|
| Khung không trả detection | 210 | 6 |
| Khung trả đúng 1 detection | 88 | 220 |
| Khung trả đúng 2 detection | 5 | 73 |
| Khung trả hơn 2 detection | 0 | 4 |
| Khung có ít nhất 1 detection | 30,69% | 98,02% |
| Khung có ít nhất 2 detection | 1,65% | 25,41% |

Nhãn WHO là nhãn động tác, không phải nhãn tọa độ hoặc số tay nhìn thấy.
Các tỷ lệ này đo mức độ có đầu ra trên những thời điểm liên quan đến bài toán,
không phải recall hay độ chính xác phát hiện tay.

## Quan sát

WiLoR trả về skeleton ở nhiều thời điểm MediaPipe bỏ trống, ví dụ khung 154,
408 và 493 trong ảnh tổng hợp. Tuy nhiên, một số khung có hình học khớp suy
ra bị lệch/kéo dài và nhãn trái/phải không nhất quán. Có 23 trong 156 khung
WiLoR trả hai detection nhưng cả hai cùng nhãn Left hoặc Right. Các trường
hợp này có thể gồm nhầm phía hoặc detection trùng; cần kiểm tra thủ công,
không coi hai detection là bằng chứng đã tìm đúng hai tay.

MediaPipe có 9 khung trùng nhãn trước bước sửa slot. Cơ chế sửa này chỉ thay
slot, không chứng minh hai bộ khớp thuộc hai bàn tay vật lý khác nhau.

Kết quả cho thấy WiLoR giảm rõ số khung không có đầu ra trên ca khó này,
đổi lại chi phí suy luận lớn hơn và vẫn có lỗi tư thế/nhãn tay. Chưa có
ground truth khớp để tính PCK/MPJPE, chưa huấn luyện CNN từ landmark WiLoR,
nên chưa kết luận bộ trích xuất nào có độ chính xác nhận dạng động tác cao hơn.

Dữ liệu gốc: `plan.json`, `mediapipe.json`, `wilor.json`, `summary.json`.
Mã tái tạo: `integrations/wilor/compare.py`. Baseline ban đầu được giữ nguyên.
