# Xem trực quan nội suy WiLoR dài 2,75 giây

[Mở trình xem video trước/sau](index.html) · [Đoạn cận cảnh](long_gap.mp4) ·
[Toàn bộ video](comparison.mp4).

Video: `2021-06-30_12-44-02-9-1`, 1.483 khung ở 16 FPS (92,6875 giây).
Khoảng thiếu dài nhất: Left, khung **90–133**, 44 khung = **2,75 giây**.
Hai mốc quan sát là khung 89 (5,5625 giây) và 134 (8,375 giây).
Right cũng thiếu khung 91–127: 37 khung = 2,3125 giây.
Toàn bộ khoảng Left 90–133 mang nhãn động tác 0 (khác).

Đoạn cận cảnh gồm khung 58–165, 108 khung = 6,75 giây; có ngữ cảnh hai giây
trước/sau khoảng thiếu. Trình xem phát mặc định 0,5×, có nút tiến/lùi từng khung
và chuyển thẳng tới hai mốc quan sát.

## Cách đọc

- Bên trái chỉ vẽ detection thật của WiLoR sau lọc v4.
- Bên phải thêm tọa độ 3D từ đúng hàm `reproduction.data.impute`.
- Xanh dương/xanh lá là Left/Right quan sát thật; cam nét đứt và khớp rỗng là nội suy.
- Khi đặt khớp nội suy lên ảnh, camera translation cũng được nội suy **chỉ để vẽ**.
  Camera không phải đầu vào CNN; vị trí cam trên ảnh không phải detection mới hoặc ground truth.
- Tọa độ 3D trong hệ model và sau trừ cổ tay được lưu riêng ở
  [cnn_coordinate_trace.json](cnn_coordinate_trace.json), không bao gồm camera.

## Nhận xét khi xem ảnh

Ở [khung 107, 6,6875 giây](frame_000107.jpg), ảnh không thấy bàn tay, nhưng baseline
vẫn điền hai bộ khớp giữa các mốc quan sát. Đây là ví dụ nội suy nối qua lúc tay
ra khỏi ảnh, không chỉ bù những khớp bị che hoặc detector mất dấu.
Việc đầu ra thay đổi liên tục không đảm bảo tư thế hoặc sự hiện diện tay đúng.
Nội suy sử dụng cả mốc tương lai nên không phải thao tác suy luận trực tuyến.

## Kiểm tra đầu ra

Đã xác minh hash pixel của đủ 1.483 khung, giữ nguyên tọa độ 2D/3D của các detection
quan sát thật và hash cache gốc. Hai MP4 đã được giải mã lại: đủ 1.483 và 108 khung,
đều ở 16 FPS. Hai kiểm thử mới xác minh camera dùng cho hình minh họa không làm
thay đổi tọa độ CNN và không nội suy khi thiếu hai mốc quan sát.

Đây chỉ là bản xem; chưa thay đổi chính sách nội suy hoặc dữ liệu huấn luyện.
