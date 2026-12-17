# Dữ liệu baseline

Bộ dữ liệu METC, DOI `10.5281/zenodo.5808789`.

Các tài nguyên được giữ:

- `raw/Interface_number_{1,2,3}/Videos/`: video gốc.
- `raw/Interface_number_{1,2,3}/Annotations/Annotator_1/`: nhãn JSON theo khung.
- `raw/statistics.csv`, `raw/summary.csv`: metadata gốc.
- `split_info.json`: 212 video, chia cố định 148 train / 21 validation / 43 test,
  seed chia tập 42. Không chia lại khi so với baseline hiện tại.
- `hand_landmarker.task`: model MediaPipe đã dùng để trích xuất.
- `landmarks_repro/*.npz`: tọa độ, cờ hiện diện, điểm tin cậy, nhãn, FPS.
- `landmarks_repro/manifest.json`: thông số trích xuất và SHA-256 cho video,
  nhãn, model và landmark. Cache hiện có đủ 212 video.
- `landmarks_wilor_pilot/`: cache WiLoR thử trên 3 video, giữ quan sát thật trước
  nội suy; định dạng tương thích với bộ đọc CNN. Xem
  [quy ước và cách tạo cache WiLoR](../integrations/wilor/CNN_CACHE.md).

Tái tạo cache từ video và nhãn đã có:

```powershell
.\run_python.bat -m reproduction.extract --workers 4
```

Lệnh mặc định bỏ qua video đã có cache và manifest. Muốn khảo sát cài đặt khác,
dùng `--out` riêng để tránh trộn cache. Không cần tải lại dữ liệu trên máy này.
Trên máy mới cần sao chép tài nguyên từ máy hiện tại hoặc chuẩn bị lại dữ liệu
METC và model MediaPipe trước khi chạy trích xuất; các tệp lớn không nằm trong Git.

Các thư mục landmark và dữ liệu tiền xử lý của thử nghiệm cũ đã được đưa vào
`_archive/before_baseline_cleanup_2026-12-15.zip` rồi dọn khỏi cây dữ liệu đang dùng.
