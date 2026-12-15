# WiLoR: bộ trích xuất skeleton thử nghiệm

Mã WiLoR chính thức được giữ nguyên trong Git submodule `third_party/WiLoR`,
commit `fcb911312a38fa8badd30d9656a167485d61b8f9`. Nguồn và SHA-256 trọng số
công khai được lưu trong `upstream.json`.

**Đã chạy được suy luận trên máy hiện tại:** hai tay trong ảnh mẫu của tác giả
và 8 khung của một video rửa tay thuộc tập validation. Xem
[kết quả kiểm tra thực tế](SMOKE_TEST.md). Đây chưa phải kết quả đánh giá CNN.

## Môi trường riêng

`.venv-wilor/` chứa Python 3.10.11 portable và các thư viện riêng, không đọc
package từ `.venv` của baseline. Launcher `run_wilor.bat` đặt cache trong
môi trường này và dùng backend không mở cửa sổ cho Matplotlib.

Trên Windows, có thể chuẩn bị lại bằng:

```powershell
git submodule update --init --recursive
powershell -ExecutionPolicy Bypass -File integrations/wilor/setup.ps1
.\run_wilor.bat -m pip check
```

Script chỉ cài vào `.venv-wilor/`. PyTorch CUDA cần tải khoảng 2,5 GB nếu chưa
có cache. Danh sách chính ở `requirements-inference.txt`; snapshot phiên bản
đã chạy ở `requirements-lock.txt`. Chumpy được cài sau NumPy, dùng
`--no-build-isolation` để đọc MANO cũ. Có bổ sung `dill` để đọc detector.

Hướng dẫn upstream ghi nhận PyTorch 2.0.0 / CUDA 11.7. Adapter hiện tại đã
kiểm tra với PyTorch 2.6.0+cu124 / torchvision 0.21.0+cu124; không sửa mã tác giả.

## Tài nguyên model

```powershell
.\run_wilor.bat integrations/wilor/manage.py download --asset all
.\run_wilor.bat integrations/wilor/manage.py check
```

Hai tệp công khai tổng khoảng 2,62 GB:
`pretrained_models/detector.pt` và `pretrained_models/wilor_final.ckpt`, tính
từ thư mục WiLoR. Downloader kiểm tra kích thước và SHA-256 từ metadata LFS,
hỗ trợ tiếp tục tải bằng HTTP Range. Tệp chưa hoàn tất có đuôi `.part`.

MANO cần đăng ký tải tại <https://mano.is.tue.mpg.de/> rồi đặt riêng tại:

```text
third_party/WiLoR/mano_data/MANO_RIGHT.pkl
```

Người dùng đã cung cấp tệp này trên máy hiện tại. Không đưa nó lên GitHub.
`check` kiểm tra revision, hash, sự hiện diện MANO và các package, không tự
chạy model. Kiểm thử suy luận thật nằm trong `SMOKE_TEST.md` và các đầu ra.

## Chạy ảnh hoặc lấy mẫu video

```powershell
.\run_wilor.bat integrations/wilor/infer.py --input third_party/WiLoR/demo_img/test1.jpg --out results_wilor/my_image_run
.\run_wilor.bat integrations/wilor/infer.py --input data/raw/Interface_number_3/Videos/2021-08-10_13-44-44-54-3.mp4 --out results_wilor/my_video_run --frames 8 --stride 32 --start-frame 16
```

Chọn thư mục `--out` chưa tồn tại. Mỗi lượt xuất `predictions.json` và overlay
khớp theo từng khung, không render mesh và không xuất `.obj`. Model vẫn dùng
MANO trong forward. Có 21 khớp mỗi detection; lưu tọa độ 3D trong hệ model,
camera translation ước lượng, tọa độ 2D theo pixel, bbox, nhãn trái/phải và
điểm detector. Tọa độ không phải đo đạc 3D đã hiệu chuẩn.

Lượt mặc định dùng model đầy đủ, FP32, batch 1, threshold 0,3; không dùng
FP16/layer dropping hoặc `torch.compile`. Thời gian trong JSON được đồng bộ
CUDA, gồm detector và tái dựng; thời gian nạp model được ghi riêng.

Đây là adapter kiểm tra suy luận, chưa phải bộ tạo cache cho CNN. Các detection
trùng hoặc nhầm phía vẫn được giữ nguyên để phân tích; chưa có tracking hoặc
chọn hai slot cố định. Cần xử lý các bước đó và thống nhất hệ tọa độ trước khi
so sánh kết quả phân loại với baseline MediaPipe.

## So sánh trực quan với MediaPipe

Đã chạy hai bộ trích xuất trên toàn bộ 601 khung của một video validation khó.
Xem [báo cáo so sánh](../../results_wilor/comparison_hard_validation/REPORT.md)
và [trình xem video](../../results_wilor/comparison_hard_validation/index.html).
Video được chọn theo tỷ lệ mất dấu của cache MediaPipe, không phải mẫu ngẫu nhiên.

Các lệnh chạy lại, dùng một thư mục kết quả mới:

```powershell
.\run_python.bat integrations/wilor/compare.py prepare --out results_wilor/comparison_new
.\run_python.bat integrations/wilor/compare.py mediapipe --plan results_wilor/comparison_new/plan.json
.\run_wilor.bat integrations/wilor/compare.py wilor --plan results_wilor/comparison_new/plan.json
.\run_wilor.bat integrations/wilor/compare.py render --plan results_wilor/comparison_new/plan.json
```

Bước prepare giải mã một lần thành mảng lossless trong `.runtime/` (khoảng
528 MiB cho video này), bảo đảm hai model nhận đúng cùng pixel. Thêm `--stem`
ở bước prepare để chọn video validation khác. Render dùng FFmpeg đi kèm gói
`imageio-ffmpeg` để xuất H.264, kèm HTML, ảnh tổng hợp và timeline. MP4 chỉ lưu
cục bộ, không được Git theo dõi; cần sao chép cùng HTML nếu chuyển kết quả
sang máy khác. Số detection không phải độ chính xác khớp.

## Giữ độc lập với baseline

Không thay landmark, model, dữ liệu chia tập hoặc kết quả `results_repro/`.
Ruff bỏ qua `third_party/`; không format hay sửa mã WiLoR. `.gitmodules` bỏ
qua tài nguyên untracked trong submodule nhưng vẫn hiển thị thay đổi trên
mã được tác giả theo dõi.
