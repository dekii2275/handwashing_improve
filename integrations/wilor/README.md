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

`infer.py` là adapter kiểm tra suy luận, chưa phải bộ tạo cache cho CNN. Đầu ra
thô giữ nguyên detection trùng hoặc nhầm phía để phân tích. Bộ lọc và tracking
hai slot nằm riêng trong `hand_filter.py`, không sửa đầu ra gốc. Vẫn cần thống
nhất hệ tọa độ và tạo cache toàn bộ dữ liệu trước khi huấn luyện CNN.

## Giữ confidence cao nhất cho mỗi nhãn tay

`hand_filter.py` chỉ dùng NumPy, có thể gọi sau `predict()` ở cả Windows và Linux:

```python
from integrations.wilor.hand_filter import TwoHandFilter

tracker = TwoHandFilter(fps=16.0)  # Tạo mới cho MỖI video, dùng FPS thực tế.
for frame_index, hands in enumerate(raw_detections_by_frame):
    result = tracker.update(frame_index, hands)  # Phải đưa cả các khung không có tay.
    selected_hands = result["hands"]  # Detection gốc được giữ; không đổi nhãn/thứ tự.
    left, right = result["slots"]  # Metadata ghép slot ước lượng, dict hoặc None.
    presence = result["presence"]  # [0/1, 0/1]; chỉ báo quan sát thật.
```

- Với **mọi khung**, mỗi nhãn Left/Right chỉ giữ detection có `detector_score` cao
  nhất. Hai detection cùng nhãn vẫn bị lọc dù tổng cộng chỉ có hai detection;
  không phụ thuộc khoảng cách bbox/khớp. Bằng điểm thì giữ detection xuất hiện trước.
  Lý do loại là `same_side_lower_confidence`, có ID và confidence của hai detection.
- Khung **0–1 detection hoặc một Left và một Right giữ nguyên toàn bộ**, kể cả
  bbox chồng nhau. `filter_applied=False`, `rejected=[]` ở các khung này.
- Chỉ với khung ban đầu **>2 detection**, sau khi chọn cao nhất mỗi nhãn, lọc thêm
  theo confidence từ cao xuống khi bbox chồng
  nhau và các khớp gần nhau; không giới hạn đơn giản bằng top-2 confidence hay
  NMS chỉ theo bbox.
- Nhánh thứ hai dành cho bbox gần như trùng nhưng detector gán khác phía:
  vẫn kiểm tra khoảng cách khớp, tâm lòng bàn tay và cổ tay. Mọi quyết định loại
  có chỉ số detection thắng, lý do và số đo để rà soát.
- Tracking ghép toàn cục tối đa hai tay bằng chuyển động tâm bbox, khớp và nhãn
  detector. Dùng chuyển động ngắn hạn, không nhìn khung tương lai. Track hết hạn
  sau khoảng vắng mặt dài hơn 0,5 giây. Track ID mới giúp nhận ra lần khởi tạo lại.
- Không đổi trái/phải theo vị trí ngang của ảnh. Khi khởi tạo, slot dựa vào nhãn
  detector. Nhãn gốc trong `hands` không đổi; ghép vào slot là metadata riêng.
  Ghép track thất bại thì tạo track mới, không thay quyết định giữ confidence cao nhất mỗi nhãn.
- Slot thiếu là `None`; không nhân đôi tay, không nội suy, không xuất khớp dự đoán.
  Bbox, confidence, khớp 2D/3D của detection được giữ không bị làm mượt hoặc sửa.
- `hands` là bản sao nguyên vẹn của các dict detection gốc theo đúng thứ tự.
  `source_indices` chỉ vị trí trong danh sách gốc (từ 0). Trong `slots`, `side`
  vẫn là nhãn gốc, `slot_side` là phía ước lượng, `source_index` bắt đầu từ 0.
  `identity_ambiguous` đánh dấu biên chi phí giữa hai cách ghép nhỏ hơn 0,10,
  không phải confidence đã hiệu chuẩn. Nhãn giải phẫu ban đầu vẫn có thể sai.

Các ngưỡng mặc định trong `FilterConfig` là heuristic, chưa xác nhận bằng ground
truth tay vật lý. Khoảng cách khớp được chia cho trung bình đường chéo hai bbox.
Quy tắc đầu: IoU ≥0,45 hoặc giao/diện tích bbox nhỏ ≥0,85, đồng thời trung vị
khoảng cách 21 khớp ≤0,10 và khoảng cách tâm lòng bàn tay ≤0,15. Nhánh khác phía:
IoU ≥0,90, khoảng cách khớp ≤0,30, lòng bàn tay ≤0,12, cổ tay ≤0,30.
Hai tay thật che nhau vẫn có nguy cơ bị gộp; số detection giảm không chứng minh
độ chính xác tăng. Nếu hai tay thật bị detector gán cùng nhãn, quy tắc mỗi nhãn giữ
một detection vẫn loại detection có confidence thấp hơn; chưa xác nhận tay vật lý.

Chạy trên kết quả 601 khung đã lưu, không cần nạp lại WiLoR hoặc dùng GPU:

```powershell
.\run_wilor.bat -m integrations.wilor.filter_saved --plan results_wilor/comparison_hard_validation/plan.json --out results_wilor/filter_new
.\run_wilor.bat -m integrations.wilor.plot_detection_timeline --plan results_wilor/comparison_hard_validation/plan.json --out results_wilor/filter_new
.\run_python.bat -m pytest integrations/wilor/tests -q
```

Dùng `--out` chưa tồn tại. Có thể truyền `--config config.json` để ghi đè các
tham số `FilterConfig`. Dùng `--no-render` nếu chỉ cần JSON/CSV (chạy được bằng
`run_python.bat`); renderer dùng môi trường WiLoR vì đã có `imageio-ffmpeg`.
Renderer kiểm tra hash pixel và giải mã lại MP4 để xác nhận số khung/FPS.

Vẽ biểu đồ số detection từng khung từ kết quả đã lưu (không chạy lại model):

```powershell
.\run_wilor.bat -m integrations.wilor.plot_detection_timeline --plan results_wilor/comparison_hard_validation/plan.json --out results_wilor/filtered_hard_validation_v4
```

Xuất PNG, SVG, CSV và thống kê JSON; thêm biểu đồ vào `index.html` của lượt lọc.

Kết quả hiện tại: [trang xem trước/sau](../../results_wilor/filtered_hard_validation_v4/index.html),
[báo cáo](../../results_wilor/filtered_hard_validation_v4/REPORT.md).
Bản v4 thay thế v3: khung có hai detection cùng nhãn cũng phải loại detection
có confidence thấp hơn. Các khung 0–1 detection hoặc một Left và một Right vẫn
được bảo toàn. Không đổi nhãn detector; không dùng tracking để giữ detection
cùng nhãn có confidence thấp hơn. Xem báo cáo v4 để biết thống kê đủ 601 khung.
Chưa có ground truth tính precision/recall. `filtered.json` dùng schema_version=2:
`hands` là dữ liệu được chọn nguyên vẹn; `slots` chỉ là metadata tracking riêng.
`filtered.json` giữ cấu hình, SHA-256 mã lọc/đầu vào và lý do từng quyết định;
`decisions.csv` tóm tắt từng khung; video và ảnh hỗ trợ rà soát các ca chồng tay.
Các file JSON/CSV, ảnh và báo cáo được lưu trong thư mục kết quả. MP4 và các bản thử
nghiệm cũ chỉ lưu ở máy; dựng lại MP4 bằng lệnh trên với cache pixel hoặc video
gốc đã chuẩn bị theo quy trình so sánh bên dưới.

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

## Chuẩn bị cache cho CNN

Đã có bộ xuất cache quan sát thật tương thích với `reproduction.data`, kiểm tra
thứ tự khớp/chiều tọa độ và công cụ audit cửa sổ CNN. Xem
[định dạng, lệnh pilot và kiểm tra](CNN_CACHE.md). Cache WiLoR nằm riêng tại
`data/landmarks_wilor_pilot/`; chưa thay đầu vào hoặc kết quả baseline MediaPipe.

## Giữ độc lập với baseline

Không thay landmark, model, dữ liệu chia tập hoặc kết quả `results_repro/`.
Ruff bỏ qua `third_party/`; không format hay sửa mã WiLoR. `.gitmodules` bỏ
qua tài nguyên untracked trong submodule nhưng vẫn hiển thị thay đổi trên
mã được tác giả theo dõi.
