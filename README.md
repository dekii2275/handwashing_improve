# Handwashing — baseline tái lập

Điểm xuất phát cho nghiên cứu mới: bộ tái lập LSTM, GRU và 1D Temporal CNN
của bài *Hand-Washing Movement Recognition Based on Hand Skeleton Landmarks*.

## Kết quả đã xác nhận

Ngày 15/12/2026 đã có 15 lượt chạy hoàn tất: 3 cấu hình tác giả công bố × 5 seed,
mỗi lượt 100 epoch. Chọn checkpoint theo validation macro-F1.

| Mô hình | Test Accuracy (%) | Test Macro-F1 (%) |
|---|---:|---:|
| LSTM | 63,66 ± 0,80 | 63,04 ± 0,99 |
| GRU | 70,46 ± 2,66 | 68,41 ± 2,55 |
| CNN | 69,02 ± 0,42 | 68,84 ± 0,49 |

Trung bình ± độ lệch chuẩn mẫu qua 5 seed huấn luyện trên cùng cách chia video.
Kết quả gần bài báo nhưng chưa khớp hoàn toàn. Chưa chạy toàn bộ lưới 288 cấu hình.
GRU và hai mô hình có nội suy được đánh giá trên các tập cửa sổ khác nhau.

Xem [báo cáo baseline](docs/BASELINE_RESULTS.md),
[bảng 15 lượt chạy](results_repro/all_runs.csv) và [bài gốc](docs/paper06.pdf).

## Cấu trúc đang dùng

```text
reproduction/               Mã baseline độc lập và 9 kiểm thử
results_repro/              15 lượt chạy: cấu hình, lịch sử, checkpoint, dự đoán, metric
data/raw/                  Video, nhãn và metadata METC gốc
data/landmarks_repro/       Landmark của 212 video và manifest SHA-256
data/split_info.json        Danh sách chia cố định 148 train / 21 val / 43 test
data/hand_landmarker.task   Model MediaPipe dùng để trích xuất
docs/                      Bài gốc, báo cáo baseline và biên bản bảo toàn dữ liệu
run_python.bat             Chạy Python với các thư viện hiện có
run_paper_reproduction.bat  Kiểm tra và chạy lại 15 lượt baseline, bỏ qua lượt đã xong
_archive/                  Bản sao lưu mã, dữ liệu dẫn xuất và nghiên cứu cũ
```

## Sử dụng trên máy hiện tại

Trong PowerShell tại thư mục dự án:

```powershell
.\run_python.bat -m pytest reproduction/tests -q
.\run_python.bat -m reproduction.run_grid --stage paper-best --seeds 42 100 2026 7 1234 --dry-run
.\run_python.bat -m reproduction.summarize
```

Lệnh dry-run hiện phải báo `15 cấu hình, đã xong 15, còn 0`.
Chạy `run_paper_reproduction.bat` để kiểm thử, kiểm tra cache trích xuất, chạy phần
baseline còn thiếu và tổng hợp. Launcher này không tự khởi động quét 288 cấu hình.

Python 3.11 portable được giữ ở `.runtime/python311/`, dùng thư viện trong
`.venv/Lib/site-packages/`. `run_python.bat` ưu tiên runtime này vì executable
của `.venv` hiện còn trỏ tới bản Python đã mất. Trên máy có virtualenv hoạt động
và không có `.runtime`, launcher dùng `.venv/Scripts/python.exe`.

## Cài trên máy mới

Chuẩn bị Python 3.11, sau đó:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Sao chép dữ liệu gốc, model MediaPipe, landmark và kết quả nếu cần từ máy này;
các tệp lớn không được Git theo dõi. Xem [hướng dẫn dữ liệu](data/README.md)
và [hướng dẫn mã baseline](reproduction/README.md).

## Thử bộ trích xuất WiLoR

Mã chính thức ở `third_party/WiLoR` dưới dạng Git submodule, cố định phiên bản.
Xem [hướng dẫn chuẩn bị WiLoR](integrations/wilor/README.md) để tải trọng số,
kiểm tra tài nguyên và chuẩn bị môi trường. Đã chạy suy luận thật trên ảnh mẫu
và 8 khung video rửa tay; xem [báo cáo](integrations/wilor/SMOKE_TEST.md).
Đã so sánh hai bộ trích xuất trên cùng 601 khung của một video validation khó;
xem [kết quả và ảnh ghép](results_wilor/comparison_hard_validation/REPORT.md).
Phần này tách khỏi baseline MediaPipe, chưa huấn luyện CNN với landmark WiLoR.

Đã bổ sung bộ lọc **giữ confidence cao nhất cho mỗi nhãn Left/Right**, kể cả
khung có đúng hai detection cùng nhãn. Khung 0–1 detection hoặc một Left và một
Right giữ nguyên. Chỉ khung >2 dùng thêm lọc hình học; tracking tạo metadata riêng.
Trên video 601 khung, 33 khung được lọc (loại 37 detection, còn 676),
xác minh 568 khung còn lại giữ nguyên nhãn, thứ tự, confidence và tọa độ.
Xem [báo cáo v4](results_wilor/filtered_hard_validation_v4/REPORT.md),
[video trước/sau](results_wilor/filtered_hard_validation_v4/index.html)
và [hướng dẫn chạy bộ lọc](integrations/wilor/README.md#giữ-confidence-cao-nhất-cho-mỗi-nhãn-tay).
Ảnh, JSON và CSV được lưu trong thư mục kết quả; MP4 có thể dựng lại từ
video gốc theo hướng dẫn. Các bản thử nghiệm cũ được giữ cục bộ.

## Quy ước phát triển

Baseline dùng Python 3.11; adapter WiLoR dùng Python 3.10. Mã UTF-8, thụt lề
4 dấu cách; Ruff định dạng tối đa 100 ký tự mỗi dòng.
Git lưu văn bản với LF và launcher Windows với CRLF theo `.gitattributes`.

```powershell
.\run_python.bat -m pip install -r requirements-dev.txt
.\run_python.bat -m ruff check .
.\run_python.bat -m ruff format --check .
.\run_python.bat -m pytest
```

Sửa định dạng bằng `ruff format .`. GitHub Actions chạy lint, kiểm tra định dạng
và 32 kiểm thử trên Windows/Python 3.11 với PyTorch CPU; không cần video hoặc GPU
cho bộ kiểm thử này. CI không huấn luyện lại hoặc đánh giá lại kết quả baseline.
Một job riêng kiểm tra cú pháp adapter, các CLI và 23 ca kiểm thử bộ lọc trên
Python 3.10 với NumPy 1.23.5; không tải trọng số hoặc yêu cầu MANO/GPU.

Git theo dõi mã nguồn, bài gốc, manifest và metric baseline JSON/CSV.
Phần WiLoR có mã tích hợp, submodule, báo cáo, ảnh và JSON kết quả so sánh.
Video, landmark NPZ, checkpoint, môi trường Python, logs và bản sao lưu chỉ lưu
ở máy; cần sao chép riêng nếu muốn chạy lại huấn luyện trên máy mới.
Các bản PDF tải thêm trong `paper/` lưu cục bộ; [đường dẫn bài báo](paper/README.md)
được lưu trong repo. Khi clone repo để chạy WiLoR, dùng
`git submodule update --init --recursive` để lấy đúng mã nguồn đã cố định.

## Dọn dự án

Mã cải tiến, bản thảo, báo cáo nghiên cứu cũ và cache tiền xử lý cũ đã được đưa
ra khỏi cây mã nguồn đang dùng. Bản sao lưu:
`_archive/before_baseline_cleanup_2026-12-15.zip`.
ZIP chứa đường dẫn gốc và danh sách SHA-256 để có thể khôi phục khi cần.
`docs/cleanup_record.json` ghi các đường dẫn đã dọn và hash của dữ liệu baseline
được giữ nguyên. Lịch sử `.git` được giữ lại.
