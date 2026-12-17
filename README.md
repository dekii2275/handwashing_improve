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

**Chạy trên Kaggle (GPU T4 x2 / CPU):**
[01 trích xuất WiLoR song song 2 GPU](kaggle/01_extract_wilor.ipynb),
[02 train CNN](kaggle/02_train_cnn.ipynb),
[03 chính sách nội suy × extractor](kaggle/03_policy_grid.ipynb),
[04 hậu xử lý chuỗi thời gian (CPU)](kaggle/04_postprocess.ipynb),
[05 ablation đặc trưng đầu vào](kaggle/05_feature_ablation.ipynb),
[06 ablation kiến trúc & Augmentation](kaggle/06_arch_ablation.ipynb) và
[hướng dẫn gói upload](kaggle/README.md). Gói được tạo bằng `kaggle/build_bundle.py`
vào `dist/kaggle_bundle/` (không theo dõi bằng Git). Không chạy batch/training trên laptop.

Mã chính thức ở `third_party/WiLoR` dưới dạng Git submodule, cố định phiên bản.
Xem [hướng dẫn chuẩn bị WiLoR](integrations/wilor/README.md) để tải trọng số,
kiểm tra tài nguyên và chuẩn bị môi trường. Đã chạy suy luận thật trên ảnh mẫu
và 8 khung video rửa tay; xem [báo cáo](integrations/wilor/SMOKE_TEST.md).
Đã so sánh hai bộ trích xuất trên cùng 601 khung của một video validation khó;
xem [kết quả và ảnh ghép](results_wilor/comparison_hard_validation/REPORT.md).
Phần này tách khỏi baseline MediaPipe.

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

Đã bổ sung bước xuất cache WiLoR cho CNN: giữ 126 tọa độ 3D và cờ quan sát thật,
không nội suy trong cache; chuẩn hóa vị trí thực hiện bởi tiền xử lý baseline.
Xem [hướng dẫn chuẩn bị](integrations/wilor/CNN_CACHE.md) và
[báo cáo thử ba video](results_wilor/cnn_cache_single_hand/REPORT.md).
WiLoR chỉ bù tay còn thiếu ở khung có đúng một tay quan sát; khung 0 tay giữ trống.
Xem [video trước/sau theo quy tắc này](results_wilor/imputation_single_hand/index.html).

## Kết quả WiLoR → CNN trên Kaggle

Cả 212 video đã được trích bằng WiLoR trên Kaggle; CNN giữ cấu hình bài báo, 5 seed.

1. [Lần 1](results_wilor/kaggle_cnn_wilor/REPORT.md): nội suy "chỉ bù khi còn 1 tay"
   đạt 76,98 / 77,53 (accuracy / macro-F1) nhưng chỉ trên 76,9% số cửa sổ test, nên
   chưa so sánh công bằng với MediaPipe (98%).
2. [Lần 2](results_wilor/kaggle_policy_grid/REPORT.md), theo
   [giao thức khóa trước](integrations/wilor/POLICY_PROTOCOL.md): 2 extractor × 3 chính
   sách nội suy, chấm mọi ô trên **cùng 42.138 cửa sổ test**, cửa sổ không tạo được
   tính là sai, chính sách chọn bằng validation.

| Tập test chung, chấm nghiêm | Phủ | Accuracy (%) | Macro-F1 (%) |
|---|---:|---:|---:|
| MediaPipe + nội suy baseline | 98,0% | 66,97 ± 0,70 | 67,73 ± 0,71 |
| WiLoR + nội suy baseline | 99,4% | 75,70 ± 0,98 | 76,33 ± 0,97 |

Chênh lệch macro-F1 +8,60 điểm (CI95 bootstrap theo video: +6,14 đến +11,32;
tốt hơn ở 37/43 video). Test đã được xem ở lần 1 trước khi khóa giao thức; chưa tách
riêng ảnh hưởng của bộ phát hiện và của biểu diễn 3D.
3. [Lần 3 — Hậu xử lý chuỗi thời gian (NB 04)](results_wilor/kaggle_postprocess/REPORT.md),
   theo [giao thức khóa trước](integrations/wilor/POSTPROCESS_PROTOCOL.md), không train lại,
   giữ nguyên độ phủ 99,4%:
   - **Online (realtime)**: `causal_hmm_train` ($\lambda=1{,}0$) đạt **76,22 / 76,85%**
     (+0,51 Macro-F1, CI95 `[+0,09; +0,91]`, 28/43 video).
   - **Offline (toàn video)**: `viterbi_train` ($\lambda=5{,}0$) đạt **77,12 / 77,77%**
     (+1,43 Macro-F1, CI95 `[+0,98; +1,91]`, 34/43 video; ensemble 5 seed đạt **79,90%**).
4. [Lần 4 — Ablation đặc trưng đầu vào + Hậu xử lý (NB 05)](results_wilor/kaggle_feature_ablation/REPORT.md),
   theo [giao thức khóa trước](integrations/wilor/FEATURE_PROTOCOL.md), cố định `PaperCNN`:
   - Biến thể chọn trên validation: **`base_vel_inter`** (290d: `norm_loc` + vận tốc $\Delta x$
     + 22 chiều tương tác 2 tay 2D + $\Delta$tương tác + 6 cờ quan sát/nội suy/confidence) đạt
     **77,26 / 77,58%** Raw (+1,56 Macro-F1 so với `base`, CI95 `[+0,33; +2,85]`, 29/43 video).
   - Kết hợp hậu xử lý chọn trên validation: **Online 77,72 / 78,05%**, **Offline 78,10 / 78,45%**
     (+2,43 so với `base` Raw, CI95 `[+1,09; +3,82]`, 31/43 video; tham khảo ensemble 5 seed đạt **80,13%**).
5. [Lần 5 — Chốt kiến trúc thời gian & Augmentation (NB 06)](results_wilor/kaggle_arch_ablation/REPORT.md),
   theo [giao thức khóa trước](integrations/wilor/ARCH_PROTOCOL.md), trên `base_vel_inter`:
   - Cấu hình chọn trên validation: **`tcn_bigru_reg`** (Hybrid 2-block Dilated TCN → 1-layer BiGRU
     + Attention & khung cuối, kèm lật đối xứng vật lý trái↔phải + `AdamW/CosineLR/Label Smoothing`)
     đạt **78,00 / 78,52%** Raw (+1,29 Macro-F1 so với `cnn_base`, CI95 `[+0,30; +2,31]`, 29/43 video).
   - Kết hợp hậu xử lý chọn trên validation (**mốc chốt cuối cùng**, độ phủ 99,4%):
     - **Online (realtime)**: `causal_hmm_train` ($\lambda=1{,}0$) → **78,38 ± 0,37 / 78,92 ± 0,30%** (**+11,19** vs baseline MediaPipe).
     - **Offline (toàn video)**: `ema_bidir` ($\alpha=0{,}05$) → **79,25 ± 0,32 / 79,73 ± 0,33%** (**+12,00** vs baseline MediaPipe; A3: +1,45 CI95 `[+0,38; +2,59]`; A4: +2,50 CI95 `[+1,28; +3,74]`; tham khảo ensemble 5 seed đạt **80,77 / 81,29%**).

Xem bảng tổng hợp đầy đủ mọi giai đoạn tại [docs/RESULTS_SUMMARY.md](docs/RESULTS_SUMMARY.md).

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
và toàn bộ kiểm thử trên Windows/Python 3.11 với PyTorch CPU; không cần video hoặc GPU
cho bộ kiểm thử này. CI không huấn luyện lại hoặc đánh giá lại kết quả baseline.
Một job riêng kiểm tra cú pháp adapter, các CLI và kiểm thử `integrations/wilor/tests`
trên Python 3.10 chỉ với NumPy 1.23.5; ca cần torch, sklearn hoặc submodule WiLoR tự
bỏ qua. Không tải trọng số hoặc yêu cầu MANO/GPU.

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
