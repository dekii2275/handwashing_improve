# Chạy WiLoR → CNN trên Kaggle

Gói này chuẩn bị notebook và dữ liệu để chạy trên Kaggle. Không chạy lại suy luận
WiLoR hoặc huấn luyện trên laptop. Hai notebook đều chặn việc thực thi ngoài Kaggle.

## Các file đã đóng gói

| File trong `dist/kaggle_bundle/` | Cách dùng |
|---|---|
| `01_extract_wilor.ipynb` | Upload notebook, trích xuất một phần dữ liệu mỗi phiên |
| `02_train_cnn.ipynb` | Upload notebook, gộp đủ cache rồi audit/train/so sánh |
| `handwashing_code.zip` | Tạo dataset **Private** cho mã nguồn đã cố định phiên bản |
| `handwashing_data.zip` | Tạo dataset **Private** cho 212 video + nhãn Annotator_1 đúng split |
| `handwashing_reference.zip` | Tạo dataset **Private** cho cache MediaPipe, 5 checkpoint CNN và 3 cache pilot |
| `wilor_weights.zip` | Tạo dataset **Private** cho hai weights WiLoR công khai đã kiểm tra SHA-256 |
| `BUILD_MANIFEST.json` | Kích thước/hash các gói, dùng kiểm tra sau khi sao chép |

**MANO_RIGHT.pkl không có trong các gói trên.** Gắn riêng file bạn đã cung cấp
vào một dataset Private theo quyền sử dụng MANO của bạn. Không bật chia sẻ công
khai notebook/dataset có tài nguyên này. Notebook tìm file trong Input và kiểm
tra hash khớp file pilot; không đưa file hoặc liên kết của nó vào outputs.

Mã WiLoR upstream và `license.txt` được giữ nguyên, commit
`fcb911312a38fa8badd30d9656a167485d61b8f9`. Các adapter của dự án nằm ngoài upstream.

## 1. Chuẩn bị Input trên Kaggle

1. Tạo các dataset Private từ bốn ZIP trên; Kaggle có thể giải nén ZIP khi tạo dataset.
   Mã cũng hỗ trợ trường hợp ZIP vẫn nằm nguyên trong Input.
2. Tạo dataset Private riêng chứa `MANO_RIGHT.pkl` đã có trên máy.
3. Upload `01_extract_wilor.ipynb`, chọn GPU và bật Internet.
4. Add Input: code, data, reference, weights, MANO. Không cần Kaggle API key trong notebook.

Tên dataset không bị cố định. Mã tự tìm `bundle_manifest.json`, `data_package.json`,
`reference_package.json`, `weights_package.json`. Nếu có nhiều bản Input, đặt các
biến `DATA_ROOT`, `REFERENCE_ROOT`, `WEIGHTS_ROOT`, `MANO_FILE` ở cell cấu hình.
Các ROOT chỉ đến thư mục chứa marker tương ứng; `MANO_FILE` chỉ đến chính file PKL.

Internet chỉ cần để tạo môi trường/cài dependencies. Weights được đọc từ dataset
đã gắn, không phụ thuộc việc tải Hugging Face trong lúc suy luận.

## 2. Trích xuất bằng notebook 01 — song song trên GPU T4 x2

Session options: **Accelerator = GPU T4 x2**, **Internet = On**.

- Một phiên chạy **cả 4 phần** (`SHARDS = [0, 1, 2, 3]`, giữ `NUM_SHARDS = 4`).
- `WORKERS_PER_GPU = 2`: mỗi T4 chạy 2 tiến trình WiLoR độc lập, ghim bằng
  `CUDA_VISIBLE_DEVICES` (GPU0: phần 0, 2; GPU1: phần 1, 3). Mỗi tiến trình chiếm
  khoảng 2,7 GiB VRAM (đo ở pilot), nên T4 16 GiB còn dư. Nếu log báo `Killed`
  (thiếu RAM), đặt `WORKERS_PER_GPU = 1`: mỗi GPU khi đó chạy lần lượt hai phần.
- `TIME_BUDGET_HOURS = 10.0` tính từ lúc phiên bắt đầu và là **hạn chót chung** cho
  mọi tiến trình. Mỗi tiến trình dừng trước video mới khi còn dưới 10 phút, nên còn
  thời gian lưu output trong giới hạn 12 giờ của Kaggle.
- Mỗi phần cân bằng theo số khung, không đổi phân chia train/validation/test.
- `REUSE_PILOT = False` mặc định: cả 212 video được trích trên Kaggle.
- Mô hình, ngưỡng 0,3, FP32, batch 1 và mã trích xuất **không đổi** so với gói trước.
  Định nghĩa cache vẫn khớp pilot, nên checkpoint cũ (nếu có) vẫn dùng được.

Ước lượng thô từ pilot: 0,27 s/khung × 221.923 khung ≈ 16–17 giờ nếu chỉ một tiến trình.
Chia cho 4 tiến trình trên 2 GPU sẽ nhanh hơn nhiều, nhưng tốc độ thực trên T4 chưa đo.
Ô kiểm tra in số ms/khung của từng GPU; tiến độ, % GPU và VRAM được in mỗi 5 phút.

Thứ tự trong notebook: kiểm tra từng GPU → **một video trên mỗi GPU cùng lúc** (bắt lỗi
sớm, đo tốc độ) → chạy toàn bộ song song. Log từng tiến trình ở `/kaggle/working/logs/`.

Mỗi video hoàn tất cập nhật:

```text
/kaggle/working/wilor_part_00/   (tương tự 01, 02, 03)
  cache/manifest.json
  cache/<video>.npz
  cache/<video>.audit.json
  wilor-cache-part-00.zip
  shard_plan.json
  status.json
```

Gói ZIP checkpoint được thay nguyên tử sau từng video, chỉ chứa cache và metadata.
Không chứa video gốc, WiLoR weights, MANO, virtualenv hoặc khóa đăng nhập.
Nếu dừng ở giữa một video, lần sau chạy lại video đó; những video đã hoàn tất được
xác minh hash và bỏ qua. Các file dở chưa đăng ký được giữ trong `.incomplete`.

## 3. Lưu phiên và tiếp tục

Chỉ `/kaggle/working` được lưu làm output khi lưu version
([tài liệu Kaggle](https://www.kaggle.com/docs/notebooks)).

Dùng **Save Version → Save & Run All (Commit)**. Cuối notebook in bảng trạng thái 4 phần:

- Cả 4 phần `xong: true`: chuyển sang notebook 02.
- Còn phần chưa xong: lưu output, thêm output của phiên này làm Input (Add Input → Your
  Work → Notebooks), rồi chạy lại notebook **y nguyên**. Video đã xong được xác minh hash
  và bỏ qua; mỗi tiến trình chỉ khôi phục video thuộc phần của mình.

Không coi file trong phiên chưa được lưu là tồn tại bền vững sau khi phiên bị mất.

## 4. Gộp cache và train bằng notebook 02 — seed song song trên 2 GPU

Session options: **GPU T4 x2**, Internet On. Add Input: code, data, reference và output
của (các) phiên notebook 01. Notebook 02 không cần MANO hoặc weights WiLoR.

Trình tự đã cố định:

1. Gộp đúng **212 video**, cùng định nghĩa extractor; chặn thiếu hoặc xung đột hash.
2. Audit hash nguồn/cache, pixel, nhãn, shape/dtype và phép chiếu; không tối ưu theo test.
3. Train thử **3 epoch chỉ train/validation**, kiểm tra loss hữu hạn và giảm.
4. Train CNN **100 epoch × seed 42, 100, 2026, 7, 1234**, chia cho các GPU
   (`TRAIN_WORKERS_PER_GPU = 2`: GPU0 chạy 42+1234 và 2026, GPU1 chạy 100 và 7).
   Mỗi seed vẫn dùng đúng cấu hình và seed riêng. Sau đó một lượt tuần tự xác minh đủ
   5 seed, bỏ qua seed đã xong, và ghi ZIP cuối. Chọn checkpoint theo validation Macro-F1.
5. So sánh baseline trên cửa sổ riêng và trên giao cửa sổ video/khung cuối/nhãn.

ZIP kết quả chỉ chứa seed **đã hoàn tất** và được ghi có khóa, nên các tiến trình song
song không ghi đè lẫn nhau. Seed đang dở khi phiên bị ngắt sẽ chạy lại từ epoch 1.
Ở baseline MediaPipe, một seed mất khoảng 2,5 phút trên GPU. Vì vậy song song hóa chủ
yếu rút ngắn phần trích xuất; phần train vốn đã ngắn.

CNN: norm_loc, T=48, 2 Conv1D, 64 filters, kernel 3, average pooling, dropout 0,2,
Adam lr=0,001, batch=256, không AMP. Scaler chỉ fit trên train.

Nội suy WiLoR dùng `single_observed_hand`: **0 tay giữ trống; 1 tay chỉ bù ô thiếu
khi đủ hai mốc quan sát; 2 tay giữ nguyên**. Cache thô không bị sửa. Chưa thêm giới
hạn khoảng cách hai mốc. Baseline MediaPipe cũ giữ chính sách cũ để đối chiếu.

Kết quả chính:

```text
/kaggle/working/audit/REPORT.md
/kaggle/working/experiment/REPORT.md
/kaggle/working/experiment/comparison.json
/kaggle/working/wilor-cnn-results.zip
```

ZIP kết quả được lưu sau mỗi seed hoàn tất và khi xong mỗi bước. Để tiếp tục train,
gắn ZIP này làm Input; nếu có nhiều ZIP kết quả, đặt `RESULTS_RESUME_ARCHIVE`.
Kiểm tra hash cache và mã train trước khi khôi phục. Seed đã hoàn tất được giữ;
seed đang dở bắt đầu lại từ epoch 1.

## 5. Notebook 03 — chính sách nội suy × extractor trên cùng tập cửa sổ

Giao thức khóa trước khi chạy: `integrations/wilor/POLICY_PROTOCOL.md` (notebook in
nguyên văn và SHA-256; mọi file kết quả ghi hash này).

Session options: **GPU T4 x2**, Internet On. Add Input: code (bản mới), data,
reference và output của notebook 01. Không cần weights WiLoR hoặc MANO.

| | Nội suy baseline | Chỉ bù khi còn 1 tay | Nội suy ≤ 8 khung + cờ |
|---|---|---|---|
| MediaPipe | train lại | mới | mới |
| WiLoR | mới | train lại | mới |

- CNN cấu hình bài báo, 5 seed → 30 lượt, chia cho 2 GPU × `TRAIN_WORKERS_PER_GPU`
  (mặc định 4 tiến trình, mỗi tiến trình 7–8 lượt).
- Tập chung U: mọi cửa sổ có nhãn của val/test, không phụ thuộc có tay. Kiểm tra nhãn
  MediaPipe/WiLoR trùng từng khung trước khi train.
- Quy tắc chính: cửa sổ không tạo được tính là sai. Phụ: dự phòng MediaPipe-baseline cùng
  seed (rồi lớp đa số train), chỉ phần phủ, giao chung 6 ô. Luôn báo tỉ lệ phủ.
- Chọn chính sách mỗi extractor bằng macro-F1 validation; `selection.json` được ghi
  trước khi tính metric test. H1–H3 có CI95 bootstrap theo video.

Kết quả: `/kaggle/working/policy_grid/report/REPORT.md`, `results.json`,
`selection.json`, `cells.csv`, `coverage.json` và `policy-grid-results.zip`.
Nếu phiên bị ngắt: gắn `policy-grid-results.zip` làm Input rồi chạy lại; lượt đã xong
được khôi phục (kiểm tra hash giao thức/mã/cache) và bỏ qua.

## 6. Notebook 04 — hậu xử lý chuỗi thời gian (chỉ CPU, không train lại)

Giao thức khóa trước khi chạy: `integrations/wilor/POSTPROCESS_PROTOCOL.md`.

Session options: **Accelerator = None (CPU)**, **Internet = Off** (hoặc On). Add Input:
`handwashing_code.zip` (bản mới), `handwashing_reference.zip` và output của notebook 03
(`policy-grid-results.zip`). Không cần video gốc, cache WiLoR, weights WiLoR hay MANO.

- Quét hai nhánh độc lập trên `probs_val.npz` của 5 seed `wilor__baseline`:
  - **Online / Causal** (không nhìn tương lai): `ema`, `causal_ma`, `causal_hmm_sticky`,
    `causal_hmm_train`.
  - **Offline / Non-causal** (toàn video): `centered_ma`, `majority_vote`, `ema_bidir`,
    `viterbi_sticky`, `viterbi_train`.
- Khóa lựa chọn tốt nhất mỗi nhánh vào `selection.json` trước khi chấm trên 42.138 cửa
  sổ test (giữ nguyên độ phủ 99,4%, bootstrap CI95 theo video 10.000 lần cho P1–P3).
- Kết quả: `/kaggle/working/postprocess/REPORT.md`, `results.json`, `selection.json`,
  `val_grid.csv` và `postprocess-results.zip`. Thời gian chạy khoảng dưới 1 phút.

## 7. Notebook 05 — tối ưu đặc trưng đầu vào (Bước 4) trên `wilor__baseline`

Giao thức khóa trước khi chạy: `integrations/wilor/FEATURE_PROTOCOL.md`.

Session options: **Accelerator = GPU T4 x2**, **Internet = On**. Add Input:
`handwashing_code.zip` (bản mới), `handwashing_data.zip`, `handwashing_reference.zip`
và output của notebook 01 (cache WiLoR 4 phần). Không cần weights WiLoR hoặc MANO.

- Ablation 5 biến thể đặc trưng (`base`, `base_vel`, `base_inter`, `base_vel_inter`,
  `geom_full`) × 5 seed = **25 lượt train** trên cùng `PaperCNN` và nội suy `baseline`.
- Tự động chọn biến thể tốt nhất và tham số hậu xử lý Bước 7 trên validation, ghi
  `selection.json`, rồi đánh giá kiểm định F1–F3 (bootstrap 10.000 lần theo video).
- Kết quả: `/kaggle/working/feature_ablation/report/REPORT.md`, `results.json`,
  `selection.json`, `variants.csv` và `feature-ablation-results.zip`.

## 8. Notebook 06 — nâng cấp kiến trúc & Augmentation (Bước 6) trên `base_vel_inter`

Giao thức khóa trước khi chạy: `integrations/wilor/ARCH_PROTOCOL.md`.

Session options: **Accelerator = GPU T4 x2**, **Internet = On**. Add Input:
`handwashing_code.zip` (bản mới), `handwashing_data.zip`, `handwashing_reference.zip`
và output của notebook 01 (cache WiLoR 4 phần). Không cần weights WiLoR hoặc MANO.

- Ablation 5 cấu hình (`cnn_base`, `cnn_reg`, `tcn_reg`, `bigru_reg`, `tcn_bigru_reg`)
  × 5 seed = **25 lượt train** trên đặc trưng thắng `base_vel_inter` (290d).
- Tự động chọn kiến trúc tốt nhất và hậu xử lý Bước 7 chỉ trên validation, ghi
  `selection.json`, rồi kiểm định A1–A4 (bootstrap 10.000 lần theo video).
- Kết quả: `/kaggle/working/arch_ablation/report/REPORT.md`, `results.json`,
  `selection.json`, `archs.csv` và `arch-ablation-results.zip`.

## Môi trường và giới hạn kiểm chứng

Môi trường Python 3.10 riêng trong `/tmp`, Torch 2.6.0+cu124/torchvision 0.21.0,
NumPy 1.23.5; chumpy cài sau NumPy với `--no-build-isolation`. Cấu hình này tránh
trộn dependencies cũ với [image Kaggle đang thay đổi](https://github.com/Kaggle/docker-python).
[uv hỗ trợ cài phiên bản Python riêng](https://docs.astral.sh/uv/guides/install-python/).
Scikit-learn Kaggle pin 1.3.2 tương thích môi trường này; môi trường baseline cũ
khác phiên bản. Ghi lại versions/GPU, không giả định bitwise giống laptop.

Đã kiểm tra cấu trúc notebook, cú pháp cell, hash archive, đường dẫn và cơ chế
checkpoint bằng kiểm thử nhẹ. **Chưa chạy GPU trong tài khoản Kaggle của bạn**;
cell probe và kiểm tra một video là cổng kiểm chứng thực tế trước lượt dài.
Không dùng `integrations.wilor.pipeline` (bộ điều phối Windows) trong notebook.

Tạo lại gói trên máy chỉ thực hiện đóng ZIP và kiểm tra file, không chạy model:

```powershell
.\run_python.bat kaggle/build_bundle.py
.\run_python.bat kaggle/validate_bundle.py
```
