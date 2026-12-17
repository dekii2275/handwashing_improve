# Tổng hợp kết quả thực nghiệm (Handwashing Recognition — METC)

Tài liệu này tổng hợp toàn bộ kết quả đã xác minh của dự án trên cùng một cách chia
video cố định (`data/split_info.json`: 148 train / 21 validation / 43 test), cùng tập
đánh giá chung **`U`** (**21.034** cửa sổ validation, **42.138** cửa sổ test, `T = 48`,
stride 1, 7 lớp: lớp 0 khác + 6 động tác WHO 1–6) và cùng bộ 5 seed huấn luyện
(`42, 100, 2026, 7, 1234`).

Trừ khi ghi chú khác, mọi chỉ số chính dưới đây đều tính theo **quy tắc Nghiêm**
(cửa sổ không phủ được tính là sai) và báo **trung bình ± độ lệch chuẩn mẫu qua 5 seed**.

---

## 1. Tiến trình cải thiện tổng thể (từ Baseline đến Pipeline tốt nhất)

| Giai đoạn | Pipeline | Nguồn | Độ phủ test | Test Acc (%) | Test Macro-F1 (%) | Chênh Macro-F1 so với Baseline |
|---|---|---|---:|---:|---:|---:|
| Baseline bài báo | MediaPipe + nội suy `baseline` + `norm_loc` (126d) + `PaperCNN` | [NB 03](../results_wilor/kaggle_policy_grid/REPORT.md) | 98,0% | 66,97 ± 0,70 | 67,73 ± 0,71 | 0,00 |
| + Bước 1–3 (Extractor 3D) | WiLoR + lọc v4 + nội suy `baseline` + `norm_loc` (126d) + `PaperCNN` | [NB 03](../results_wilor/kaggle_policy_grid/REPORT.md) | **99,4%** | 75,70 ± 0,98 | 76,33 ± 0,97 | **+8,60** |
| + Bước 7 (Online) | `wilor__baseline` + `causal_hmm_train` ($\lambda=1{,}0$) | [NB 04](../results_wilor/kaggle_postprocess/REPORT.md) | 99,4% | 76,22 ± 0,94 | 76,85 ± 0,92 | **+9,12** |
| + Bước 7 (Offline) | `wilor__baseline` + `viterbi_train` ($\lambda=5{,}0$) | [NB 04](../results_wilor/kaggle_postprocess/REPORT.md) | 99,4% | 77,12 ± 1,09 | 77,77 ± 1,12 | **+10,04** |
| + Bước 4 (Đặc trưng) | WiLoR + `base_vel_inter` (290d) + `PaperCNN` (Raw) | [NB 05](../results_wilor/kaggle_feature_ablation/REPORT.md) | 99,4% | 77,26 ± 0,51 | 77,58 ± 0,58 | **+9,85** |
| **+ Bước 4 + Bước 7 (Online)** | WiLoR + `base_vel_inter` + `causal_hmm_train` ($\lambda=1{,}0$) | [NB 05](../results_wilor/kaggle_feature_ablation/REPORT.md) | 99,4% | 77,72 ± 0,54 | 78,05 ± 0,58 | +10,32 |
| **+ Bước 4 + Bước 7 (Offline)** | WiLoR + `base_vel_inter` + `centered_ma` ($W=65$) | [NB 05](../results_wilor/kaggle_feature_ablation/REPORT.md) | 99,4% | 78,10 ± 0,63 | 78,45 ± 0,70 | +10,72 |
| + Bước 6 (Kiến trúc + Aug) | WiLoR + `base_vel_inter` + **`tcn_bigru_reg`** (Raw) | [NB 06](../results_wilor/kaggle_arch_ablation/REPORT.md) | 99,4% | 78,00 ± 0,35 | 78,52 ± 0,31 | **+10,79** |
| **Chốt — Online (Realtime)** | WiLoR + `base_vel_inter` + **`tcn_bigru_reg`** + `causal_hmm_train` ($\lambda=1{,}0$) | [NB 06](../results_wilor/kaggle_arch_ablation/REPORT.md) | 99,4% | **78,38 ± 0,37** | **78,92 ± 0,30** | **+11,19** |
| **Chốt — Offline (Toàn video)** | WiLoR + `base_vel_inter` + **`tcn_bigru_reg`** + `ema_bidir` ($\alpha=0{,}05$) | [NB 06](../results_wilor/kaggle_arch_ablation/REPORT.md) | 99,4% | **79,25 ± 0,32** | **79,73 ± 0,33** | **+12,00** |
| *Tham khảo (Ensemble 5 seed)* | *Ensemble 5 seed `tcn_bigru_reg` + `ema_bidir` ($\alpha=0{,}05$)* | [NB 06](../results_wilor/kaggle_arch_ablation/REPORT.md) | *99,4%* | *80,77* | ***81,29*** | *+13,56 (vs 1-seed)* |

> **Lưu ý công bằng**: Dòng *Ensemble 5 seed* (`81,29%`) là kết quả tham khảo mô tả (ghép 5 mô hình), không dùng để so trực tiếp 1-đối-1 với baseline 1-seed (`67,73%`). Mốc đơn-seed chốt cuối cùng là **78,92%** (Online/realtime) và **79,73%** (Offline/toàn video), tăng **+12,00 điểm Macro-F1** so với baseline tái lập (và vượt mốc công bố 70,5% của bài gốc **+9,23 điểm**).

---

## 2. Chi tiết các thí nghiệm đã hoàn thành

### 2.1. Tái lập Baseline MediaPipe trên laptop (15/12/2026)

Chi tiết: [docs/BASELINE_RESULTS.md](BASELINE_RESULTS.md), [results_repro/all_runs.csv](../results_repro/all_runs.csv).

| Mô hình | Đặc trưng / Nội suy / T | Cửa sổ test riêng | Test Acc (%) | Test Macro-F1 (%) |
|---|---|---:|---:|---:|
| LSTM (h=64, l=2) | `raw` / có nội suy / T=30 | 42.050 | 63,66 ± 0,80 | 63,04 ± 0,99 |
| GRU (h=128, l=2) | `norm_zoom` / không nội suy / T=48 | 11.427 | 70,46 ± 2,66 | 68,41 ± 2,55 |
| CNN (f=64, k=3, l=2) | `norm_loc` / có nội suy / T=48 | 41.276 | 69,02 ± 0,42 | 68,84 ± 0,49 |

### 2.2. Notebook 03 — Lưới 2 Extractor × 3 Chính sách nội suy trên cùng tập `U`

Giao thức: [POLICY_PROTOCOL.md](../integrations/wilor/POLICY_PROTOCOL.md) (`SHA-256: 0755ba640c5bd3d2…`).
Báo cáo & dữ liệu: [REPORT.md](../results_wilor/kaggle_policy_grid/REPORT.md), [results.json](../results_wilor/kaggle_policy_grid/results.json), [selection.json](../results_wilor/kaggle_policy_grid/selection.json).

- Chọn trên validation (Nghiêm): WiLoR → `baseline` (79,75%), MediaPipe → `baseline` (74,52%).
- Chứng minh chính sách `single_observed_hand` tuy đạt 77,61% trên phần tự phủ nhưng chỉ phủ 76,9% cửa sổ test (tụt xuống 68,96% khi chấm nghiêm trên `U`).
- **Kiểm định khẳng định**:
  - **H1 / H2** (`WiLoR[baseline] − MediaPipe[baseline]`, Nghiêm): **+8,60 Macro-F1**, CI95 `[+6,14; +11,32]`, thắng **37/43 video** → **ủng hộ**.
  - **H3** (có dự phòng MediaPipe-baseline): **+8,30 Macro-F1**, CI95 `[+5,85; +11,01]`, thắng **36/43 video** → **ủng hộ**.

### 2.3. Notebook 04 — Hậu xử lý chuỗi thời gian trên `wilor__baseline` (không train lại)

Giao thức: [POSTPROCESS_PROTOCOL.md](../integrations/wilor/POSTPROCESS_PROTOCOL.md) (`SHA-256: 8fc966a2229d8532…`).
Báo cáo & dữ liệu: [REPORT.md](../results_wilor/kaggle_postprocess/REPORT.md), [results.json](../results_wilor/kaggle_postprocess/results.json), [selection.json](../results_wilor/kaggle_postprocess/selection.json), [val_grid.csv](../results_wilor/kaggle_postprocess/val_grid.csv).

- Chọn trên validation:
  - Online: `causal_hmm_train` ($\lambda=1{,}0$) → Test **76,85 ± 0,92%** Macro-F1 (đổi nhãn/video: 14,5 → 10,2; GT: 8,7).
  - Offline: `viterbi_train` ($\lambda=5{,}0$) → Test **77,77 ± 1,12%** Macro-F1 (đổi nhãn/video: 14,5 → 6,7).
  - Ensemble 5 seed + Offline: **79,22% Acc / 79,90% Macro-F1**.
- **Kiểm định khẳng định**:
  - **P1** (`Online − Raw`): **+0,51 Macro-F1**, CI95 `[+0,09; +0,91]`, thắng 28/43 video → **ủng hộ**.
  - **P2** (`Offline − Raw`): **+1,43 Macro-F1**, CI95 `[+0,98; +1,91]`, thắng 34/43 video → **ủng hộ**.
  - **P3** (`Offline − Online`): **+0,92 Macro-F1**, CI95 `[+0,39; +1,48]`, thắng 26/43 video → **ủng hộ**.
- Cả 7/7 lớp đều tăng F1 (mạnh nhất là Lớp 3: +2,44 điểm). Ma trận chuyển trạng thái học từ tập train (`A_train`) vượt trội ma trận `sticky` đều ở cả hai nhánh.

### 2.4. Notebook 05 — Ablation 5 biến thể đặc trưng đầu vào (Bước 4) + Hậu xử lý (Bước 7)

Giao thức: [FEATURE_PROTOCOL.md](../integrations/wilor/FEATURE_PROTOCOL.md) (`SHA-256: f8393b8076b30ba9…`).
Báo cáo & dữ liệu: [REPORT.md](../results_wilor/kaggle_feature_ablation/REPORT.md), [results.json](../results_wilor/kaggle_feature_ablation/results.json), [selection.json](../results_wilor/kaggle_feature_ablation/selection.json), [variants.csv](../results_wilor/kaggle_feature_ablation/variants.csv).

| Biến thể | Chiều | Val Acc (%) | Val Macro-F1 (%) | Test Acc (%) | Test Macro-F1 (%) |
|---|---:|---:|---:|---:|---:|
| `base` (`norm_loc` gốc) | 126 | 78,38 ± 0,48 | 79,70 ± 0,33 | 75,40 ± 0,81 | 76,02 ± 0,86 |
| `base_vel` (+ $\Delta x$) | 240 | 79,00 ± 0,31 | 80,10 ± 0,32 | 76,16 ± 0,71 | 76,80 ± 0,64 |
| `base_inter` (+ tương tác 2 tay + cờ) | 148 | 79,99 ± 0,39 | 81,32 ± 0,32 | 76,70 ± 1,12 | 76,97 ± 1,26 |
| **`base_vel_inter` (chọn trên val)** | **290** | **80,28 ± 0,66** | **81,67 ± 0,61** | **77,26 ± 0,51** | **77,58 ± 0,58** |
| `geom_full` (+ bones + distances) | 418 | 79,55 ± 0,43 | 81,03 ± 0,43 | 77,49 ± 0,51 | 77,83 ± 0,51 |

- Kết hợp hậu xử lý (chọn trên validation cho `base_vel_inter`):
  - Online (`causal_hmm_train`, $\lambda=1{,}0$): **77,72 ± 0,54% Acc / 78,05 ± 0,58% Macro-F1**.
  - Offline (`centered_ma`, $W=65$): **78,10 ± 0,63% Acc / 78,45 ± 0,70% Macro-F1**.
  - Ensemble 5 seed + Offline: **79,64% Acc / 80,13% Macro-F1**.
- **Kiểm định khẳng định**:
  - **F1** (`base_vel_inter Raw − base Raw`): **+1,56 Macro-F1**, CI95 `[+0,33; +2,85]`, thắng 29/43 video → **ủng hộ**.
  - **F2** (`base_vel_inter Offline − base Offline`): +0,82 Macro-F1, CI95 `[-0,53; +2,18]`, 23/16 video → *chưa đủ bằng chứng riêng lẻ*.
  - **F3** (`base_vel_inter Offline − base Raw`): **+2,43 Macro-F1**, CI95 `[+1,09; +3,82]`, thắng 31/43 video → **ủng hộ**.

### 2.5. Notebook 06 — Ablation 5 kiến trúc thời gian + Augmentation (Bước 6) + Hậu xử lý (Bước 7)

Giao thức: [ARCH_PROTOCOL.md](../integrations/wilor/ARCH_PROTOCOL.md) (`SHA-256: f8e8014dc6f8aac2…`).
Báo cáo & dữ liệu: [REPORT.md](../results_wilor/kaggle_arch_ablation/REPORT.md), [results.json](../results_wilor/kaggle_arch_ablation/results.json), [selection.json](../results_wilor/kaggle_arch_ablation/selection.json), [archs.csv](../results_wilor/kaggle_arch_ablation/archs.csv).

| Cấu hình | Tham số | Val Acc (%) | Val Macro-F1 (%) | Test Acc (%) | Test Macro-F1 (%) |
|---|---:|---:|---:|---:|---:|
| `cnn_base` (`PaperCNN` gốc) | 72,7K | 79,69 ± 0,46 | 81,06 ± 0,45 | 76,87 ± 0,24 | 77,24 ± 0,28 |
| `cnn_reg` (`PaperCNN` + Aug + AdamW/Cosine/LS) | 72,7K | 80,47 ± 0,41 | 81,87 ± 0,45 | 77,58 ± 0,56 | 78,08 ± 0,51 |
| `tcn_reg` (Dilated TCN 4 blk, RF=61 + Attn) | 450,8K | 81,01 ± 0,75 | 82,60 ± 0,70 | 78,62 ± 0,34 | 79,18 ± 0,33 |
| `bigru_reg` (BiGRU 2 lớp + Attn & Last) | 631,7K | 81,59 ± 0,25 | 83,02 ± 0,25 | 77,98 ± 0,66 | 78,56 ± 0,62 |
| **`tcn_bigru_reg` (chọn trên val)** | **533,4K** | **81,41 ± 0,45** | **83,03 ± 0,48** | **78,00 ± 0,35** | **78,52 ± 0,31** |

- Kết hợp hậu xử lý (chọn trên validation cho `tcn_bigru_reg`):
  - Online (`causal_hmm_train`, $\lambda=1{,}0$): **78,38 ± 0,37% Acc / 78,92 ± 0,30% Macro-F1** (đổi nhãn/video: 11,2).
  - Offline (`ema_bidir`, $\alpha=0{,}05$): **79,25 ± 0,32% Acc / 79,73 ± 0,33% Macro-F1** (đổi nhãn/video: 7,6; GT: 8,7).
  - Ensemble 5 seed: Raw **80,13% Acc / 80,74% Macro-F1**, Offline **80,77% Acc / 81,29% Macro-F1**.
- **Kiểm định khẳng định**:
  - **A1** (`tcn_bigru_reg Raw − cnn_base Raw`): **+1,29 Macro-F1**, CI95 `[+0,30; +2,31]`, thắng 29/43 video → **ủng hộ**.
  - **A2** (`tcn_bigru_reg Raw − cnn_reg Raw`): +0,44 Macro-F1, CI95 `[-0,43; +1,35]`, 21/21 video → *chưa đủ bằng chứng riêng lẻ trước hậu xử lý*.
  - **A3** (`tcn_bigru_reg Offline − cnn_base Offline`): **+1,45 Macro-F1**, CI95 `[+0,38; +2,59]`, thắng 24/13 video → **ủng hộ**.
  - **A4** (`tcn_bigru_reg Offline − cnn_base Raw`): **+2,50 Macro-F1**, CI95 `[+1,28; +3,74]`, thắng 30/11 video → **ủng hộ**.

---

## 3. F1 theo từng lớp trên tập test (trung bình 5 seed, quy tắc Nghiêm, %)

| Cấu hình | Lớp 0 | Lớp 1 | Lớp 2 | Lớp 3 | Lớp 4 | Lớp 5 | Lớp 6 | Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` Raw (NB 05) | 74,19 | 75,35 | 81,50 | 70,53 | 75,14 | 80,53 | 74,87 | 76,02 |
| `base_vel_inter` Raw (NB 05) | 76,89 | 76,96 | 81,50 | 70,75 | 76,06 | 81,72 | 79,17 | 77,58 |
| `base_vel_inter` + Offline (NB 05) | 77,69 | 77,83 | 81,91 | 71,80 | 76,87 | 82,86 | 80,18 | 78,45 |
| **`tcn_bigru_reg` Raw (NB 06)** | 77,14 | 76,86 | 83,15 | 73,67 | 76,41 | 82,38 | 80,04 | 78,52 |
| **`tcn_bigru_reg` + Offline (NB 06)** | **78,55** | **77,59** | **84,36** | **75,53** | **77,36** | **83,44** | **81,30** | **79,73** |

Ở cấu hình chốt cuối cùng (`tcn_bigru_reg + Offline`), **cả 7/7 lớp đều vượt mốc 75,5% F1**, trong đó **Lớp 6 tăng +6,43 điểm** (`74,87% → 81,30%`) và **Lớp 3 tăng +5,00 điểm** (`70,53% → 75,53%`) so với `wilor__baseline` gốc.

---

## 4. Lưu trữ tệp bằng chứng & checkpoint

- Toàn bộ tệp báo cáo nhẹ (`REPORT.md`, `results.json`, `selection.json`, `*.csv`, `manifest.json`) đã được đưa vào cây mã nguồn trong `results_wilor/` và được Git theo dõi.
- Các tệp checkpoint lớn (`.pt`, `probs_*.npz`, và các gói ZIP gốc như `policy-grid-results.zip`, `feature-ablation-results.zip`) giữ cục bộ ngoài Git theo quy tắc `.gitignore` của dự án.
