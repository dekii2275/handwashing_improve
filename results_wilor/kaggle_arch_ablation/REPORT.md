# Nâng cấp kiến trúc thời gian & Augmentation (Bước 6) trên `base_vel_inter`

Giao thức `ARCH_PROTOCOL.md`, SHA-256 `f8e8014dc6f8aac2…`. Cố định WiLoR + nội suy `baseline` + `base_vel_inter` (290d), 5 seed; chấm trên `U` (21034 val, 42138 test, độ phủ 99.4%).

## 1. Bảng ablation 5 cấu hình kiến trúc (Raw, quy tắc Nghiêm)

| Cấu hình | Mô tả | Val Acc (%) | Val Macro-F1 (%) | Test Acc (%) | Test Macro-F1 (%) |
|---|---|---:|---:|---:|---:|
| `cnn_base` | PaperCNN gốc (Adam, không Aug) | 79.69 ± 0.46 | 81.06 ± 0.45 | 76.87 ± 0.24 | 77.24 ± 0.28 |
| `cnn_reg` | PaperCNN + Aug + AdamW/Cosine/LS | 80.47 ± 0.41 | 81.87 ± 0.45 | 77.58 ± 0.56 | 78.08 ± 0.51 |
| `tcn_reg` | Dilated TCN (4 blk, RF=61) + Attn + Reg | 81.01 ± 0.75 | 82.60 ± 0.70 | 78.62 ± 0.34 | 79.18 ± 0.33 |
| `bigru_reg` | BiGRU 2 lớp + Attn & Last + Reg | 81.59 ± 0.25 | 83.02 ± 0.25 | 77.98 ± 0.66 | 78.56 ± 0.62 |
| `tcn_bigru_reg` **(chọn)** | Hybrid TCN-BiGRU + Attn & Last + Reg | 81.41 ± 0.45 | 83.03 ± 0.48 | 78.00 ± 0.35 | 78.52 ± 0.31 |

## 2. Kết hợp Bước 6 (`tcn_bigru_reg`) + Bước 7 (Hậu xử lý chọn trên validation)

| Cấu hình | Hậu xử lý chọn | Test Acc (%) | Test Macro-F1 (%) | Đổi nhãn / video |
|---|---|---:|---:|---:|
| `cnn_base` (Raw) | — | 76.87 ± 0.24 | 77.24 ± 0.28 | 17.4 |
| `cnn_base` + Online | `causal_hmm_train__lam=2.0` | 77.36 ± 0.53 | 77.72 ± 0.57 | 8.9 |
| `cnn_base` + Offline | `viterbi_train__lam=5.0` | 77.89 ± 0.46 | 78.28 ± 0.50 | 6.6 |
| `tcn_bigru_reg` (Raw) | — | 78.00 ± 0.35 | 78.52 ± 0.31 | 22.4 |
| `tcn_bigru_reg` + Online | `causal_hmm_train__lam=1.0` | 78.38 ± 0.37 | 78.92 ± 0.30 | 11.2 |
| `tcn_bigru_reg` + Offline | `ema_bidir__alpha=0.05` | 79.25 ± 0.32 | 79.73 ± 0.33 | 7.6 |

## 3. So sánh khẳng định trên test (bootstrap 10.000 lần theo video)

| Mã | So sánh | Δ Macro-F1 test | CI95 (video) | Δ Acc test | Δ Macro-F1 val | Video tốt / kém | Kết luận |
|---|---|---:|---|---:|---:|---|---|
| A1 | tcn_bigru_reg (Raw) − cnn_base (Raw) | +1.29 | [+0.30; +2.31] | +1.13 | +1.97 | 29 / 13 (trên 43) | **ủng hộ** |
| A2 | tcn_bigru_reg (Raw) − cnn_reg (Raw) | +0.44 | [-0.43; +1.35] | +0.42 | +1.16 | 21 / 21 (trên 43) | chưa đủ bằng chứng |
| A3 | tcn_bigru_reg + Offline − cnn_base + Offline | +1.45 | [+0.38; +2.59] | +1.37 | +2.24 | 24 / 13 (trên 43) | **ủng hộ** |
| A4 | tcn_bigru_reg + Offline − cnn_base (Raw) | +2.50 | [+1.28; +3.74] | +2.38 | +3.35 | 30 / 11 (trên 43) | **ủng hộ** |

## 4. F1 theo từng lớp trên test (trung bình 5 seed, %)

| Cấu hình | Lớp 0 | Lớp 1 | Lớp 2 | Lớp 3 | Lớp 4 | Lớp 5 | Lớp 6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cnn_base` (Raw) | 76.37 | 76.95 | 81.44 | 72.19 | 74.82 | 80.55 | 78.35 |
| `tcn_bigru_reg` (Raw) | 77.14 | 76.86 | 83.15 | 73.67 | 76.41 | 82.38 | 80.04 |
| `tcn_bigru_reg` + Offline | 78.55 | 77.59 | 84.36 | 75.53 | 77.36 | 83.44 | 81.30 |

## 5. Tham khảo (mô tả): Ensemble 5 seed của `tcn_bigru_reg` trên test

- Raw Ensemble: **80.13%** Acc / **80.74%** Macro-F1
- Offline Ensemble: **80.77%** Acc / **81.29%** Macro-F1
