# Tối ưu đặc trưng đầu vào (Bước 4) trên `wilor__baseline`

Giao thức `FEATURE_PROTOCOL.md`, SHA-256 `f8393b8076b30ba9…`. Cố định `PaperCNN`, nội suy `baseline`, 5 seed; chấm trên tập chung `U` (21034 val, 42138 test, độ phủ 99.4%).

## 1. Bảng ablation 5 biến thể đặc trưng (Raw CNN, quy tắc Nghiêm)

| Biến thể | Mô tả | Val Acc (%) | Val Macro-F1 (%) | Test Acc (%) | Test Macro-F1 (%) |
|---|---|---:|---:|---:|---:|
| `base` | norm_loc gốc (126d) | 78.38 ± 0.48 | 79.70 ± 0.33 | 75.40 ± 0.81 | 76.02 ± 0.86 |
| `base_vel` | norm_loc + vận tốc Δx (240d) | 79.00 ± 0.31 | 80.10 ± 0.32 | 76.16 ± 0.71 | 76.80 ± 0.64 |
| `base_inter` | norm_loc + tương tác 2 tay + cờ (148d) | 79.99 ± 0.39 | 81.32 ± 0.32 | 76.70 ± 1.12 | 76.97 ± 1.26 |
| `base_vel_inter` **(chọn)** | norm_loc + Δx + tương tác 2 tay + Δtương tác + cờ (290d) | 80.28 ± 0.66 | 81.67 ± 0.61 | 77.26 ± 0.51 | 77.58 ± 0.58 |
| `geom_full` | norm_loc + bones + dist + Δx + tương tác 2 tay + cờ (418d) | 79.55 ± 0.43 | 81.03 ± 0.43 | 77.49 ± 0.51 | 77.83 ± 0.51 |

## 2. Kết hợp Bước 4 (`base_vel_inter`) + Bước 7 (Hậu xử lý chọn trên validation)

| Cấu hình | Hậu xử lý chọn | Test Acc (%) | Test Macro-F1 (%) | Đổi nhãn / video |
|---|---|---:|---:|---:|
| `base` (Raw) | — | 75.40 ± 0.81 | 76.02 ± 0.86 | 14.6 |
| `base` + Online | `ema__alpha=0.15` | 75.92 ± 0.79 | 76.50 ± 0.85 | 10.7 |
| `base` + Offline | `viterbi_train__lam=5.0` | 76.99 ± 0.96 | 77.63 ± 1.05 | 6.5 |
| `base_vel_inter` (Raw) | — | 77.26 ± 0.51 | 77.58 ± 0.58 | 17.9 |
| `base_vel_inter` + Online | `causal_hmm_train__lam=1.0` | 77.72 ± 0.54 | 78.05 ± 0.58 | 9.7 |
| `base_vel_inter` + Offline | `centered_ma__window=65` | 78.10 ± 0.63 | 78.45 ± 0.70 | 6.8 |

## 3. So sánh khẳng định trên test (bootstrap 10.000 lần theo video)

| Mã | So sánh | Δ Macro-F1 test | CI95 (video) | Δ Acc test | Δ Macro-F1 val | Video tốt / kém | Kết luận |
|---|---|---:|---|---:|---:|---|---|
| F1 | base_vel_inter (Raw) − base (Raw) | +1.56 | [+0.33; +2.85] | +1.86 | +1.97 | 29 / 11 (trên 43) | **ủng hộ** |
| F2 | base_vel_inter + Offline − base + Offline | +0.82 | [-0.53; +2.18] | +1.11 | +1.29 | 23 / 16 (trên 43) | chưa đủ bằng chứng |
| F3 | base_vel_inter + Offline − base (Raw) | +2.43 | [+1.09; +3.82] | +2.70 | +2.68 | 31 / 10 (trên 43) | **ủng hộ** |

## 4. F1 theo từng lớp trên test (trung bình 5 seed, %)

| Cấu hình | Lớp 0 | Lớp 1 | Lớp 2 | Lớp 3 | Lớp 4 | Lớp 5 | Lớp 6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base` (Raw) | 74.19 | 75.35 | 81.50 | 70.53 | 75.14 | 80.53 | 74.87 |
| `base_vel_inter` (Raw) | 76.89 | 76.96 | 81.50 | 70.75 | 76.06 | 81.72 | 79.17 |
| `base_vel_inter` + Offline | 77.69 | 77.83 | 81.91 | 71.80 | 76.87 | 82.86 | 80.18 |

## 5. Tham khảo (mô tả): Ensemble 5 seed của `base_vel_inter` trên test

- Raw Ensemble: **78.75%** Acc / **79.23%** Macro-F1
- Offline Ensemble: **79.64%** Acc / **80.13%** Macro-F1
