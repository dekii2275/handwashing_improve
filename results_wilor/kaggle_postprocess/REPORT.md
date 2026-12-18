# Hậu xử lý chuỗi thời gian trên `wilor__baseline`

Giao thức `POSTPROCESS_PROTOCOL.md`, SHA-256 `8fc966a2229d8532…`. Áp dụng trên xác suất 5 seed từ notebook 03, không train lại và giữ nguyên độ phủ (98.1% val, 99.4% test).

## 1. Lựa chọn trên validation (21.034 cửa sổ, quy tắc Nghiêm)

- **Raw (`wilor__baseline` gốc)**: 78.44 ± 0.35 Acc / 79.75 ± 0.26 Macro-F1
- **Chọn Online (Causal)**: `causal_hmm_train__lam=1.0` → 78.99 ± 0.43 Acc / 80.33 ± 0.43 Macro-F1
- **Chọn Offline (Non-causal)**: `viterbi_train__lam=5.0` → 79.62 ± 0.26 Acc / 81.00 ± 0.17 Macro-F1

### Top 5 mỗi nhánh trên validation

| Nhánh | Ứng viên | Val Nghiêm Acc (%) | Val Nghiêm Macro-F1 (%) | Đổi nhãn / video |
|---|---|---:|---:|---:|
| Online | `causal_hmm_train__lam=1.0` | 78.99 ± 0.43 | 80.33 ± 0.43 | 9.8 |
| Online | `ema__alpha=0.2` | 78.93 ± 0.40 | 80.30 ± 0.35 | 10.7 |
| Online | `ema__alpha=0.15` | 78.93 ± 0.42 | 80.29 ± 0.40 | 10.4 |
| Online | `causal_ma__window=9` | 78.89 ± 0.42 | 80.27 ± 0.39 | 10.9 |
| Online | `causal_hmm_train__lam=0.5` | 78.91 ± 0.39 | 80.26 ± 0.34 | 10.8 |
| Offline | `viterbi_train__lam=5.0` | 79.62 ± 0.26 | 81.00 ± 0.17 | 6.7 |
| Offline | `ema_bidir__alpha=0.05` | 79.71 ± 0.14 | 80.94 ± 0.11 | 7.6 |
| Offline | `centered_ma__window=49` | 79.37 ± 0.30 | 80.65 ± 0.27 | 7.9 |
| Offline | `centered_ma__window=65` | 79.35 ± 0.41 | 80.63 ± 0.27 | 7.0 |
| Offline | `viterbi_train__lam=3.0` | 79.28 ± 0.18 | 80.58 ± 0.18 | 7.4 |

## 2. Kết quả trên test (42.138 cửa sổ, quy tắc Nghiêm)

| Cấu hình | Test Nghiêm Acc (%) | Test Nghiêm Macro-F1 (%) | Dự phòng Acc / F1 (%) | Đổi nhãn / video (GT: 8.7) |
|---|---:|---:|---:|---:|
| Raw (`wilor__baseline` gốc) | 75.70 ± 0.98 | 76.33 ± 0.97 | 76.02 ± 0.98 / 76.38 ± 0.97 | 14.5 |
| Online (`causal_hmm_train__lam=1.0`) | 76.22 ± 0.94 | 76.85 ± 0.92 | 76.54 ± 0.94 / 76.89 ± 0.92 | 10.2 |
| Offline (`viterbi_train__lam=5.0`) | 77.12 ± 1.09 | 77.77 ± 1.12 | 77.44 ± 1.09 / 77.81 ± 1.12 | 6.7 |

## 3. So sánh khẳng định trên test (bootstrap 10.000 lần theo video)

| Mã | So sánh | Δ Macro-F1 test | CI95 (video) | Δ Acc test | Δ Macro-F1 val | Video tốt hơn / kém hơn | Kết luận |
|---|---|---:|---|---:|---:|---|---|
| P1 | Online (causal_hmm_train__lam=1.0) − Raw | +0.51 | [+0.09; +0.91] | +0.52 | +0.58 | 28 / 12 (trên 43) | **ủng hộ** |
| P2 | Offline (viterbi_train__lam=5.0) − Raw | +1.43 | [+0.98; +1.91] | +1.41 | +1.25 | 34 / 6 (trên 43) | **ủng hộ** |
| P3 | Offline (viterbi_train__lam=5.0) − Online (causal_hmm_train__lam=1.0) | +0.92 | [+0.39; +1.48] | +0.90 | +0.67 | 26 / 14 (trên 43) | **ủng hộ** |

## 4. F1 theo từng lớp trên test (trung bình 5 seed, quy tắc Nghiêm, %)

| Cấu hình | Lớp 0 | Lớp 1 | Lớp 2 | Lớp 3 | Lớp 4 | Lớp 5 | Lớp 6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw | 74.38 | 76.20 | 81.56 | 70.96 | 74.98 | 80.21 | 76.04 |
| Online | 74.93 | 76.96 | 81.74 | 71.39 | 75.26 | 81.17 | 76.51 |
| Offline | 75.74 | 77.68 | 82.77 | 73.40 | 75.34 | 82.22 | 77.23 |

## 5. Tham khảo (mô tả): Ensemble trung bình xác suất 5 seed trên test

| Biến thể Ensemble | Test Nghiêm Acc (%) | Test Nghiêm Macro-F1 (%) | Đổi nhãn / video |
|---|---:|---:|---:|
| Ensemble 5 seed (Raw) | 77.44 | 78.11 | 13.5 |
| Ensemble 5 seed + Online (`causal_hmm_train__lam=1.0`) | 78.06 | 78.73 | 8.8 |
| Ensemble 5 seed + Offline (`viterbi_train__lam=5.0`) | 79.22 | 79.90 | 5.9 |
