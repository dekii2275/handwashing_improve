# Chính sách nội suy × extractor trên cùng tập cửa sổ

Giao thức `POLICY_PROTOCOL.md`, SHA-256 `0755ba640c5bd3d2…`. CNN cấu hình bài báo, 5 seed, mọi ô train lại trong cùng phiên. Giá trị: trung bình ± độ lệch chuẩn mẫu qua 5 seed, đơn vị %.

Tập chung U: **21034** cửa sổ validation, **42138** cửa sổ test (mọi khung cuối có nhãn, không phụ thuộc có tay). Giao chung cả 6 ô: 8115 (val), 11051 (test). Lớp đa số dùng làm dự phòng cuối: 0.

## 1. Validation — dùng để chọn chính sách

| Extractor | Chính sách | Phủ | Nghiêm (không phủ = sai): Acc / F1 | Dự phòng MediaPipe-baseline: Acc / F1 |
|---|---|---:|---:|---:|
| MediaPipe | nội suy baseline | 97.1% | 72.49 ± 0.62 / 74.52 ± 0.34 | 75.01 ± 0.62 / 75.12 ± 0.33 |
| MediaPipe | chỉ bù khi còn 1 tay | 38.8% | 30.10 ± 0.63 / 41.36 ± 0.24 | 75.70 ± 0.90 / 75.51 ± 0.60 |
| MediaPipe | nội suy ≤ 8 khung + cờ | 82.9% | 61.62 ± 0.66 / 69.61 ± 0.67 | 74.32 ± 0.70 / 74.37 ± 0.59 |
| WiLoR | nội suy baseline | 98.1% | 78.44 ± 0.35 / 79.75 ± 0.26 | 80.24 ± 0.35 / 80.20 ± 0.25 |
| WiLoR | chỉ bù khi còn 1 tay | 84.3% | 66.70 ± 0.44 / 74.14 ± 0.38 | 78.74 ± 0.67 / 78.51 ± 0.64 |
| WiLoR | nội suy ≤ 8 khung + cờ | 92.7% | 73.91 ± 0.52 / 78.20 ± 0.71 | 79.69 ± 0.55 / 79.65 ± 0.74 |

**Chọn (macro-F1 Nghiêm cao nhất trên validation):** WiLoR → nội suy baseline; MediaPipe → nội suy baseline.

## 2. Test — so sánh khẳng định

| Mã | So sánh | Quy tắc | Δ macro-F1 test | CI95 (video) | Δ accuracy test | Δ macro-F1 val | Video tốt hơn / kém hơn | Kết luận |
|---|---|---|---:|---|---:|---:|---|---|
| H1 | WiLoR[chọn] − MediaPipe[chọn] | Nghiêm (không phủ = sai) | +8.60 | [+6.14; +11.32] | +8.74 | +5.22 | 37 / 6 (trên 43) | **ủng hộ** |
| H2 | WiLoR[chọn] − MediaPipe[baseline] | Nghiêm (không phủ = sai) | +8.60 | [+6.14; +11.32] | +8.74 | +5.22 | 37 / 6 (trên 43) | **ủng hộ** |
| H3 | WiLoR[chọn]+dự phòng − MediaPipe[baseline] | Dự phòng MediaPipe-baseline | +8.30 | [+5.85; +11.01] | +7.59 | +5.08 | 36 / 7 (trên 43) | **ủng hộ** |

Ủng hộ khi Δ test > 0, CI95 test không chứa 0 và Δ validation cùng dấu. CI bootstrap theo video, gộp 5 seed; có điều kiện theo các model đã train.

## 3. Test — mọi ô, mọi quy tắc (mô tả)

| Extractor | Chính sách | Phủ | Nghiêm (không phủ = sai): Acc / F1 | Dự phòng MediaPipe-baseline: Acc / F1 | Chỉ phần phủ: Acc / F1 | Giao chung 6 ô: Acc / F1 |
|---|---|---:|---:|---:|---:|---:|
| MediaPipe | nội suy baseline | 98.0% | 66.97 ± 0.70 / 67.73 ± 0.71 | 68.44 ± 0.70 / 68.07 ± 0.70 | 68.37 ± 0.71 / 68.20 ± 0.71 | 74.59 ± 1.24 / 73.10 ± 1.37 |
| MediaPipe | chỉ bù khi còn 1 tay | 27.1% | 18.66 ± 1.10 / 30.55 ± 2.01 | 67.01 ± 1.07 / 66.53 ± 1.04 | 68.80 ± 4.06 / 66.29 ± 4.60 | 69.33 ± 4.02 / 66.51 ± 4.52 |
| MediaPipe | nội suy ≤ 8 khung + cờ | 73.2% | 52.62 ± 1.05 / 62.36 ± 1.23 | 68.04 ± 0.98 / 67.52 ± 0.95 | 71.87 ± 1.44 / 72.11 ± 1.40 | 73.64 ± 1.87 / 71.63 ± 2.52 |
| WiLoR | nội suy baseline | 99.4% | 75.70 ± 0.98 / 76.33 ± 0.97 | 76.02 ± 0.98 / 76.38 ± 0.97 | 76.18 ± 0.99 / 76.53 ± 0.97 | 80.74 ± 1.23 / 79.77 ± 1.56 |
| WiLoR | chỉ bù khi còn 1 tay | 76.9% | 59.24 ± 0.32 / 68.96 ± 0.45 | 73.01 ± 0.21 / 73.26 ± 0.23 | 77.06 ± 0.42 / 77.61 ± 0.49 | 79.97 ± 0.96 / 78.95 ± 1.18 |
| WiLoR | nội suy ≤ 8 khung + cờ | 92.6% | 70.05 ± 0.65 / 74.32 ± 0.81 | 75.11 ± 0.62 / 75.47 ± 0.81 | 75.66 ± 0.70 / 76.20 ± 0.83 | 80.91 ± 0.70 / 79.68 ± 1.12 |

Chỉ cột **Nghiêm** và **Dự phòng** chấm mọi phương pháp trên cùng toàn bộ U. Cột *Chỉ phần phủ* mỗi ô có mẫu số riêng, không dùng để xếp hạng. Cột *Giao chung 6 ô* so chất lượng bộ phân loại trên cửa sổ mọi ô đều có.

## 4. Kiểm tra tái lập

| Ô | Cửa sổ test | Kỳ vọng | Chỉ phần phủ Acc / F1 (lần này) | Số cũ |
|---|---:|---:|---|---|
| mediapipe__baseline | 41276 | 41276 | 68.37 / 68.20 | 69.02 / 68.84 (laptop baseline) |
| wilor__single_observed_hand | 32394 | 32394 | 77.06 / 77.61 | 76.98 / 77.53 (notebook 02) |

## 5. Độ phủ theo lớp trên test

| Ô | Lớp 0 | Lớp 1 | Lớp 2 | Lớp 3 | Lớp 4 | Lớp 5 | Lớp 6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| MediaPipe — nội suy baseline | 95% | 97% | 100% | 100% | 100% | 100% | 98% |
| MediaPipe — chỉ bù khi còn 1 tay | 16% | 18% | 43% | 25% | 32% | 17% | 58% |
| MediaPipe — nội suy ≤ 8 khung + cờ | 60% | 66% | 92% | 78% | 70% | 77% | 91% |
| WiLoR — nội suy baseline | 99% | 99% | 100% | 100% | 100% | 100% | 99% |
| WiLoR — chỉ bù khi còn 1 tay | 65% | 69% | 95% | 74% | 86% | 83% | 89% |
| WiLoR — nội suy ≤ 8 khung + cờ | 83% | 86% | 100% | 98% | 100% | 100% | 99% |

## Giới hạn

- Test đã được xem một lần ở notebook 02; đây là bằng chứng tiếp theo trên cùng chia video.
- `short_gap` đổi cả giới hạn khoảng trống và thêm cờ nội suy.
- WiLoR (tọa độ 3D model) và MediaPipe (tọa độ ảnh): so sánh pipeline hoàn chỉnh.
- Checkpoint chọn trên cửa sổ validation của từng ô, không trên U.
