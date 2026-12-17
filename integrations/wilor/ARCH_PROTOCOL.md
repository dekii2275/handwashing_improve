# Giao thức: nâng cấp kiến trúc thời gian + Augmentation (Bước 6) trên `base_vel_inter`

Ngày khóa: 18/12/2026. Cố định toàn bộ extractor (WiLoR 212 video đã audit), chính sách
nội suy (`baseline`, độ phủ 99,4% test) và bộ đặc trưng thắng từ Notebook 05
(`base_vel_inter`, 290 chiều); chỉ thay đổi **quy trình huấn luyện/Augmentation** và
**kiến trúc bộ phân loại thời gian**.

Mã đánh giá đọc file này và ghi SHA-256 vào mọi tệp kết quả; sửa file nghĩa là đổi
giao thức và phải ghi rõ trong báo cáo.

## Câu hỏi

1. Thêm **Augmentation vật lý (lật đối xứng trái↔phải 2 bàn tay + nhiễu Gaussian nhẹ)**
   và tối ưu huấn luyện (`AdamW`, `CosineAnnealingLR`, `Label Smoothing 0,05`) có cải
   thiện `PaperCNN` không?
2. Thay `PaperCNN` (receptive field 5 khung + `AdaptiveAvgPool1d`) bằng các kiến trúc
   thời gian giàu ngữ cảnh hơn (**Dilated TCN + Attention**, **BiGRU + Attention**,
   **Hybrid TCN–BiGRU + Attention**) có tiếp tục cải thiện Macro-F1 trên tập test chung
   `U` không (trước và sau hậu xử lý Bước 7)?

## Thiết kế ablation 5 cấu hình × 5 seed (25 lượt train)

Cố định: `base_vel_inter` (290d), `T = 48`, batch size 256, 100 epoch, FP32, `StandardScaler`
fit chỉ trên tập train, 5 seed (`42, 100, 2026, 7, 1234`), chọn checkpoint theo validation
Macro-F1.

| Ký hiệu | Kiến trúc | Huấn luyện & Augmentation | Mục tiêu |
|---|---|---|---|
| `cnn_base` | `PaperCNN` gốc (2 Conv1D, 64f, k=3, AvgPool) | `Adam(1e-3)`, CE gốc, không Aug | Đối chứng (tái lập `base_vel_inter` NB 05) |
| `cnn_reg` | `PaperCNN` gốc | `Aug + AdamW + CosineLR + Label Smoothing` | Tách riêng đóng góp của Augmentation & lịch train |
| `tcn_reg` | Dilated TCN (4 residual blocks, `c=128`, `d=1,2,4,8`, BN, GELU, Drop 0,25) + Attention Pooling | Như `cnn_reg` | Phủ trọn cửa sổ 48 khung (RF = 61 khung) |
| `bigru_reg` | 2-layer BiGRU (`h=128×2`, LayerNorm, Drop 0,25) + Attention Pooling & khung cuối `t=47` | Như `cnn_reg` | Mô hình hóa thứ tự động tác & khung cuối |
| `tcn_bigru_reg` | 2 block Dilated TCN (`d=1,2`, `c=128`) → 1-layer BiGRU (`h=128×2`) + Attention & khung cuối | Như `cnn_reg` | Kết hợp trích xuất cục bộ (TCN) + chuỗi dài (BiGRU) |

### Quy tắc Augmentation (chỉ bật trong pha train)

- **Lật đối xứng trái↔phải (`p = 0,5`)**: tính chính xác qua phép biến đổi tuyến tính tương
  đương lật ảnh gốc trước `StandardScaler` (hoán đổi Left↔Right cho `norm_loc`, `Δnorm_loc`,
  `tip_L_to_palm_R ↔ tip_R_to_palm_L`, cờ quan sát/nội suy/confidence; đảo dấu trục `X` của
  3D và `dy` của `d_palm`/`d_wrist` và đạo hàm tương ứng; giữ nguyên nhãn WHO 0–6).
- **Nhiễu Gaussian nhẹ (`σ = 0,02`)** cộng trực tiếp vào tensor đầu vào đã chuẩn hóa.
- **Tối ưu (`*_reg`)**: `AdamW(lr=1e-3, weight_decay=1e-2)`, `CosineAnnealingLR(T_max=100, eta_min=1e-5)`,
  `CrossEntropyLoss(label_smoothing=0.05)`, gradient clipping `max_norm=1.0`.

## Tập đánh giá chung `U` và chọn cấu hình

- Tập `U`: 21.034 cửa sổ validation, 42.138 cửa sổ test, quy tắc **Nghiêm**, độ phủ 99,4%.
- **Chọn `best_arch`**: cấu hình có **Macro-F1 Nghiêm trung bình 5 seed cao nhất trên validation**;
  ghi `selection.json` **trước** khi tính bất kỳ metric test nào.
- Chạy hậu xử lý Bước 7 (Online & Offline, chọn chỉ trên validation) cho `cnn_base` và `best_arch`.

## So sánh khẳng định trên test (bootstrap 10.000 lần theo video, seed 2026)

| Mã | So sánh (B − A) | Quy tắc |
|---|---|---|
| A1 | `best_arch` (Raw) − `cnn_base` (Raw) | Nghiêm |
| A2 | `best_arch` (Raw) − `cnn_reg` (Raw) | Nghiêm |
| A3 | `best_arch` + Offline − `cnn_base` + Offline | Nghiêm |
| A4 | `best_arch` + Offline − `cnn_base` (Raw) | Nghiêm |

**Ủng hộ** khi: chênh lệch test > 0, CI95 test không chứa 0, và chênh lệch validation cùng dấu.
