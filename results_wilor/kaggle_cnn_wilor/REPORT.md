# CNN từ landmark WiLoR: kết quả so sánh

Cấu hình cố định trước khi đánh giá test: norm_loc, 48 khung, 2 Conv1D, 64 filters, kernel 3, average pooling, Adam 0,001, batch 256, 100 epoch, 5 seed. Chọn checkpoint theo validation Macro-F1.

| Phương pháp/phạm vi | Accuracy (%) | Macro-F1 (%) |
|---|---:|---:|
| wilor_own_windows | 76.98 ± 0.57 | 77.53 ± 0.54 |
| wilor_common_windows | 77.02 ± 0.56 | 77.56 ± 0.53 |
| mediapipe_own_windows | 69.02 ± 0.42 | 68.84 ± 0.49 |
| mediapipe_common_windows | 71.11 ± 0.42 | 71.28 ± 0.48 |

Số cửa sổ test có thể tạo: 42138; giao hai phương pháp: 32325. Thống kê là trung bình ± độ lệch chuẩn mẫu qua 5 seed trên cùng chia video.

`own_windows` đánh giá trên cửa sổ riêng của mỗi pipeline; `common_windows` dùng cùng video/khung cuối và nhãn. So sánh hai pipeline hoàn chỉnh, không tách riêng ảnh hưởng extractor: WiLoR dùng 3D model và chỉ nội suy khi có một tay quan sát; MediaPipe giữ tọa độ ảnh và nội suy baseline. Không có ground truth khớp để suy ra độ chính xác xương.
