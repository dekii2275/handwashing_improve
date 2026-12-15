# Baseline tái lập — 15/12/2026

Bài gốc: Maksims Ivanovs và Ilze Ivanova, *Hand-Washing Movement Recognition
Based on Hand Skeleton Landmarks*. Bản PDF: [paper06.pdf](paper06.pdf).

## Phạm vi đã hoàn thành

- Ba cấu hình tốt nhất được tác giả mô tả, mỗi cấu hình chạy với 5 seed:
  `42`, `100`, `2026`, `7`, `1234`; tổng cộng 15 lượt, mỗi lượt 100 epoch.
- MediaPipe trích xuất lại 212 video, có manifest và SHA-256 trong
  `data/landmarks_repro/manifest.json`.
- Chia cố định theo video: 148 train / 21 validation / 43 test, seed chia tập 42.
  Năm seed huấn luyện không phải năm cách chia dữ liệu khác nhau.
- Chọn checkpoint có validation macro-F1 cao nhất rồi đánh giá test.
- Các cấu hình lưu `device=cuda`, PyTorch `2.6.0+cu124`, `amp=false`.
- Chưa hoàn thành quét toàn bộ 288 cấu hình; mã chạy lưới vẫn có trong
  `reproduction/run_grid.py` để dùng khi cần.

## So với Bảng 4 của bài gốc

Các số tái lập là trung bình ± độ lệch chuẩn mẫu qua 5 seed, đơn vị %.
Chênh lệch là trung bình tái lập trừ số bài báo, đơn vị điểm phần trăm.

| Mô hình | Accuracy bài báo | Accuracy tái lập | Macro-F1 bài báo | Macro-F1 tái lập | Chênh Macro-F1 |
|---|---:|---:|---:|---:|---:|
| LSTM | 65,90 | 63,66 ± 0,80 | 65,70 | 63,04 ± 0,99 | −2,66 |
| GRU | 69,70 | 70,46 ± 2,66 | 68,10 | 68,41 ± 2,55 | +0,31 |
| CNN | 70,30 | 69,02 ± 0,42 | 70,50 | 68,84 ± 0,49 | −1,66 |

Kết quả gần mức công bố nhưng chưa khớp hoàn toàn. Đây là mốc baseline thực
nghiệm cho nghiên cứu mới, chưa phải bằng chứng tái lập chính xác toàn bộ bài báo.

## Cấu hình và dữ liệu đánh giá

| Mô hình | Đặc trưng | Nội suy | T | Kiến trúc | Cửa sổ train / validation / test |
|---|---|---|---:|---|---|
| LSTM | raw | Có | 30 | hidden 64, 2 lớp | 148.413 / 20.799 / 42.050 |
| GRU | norm_zoom | Không | 48 | hidden 128, 2 lớp | 48.130 / 8.155 / 11.427 |
| CNN | norm_loc | Có | 48 | 64 filters, kernel 3, 2 lớp, average pooling | 145.785 / 20.421 / 41.276 |

Adam, learning rate 0,001, batch size 256, cross-entropy không trọng số,
dropout 0,2; không scheduler hoặc weight decay. StandardScaler chỉ fit trên train.
Cửa sổ stride 1, nhãn ở khung cuối; mỗi khung phải có ít nhất một tay sau bước
nội suy nếu bật nội suy. Đầu vào chính gồm 126 tọa độ, không thêm cờ nội suy.

## Giới hạn cần giữ khi nghiên cứu tiếp

- Bài báo không cung cấp danh sách video chia tập cụ thể. Kết quả hiện tại dùng
  danh sách cố định trong `data/split_info.json`.
- Cài đặt MediaPipe, cách xử lý trùng nhãn tay, pooling của CNN và cách dùng cờ
  nội suy có các lựa chọn chưa được tác giả mô tả đầy đủ hoặc nhất quán.
  Chi tiết các giả định nằm trong [hướng dẫn mã nguồn](../reproduction/README.md).
- GRU không nội suy có 11.427 cửa sổ test, khác 41.276 cửa sổ của CNN và
  42.050 cửa sổ của LSTM. Không dùng thứ hạng hiện tại để kết luận mô hình nào
  tốt hơn trên cùng một tập mẫu; muốn so sánh như vậy cần đánh giá trên mẫu chung.
- Số bài báo là kết quả cấu hình tốt nhất, còn bảng tái lập báo cáo trung bình
  nhiều seed. Hai cách tổng hợp không hoàn toàn tương đương.

## Tệp bằng chứng

- [all_runs.csv](../results_repro/all_runs.csv): bảng 15 lượt chạy.
- `results_repro/<run_id>/config.json`: cấu hình, thiết bị, số cửa sổ, phiên bản torch.
- `history.json`: lịch sử 100 epoch; `done.json`: checkpoint được chọn và metric.
- `best_model.pt`: checkpoint; `probs_val.npz`, `probs_test.npz`: xác suất dự đoán,
  nhãn, tên video và chỉ số khung để phân tích lại.

Các kết quả và dữ liệu baseline được giữ nguyên khi dọn dự án. Danh sách SHA-256
của các tệp được bảo toàn và thông tin bản sao lưu nằm trong `cleanup_record.json`.
