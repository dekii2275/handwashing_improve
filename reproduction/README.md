# Bộ tái lập baseline

Mã tái lập LSTM / GRU / 1D CNN theo bài của Ivanovs & Ivanova.
Mã chỉ phụ thuộc thư viện Python và các tài nguyên trong `data/`; mọi đường dẫn
được xác định trong `common.py`, có thể đổi gốc dự án bằng biến `HW_ROOT`.

## Trạng thái

Đã hoàn tất ba preset tốt nhất tác giả mô tả với 5 seed, 100 epoch mỗi lượt.
Xem [báo cáo baseline](../docs/BASELINE_RESULTS.md). Mã hỗ trợ quét lưới,
nhưng chưa có kết quả toàn bộ 288 cấu hình.

| Bước | Mã | Đầu ra |
|---|---|---|
| Trích xuất 212 video | `extract.py` | `data/landmarks_repro/`, manifest SHA-256 |
| Nội suy, đặc trưng, scaler, cửa sổ | `data.py` | Dữ liệu trong bộ nhớ |
| Ba kiến trúc baseline | `models.py` | LSTM, GRU, CNN |
| Huấn luyện và đánh giá | `train.py` | `results_repro/<run_id>/` |
| Chạy nhiều cấu hình | `run_grid.py` | Bỏ qua lượt có `done.json` |
| Tổng hợp | `summarize.py` | `results_repro/all_runs.csv` |

## Lệnh chạy

Chạy từ thư mục gốc dự án. `run_python.bat` sử dụng môi trường hiện có.

```powershell
.\run_python.bat -m pytest reproduction/tests -q
.\run_python.bat -m reproduction.extract --workers 4
.\run_python.bat -m reproduction.run_grid --stage paper-best --seeds 42 100 2026 7 1234
.\run_python.bat -m reproduction.summarize
```

Không cần trích xuất lại nếu manifest và cache đã có đủ. Thêm `--dry-run` để
kiểm tra số lượt còn thiếu. Một lượt chạy dở chưa có `done.json` sẽ chạy lại
từ đầu. Các lượt đã hoàn tất được giữ nguyên. Muốn thí nghiệm mới mà không
dùng lại kết quả hiện có, truyền `--out` trỏ đến thư mục kết quả riêng.

Chạy riêng một preset:

```powershell
.\run_python.bat -m reproduction.train --preset cnn --seed 42
```

Quét lưới là thao tác tùy chọn, phải gọi riêng:

```powershell
.\run_python.bat -m reproduction.run_grid --stage full --arch cnn --dry-run
.\run_python.bat -m reproduction.run_grid --stage full --arch cnn
```

Mặc định cần GPU CUDA. `--allow-cpu` cho phép CPU; `--amp` dùng mixed precision.
Baseline đã lưu dùng CUDA, không AMP. Xem thời gian từng lượt trong `train_time_s`
của `done.json`; không dùng ước lượng thời gian từ các thử nghiệm cũ.

## Quy trình baseline

- Chia 70/10/20 theo video, dùng danh sách cố định `data/split_info.json`.
- Mỗi khung: 2 tay × 21 điểm × 3 tọa độ; tay vắng có tọa độ và cờ bằng 0.
- Nội suy tuyến tính các khoảng mất tay nằm giữa hai lần phát hiện. Đầu/cuối
  không nội suy được giữ nguyên 0. Sau nội suy bật cờ hiện diện của tay đó.
- Biểu diễn: raw, norm_loc, norm_zoom, bones, distances, all.
- StandardScaler fit trên toàn bộ khung train, áp dụng cho validation và test.
- Cửa sổ stride 1, nhãn khung cuối; mọi khung phải có ít nhất một tay theo cờ
  hiện diện sau xử lý. Tập cửa sổ phụ thuộc độ dài và lựa chọn nội suy.
- Adam lr=0,001, batch=256, 100 epoch, dropout=0,2, cross-entropy không trọng số;
  không weight decay hoặc scheduler. Chọn checkpoint theo validation macro-F1.

| Preset | Đặc trưng | Nội suy | T | Tham số kiến trúc |
|---|---|---|---:|---|
| lstm | raw | Có | 30 | hidden=64, layers=2 |
| gru | norm_zoom | Không | 48 | hidden=128, layers=2 |
| cnn | norm_loc | Có | 48 | filters=64, kernel=3, layers=2, pooling=avg |

## Các giả định cần công bố

Khi dùng cache WiLoR có `coordinate_source=joints_3d_model` trong manifest, bộ đọc
tự chọn `single_observed_hand`: chỉ nội suy tay thiếu ở khung có đúng 1 tay quan sát
thật và đủ hai mốc trước/sau; khung 0 tay giữ trống. Cấu hình train/grid ghi chính
sách này và dùng run ID riêng cho lượt có nội suy. Cache MediaPipe tiếp tục dùng
quy trình baseline mô tả ở trên. Xem [hướng dẫn WiLoR](../integrations/wilor/CNN_CACHE.md).

1. Danh sách chia video của tác giả không được công bố; cách chia hiện tại có
   thể khác tác giả. Năm seed đang dùng thay đổi huấn luyện, giữ nguyên chia tập.
2. MediaPipe dùng Tasks HandLandmarker, chế độ VIDEO, ngưỡng 0,5, tối đa 2 tay.
   Khi hai detection cùng nhãn Left/Right, detection có điểm cao giữ nhãn,
   detection còn lại chuyển sang ô tay đối diện. Đây là lựa chọn triển khai.
3. CNN dùng 2 lớp và adaptive average pooling theo phần mô tả. Bảng kiến trúc
   còn ghi lựa chọn 3 lớp và max pooling. Có thể khảo sát riêng bằng
   `--cnn-layers 2 3` khi chạy lưới hoặc `--pooling max` khi train.
4. Bộ lọc cửa sổ dùng cờ hiện diện sau nội suy. Cờ nội suy không được ghép vào
   đầu vào baseline; `--flags-as-features` là tùy chọn cho thử nghiệm riêng.
5. norm_zoom chia max trị tuyệt đối theo từng tay ở từng khung.
6. Sáu biểu diễn được chọn để dựng lưới 96 cấu hình mỗi kiến trúc. `all` ghép
   norm_loc + bones + distances, tổng 276 chiều. Đây là cách diễn giải lưới.
7. Không khẳng định tiêu chí chọn cấu hình tốt nhất của tác giả khi bài báo chưa
   mô tả đủ. `summarize.py` in cả bảng chọn theo validation và theo test để
   đối chiếu; không dùng bảng chọn theo test làm bằng chứng cải tiến.
8. Các lựa chọn không nêu rõ gồm cross-entropy không trọng số, không scheduler,
   không weight decay. Vì có các giả định này, chưa coi là tái lập chính xác.

## Tệp mỗi lượt chạy

`config.json`, `history.json`, `done.json`, `best_model.pt`, `probs_val.npz`,
`probs_test.npz`. Tệp xác suất chứa softmax, nhãn, tên video và chỉ số khung cuối.
Giữ bộ tệp này làm bằng chứng baseline cho nghiên cứu tiếp theo.
