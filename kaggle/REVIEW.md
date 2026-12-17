# Rà soát chuyển từ laptop sang Kaggle

## Trạng thái lúc dừng máy cá nhân

Lượt kiểm thử 56 ca và train thử 3 epoch trên hai video train/một validation đã
kết thúc trước khi đổi yêu cầu. Chưa khởi chạy trích xuất toàn bộ 212 video.
Không khởi chạy thêm suy luận hoặc huấn luyện trên laptop khi chuẩn bị gói này.

## Các điểm đã sửa/đóng gói

| Phát hiện | Cách xử lý trong gói Kaggle |
|---|---|
| Bộ điều phối local dùng `.venv-wilor/python.exe`, đường dẫn Windows | Notebook gọi subprocess bằng Python Linux riêng, không gọi pipeline Windows |
| Kernel Kaggle có thể khác Python/NumPy cũ của WiLoR | Virtualenv Python 3.10 trong `/tmp`, pin Torch/torchvision/NumPy/chumpy |
| Cài requirements lên kernel có thể xung đột thư viện có sẵn | Mọi model chạy trong subprocess venv; kernel chỉ dùng stdlib và hiển thị |
| Trích xuất 221.923 khung có thể dài hơn một phiên | 4 phần cân bằng theo số khung, ngân sách thời gian và checkpoint từng video |
| `/kaggle/working` là output, Input là nguồn đọc | Mã/env/weights/MANO ở scratch; chỉ cache và kết quả vào working |
| MANO được cung cấp riêng, không được gộp mặc định | Không có PKL trong bốn ZIP; bắt buộc mount riêng và kiểm tra hash |
| Copy cả repo sẽ thiếu submodule hoặc lẫn model/env/cache riêng | Gói mã theo allowlist, kèm source WiLoR và mean params đã pin; giữ license gốc |
| Tái dùng cache có thể nhầm phiên bản/mô hình hoặc trộn kết quả | Kiểm tra toàn bộ định nghĩa extractor và SHA; trùng video khác hash bị chặn |
| 3 cache pilot được tạo trên Windows | Mặc định trích cả 212 trên Kaggle; tùy chọn reuse ghi rõ nguồn gốc |
| Kernel bị ngắt giữa video/seed | Cache từng video, ZIP nguyên tử; phần dở được giữ riêng; seed hoàn tất được reuse |
| Hash manifest phụ thuộc thứ tự merge hoặc tên dataset | Manifest merge được chuẩn hóa thứ tự, không chứa đường dẫn mount vào định nghĩa |
| Khôi phục checkpoint train bằng cache/code khác | ZIP train chứa hash manifest cache và mã model/tiền xử lý/train |
| Train thử vô tình đọc test | Train thử chỉ tạo train/validation datasets, không ghi `probs_test.npz` |
| Train từ cache thiếu | Gộp đúng 212 và audit cùng hash manifest là điều kiện bắt buộc trước train |
| Nội suy khung không có tay gây skeleton giả | Giữ quy tắc đã duyệt: chỉ bù ô thiếu khi khung gốc có đúng một tay |
| Chỉ so F1 trên các tập cửa sổ khác nhau | Báo thêm giao cửa sổ theo video/khung cuối và kiểm tra nhãn bằng nhau |
| Xác suất baseline đã lưu float16 có thể ảnh hưởng argmax | Tính lại dự đoán FP32 từ checkpoint baseline gốc |

| Gói cũ chỉ dùng GPU 0; T4 x2 bỏ phí một GPU | Mỗi GPU chạy `WORKERS_PER_GPU` tiến trình độc lập qua `CUDA_VISIBLE_DEVICES`; cả 4 phần chạy trong một phiên |
| Nhiều phần chạy nối tiếp trên một slot có thể vượt giới hạn phiên | Hạn chót chung `--deadline-unix` tính từ đầu phiên, dùng cho mọi tiến trình |
| Khởi động đồng thời có thể tranh RAM/đĩa và file cấu hình ultralytics | Các tiến trình khởi động lệch nhau 20 giây |
| Train song song nhiều seed cùng ghi một ZIP checkpoint | ZIP chỉ gồm seed đã có `done.json`, ghi dưới `flock`, hash tính trên đúng byte được ghi; scaler ghi nguyên tử |

## Dữ liệu đi kèm

- 212 video và nhãn Annotator_1 đúng danh sách chia 148/21/43; không tải hoặc chia lại.
- Cache MediaPipe đủ 212 video, manifest và 5 checkpoint CNN baseline.
- Ba cache WiLoR pilot giữ làm nguồn tham khảo/tái dùng tùy chọn.
- Hai weights WiLoR công khai đã kiểm tra hash; không có MANO trong ZIP.
- Source WiLoR upstream nguyên trạng, mã adapter ngoài upstream, requirements Linux.

## Những điều chưa được khẳng định

- Chưa đo tốc độ thực khi chạy 2 tiến trình/T4 (CPU Kaggle có 4 lõi); ô kiểm tra in ms/khung, có thể hạ `WORKERS_PER_GPU` về 1.
- Chưa xác nhận thực thi GPU thành công trong phiên Kaggle cụ thể của bạn. Probe CUDA,
  kiểm tra một video và smoke train là các cổng thực thi trong notebook.
- GPU, driver và image Kaggle có thể thay đổi; không cam kết thời gian từ laptop áp dụng trên Kaggle.
- Cùng 21 khớp không có nghĩa WiLoR XYZ bằng hệ tọa độ MediaPipe. Kết quả là so sánh
  hai pipeline hoàn chỉnh, không cô lập riêng chất lượng extractor.
- Nhãn Left/Right và hình học ngón tay vẫn có thể sai. Không có ground truth khớp
  để tính độ chính xác skeleton; không đổi ngưỡng hoặc chính sách theo test.
- Gói này chưa tự đăng nhập, upload hay tạo dataset/notebook trên tài khoản Kaggle.

## Nguồn kiểm tra nền tảng

- [Kaggle Notebooks: giới hạn phiên, outputs, Save & Run All](https://www.kaggle.com/docs/notebooks)
- [Kaggle Datasets: upload ZIP và quyền chia sẻ](https://www.kaggle.com/docs/datasets)
- [Image Python chính thức của Kaggle](https://github.com/Kaggle/docker-python/blob/main/Dockerfile.tmpl)
- [uv: cài Python phiên bản riêng](https://docs.astral.sh/uv/guides/install-python/)

Xem `BUILD_MANIFEST.json` để kiểm tra kích thước và hash các gói; xem README để chạy.
