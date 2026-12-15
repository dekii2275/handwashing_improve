# Kiểm tra suy luận WiLoR — 15/12/2026

Đã chạy suy luận thật với mã WiLoR chính thức tại commit
`fcb911312a38fa8badd30d9656a167485d61b8f9`, hai trọng số đã xác minh SHA-256
và tệp MANO do người dùng cung cấp. Mã upstream không bị chỉnh sửa.

## Môi trường và cách chạy

- Python 3.10.11 portable, môi trường `.venv-wilor/` độc lập với baseline.
- PyTorch 2.6.0+cu124, torchvision 0.21.0+cu124, NumPy 1.23.5,
  pytorch-lightning 2.0.9, ultralytics 8.1.34, smplx 0.1.28, chumpy 0.70.
- RTX 3050 Laptop 6 GB; model đầy đủ, FP32, batch 1, không dùng `--fast`,
  không `torch.compile` và không bỏ block backbone.
- Chỉ xuất khớp và overlay 2D. Tắt khởi tạo mesh renderer bằng
  `init_renderer=False`; MANO vẫn được sử dụng trong forward gốc của WiLoR.
- Dùng `torch.load(mmap=True)` và `load_state_dict(assign=True)` để giảm
  sao chép checkpoint ở RAM. Kiểm tra không có key thiếu hoặc thừa khi nạp.
- Detector cũ cần `dill`, chưa được upstream liệt kê. Chỉ cho phép pickle đầy
  đủ trong lúc nạp đúng checkpoint detector đã kiểm tra hash, để tương thích
  với mặc định `weights_only` mới của PyTorch 2.6. Không bật auto-install.
- Danh sách phiên bản đầy đủ: `requirements-lock.txt`; các dependency chính:
  `requirements-inference.txt`.

## Ảnh mẫu của tác giả

```powershell
.\run_wilor.bat integrations/wilor/infer.py --input third_party/WiLoR/demo_img/test1.jpg --out results_wilor/smoke_image
```

Ảnh trả về hai detection, một Left và một Right, mỗi detection có 21 khớp 3D
hữu hạn và tọa độ 2D chiếu lên ảnh. Điểm detector lần lượt khoảng 0,701 và 0,742.
Ảnh overlay đã được kiểm tra trực quan; không có ground truth khớp để tính
sai số định lượng.

- Nạp model và xác minh tài nguyên: 28,34 giây ở lần chạy ảnh.
- Lượt suy luận ảnh đầu: 7,00 giây, gồm chi phí khởi động lần đầu.
- Đỉnh bộ nhớ tensor GPU được PyTorch ghi nhận: 2.687,30 MiB (~2,62 GiB).

Đầu ra: `results_wilor/smoke_image/predictions.json` và `frame_000000.jpg`.

## Video rửa tay METC

Video `2021-08-10_13-44-44-54-3.mp4`, thuộc tập validation đang cố định.
Lấy 8 khung từ vị trí 16, cách nhau 32 khung. Không dùng tập test để chọn mẫu.

```powershell
.\run_wilor.bat integrations/wilor/infer.py --input data/raw/Interface_number_3/Videos/2021-08-10_13-44-44-54-3.mp4 --out results_wilor/smoke_video --frames 8 --stride 32 --start-frame 16
```

| Khung | Số detection tay | Suy luận (giây) |
|---:|---:|---:|
| 16 | 1 | 3,491 |
| 48 | 2 | 0,259 |
| 80 | 2 | 0,244 |
| 112 | 2 | 0,258 |
| 144 | 2 | 0,286 |
| 176 | 2 | 0,249 |
| 208 | 2 | 0,238 |
| 240 | 3 | 0,345 |

Trên 7 khung sau lượt đầu, trung bình 0,268 giây/khung, trung vị 0,258 giây.
Nghịch đảo thời gian trung bình khoảng 3,73 khung/giây; đây là phép thử lấy
mẫu ngắn, không phải benchmark tốc độ video liên tục. Nạp model ở lượt video
mất 15,65 giây. Đỉnh bộ nhớ tensor GPU: 2.687,30 MiB.

Đầu ra: `results_wilor/smoke_video/predictions.json`, 8 ảnh overlay và
`contact_sheet.jpg`.

## Quan sát và phạm vi kết luận

- 6/8 khung có hai detection; một khung có một detection. Số detection không
  tự nó xác định số tay thật hoặc độ chính xác tư thế.
- Khung 240 có một detection Left điểm 0,308 và một Right điểm 0,580 gần như
  cùng bbox trên một tay. Đây là detection trùng/nhầm phía, đã giữ nguyên
  trong JSON và overlay, không tự lọc để làm đẹp kết quả.
- Một số bàn tay bị cắt ở rìa ảnh; các khớp được suy ra có thể nằm ngoài ảnh.
- Chưa có tracking theo thời gian, chọn hai slot Left/Right ổn định, chuyển
  hệ tọa độ sang cache baseline hoặc huấn luyện lại CNN.
- Phép thử xác nhận WiLoR chạy được trên máy và xuất skeleton thật. Chưa đủ
  để kết luận chất lượng landmark hoặc Macro-F1 cao hơn MediaPipe.

Baseline MediaPipe và 15 kết quả huấn luyện ban đầu được giữ nguyên.
