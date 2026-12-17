# Cache WiLoR cho CNN

Đây là bước chuẩn bị dữ liệu, giữ kiến trúc CNN và dùng quy tắc nội suy riêng cho WiLoR.
Chạy thử ba video trước khi quyết định trích xuất đủ 212 video hoặc huấn luyện.

## Quy ước khớp và tọa độ

WiLoR upstream ghép 16 khớp MANO với 5 đầu ngón và áp dụng:

```text
mano_to_openpose = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
```

Kết quả đã theo thứ tự cổ tay (0), ngón cái (1–4), trỏ (5–8), giữa (9–12),
áp út (13–16), út (17–20). Không sắp xếp lại lần nữa. Exporter kiểm tra mã
upstream; khi nạp model còn kiểm tra buffer joint map và thứ tự vertex đầu ngón
`[744, 320, 443, 554, 671]`.

`infer.predict()` đã phục hồi dấu X cho tay trái sau khi model nhận ảnh crop lật.
Cache chép `joints_3d_model` sang float32, không lật thêm, không cộng camera translation,
không thay đổi thang đo. Đây là tọa độ trong hệ model MANO, không phải đo đạc 3D
thực tế đã hiệu chuẩn và không đồng nhất với XYZ chuẩn hóa ảnh của MediaPipe.

Chuẩn hóa vị trí vẫn thực hiện trong `reproduction.data.norm_loc`: trừ cổ tay
của từng tay ở từng khung. Giữ cả tọa độ trước chuẩn hóa trong cache để kiểm tra
nguồn và dùng các biểu diễn đặc trưng khác khi cần.

## Định dạng mỗi video

| Khóa NPZ | Shape / dtype | Ý nghĩa |
|---|---|---|
| `coords` | `(N, 126)` float32 | Left rồi Right, mỗi tay 21 × XYZ |
| `presence` | `(N, 2)` uint8 | Detection thật sau lọc; 0 nếu vắng |
| `confidence` | `(N, 2)` float32 | Điểm detector, 0 nếu vắng |
| `labels` | `(N,)` int64 | Nhãn gốc Annotator_1, 0–6 |
| `fps` | scalar float32 | FPS thực tế của video |
| `source_indices` | `(N, 2)` int32 | ID detection gốc, bắt đầu từ 0; vắng là -1 |
| `frame_index` | `(N,)` int64 | Đủ khung liên tiếp, bắt đầu từ 0 |
| `frame_sha256` | `(N,)` S64 | Hash pixel BGR đầu vào suy luận |
| `keypoints_2d_pixels` | `(N, 2, 21, 2)` float32 | Dùng đối chiếu ảnh và phép chiếu |
| `bbox_xyxy` | `(N, 2, 4)` float32 | Bbox nguồn, 0 nếu vắng |
| `camera_translation_estimated` | `(N, 2, 3)` float32 | Chỉ để kiểm tra phép chiếu |
| `raw_count`, `filter_applied` | `(N,)` int32 / uint8 | Số detection gốc và trạng thái lọc |
| `inference_seconds` | `(N,)` float64 | Thời gian suy luận từng khung; không gồm nạp model |
| `joint_names`, `slot_order`, `image_size_wh` | metadata | Tên khớp, thứ tự tay, kích thước ảnh |

Bộ lọc v4 chạy trước khi đóng gói. Mỗi nhãn Left/Right chỉ giữ confidence cao nhất;
khung ban đầu >2 detection dùng thêm lọc hình học như v4. `hands.side` gốc quyết định
ô tay; metadata `slot_side` của tracker không sửa ô trong cache. Tạo tracker mới cho
mỗi video. Tay vắng có toàn bộ tọa độ/confidence 0, không sao chép hoặc dự đoán bù.

Không nội suy hoặc làm mượt trong cache. `presence` luôn giữ quan sát thật.
Các quyết định loại detection nằm ở `<stem>.audit.json`. Manifest ghi cấu hình,
hash mã/weights/MANO/split/nguồn/cache và thống kê từng video.
Các file NPZ chỉ lưu ở máy, theo quy tắc Git hiện tại; cần sao chép cache hoặc
chạy lại lệnh trích xuất khi chuyển máy.

## Chạy pilot

Ba video chọn trước khi xem kết quả WiLoR mới:

- Train góc 1: `2021-06-30_12-44-02-9-1`, tỷ lệ MediaPipe có đầu ra ở trung vị của góc này.
- Train góc 3: `2021-06-30_09-50-42-13`, chọn cùng quy tắc trung vị.
- Validation góc 2: `2021-08-12_13-45-31-66-2`, ca khó đã kiểm tra từ trước.

Không lấy video test vào pilot. Danh sách train/validation gốc được giữ nguyên.
Lựa chọn pilot nhằm kiểm tra kỹ thuật qua nhiều góc quay, chưa đại diện toàn bộ METC.

```powershell
.\run_wilor.bat -m integrations.wilor.export_cache --stems 2021-08-12_13-45-31-66-2 2021-06-30_09-50-42-13 2021-06-30_12-44-02-9-1 --saved-run results_wilor/comparison_hard_validation/wilor.json --out data/landmarks_wilor_pilot
```

Video validation tái dùng kết quả đầy đủ đã lưu, kiểm tra lại hash video và pixel
từng khung khi giải mã. Hai video train suy luận mới, nạp model một lần cho cả lượt.
Đọc video liên tiếp, giữ mọi khung, không seek lấy mẫu. Sai số lượng video/nhãn,
khung giải mã thiếu/thừa hoặc landmark không hợp lệ sẽ dừng, không cắt âm thầm.

Chạy lại cùng lệnh để bỏ qua video đã hoàn tất sau khi xác minh settings và hash
nguồn/cache. Nếu đổi code hoặc cấu hình, chọn thư mục đầu ra mới. Không ghi đè cache
MediaPipe. Thời gian xuất cache gồm giải mã, lọc và ghi dữ liệu; thời gian suy luận
được đo riêng bằng CUDA synchronization. Video tái dùng giữ thời gian suy luận cũ.

## Quy tắc nội suy WiLoR hiện tại

| Số tay quan sát thật trong khung | Xử lý |
|---|---|
| 0 | Giữ trống cả hai ô, tọa độ/cờ hiện diện bằng 0 |
| 1 | Chỉ bù ô còn thiếu nếu có hai mốc quan sát thật trước và sau của tay đó |
| 2 | Giữ nguyên |

Điều kiện dựa trên `presence` gốc, không dùng kết quả nội suy của tay này để cho
phép bù tay kia. `reproduction.data.impute(..., policy="single_observed_hand")`
thực hiện quy tắc này; `load_dataset` tự chọn nó khi nhận manifest WiLoR.
Lệnh train/grid ghi chính sách vào cấu hình và thêm hậu tố vào run ID khi có nội suy.
Mặc định trực tiếp của `impute` và cache MediaPipe vẫn dùng `baseline` để giữ khả
năng tái lập các kết quả cũ. Chưa đặt giới hạn khoảng cách hai mốc; các khung 0 tay
nằm giữa hai mốc luôn được giữ trống.

Cache vẫn là quan sát thật. Với bộ lọc cửa sổ hiện tại (mọi khung phải có ít nhất
một tay), số cửa sổ sau nội suy WiLoR bằng số cửa sổ không nội suy; chỉ đặc trưng
tay còn thiếu trong các cửa sổ đó được bổ sung.

## Kiểm tra trước khi train

```powershell
.\run_python.bat -m pytest integrations/wilor/tests reproduction/tests -q
.\run_python.bat -m integrations.wilor.audit_cache --cache data/landmarks_wilor_pilot --out results_wilor/cnn_cache_single_hand
```

Chọn thư mục báo cáo mới nếu đã tồn tại. Audit thực hiện:

- Đối chiếu hash video, nhãn, cache và pixel của tất cả khung; kiểm tra shape/dtype,
  giá trị hữu hạn, tay vắng, thứ tự khung và nhãn khung gốc.
- Kiểm tra cổ tay về 0 sau `norm_loc`; chiếu lại 3D với camera ước lượng để đối
  chiếu 2D, phát hiện sự không nhất quán về trục hoặc việc lật/cộng tọa độ nhầm.
- Tính số cửa sổ 48 khung, stride 1, nhãn khung cuối, không nội suy/quy tắc 1 tay/baseline cũ;
  ghi số lượt tay/khung nội suy và khoảng nội suy dài nhất cho từng tay.
- Dùng trực tiếp `reproduction.data.load_dataset` với pilot split lấy từ phân chia
  gốc; kiểm tra scaler fit trên riêng hai video train, không dùng validation/test.
- Đưa một batch `(4, 48, 126)` qua CNN baseline, kiểm tra đầu ra `(4, 7)` hữu hạn;
  không cập nhật trọng số hoặc đánh giá accuracy của model chưa huấn luyện.
- Xuất sáu ảnh đánh số khớp mỗi video ở các thời điểm cách đều trong khoảng nhãn WHO.
- Đánh dấu cặp khung nghi đổi nhãn khi ghép chéo tâm lòng bàn tay gần hơn ghép
  theo nhãn rõ rệt; lưu ảnh trước/sau để rà. Không dùng heuristic này sửa cache.

Kết quả hiện tại: [báo cáo pilot](../../results_wilor/cnn_cache_single_hand/REPORT.md),
[ảnh kiểm tra](../../results_wilor/cnn_cache_single_hand/index.html).

Kiểm tra gán đúng ô theo nhãn detector không xác nhận nhãn giải phẫu đúng: WiLoR
vẫn có thể gán hai tay thật cùng nhãn, đổi nhãn theo thời gian hoặc suy ra khớp sai.
Các ảnh giúp rà trực quan; chưa có ground truth để xác nhận danh tính và sai số khớp.

Nội suy baseline cũ được giữ làm đối chiếu. Tập cửa sổ của hai extractor có thể
khác nhau; báo cáo sau này cần đánh giá trên cùng cửa sổ và kèm mức bao phủ.

## Xem trực quan một khoảng nội suy dài

```powershell
.\run_wilor.bat -m integrations.wilor.visualize_imputation --cache data/landmarks_wilor_pilot --stem 2021-06-30_12-44-02-9-1 --out results_wilor/imputation_single_hand
```

Xuất video toàn bộ trước/sau, đoạn cận cảnh khoảng dài nhất (kèm hai giây ngữ
cảnh mỗi bên), ảnh mốc và trang phát chậm/tiến từng khung. Cam nét đứt là nội suy,
xanh dương/xanh lá là detection thật. Đầu ra dùng đúng `reproduction.data.impute`
trên tọa độ 3D; camera translation chỉ được nội suy bổ sung để chiếu lên ảnh minh
họa, không đưa vào đặc trưng CNN. Tọa độ 3D gốc/nội suy và sau trừ cổ tay được lưu
trong `cnn_coordinate_trace.json`. Cache quan sát thật không bị sửa.

Xem [video theo quy tắc 1 tay](../../results_wilor/imputation_single_hand/index.html).
Đoạn cận cảnh vẫn xét khoảng thiếu ban đầu dài nhất để đối chiếu với bản cũ;
bảng thống kê ghi các đoạn liên tiếp thực sự được bù theo quy tắc mới.
