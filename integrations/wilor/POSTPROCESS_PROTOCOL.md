# Giao thức: hậu xử lý chuỗi thời gian trên xác suất `wilor__baseline`

Ngày khóa: 17/12/2026. Áp dụng lên đầu ra xác suất (`probs_val.npz`, `probs_test.npz`)
của 5 seed `wilor__baseline` đã huấn luyện ở notebook 03 (`policy-grid-results.zip`),
không huấn luyện lại mô hình và không thay đổi độ phủ cửa sổ.

Mã đánh giá đọc file này và ghi SHA-256 vào mọi tệp kết quả; sửa file nghĩa là đổi
giao thức và phải ghi rõ trong báo cáo.

## Câu hỏi

1. Hậu xử lý chuỗi thời gian **chỉ nhìn quá khứ (Online / Causal)** có cải thiện
   Macro-F1 trên tập test chung `U` so với dự đoán khung đơn `wilor__baseline` không?
2. Hậu xử lý **toàn video (Offline / Non-causal)** có cải thiện Macro-F1 so với dự đoán
   khung đơn và so với nhánh Online không?

## Dữ liệu và quy tắc bất biến

- **Nguồn xác suất**: 5 seed (`42, 100, 2026, 7, 1234`) của ô `wilor__baseline` trong
  `policy-grid-results.zip` (cấu hình CNN bài báo, `norm_loc`, `T = 48`, nội suy `baseline`).
- **Tập chung `U`**: giống hệt `POLICY_PROTOCOL.md` — 21.034 cửa sổ validation và
  42.138 cửa sổ test (`t >= 47`, nhãn 0–6). Khung không được `wilor__baseline` phủ
  giữ nguyên trạng thái bỏ trống (`ABSTAIN`, tính là sai dưới quy tắc Nghiêm), nên
  độ phủ không đổi (98,1% val, 99,4% test).
- **Ranh giới video và khoảng hở**: mọi bộ lọc chạy độc lập trên từng đoạn khung liên
  tiếp (`frame[k] == frame[k-1] + 1`) trong cùng một video; không lọc tràn qua video
  khác hoặc qua khoảng khung không phủ.
- **Ma trận chuyển trạng thái thực nghiệm (`A_train`)**: ước lượng duy nhất từ nhãn
  khung của 148 video tập train (`data/landmarks_repro`), có làm mượt Laplace (+1)
  theo từng hàng; tuyệt đối không dùng nhãn val/test.

## Không gian ứng viên (khóa trước)

### Nhánh 1 — Online / Causal (không nhìn tương lai)

| Phương pháp | Lưới siêu tham số |
|---|---|
| `ema` | $\alpha \in \{0{,}05;\ 0{,}08;\ 0{,}10;\ 0{,}15;\ 0{,}20;\ 0{,}30;\ 0{,}50\}$ |
| `causal_ma` | $W \in \{5,\ 9,\ 15,\ 25,\ 35,\ 48\}$ khung |
| `causal_hmm_sticky` | $p_{\text{stay}} \in \{0{,}90;\ 0{,}95;\ 0{,}98;\ 0{,}99;\ 0{,}995\}$ |
| `causal_hmm_train` | trọng số chuyển trạng thái $\lambda \in \{0{,}5;\ 1{,}0;\ 2{,}0\}$ với $A_{\text{train}}$ |

### Nhánh 2 — Offline / Non-causal (được nhìn toàn đoạn video)

| Phương pháp | Lưới siêu tham số |
|---|---|
| `centered_ma` | $W \in \{9,\ 15,\ 25,\ 35,\ 49,\ 65,\ 81\}$ khung |
| `majority_vote` | $W \in \{9,\ 15,\ 25,\ 35,\ 49,\ 65\}$ khung (bỏ phiếu đa số đối xứng trên nhãn `argmax`, hòa giữ nhãn gốc) |
| `ema_bidir` | $\alpha \in \{0{,}05;\ 0{,}08;\ 0{,}10;\ 0{,}15;\ 0{,}20;\ 0{,}30\}$ |
| `viterbi_sticky` | $p_{\text{stay}} \in \{0{,}90;\ 0{,}95;\ 0{,}98;\ 0{,}99;\ 0{,}995;\ 0{,}998\}$ |
| `viterbi_train` | trọng số chuyển trạng thái $\lambda \in \{0{,}5;\ 1{,}0;\ 2{,}0;\ 3{,}0;\ 5{,}0\}$ với $A_{\text{train}}$ |

## Chọn cấu hình (chỉ dùng validation)

- Chấm toàn bộ lưới ứng viên trên `probs_val.npz` (tập `U` validation, quy tắc Nghiêm).
- Chọn `best_online` (cao nhất trong nhánh Online) và `best_offline` (cao nhất trong
  nhánh Offline) theo **Macro-F1 Nghiêm trung bình 5 seed trên validation** (hòa thì
  chọn Accuracy cao hơn).
- Ghi `selection.json` **trước** khi tính bất kỳ chỉ số nào trên test.

## So sánh khẳng định trên test

Đánh giá trên `U` test (42.138 cửa sổ, quy tắc Nghiêm), CI95 bootstrap theo video
(43 video test, 10.000 lần, seed 2026, gộp 5 seed giống `POLICY_PROTOCOL.md`):

| Mã | So sánh (B − A) | Quy tắc |
|---|---|---|
| P1 | `best_online` − `raw` (`wilor__baseline` gốc) | Nghiêm |
| P2 | `best_offline` − `raw` (`wilor__baseline` gốc) | Nghiêm |
| P3 | `best_offline` − `best_online` | Nghiêm |

**Ủng hộ** khi: chênh lệch test > 0, CI95 test không chứa 0, và chênh lệch validation
cùng dấu. Ngoài ra báo cáo mô tả: F1 từng lớp (0–6), tỉ lệ chuyển nhãn giả (flicker /
số lần đổi nhãn mỗi video), quy tắc Dự phòng MediaPipe-baseline, và ensemble 5 seed.

## Giới hạn đã biết

- Tập test đã được quan sát ở notebook 02 và 03; đây là bước cải tiến hậu xử lý tiếp
  theo trên cùng cách chia video.
- Hậu xử lý không sửa được các đoạn mô hình dự đoán sai kéo dài cả động tác, nhưng
  giảm mạnh lỗi nhấp nháy khung đơn và ranh giới chuyển động.
