"""Audit a small WiLoR cache using the existing preprocessing and CNN forward pass.

Creates a pilot-only split, window statistics and six deterministic overlays per
video. Does not optimize a model, select thresholds, or edit the canonical split.
"""

import argparse
import hashlib
import html
import json
from pathlib import Path

import numpy as np

from integrations.wilor.export_cache import atomic_json, validate_cache, verify_joint_order
from reproduction.common import LANDMARK_DIR, load_split, sha256_file, video_paths
from reproduction.data import (
    HAND_BONES,
    WindowTensor,
    featurize,
    impute,
    load_dataset,
    window_starts,
)


def longest_run(mask):
    runs = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return int(np.max(np.flatnonzero(runs == -1) - np.flatnonzero(runs == 1), initial=0))


def identity_candidates(arrays):
    """Flag abrupt crossed palm matches for review, without claiming anatomical swaps."""
    both = arrays["presence"].all(axis=1)
    palm = arrays["keypoints_2d_pixels"][:, :, [0, 5, 9, 13, 17]].mean(axis=2)
    boxes = arrays["bbox_xyxy"]
    diagonals = np.linalg.norm(boxes[:, :, 2:] - boxes[:, :, :2], axis=2)
    candidates = []
    for i in range(1, len(both)):
        if not (both[i - 1] and both[i]):
            continue
        scale = max(1.0, float(diagonals[i - 1 : i + 1].mean()))
        direct = float(np.linalg.norm(palm[i] - palm[i - 1], axis=1).mean() / scale)
        crossed = float(np.linalg.norm(palm[i, ::-1] - palm[i - 1], axis=1).mean() / scale)
        if direct > 0.30 and crossed < 0.50 * direct:
            candidates.append({"frame": i, "direct_cost": direct, "crossed_cost": crossed})
    return candidates


def cache_statistics(arrays, window=48):
    coords, presence, labels = arrays["coords"], arrays["presence"], arrays["labels"]
    validate_cache(arrays)
    normalized = featurize(coords, presence, "norm_loc").reshape(-1, 2, 21, 3)
    if not np.isfinite(normalized).all() or np.any(normalized[:, :, 0] != 0):
        raise ValueError("Wrist centering failed")
    ci, pi, flags = impute(coords, presence, policy="single_observed_hand")
    _, baseline_presence, _ = impute(coords, presence, policy="baseline")
    empty = ~presence.any(axis=1)
    if np.any(pi[empty]) or np.any(ci[empty]) or np.any(flags[empty]):
        raise ValueError("Single-hand interpolation filled an originally empty frame")
    if np.any(flags.sum(axis=1) > 1) or np.any(presence.sum(axis=1)[flags.any(axis=1)] != 1):
        raise ValueError("Interpolation did not require exactly one original observed hand")
    if not np.array_equal(
        coords[presence.repeat(63, axis=1).astype(bool)],
        ci[presence.repeat(63, axis=1).astype(bool)],
    ):
        raise ValueError("Interpolation altered observed coordinates")
    camera = coords.reshape(-1, 2, 21, 3).astype(np.float64)
    camera += arrays["camera_translation_estimated"][:, :, None, :]
    camera = camera[presence.astype(bool)]
    return {
        "frames": len(labels),
        "shapes": {
            k: list(arrays[k].shape) for k in ("coords", "presence", "confidence", "labels")
        },
        "all_finite": True,
        "missing_hand_zero_verified": True,
        "wrist_centering_verified": True,
        "possible_side_swap_candidates": identity_candidates(arrays),
        "observed_hand_frames": int(presence.sum()),
        "imputation_policy": "single_observed_hand",
        "zero_observed_frames_preserved": int(empty.sum()),
        "fills_only_original_one_hand_frames": True,
        "windows_no_imputation": int(len(window_starts(presence, labels, window))),
        "windows_with_imputation": int(len(window_starts(pi, labels, window))),
        "windows_with_baseline_imputation": int(
            len(window_starts(baseline_presence, labels, window))
        ),
        "imputed_hand_frames": int(flags.sum()),
        "imputed_fraction_of_missing_hand_frames": float(
            flags.sum() / max(1, (presence == 0).sum())
        ),
        "longest_imputed_gap_frames": [longest_run(flags[:, slot]) for slot in range(2)],
        "longest_imputed_gap_seconds": [
            longest_run(flags[:, slot]) / float(arrays["fps"]) for slot in range(2)
        ],
        "all_observed_camera_depths_positive": bool(np.all(camera[:, :, 2] > 0)),
        "label_counts": {str(label): int(np.sum(labels == label)) for label in range(7)},
    }


def overlay(frame, arrays, index, stem):
    import cv2

    image = frame.copy()
    colors = [(225, 105, 30), (50, 175, 60)]
    for slot, side in enumerate(("Left", "Right")):
        if not arrays["presence"][index, slot]:
            continue
        points = np.rint(arrays["keypoints_2d_pixels"][index, slot]).astype(int)
        box = np.rint(arrays["bbox_xyxy"][index, slot]).astype(int)
        color = colors[slot]
        cv2.rectangle(image, tuple(box[:2]), tuple(box[2:]), color, 2)
        for a, b in HAND_BONES:
            cv2.line(image, tuple(points[a]), tuple(points[b]), color, 2, cv2.LINE_AA)
        for joint, point in enumerate(points):
            cv2.circle(image, tuple(point), 3, color, -1)
            for ink, thickness in (((255, 255, 255), 2), ((20, 20, 20), 1)):
                cv2.putText(
                    image,
                    str(joint),
                    tuple(point + [3, -3]),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.30,
                    ink,
                    thickness,
                    cv2.LINE_AA,
                )
        label = f"{side} #{arrays['source_indices'][index, slot] + 1} conf={arrays['confidence'][index, slot]:.3f}"
        cv2.putText(
            image,
            label,
            (8, 25 + 23 * slot),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            image, label, (8, 25 + 23 * slot), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA
        )
    header = np.full((66, image.shape[1], 3), 248, np.uint8)
    for row, text in enumerate(
        (
            stem,
            f"frame {index} | {index / float(arrays['fps']):.3f}s | label {arrays['labels'][index]} | observed {int(arrays['presence'][index].sum())}",
        )
    ):
        cv2.putText(
            header,
            text,
            (9, 24 + 25 * row),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (30, 30, 30),
            1,
            cv2.LINE_AA,
        )
    return np.vstack((header, image))


def review_images(record, arrays, out, extra_frames=()):
    import cv2

    stem = record["video_stem"]
    active = np.flatnonzero((arrays["labels"] >= 1) & (arrays["labels"] <= 6))
    lo, hi = (active[0], active[-1]) if len(active) else (0, len(arrays["labels"]) - 1)
    selected = np.unique(np.linspace(lo, hi, 6, dtype=int))
    capture = cv2.VideoCapture(str(video_paths(record)[0]))
    tiles = []
    try:
        for index in range(len(arrays["labels"])):
            ok, frame = capture.read()
            if (
                not ok
                or hashlib.sha256(frame.tobytes()).hexdigest().encode()
                != arrays["frame_sha256"][index]
            ):
                raise ValueError(f"{stem}: audit pixels do not match extraction at {index}")
            if index in selected or index in extra_frames:
                image = overlay(frame, arrays, index, stem)
                if not cv2.imwrite(str(out / f"{stem}_frame_{index:06d}.jpg"), image):
                    raise OSError("Could not save review frame")
                if index in selected:
                    tiles.append(image)
        if capture.read()[0]:
            raise ValueError("Audit video has extra frames")
    finally:
        capture.release()
    while len(tiles) < 6:
        tiles.append(np.full_like(tiles[0], 248))
    sheet = np.vstack([np.hstack(tiles[i : i + 2]) for i in range(0, 6, 2)])
    if not cv2.imwrite(str(out / f"{stem}_review.jpg"), sheet):
        raise OSError("Could not save review sheet")
    return selected.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new report directory; existing reports are preserved")
    args.out.mkdir(parents=True)
    manifest_path = args.cache / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if verify_joint_order() != manifest["settings"]["joint_map_source_sha256"]:
        raise ValueError("Upstream joint order source changed")
    canonical = load_split()
    pilot = {
        part: [r for r in canonical[part] if r["video_stem"] in manifest["videos"]]
        for part in ("train", "val", "test")
    }
    if not pilot["train"] or not pilot["val"]:
        raise ValueError("Loader audit requires at least one actual train and one validation video")
    atomic_json(args.out / "pilot_split.json", pilot)
    report = {"window_length": 48, "stride": 1, "cnn_input": "(batch, 48, 126)", "videos": {}}
    for part in ("train", "val", "test"):
        for record in pilot[part]:
            stem = record["video_stem"]
            meta = manifest["videos"][stem]
            path = args.cache / f"{stem}.npz"
            video, annotation = video_paths(record)
            if (
                sha256_file(path) != meta["landmarks_sha256"]
                or sha256_file(video) != meta["video_sha256"]
                or sha256_file(annotation) != meta["annotation_sha256"]
            ):
                raise ValueError(f"{stem}: cache or original source changed")
            with np.load(path, allow_pickle=False) as arrays:
                labels = np.array(
                    [
                        int(x["code"])
                        for x in json.loads(annotation.read_text(encoding="utf-8"))["labels"]
                    ],
                    dtype=np.int64,
                )
                validate_cache(arrays, labels)
                stats = cache_statistics(arrays)
                camera = (
                    arrays["coords"].reshape(-1, 2, 21, 3).astype(np.float64)
                    + arrays["camera_translation_estimated"][:, :, None, :]
                )
                observed = arrays["presence"].astype(bool)
                camera = camera[observed]
                size = arrays["image_size_wh"]
                projected = (
                    camera[:, :, :2]
                    / camera[:, :, 2:3]
                    * manifest["settings"]["projection_focal_ratio"]
                    * max(size)
                    + size / 2
                )
                errors = np.linalg.norm(
                    projected - arrays["keypoints_2d_pixels"][observed], axis=-1
                )
                stats["projection_max_error_pixels"] = float(np.max(errors, initial=0))
                if stats["projection_max_error_pixels"] > 0.25:
                    raise ValueError(f"{stem}: 3D axes and saved 2D projection are inconsistent")
                identity_frames = sorted(
                    {
                        frame
                        for candidate in stats["possible_side_swap_candidates"][:4]
                        for frame in (candidate["frame"] - 1, candidate["frame"])
                    }
                )
                stats["identity_review_frames"] = identity_frames
                stats["review_frames"] = review_images(record, arrays, args.out, identity_frames)
                with np.load(LANDMARK_DIR / f"{stem}.npz", allow_pickle=False) as baseline:
                    if not np.array_equal(baseline["labels"], arrays["labels"]):
                        raise ValueError("MediaPipe and WiLoR frame labels are not aligned")
                    bp = baseline["presence"]
                    _, bpi, _ = impute(baseline["coords"], bp)
                    stats["mediapipe"] = {
                        "at_least_one_pct": float(100 * np.mean(bp.any(axis=1))),
                        "windows_no_imputation": int(len(window_starts(bp, labels, 48))),
                        "windows_with_baseline_imputation": int(
                            len(window_starts(bpi, labels, 48))
                        ),
                    }
                report["videos"][stem] = {**meta, **stats}
    loader_checks = {}
    for use_imputation in (False, True):
        data, scaler = load_dataset(args.cache, pilot, "norm_loc", use_imputation)
        for part in data.values():
            if any(not np.isfinite(x).all() or x.shape[1] != 126 for x in part.frames):
                raise ValueError("Existing loader produced invalid standardized features")
        train_features = []
        for record in pilot["train"]:
            with np.load(args.cache / f"{record['video_stem']}.npz", allow_pickle=False) as arrays:
                coords, presence = arrays["coords"], arrays["presence"]
                if use_imputation:
                    coords, presence, _ = impute(coords, presence, policy="single_observed_hand")
                train_features.append(featurize(coords, presence, "norm_loc"))
        expected_mean = np.concatenate(train_features).astype(np.float64).mean(axis=0)
        np.testing.assert_allclose(scaler.mean_, expected_mean, atol=1e-10)
        windows = {}
        for part in ("train", "val"):
            windows[part] = sum(
                len(window_starts(p, y, 48)) for p, y in zip(data[part].presence, data[part].labels)
            )
        key = "with_imputation" if use_imputation else "without_imputation"
        loader_checks[key] = {"train_only_scaler_verified": True, "windows": windows}
        if use_imputation:
            import torch

            from reproduction.models import PaperCNN

            torch.manual_seed(42)
            model = PaperCNN(126, filters=64, kernel=3, layers=2, pooling="avg").eval()
            tensors = WindowTensor(data["train"], 48, "cpu")
            inputs, targets = next(tensors.batches(batch_size=4))
            with torch.no_grad():
                logits = model(inputs)
            if logits.shape != (len(inputs), 7) or not torch.isfinite(logits).all():
                raise ValueError("CNN forward compatibility check failed")
            loader_checks[key]["cnn_forward"] = {
                "input_shape": list(inputs.shape),
                "target_shape": list(targets.shape),
                "output_shape": list(logits.shape),
                "finite": True,
                "optimizer_steps": 0,
            }
    report.update(
        loader_checks=loader_checks,
        cache_manifest_sha256=sha256_file(manifest_path),
        canonical_split_modified=False,
        anatomical_identity_ground_truth_available=False,
        training_performed=False,
        imputation_policy="single_observed_hand",
    )
    atomic_json(args.out / "summary.json", report)
    rows = []
    for stem, r in report["videos"].items():
        rows.append(
            f"| {stem} | {r['split']} | {r['frames']} | {r['at_least_one_pct']:.2f}% | "
            f"{r['mediapipe']['at_least_one_pct']:.2f}% | {r['windows_no_imputation']} | "
            f"{r['windows_with_imputation']} | {r['windows_with_baseline_imputation']} | {r['imputed_hand_frames']} |"
        )
    text = """# Kiểm tra cache WiLoR trước huấn luyện CNN

Đã kiểm tra ba video pilot: hai train, một validation, thuộc ba góc quay.
Chọn hai video train có tỷ lệ MediaPipe có đầu ra ở trung vị của từng góc 1 và 3;
video validation là ca khó góc 2 đã phân tích. Không dùng kết quả WiLoR để chọn video.
Đây là kiểm tra kỹ thuật, chưa phải đánh giá đại diện toàn bộ dữ liệu.

## Hợp đồng dữ liệu

- `coords`: float32 `(N, 126)`, thứ tự Left rồi Right, mỗi tay 21 khớp XYZ.
- `presence`: uint8 `(N, 2)`, chỉ đánh dấu detection thật được giữ; tay thiếu có tọa độ/confidence 0.
- `confidence`: float32 `(N, 2)`; `labels`: int64 `(N,)`, giữ đúng nhãn khung gốc; `fps` lưu riêng.
- Thứ tự khớp: 0 cổ tay, 1–4 ngón cái, 5–8 trỏ, 9–12 giữa, 13–16 áp út, 17–20 út.
- Lưu `joints_3d_model`, không thêm camera translation, không lật X lần nữa, không nội suy/làm mượt.
- Tiền xử lý CNN dùng `norm_loc` trừ khớp 0; scaler chỉ fit video train.
- Ô Left/Right dựa nhãn detector gốc sau lọc v4, không lấy `slot_side` của tracking.
- Nội suy WiLoR: khung gốc có đúng 1 tay thì chỉ bù tay thiếu khi có đủ hai mốc;
  khung gốc 0 tay giữ trống, khung 2 tay giữ nguyên. Điều kiện dựa quan sát thật trước nội suy.

## Mức có đầu ra và cửa sổ CNN

T=48, stride=1, nhãn khung cuối; mỗi khung trong cửa sổ phải có ít nhất một tay sau xử lý.

| Video | Tập | Khung | WiLoR có ≥1 | MediaPipe có ≥1 | Cửa sổ không nội suy | Cửa sổ quy tắc 1 tay | Cửa sổ baseline cũ | Lượt tay/khung nội suy mới |
|---|---|---:|---:|---:|---:|---:|---:|---:|
""" + "\n".join(rows)
    text += """

## Kiểm tra đã thực hiện

Khớp hash video/nhãn/pixel từng khung; đọc lại NPZ với `allow_pickle=False`;
kiểm tra shape, dtype, NaN/Inf, thứ tự khung, nhãn, ô tay thiếu và tọa độ cổ tay sau `norm_loc`.
Chiếu lại 3D qua camera ước lượng để đối chiếu tọa độ 2D đã lưu, kiểm tra tính nhất quán trục.
Bộ đọc `reproduction.data.load_dataset` chạy được cả hai chế độ nội suy;
scaler được đối chiếu trực tiếp với trung bình trên riêng video train.
CNN hiện tại nhận batch `(4, 48, 126)` và trả logits hữu hạn `(4, 7)`; không chạy optimizer.

## Giới hạn và bước tiếp theo

Nhãn Left/Right vẫn có thể sai giải phẫu. Việc gán đúng ô theo nhãn detector không chứng minh
theo dõi đúng danh tính tay; các ảnh dưới đây hỗ trợ rà thủ công, chưa có ground truth khớp.
Đã rà thêm các cặp khung liên tiếp có hai tay: nếu ghép chéo tâm lòng bàn tay gần hơn
ghép theo nhãn một cách rõ rệt, ghi ứng viên nghi đổi nhãn trong `summary.json` và lưu
ảnh để kiểm tra. Đây là heuristic (tay giao nhau cũng có thể bị đánh dấu), không sửa cache.
Nội suy baseline nối mọi khoảng thiếu nằm giữa hai lần có tay, kể cả khoảng dài;
được giữ làm số liệu đối chiếu. WiLoR dùng quy tắc 1 tay: không tạo cửa sổ mới đi qua
khung 0 tay, chỉ bổ sung đặc trưng tay còn thiếu trong cửa sổ vốn đã hợp lệ.
Chưa giới hạn độ xa hai mốc quan sát; nếu khoảng chứa khung 0 tay, các khung đó vẫn giữ trống.
Chưa trích xuất 212 video, chưa huấn luyện CNN, chưa đánh giá độ chính xác động tác.

## Ảnh kiểm tra thứ tự khớp

Sáu thời điểm cách đều trong vùng có nhãn WHO, chọn trước khi xem kết quả model.
Xanh dương: Left; xanh lá: Right; các số 0–20 là chỉ số khớp trong cache.
"""
    for stem, stats in report["videos"].items():
        text += f"\n### {stem}\n\n![Ảnh kiểm tra {stem}]({stem}_review.jpg)\n"
        text += (
            f"\nỨng viên nghi đổi nhãn: {len(stats['possible_side_swap_candidates'])} cặp khung. "
        )
        text += (
            " · ".join(
                f"[Khung {i}]({stem}_frame_{i:06d}.jpg)" for i in stats["identity_review_frames"]
            )
            + "\n"
        )
    (args.out / "REPORT.md").write_text(text, encoding="utf-8")
    blocks = "".join(
        f"<h2>{html.escape(stem)}</h2><p>{r['frames']} khung · có ≥1 detection: {r['at_least_one_pct']:.2f}% · "
        f"cửa sổ 48 khung: {r['windows_no_imputation']} không nội suy / {r['windows_with_imputation']} nội suy khi có 1 tay</p>"
        f'<a href="{stem}_review.jpg"><img src="{stem}_review.jpg" alt="Kiểm tra 21 khớp và nhãn tay"></a>'
        for stem, r in report["videos"].items()
    )
    (args.out / "index.html").write_text(
        '<!doctype html><html lang="vi"><meta charset="utf-8"><title>WiLoR — kiểm tra cache CNN</title>'
        "<style>body{font:16px system-ui;max-width:1280px;margin:24px auto;padding:0 16px;line-height:1.6}"
        "img{width:100%}a{color:#1760a8}</style><h1>WiLoR: kiểm tra cache trước CNN</h1>"
        "<p>Ba video pilot, chưa huấn luyện. Đã kiểm tra nhãn/khung, tọa độ, ô tay, tiền xử lý và CNN forward. "
        "Ô tay theo nhãn detector; chưa có ground truth xác nhận danh tính giải phẫu.</p>"
        '<p><a href="REPORT.md">Báo cáo đầy đủ</a> · <a href="summary.json">Thống kê kiểm tra</a></p>'
        + blocks
        + "</html>",
        encoding="utf-8",
    )
    print(json.dumps(loader_checks, indent=2, ensure_ascii=False))
    print(f"Report: {args.out / 'REPORT.md'}")


if __name__ == "__main__":
    main()
