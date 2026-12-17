"""Verify every fixed-split WiLoR cache before training, without fitting a model."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from integrations.wilor.audit_cache import cache_statistics
from integrations.wilor.export_cache import atomic_json, validate_cache
from reproduction.common import LANDMARK_DIR, SPLIT_FILE, load_split, sha256_file, video_paths


def audit(cache, out, verify_pixels=True):
    import cv2

    cache, out = Path(cache), Path(out)
    manifest_path = cache / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    split = load_split()
    records = [(part, r) for part in ("train", "val", "test") for r in split[part]]
    expected = {r["video_stem"] for _, r in records}
    if set(manifest["videos"]) != expected:
        raise ValueError("Expected a complete cache for exactly the fixed 212-video split")
    if manifest["settings"]["split_sha256"] != sha256_file(SPLIT_FILE):
        raise ValueError("Fixed split changed after extraction")
    if manifest["settings"]["coordinate_source"] != "joints_3d_model":
        raise ValueError("Expected observed-only WiLoR model coordinates")
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for index, (part, record) in enumerate(records, 1):
        stem = record["video_stem"]
        meta = manifest["videos"][stem]
        path = cache / f"{stem}.npz"
        video, annotation = video_paths(record)
        for source, digest in (
            (path, meta["landmarks_sha256"]),
            (video, meta["video_sha256"]),
            (annotation, meta["annotation_sha256"]),
            (cache / f"{stem}.audit.json", meta["audit_sha256"]),
        ):
            if sha256_file(source) != digest:
                raise ValueError(f"{stem}: checksum differs: {source.name}")
        labels = np.asarray(
            [int(r["code"]) for r in json.loads(annotation.read_text(encoding="utf-8"))["labels"]],
            dtype=np.int64,
        )
        with np.load(path, allow_pickle=False) as arrays:
            validate_cache(arrays, labels)
            n = len(labels)
            for field, shape in (
                ("keypoints_2d_pixels", (n, 2, 21, 2)),
                ("bbox_xyxy", (n, 2, 4)),
                ("camera_translation_estimated", (n, 2, 3)),
                ("raw_count", (n,)),
                ("filter_applied", (n,)),
                ("frame_sha256", (n,)),
            ):
                if arrays[field].shape != shape:
                    raise ValueError(f"{stem}: bad shape for {field}")
            if arrays["slot_order"].tolist() != ["Left", "Right"]:
                raise ValueError(f"{stem}: reversed cache slot order")
            if np.any(arrays["source_indices"] >= arrays["raw_count"][:, None]):
                raise ValueError(f"{stem}: invalid original source index")
            stats = cache_statistics(arrays)
            if stats["windows_no_imputation"] != stats["windows_with_imputation"]:
                raise ValueError("Single-hand interpolation changed the valid window set")
            observed = arrays["presence"].astype(bool)
            xyz = arrays["coords"].reshape(n, 2, 21, 3).astype(float)
            xyz += arrays["camera_translation_estimated"][:, :, None, :]
            xyz = xyz[observed]
            size = arrays["image_size_wh"]
            xy = (
                xyz[:, :, :2]
                / xyz[:, :, 2:3]
                * manifest["settings"]["projection_focal_ratio"]
                * max(size)
                + size / 2
            )
            errors = np.linalg.norm(xy - arrays["keypoints_2d_pixels"][observed], axis=-1)
            max_error = float(np.max(errors, initial=0))
            if not np.isfinite(errors).all() or max_error > 0.25:
                raise ValueError(f"{stem}: inconsistent 3D/2D projection")
            if verify_pixels:
                capture = cv2.VideoCapture(str(video))
                try:
                    for frame_index in range(n):
                        ok, image = capture.read()
                        if (
                            not ok
                            or hashlib.sha256(image.tobytes()).hexdigest().encode()
                            != arrays["frame_sha256"][frame_index]
                        ):
                            raise ValueError(f"{stem}: pixel hash mismatch at {frame_index}")
                    if capture.read()[0]:
                        raise ValueError(f"{stem}: unexpected extra video frames")
                finally:
                    capture.release()
            with np.load(LANDMARK_DIR / f"{stem}.npz", allow_pickle=False) as baseline:
                np.testing.assert_array_equal(baseline["labels"], labels)
            results.append(
                {
                    "stem": stem,
                    "split": part,
                    **stats,
                    "projection_max_error_pixels": max_error,
                    "pixels_verified": n if verify_pixels else 0,
                }
            )
        print(f"AUDIT {index}/{len(records)} {stem}: {n} frames OK", flush=True)
    summary = {
        "complete": True,
        "imputation_policy": "single_observed_hand",
        "manifest_sha256": sha256_file(manifest_path),
        "split_sha256": sha256_file(SPLIT_FILE),
        "verified_pixels": verify_pixels,
        "videos": results,
        "by_split": {
            part: {
                "videos": sum(r["split"] == part for r in results),
                "frames": sum(r["frames"] for r in results if r["split"] == part),
                "windows": sum(r["windows_with_imputation"] for r in results if r["split"] == part),
                "imputed_hand_frames": sum(
                    r["imputed_hand_frames"] for r in results if r["split"] == part
                ),
                "empty_frames_kept": sum(
                    r["zero_observed_frames_preserved"] for r in results if r["split"] == part
                ),
            }
            for part in ("train", "val", "test")
        },
    }
    atomic_json(out / "summary.json", summary)
    with (out / "videos.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["video", "split", "frames", "windows", "imputed_hand_frames", "empty_frames_kept"]
        )
        writer.writerows(
            [
                r["stem"],
                r["split"],
                r["frames"],
                r["windows_with_imputation"],
                r["imputed_hand_frames"],
                r["zero_observed_frames_preserved"],
            ]
            for r in results
        )
    rows = "\n".join(
        f"| {part} | {s['videos']} | {s['frames']} | {s['windows']} | {s['empty_frames_kept']} |"
        for part, s in summary["by_split"].items()
    )
    (out / "REPORT.md").write_text(
        "# Kiểm tra toàn bộ cache WiLoR\n\n"
        "Đã kiểm tra hash nguồn/cache, nhãn, số khung, tọa độ và phép chiếu 3D/2D. "
        "Nội suy chỉ bù tay thiếu trong khung có một tay quan sát; mọi khung 0 tay giữ trống.\n\n"
        "| Tập | Video | Khung | Cửa sổ 48 khung | Khung 0 tay giữ nguyên |\n|---|---:|---:|---:|---:|\n"
        + rows
        + "\n\nĐây là kiểm tra dữ liệu, không đo độ chính xác khớp hoặc tối ưu cấu hình theo test.\n",
        encoding="utf-8",
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    audit(args.cache, args.out)
