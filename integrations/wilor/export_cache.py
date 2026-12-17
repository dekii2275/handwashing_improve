"""Export complete videos to observed-only WiLoR caches for reproduction.data.

Use --stems to explicitly select pilot videos. Models load once, only if needed.
Completed videos resume after checking settings and source/output SHA-256.
"""

import argparse
import ast
import hashlib
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from integrations.wilor.hand_filter import SIDES, FilterConfig, TwoHandFilter
from reproduction.common import LANDMARK_DIR, ROOT, SPLIT_FILE, load_split, sha256_file, video_paths

MANO_MAP = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
JOINT_NAMES = ["wrist"] + [
    f"{finger}_{joint}"
    for finger in ("thumb", "index", "middle", "ring", "pinky")
    for joint in ("base", "middle", "distal", "tip")
]
CONTRACT = {
    "schema_version": 1,
    "slot_order": list(SIDES),
    "joint_order": JOINT_NAMES,
    "coordinate_source": "joints_3d_model",
    "coordinate_units": "MANO model units; not calibrated scene coordinates",
    "left_x_reflection": "already restored by infer.predict; never reflect again",
    "camera_translation_added": False,
    "wrist_centered_in_cache": False,
    "normalization": "reproduction.data.norm_loc subtracts joint 0 downstream",
    "interpolation": False,
    "smoothing": False,
    "presence": "real retained detections, indexed by original detector side",
    "selection_policy": "highest_confidence_per_side_then_geometry_on_overflow",
}


def read_json(path):
    return Path(path).read_text(encoding="utf-8")


def atomic_json(path, value):
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    temporary.replace(path)


def verify_joint_order():
    """Confirm upstream already maps MANO to wrist + five 4-joint finger chains."""
    source = ROOT / "third_party/WiLoR/wilor/models/mano_wrapper.py"
    tree = ast.parse(read_json(source))
    maps = [
        ast.literal_eval(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "mano_to_openpose" for t in node.targets)
    ]
    if maps != [MANO_MAP]:
        raise ValueError("Upstream MANO joint order changed; review the coordinate contract")
    return sha256_file(source)


def pack_frame(result):
    """Use hands.side, never temporal slot_side; preserve 3D values until float32 cast."""
    packed = {
        "coords": np.zeros((2, 21, 3), np.float32),
        "presence": np.zeros(2, np.uint8),
        "confidence": np.zeros(2, np.float32),
        "keypoints_2d_pixels": np.zeros((2, 21, 2), np.float32),
        "bbox_xyxy": np.zeros((2, 4), np.float32),
        "camera_translation_estimated": np.zeros((2, 3), np.float32),
        "source_indices": np.full(2, -1, np.int32),
    }
    if len(result["hands"]) != len(result["source_indices"]):
        raise ValueError("Selected detections and source indices differ in length")
    if len(set(result["source_indices"])) != len(result["source_indices"]):
        raise ValueError("A source detection cannot fill both hand slots")
    for hand, source in zip(result["hands"], result["source_indices"]):
        slot = SIDES.index(hand["side"])
        if packed["presence"][slot] or source < 0:
            raise ValueError("Expected at most one valid original source per detector side")
        for field, original in (
            ("coords", "joints_3d_model"),
            ("keypoints_2d_pixels", "keypoints_2d_pixels"),
            ("bbox_xyxy", "bbox_xyxy"),
            ("camera_translation_estimated", "camera_translation_estimated"),
        ):
            value = np.asarray(hand[original], dtype=np.float32)
            if value.shape != packed[field][slot].shape or not np.isfinite(value).all():
                raise ValueError(f"Invalid shape or nonfinite values in {original}")
            packed[field][slot] = value
        score = float(hand["detector_score"])
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid detector confidence")
        packed["confidence"][slot] = score
        packed["presence"][slot] = 1
        packed["source_indices"][slot] = source
    packed["coords"] = packed["coords"].reshape(126)
    return packed


def validate_cache(arrays, labels=None):
    """Validate the training contract without allowing pickle objects."""
    n = len(arrays["coords"])
    for field, shape, dtype in (
        ("coords", (n, 126), np.float32),
        ("presence", (n, 2), np.uint8),
        ("confidence", (n, 2), np.float32),
        ("labels", (n,), np.int64),
        ("source_indices", (n, 2), np.int32),
    ):
        value = arrays[field]
        if value.shape != shape or value.dtype != dtype or not np.isfinite(value).all():
            raise ValueError(f"Invalid cached {field}")
    if n == 0 or not np.isin(arrays["presence"], [0, 1]).all():
        raise ValueError("Empty cache or invalid presence flags")
    missing = arrays["presence"] == 0
    if (
        np.any(arrays["coords"].reshape(n, 2, 21, 3)[missing] != 0)
        or np.any(arrays["confidence"][missing] != 0)
        or np.any(arrays["source_indices"][missing] != -1)
        or np.any(arrays["source_indices"][~missing] < 0)
        or np.any((arrays["confidence"] < 0) | (arrays["confidence"] > 1))
    ):
        raise ValueError("Presence, coordinates, confidence and source IDs are inconsistent")
    if not np.isin(arrays["labels"], np.arange(7)).all():
        raise ValueError("Expected unmodified frame labels in 0..6")
    if labels is not None and not np.array_equal(arrays["labels"], labels):
        raise ValueError("Cache labels differ from source annotations")
    if arrays["frame_index"].tolist() != list(range(n)):
        raise ValueError("Cache lost or reordered source frames")
    if not math.isfinite(float(arrays["fps"])) or float(arrays["fps"]) <= 0:
        raise ValueError("Invalid cached FPS")
    both = arrays["presence"].all(axis=1)
    if np.any(arrays["source_indices"][both, 0] == arrays["source_indices"][both, 1]):
        raise ValueError("A source detection fills both hand slots")


def export_video(record, part, out, predict, saved=None):
    import cv2

    stem = record["video_stem"]
    video, annotation = video_paths(record)
    labels = np.asarray(
        [int(r["code"]) for r in json.loads(read_json(annotation))["labels"]], dtype=np.int64
    )
    video_hash = sha256_file(video)
    baseline = json.loads(read_json(LANDMARK_DIR / "manifest.json"))["videos"][stem]
    if (
        video_hash != baseline["video_sha256"]
        or sha256_file(annotation) != baseline["annotation_sha256"]
    ):
        raise ValueError(f"{stem}: source video/annotations differ from baseline")
    if saved is not None:
        if saved["data"]["video_sha256"] != video_hash:
            raise ValueError("Saved inference refers to a different video")
        if [r["frame"] for r in saved["data"]["frames"]] != list(range(len(labels))):
            raise ValueError("Saved inference must contain every annotated frame")
    capture = cv2.VideoCapture(str(video))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    reported = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if not math.isfinite(fps) or fps <= 0 or reported != len(labels):
        capture.release()
        raise ValueError(f"{stem}: FPS or video/annotation frame count mismatch")
    tracker = TwoHandFilter(fps)
    rows, hashes, times, raw_counts, filtered, rejections = [], [], [], [], [], []
    started = time.perf_counter()
    try:
        for index in range(len(labels)):
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"{stem}: decode failure at frame {index}")
            image_size_wh = [frame.shape[1], frame.shape[0]]
            pixel_hash = hashlib.sha256(frame.tobytes()).hexdigest()
            if saved is not None:
                if pixel_hash != saved["data"]["frame_sha256"][index]:
                    raise ValueError(f"{stem}: frame pixels differ from saved inference")
                source = saved["data"]["frames"][index]
                hands, elapsed = source["hands"], source["inference_seconds"]
            else:
                hands, elapsed = predict(frame)
            result = tracker.update(index, hands)
            if result["hands"] != [hands[i] for i in result["source_indices"]]:
                raise ValueError("Filter modified source detections")
            rows.append(pack_frame(result))
            hashes.append(pixel_hash)
            times.append(elapsed)
            raw_counts.append(len(hands))
            filtered.append(result["filter_applied"])
            if result["rejected"]:
                rejections.append({"frame": index, "rejected": result["rejected"]})
            if (index + 1) % 100 == 0 or index + 1 == len(labels):
                print(f"{stem}: {index + 1}/{len(labels)} frames", flush=True)
        if capture.read()[0]:
            raise ValueError(f"{stem}: extra video frames beyond annotations")
    finally:
        capture.release()
    arrays = {key: np.stack([row[key] for row in rows]) for key in rows[0]}
    arrays.update(
        labels=labels,
        fps=np.float32(fps),
        frame_index=np.arange(len(labels), dtype=np.int64),
        frame_sha256=np.asarray(hashes, dtype="S64"),
        raw_count=np.asarray(raw_counts, dtype=np.int32),
        filter_applied=np.asarray(filtered, dtype=np.uint8),
        inference_seconds=np.asarray(times, dtype=np.float64),
        joint_names=np.asarray(JOINT_NAMES),
        slot_order=np.asarray(SIDES),
        image_size_wh=np.asarray(image_size_wh, dtype=np.int32),
    )
    validate_cache(arrays, labels)
    cache = out / f"{stem}.npz"
    temporary = cache.with_name(cache.name + ".part")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    with np.load(temporary, allow_pickle=False) as loaded:
        validate_cache(loaded, labels)
    temporary.replace(cache)
    audit_path = out / f"{stem}.audit.json"
    atomic_json(audit_path, {"video_stem": stem, "rejections": rejections})
    observed = arrays["presence"].sum(axis=1)
    return {
        "stem": stem,
        "split": part,
        "location": record["location"],
        "frames": len(labels),
        "annotation_frames": len(labels),
        "fps": fps,
        "video_sha256": video_hash,
        "annotation_sha256": sha256_file(annotation),
        "landmarks_sha256": sha256_file(cache),
        "audit_sha256": sha256_file(audit_path),
        "input_pixel_hashes_verified": len(labels),
        "inference_source": str(saved["path"]) if saved else "fresh_gpu_inference",
        "saved_run_sha256": saved["sha256"] if saved else None,
        "export_wall_seconds": time.perf_counter() - started,
        "inference_seconds": float(np.sum(times)),
        "mean_inference_ms": 1000 * float(np.mean(times)),
        "raw_detections": int(np.sum(raw_counts)),
        "selected_detections": int(observed.sum()),
        "filtered_frames": int(np.sum(filtered)),
        "frames_by_detection_count": {str(i): int(np.sum(observed == i)) for i in range(3)},
        "at_least_one_pct": float(100 * np.mean(observed > 0)),
        "two_hands_pct": float(100 * np.mean(observed == 2)),
    }


def main():
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stems", nargs="+", required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "data/landmarks_wilor_pilot")
    parser.add_argument("--saved-run", type=Path, action="append", default=[])
    parser.add_argument("--threshold", type=float, default=0.3)
    args = parser.parse_args()
    if not 0 < args.threshold <= 1 or len(args.stems) != len(set(args.stems)):
        parser.error("Use a threshold in (0, 1] and unique video stems")
    if args.out.resolve() == LANDMARK_DIR.resolve():
        parser.error("WiLoR cache must be separate from the MediaPipe baseline")
    split = load_split()
    lookup = {r["video_stem"]: (part, r) for part in ("train", "val", "test") for r in split[part]}
    if any(stem not in lookup for stem in args.stems):
        parser.error("Every requested stem must exist in the fixed split")
    spec = json.loads(read_json(Path(__file__).with_name("upstream.json")))
    source = ROOT / spec["source_directory"]
    model_config_path = source / "pretrained_models/model_config.yaml"
    model_config = yaml.safe_load(read_json(model_config_path))
    settings = {
        **CONTRACT,
        "threshold": args.threshold,
        "filter": asdict(FilterConfig()),
        "split_sha256": sha256_file(SPLIT_FILE),
        "upstream_commit": spec["commit"],
        "weight_sha256": {k: v["sha256"] for k, v in spec["assets"].items()},
        "mano_sha256": sha256_file(source / spec["manual_asset"]["path"]),
        "joint_map_source_sha256": verify_joint_order(),
        "model_config_sha256": sha256_file(model_config_path),
        "projection_focal_ratio": model_config["EXTRA"]["FOCAL_LENGTH"]
        / model_config["MODEL"]["IMAGE_SIZE"],
        "code_sha256": {
            name: sha256_file(Path(__file__).with_name(name))
            for name in ("export_cache.py", "hand_filter.py", "infer.py")
        },
    }
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "manifest.json"
    manifest = (
        json.loads(read_json(manifest_path))
        if manifest_path.exists()
        else {"settings": settings, "videos": {}}
    )
    if manifest["settings"] != settings:
        raise ValueError("Cache settings/code changed; choose a new output directory")
    saved_runs = {}
    for path in args.saved_run:
        data = json.loads(read_json(path))
        if (
            data.get("method") != "WiLoR"
            or data.get("source_commit") != spec["commit"]
            or data.get("threshold") != args.threshold
            or data.get("mano_sha256") != settings["mano_sha256"]
            or data.get("interpolation") is not False
            or data.get("smoothing") is not False
        ):
            raise ValueError("Saved inference settings differ from this exporter")
        saved_runs[data["video_sha256"]] = {"path": path, "sha256": sha256_file(path), "data": data}
    model_state = None

    def predict(frame):
        nonlocal model_state
        from integrations.wilor import infer

        if model_state is None:
            if not infer.torch.cuda.is_available():
                raise RuntimeError("Fresh WiLoR extraction requires CUDA")
            infer.torch.set_num_threads(2)
            start = time.perf_counter()
            model_state = infer.load_models("cuda:0")
            model, _, _, _ = model_state
            if model.mano.joint_map.cpu().tolist() != MANO_MAP:
                raise ValueError("Loaded model joint map differs from the cache contract")
            if model.mano.extra_joints_idxs.cpu().tolist() != [744, 320, 443, 554, 671]:
                raise ValueError("Loaded model fingertip order differs from the cache contract")
            manifest["runtime"] = {
                "model_load_seconds": time.perf_counter() - start,
                "torch": infer.torch.__version__,
                "opencv": infer.cv2.__version__,
                "gpu": infer.torch.cuda.get_device_name(0),
                "precision": "FP32",
                "batch_size": 1,
            }
        model, cfg, detector, _ = model_state
        infer.torch.cuda.synchronize()
        start = time.perf_counter()
        hands = infer.predict(frame, model, cfg, detector, "cuda:0", args.threshold)
        infer.torch.cuda.synchronize()
        return hands, time.perf_counter() - start

    for stem in args.stems:
        part, record = lookup[stem]
        cache = args.out / f"{stem}.npz"
        if stem in manifest["videos"]:
            previous = manifest["videos"][stem]
            video, annotation = video_paths(record)
            if (
                sha256_file(cache) != previous["landmarks_sha256"]
                or sha256_file(video) != previous["video_sha256"]
                or sha256_file(annotation) != previous["annotation_sha256"]
                or sha256_file(args.out / f"{stem}.audit.json") != previous["audit_sha256"]
            ):
                raise ValueError(f"{stem}: changed source/cache; refusing to resume")
            with np.load(cache, allow_pickle=False) as arrays:
                validate_cache(arrays)
            print(f"{stem}: verified complete, skipping", flush=True)
            continue
        if cache.exists() or (args.out / f"{stem}.audit.json").exists():
            raise FileExistsError(f"Unregistered cache exists: {stem}; choose another output")
        saved = saved_runs.get(sha256_file(video_paths(record)[0]))
        manifest["videos"][stem] = export_video(record, part, args.out, predict, saved)
        atomic_json(manifest_path, manifest)
        print(json.dumps(manifest["videos"][stem], ensure_ascii=False), flush=True)
    print(f"Complete: {len(args.stems)} requested videos in {args.out}", flush=True)


if __name__ == "__main__":
    main()
