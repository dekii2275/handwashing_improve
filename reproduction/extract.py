"""Bước 1 - Trích xuất landmark MediaPipe Hands cho toàn bộ 212 video METC (Mục 3.2 bài báo).

Mỗi khung hình lưu: 126 tọa độ (trái | phải), cờ có tay cho từng tay, điểm tin cậy,
nhãn chuyển động. Tay không phát hiện được: cờ = 0, tọa độ = 0 (đúng như bài báo mô tả).

Cách dùng (trên máy có video):
    python -m reproduction.extract --workers 4
    python -m reproduction.extract --limit 2          # thử nhanh 2 video

Hai lựa chọn không được bài báo mô tả, đặt mặc định theo cách dùng MediaPipe thông thường:
  --mode video   : bật theo dõi (tracking) giữa các khung, như "real-time hand tracking"
                   trong bài báo. Dùng --mode image để chạy độc lập từng khung như cache cũ.
  sửa trùng tay  : khi MediaPipe gán cả hai tay cùng là "Left" (hoặc "Right"), code cũ
                   ghi đè và làm mất một tay. Ở đây tay có điểm handedness cao hơn giữ nhãn,
                   tay còn lại sang ô đối diện. Tắt bằng --no-handedness-fix.
"""

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reproduction.common import (  # noqa: E402
    HAND_DIM,
    LANDMARK_DIR,
    MODEL_ASSET,
    NOMINAL_FPS,
    RAW_DIM,
    load_split,
    sha256_file,
    video_paths,
)


def assign_hands(detections, fix_collisions=True):
    """detections: list of (label 'Left'/'Right', score, flat63). Trả về coords, presence, conf, collision."""
    coords = np.zeros(RAW_DIM, np.float32)
    presence = np.zeros(2, np.uint8)
    conf = np.zeros(2, np.float32)
    slot_of = {"Left": 0, "Right": 1}
    collision = len(detections) == 2 and detections[0][0] == detections[1][0]
    order = sorted(detections, key=lambda d: -d[1])  # điểm cao trước
    for label, score, flat in order:
        slot = slot_of[label]
        if presence[slot]:
            if not fix_collisions:
                # hành vi cũ: tay sau ghi đè tay trước
                pass
            else:
                slot = 1 - slot
                if presence[slot]:
                    continue
        coords[slot * HAND_DIM : (slot + 1) * HAND_DIM] = flat
        presence[slot] = 1
        conf[slot] = score
    return coords, presence, conf, collision


def extract_video(record, out_dir: str, mode: str, min_conf: float, fix: bool):
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    video, annotation = video_paths(record)
    if not video.is_file() or not annotation.is_file():
        raise FileNotFoundError(f"Thiếu video hoặc nhãn: {record['video_stem']}")
    labels_json = json.loads(annotation.read_text(encoding="utf-8"))["labels"]
    labels = np.array([int(x["code"]) for x in labels_json], np.int64)

    running = vision.RunningMode.VIDEO if mode == "video" else vision.RunningMode.IMAGE
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_ASSET)),
        running_mode=running,
        num_hands=2,
        min_hand_detection_confidence=min_conf,
        min_hand_presence_confidence=min_conf,
        min_tracking_confidence=min_conf,
    )
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or NOMINAL_FPS
    reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    rows_c, rows_p, rows_s = [], [], []
    collisions = 0
    with vision.HandLandmarker.create_from_options(options) as det:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            img = mp.Image(
                image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            )
            if mode == "video":
                res = det.detect_for_video(img, int(round(i * 1000.0 / fps)))
            else:
                res = det.detect(img)
            dets = []
            for lms, hd in zip(res.hand_landmarks or [], res.handedness or []):
                flat = np.array([[p.x, p.y, p.z] for p in lms], np.float32).ravel()
                dets.append((hd[0].category_name, float(hd[0].score), flat))
            c, p, s, col = assign_hands(dets, fix)
            collisions += int(col)
            rows_c.append(c)
            rows_p.append(p)
            rows_s.append(s)
            i += 1
    cap.release()

    n = min(len(rows_c), len(labels))
    coords = np.stack(rows_c[:n]) if n else np.zeros((0, RAW_DIM), np.float32)
    presence = np.stack(rows_p[:n]) if n else np.zeros((0, 2), np.uint8)
    conf = np.stack(rows_s[:n]) if n else np.zeros((0, 2), np.float32)
    out = Path(out_dir) / f"{record['video_stem']}.npz"
    np.savez_compressed(
        out,
        coords=coords,
        presence=presence,
        confidence=conf,
        labels=labels[:n],
        fps=np.float32(fps),
    )
    return {
        "stem": record["video_stem"],
        "location": record["location"],
        "decoded_frames": len(rows_c),
        "reported_frames": reported,
        "annotation_frames": int(len(labels)),
        "saved_frames": int(n),
        "fps": float(fps),
        "rate_at_least_one_hand": float(presence.any(1).mean()) if n else 0.0,
        "rate_two_hands": float(presence.all(1).mean()) if n else 0.0,
        "handedness_collisions": collisions,
        "video_sha256": sha256_file(video),
        "annotation_sha256": sha256_file(annotation),
        "landmarks_sha256": sha256_file(out),
    }


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", type=Path, default=LANDMARK_DIR)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--mode", choices=["video", "image"], default="video")
    ap.add_argument("--min-conf", type=float, default=0.5)
    ap.add_argument("--no-handedness-fix", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="chỉ xử lý N video đầu (thử nhanh)")
    ap.add_argument("--force", action="store_true", help="trích xuất lại kể cả khi đã có")
    args = ap.parse_args()

    import mediapipe as mp

    args.out.mkdir(parents=True, exist_ok=True)
    settings = {
        "mediapipe_version": mp.__version__,
        "model_asset_sha256": sha256_file(MODEL_ASSET),
        "mode": args.mode,
        "min_conf": args.min_conf,
        "handedness_fix": not args.no_handedness_fix,
    }
    manifest_path = args.out / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    )
    if manifest.get("settings") not in (None, settings):
        if not args.force:
            raise SystemExit(
                f"Cache {args.out} được tạo với cấu hình khác:\n{manifest['settings']}\n"
                "Dùng --force hoặc --out khác để không trộn hai cấu hình."
            )
        manifest = {}
    manifest["settings"] = settings
    videos = manifest.setdefault("videos", {})

    split = load_split()
    records = [r for p in ("train", "val", "test") for r in split[p]]
    if args.limit:
        records = records[: args.limit]
    todo = [
        r
        for r in records
        if args.force
        or r["video_stem"] not in videos
        or not (args.out / f"{r['video_stem']}.npz").exists()
    ]
    print(f"{len(records) - len(todo)} video đã có, cần trích xuất {len(todo)}", flush=True)

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(
                extract_video,
                r,
                str(args.out),
                args.mode,
                args.min_conf,
                not args.no_handedness_fix,
            ): r
            for r in todo
        }
        for k, fut in enumerate(as_completed(futs), 1):
            item = fut.result()
            videos[item["stem"]] = item
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            warn = (
                ""
                if item["decoded_frames"] == item["annotation_frames"]
                else "  [!] số khung video != số nhãn"
            )
            print(
                f"[{k}/{len(todo)}] {item['stem']}: {item['saved_frames']} khung, "
                f">=1 tay {item['rate_at_least_one_hand']:.2f}, 2 tay {item['rate_two_hands']:.2f}, "
                f"trùng tay {item['handedness_collisions']} ({time.time() - t0:.0f}s){warn}",
                flush=True,
            )

    sel = [videos[r["video_stem"]] for r in records if r["video_stem"] in videos]
    frames = sum(v["saved_frames"] for v in sel)
    if frames:
        one = sum(v["rate_at_least_one_hand"] * v["saved_frames"] for v in sel) / frames
        two = sum(v["rate_two_hands"] * v["saved_frames"] for v in sel) / frames
        mism = [v["stem"] for v in sel if v["decoded_frames"] != v["annotation_frames"]]
        print(
            f"\nTổng {len(sel)} video, {frames} khung; >=1 tay {one:.3f}; 2 tay {two:.3f}; "
            f"lệch số khung: {len(mism)} video"
        )


if __name__ == "__main__":
    main()
