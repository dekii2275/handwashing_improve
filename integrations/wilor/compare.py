"""Compare MediaPipe and WiLoR on identical, losslessly decoded validation frames."""

import argparse
import hashlib
import html
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLBACKEND", "Agg")


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def prepare(out, stem):
    requested_stem = stem
    split = json.loads((ROOT / "data/split_info.json").read_text(encoding="utf-8"))
    manifest = json.loads((ROOT / "data/landmarks_repro/manifest.json").read_text("utf-8"))
    ranked = sorted(
        split["val"],
        key=lambda r: (
            manifest["videos"][r["video_stem"]]["rate_at_least_one_hand"],
            manifest["videos"][r["video_stem"]]["rate_two_hands"],
        ),
    )
    record = next((r for r in ranked if r["video_stem"] == stem), None) if stem else ranked[0]
    if record is None:
        raise ValueError("Requested video must belong to the fixed validation split")
    stem = record["video_stem"]
    cached = manifest["videos"][stem]
    video = ROOT / "data/raw" / record["location"] / "Videos" / record["filename"]
    annotation = ROOT / "data/raw" / record["location"] / "Annotations/Annotator_1" / f"{stem}.json"
    if digest(video) != cached["video_sha256"]:
        raise RuntimeError("Input video differs from baseline manifest")
    labels = [int(x["code"]) for x in json.loads(annotation.read_text("utf-8"))["labels"]]
    cache = ROOT / ".runtime" / f"{out.name}_{stem}_frames.npy"
    if out.exists() or cache.exists():
        raise FileExistsError("Choose a new output directory; existing results are preserved")
    out.mkdir(parents=True)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, first = cap.read()
    if not ok or fps <= 0 or count <= 0:
        raise RuntimeError("Could not read video metadata/first frame")
    height, width = first.shape[:2]
    cache.parent.mkdir(parents=True, exist_ok=True)
    frames = np.lib.format.open_memmap(
        cache, mode="w+", dtype=np.uint8, shape=(count, height, width, 3)
    )
    checksums = []
    frame = first
    try:
        for index in range(count):
            if index:
                ok, frame = cap.read()
            if not ok or frame.shape != first.shape:
                raise RuntimeError(f"Decode failure at frame {index}")
            frames[index] = frame
            checksums.append(hashlib.sha256(frame.tobytes()).hexdigest())
            if (index + 1) % 100 == 0:
                print(f"Decoded {index + 1}/{count}", flush=True)
        if cap.read()[0]:
            raise RuntimeError("Video has more frames than metadata reported")
        frames.flush()
    finally:
        cap.release()
    del frames
    if len(labels) != count:
        raise RuntimeError("Frame/annotation count mismatch")
    plan = {
        "video_stem": stem,
        "video": str(video.relative_to(ROOT)),
        "split": "val",
        "video_sha256": cached["video_sha256"],
        "selection_rule": (
            "User-selected validation video"
            if requested_stem
            else "Lowest cached MediaPipe >=1-hand coverage among 21 validation videos"
        ),
        "selection_cached_metrics": {
            k: cached[k]
            for k in ("rate_at_least_one_hand", "rate_two_hands", "handedness_collisions")
        },
        "frames_cache": str(cache.relative_to(ROOT)),
        "frames": count,
        "fps": fps,
        "width": width,
        "height": height,
        "labels": labels,
        "frame_sha256": checksums,
        "decoder_opencv": cv2.__version__,
        "ranking": [
            {
                "stem": r["video_stem"],
                "at_least_one_hand": manifest["videos"][r["video_stem"]]["rate_at_least_one_hand"],
            }
            for r in ranked
        ],
    }
    write_json(out / "plan.json", plan)
    print(f"Prepared {count} identical input frames: {out / 'plan.json'}", flush=True)


def inputs(plan_path):
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    frames = np.load(ROOT / plan["frames_cache"], mmap_mode="r")
    if frames.shape != (plan["frames"], plan["height"], plan["width"], 3):
        raise RuntimeError("Frame cache shape mismatch")
    return plan, frames


def get_frame(frames, plan, index):
    frame = frames[index].copy()
    if hashlib.sha256(frame.tobytes()).hexdigest() != plan["frame_sha256"][index]:
        raise RuntimeError(f"Frame cache integrity failure: {index}")
    return frame


def run_mediapipe(plan_path):
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    from reproduction.extract import assign_hands

    plan, frames = inputs(plan_path)
    output = plan_path.with_name("mediapipe.json")
    if output.exists():
        raise FileExistsError(output)
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(
            model_asset_path=str(ROOT / "data/hand_landmarker.task")
        ),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    records, cached_presence = [], []
    start = time.perf_counter()
    with vision.HandLandmarker.create_from_options(options) as detector:
        load_seconds = time.perf_counter() - start
        for index in range(plan["frames"]):
            frame = get_frame(frames, plan, index)
            tick = time.perf_counter()
            image = mp.Image(
                image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            )
            result = detector.detect_for_video(image, round(index * 1000 / plan["fps"]))
            detections = [
                (
                    hd[0].category_name,
                    float(hd[0].score),
                    np.array([[p.x, p.y, p.z] for p in points], np.float32).ravel(),
                )
                for points, hd in zip(result.hand_landmarks, result.handedness)
            ]
            coords, presence, scores, collision = assign_hands(detections, True)
            hands = []
            for slot, side in enumerate(("Left", "Right")):
                if not presence[slot]:
                    continue
                points = coords[slot * 63 : (slot + 1) * 63].reshape(21, 3)
                xy = points[:, :2] * np.array([plan["width"], plan["height"]])
                raw_side = next(d[0] for d in detections if np.array_equal(d[2], points.ravel()))
                hands.append(
                    {
                        "side": side,
                        "raw_side": raw_side,
                        "side_reassigned": raw_side != side,
                        "handedness_score": float(scores[slot]),
                        "landmarks_xyz_normalized": points.tolist(),
                        "keypoints_2d_pixels": xy.tolist(),
                    }
                )
            elapsed = time.perf_counter() - tick
            records.append(
                {
                    "frame": index,
                    "inference_seconds": elapsed,
                    "handedness_collision": bool(collision),
                    "hands": hands,
                }
            )
            cached_presence.append(presence.tolist())
            if (index + 1) % 100 == 0:
                print(f"MediaPipe {index + 1}/{plan['frames']}", flush=True)
    with np.load(ROOT / "data/landmarks_repro" / f"{plan['video_stem']}.npz") as baseline:
        agreement = float(np.mean(np.asarray(cached_presence) == baseline["presence"]))
    write_json(
        output,
        {
            "method": "MediaPipe Hands",
            "runtime": "CPU / VIDEO with tracking",
            "version": mp.__version__,
            "threshold": 0.5,
            "max_hands": 2,
            "handedness_fix": True,
            "interpolation": False,
            "smoothing": False,
            "model_load_seconds": load_seconds,
            "video_sha256": plan["video_sha256"],
            "frame_sha256": plan["frame_sha256"],
            "baseline_presence_agreement": agreement,
            "frames": records,
        },
    )
    print(f"Saved {output}; baseline presence agreement={agreement:.4f}", flush=True)


def run_wilor(plan_path):
    import torch

    from integrations.wilor.infer import SPEC, load_models, predict

    plan, frames = inputs(plan_path)
    output = plan_path.with_name("wilor.json")
    if output.exists():
        raise FileExistsError(output)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.set_num_threads(2)
    start = time.perf_counter()
    model, cfg, detector, mano_hash = load_models("cuda:0")
    load_seconds = time.perf_counter() - start
    torch.cuda.reset_peak_memory_stats()
    records = []
    for index in range(plan["frames"]):
        frame = get_frame(frames, plan, index)
        torch.cuda.synchronize()
        tick = time.perf_counter()
        hands = predict(frame, model, cfg, detector, "cuda:0", 0.3)
        torch.cuda.synchronize()
        records.append(
            {"frame": index, "inference_seconds": time.perf_counter() - tick, "hands": hands}
        )
        if (index + 1) % 25 == 0:
            print(f"WiLoR {index + 1}/{plan['frames']}; current hands={len(hands)}", flush=True)
    write_json(
        output,
        {
            "method": "WiLoR",
            "runtime": "GPU / independent frames / FP32 / batch 1",
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "source_commit": SPEC["commit"],
            "mano_sha256": mano_hash,
            "model_load_seconds": load_seconds,
            "threshold": 0.3,
            "max_hands": None,
            "tracking": False,
            "interpolation": False,
            "smoothing": False,
            "peak_gpu_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
            "video_sha256": plan["video_sha256"],
            "frame_sha256": plan["frame_sha256"],
            "frames": records,
        },
    )
    print(f"Saved {output}", flush=True)


def summarize(records, mask):
    selected = [r for r, keep in zip(records, mask) if keep]
    counts = np.array([len(r["hands"]) for r in selected])
    times = [r["inference_seconds"] for r in selected]
    return {
        "frames": len(selected),
        "zero_hands": int((counts == 0).sum()),
        "one_hand": int((counts == 1).sum()),
        "exactly_two_hands": int((counts == 2).sum()),
        "more_than_two": int((counts > 2).sum()),
        "at_least_one_pct": float(100 * np.mean(counts >= 1)),
        "at_least_two_pct": float(100 * np.mean(counts >= 2)),
        "mean_ms": 1000 * statistics.mean(times),
        "median_ms": 1000 * statistics.median(times),
    }


def draw_hands(frame, hands):
    from reproduction.data import HAND_BONES

    result = frame.copy()
    for hand in hands:
        color = (65, 190, 60) if hand["side"] == "Right" else (235, 110, 40)
        points = np.rint(hand["keypoints_2d_pixels"]).astype(int)
        for a, b in HAND_BONES:
            cv2.line(result, tuple(points[a]), tuple(points[b]), color, 2, cv2.LINE_AA)
        for point in points:
            cv2.circle(result, tuple(point), 3, color, -1, cv2.LINE_AA)
        location = (
            int(np.clip(points[0, 0], 0, frame.shape[1] - 80)),
            int(np.clip(points[0, 1] - 8, 20, frame.shape[0] - 5)),
        )
        text = hand["side"] + ("*" if hand.get("side_reassigned") else "")
        cv2.putText(result, text, location, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return result


def make_panel(frame, record, name, runtime, index, fps):
    image = draw_hands(frame, record["hands"])
    panel = cv2.copyMakeBorder(image, 94, 38, 0, 0, cv2.BORDER_CONSTANT, value=(248, 248, 248))
    cv2.putText(panel, name, (14, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (35, 35, 35), 2)
    cv2.putText(panel, runtime, (14, 53), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (65, 65, 65), 1)
    cv2.putText(
        panel,
        f"Frame {index} | {index / fps:.2f}s | hands={len(record['hands'])}",
        (14, 79),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (35, 35, 35),
        1,
    )
    cv2.putText(
        panel,
        "Left=blue | Right=green | raw landmarks; no imputation",
        (10, panel.shape[0] - 13),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (60, 60, 60),
        1,
    )
    return panel


def render(plan_path):
    import imageio_ffmpeg
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plan, frames = inputs(plan_path)
    out = plan_path.parent
    media, wilor = [
        json.loads((out / name).read_text("utf-8")) for name in ("mediapipe.json", "wilor.json")
    ]
    for run in (media, wilor):
        if (
            run["video_sha256"] != plan["video_sha256"]
            or run["frame_sha256"] != plan["frame_sha256"]
            or [r["frame"] for r in run["frames"]] != list(range(plan["frames"]))
        ):
            raise RuntimeError("Results were not computed on identical frames")
    all_mask = np.ones(plan["frames"], dtype=bool)
    active_mask = (np.asarray(plan["labels"]) >= 1) & (np.asarray(plan["labels"]) <= 6)
    summary = {
        "video_stem": plan["video_stem"],
        "split": "validation",
        "frames": plan["frames"],
        "fps": plan["fps"],
        "selection_rule": plan["selection_rule"],
        "identical_frame_hashes": True,
        "all_frames": {r["method"]: summarize(r["frames"], all_mask) for r in (media, wilor)},
        "who_labeled_frames": {
            r["method"]: summarize(r["frames"], active_mask) for r in (media, wilor)
        },
    }
    write_json(out / "summary.json", summary)
    video_path = out / "comparison.mp4"
    if video_path.exists():
        raise FileExistsError(video_path)
    width, height = plan["width"] * 2, plan["height"] + 132
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(plan["fps"]),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "21",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(video_path),
    ]
    encoder = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    active = np.flatnonzero(active_mask)
    examples = np.linspace(active[0], active[-1], 6, dtype=int)
    tiles = []
    for index in range(plan["frames"]):
        frame = get_frame(frames, plan, index)
        panels = [
            make_panel(frame, r["frames"][index], r["method"], r["runtime"], index, plan["fps"])
            for r in (media, wilor)
        ]
        combined = np.hstack(panels)
        encoder.stdin.write(combined.tobytes())
        if index in examples:
            cv2.imwrite(str(out / f"compare_{index:06d}.jpg"), combined)
            tiles.append(cv2.resize(combined, (640, height // 2)))
    encoder.stdin.close()
    error = encoder.stderr.read().decode(errors="replace")
    if encoder.wait() != 0:
        raise RuntimeError(error)
    sheet = np.vstack([np.hstack(tiles[i : i + 2]) for i in range(0, 6, 2)])
    cv2.imwrite(str(out / "contact_sheet.jpg"), sheet)
    plt.rcParams.update({"font.size": 11, "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(13, 3.5))
    seconds = np.arange(plan["frames"]) / plan["fps"]
    for run, color in ((media, "#2466b0"), (wilor, "#d56b22")):
        ax.plot(
            seconds,
            [len(r["hands"]) for r in run["frames"]],
            label=run["method"],
            color=color,
            lw=1.1,
            alpha=0.85,
        )
    ax.set(xlabel="Video time (seconds)", ylabel="Reported hands", title=plan["video_stem"])
    ax.legend(loc="upper left")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / "hand_count_timeline.png", dpi=180)
    plt.close(fig)
    table_rows = "".join(
        f"<tr><td>{html.escape(method)}</td><td>{s['zero_hands']}</td>"
        f"<td>{s['one_hand']}</td><td>{s['exactly_two_hands']}</td><td>{s['more_than_two']}</td>"
        f"<td>{s['at_least_one_pct']:.1f}%</td><td>{s['mean_ms']:.1f} ms</td></tr>"
        for method, s in summary["all_frames"].items()
    )
    page = f"""<!doctype html><html lang="vi"><meta charset="utf-8">
<title>MediaPipe / WiLoR — video khó</title><style>
body{{font:16px system-ui;background:#f4f6f8;color:#183047;margin:24px auto;max-width:1300px}}
video,img{{width:100%;background:white;border-radius:8px}} table{{border-collapse:collapse;width:100%;background:white}}
td,th{{padding:10px;border-bottom:1px solid #ddd;text-align:left}}button{{padding:8px 16px;margin:8px}}
p{{line-height:1.6}} a{{color:#175bb4}}
</style><h1>MediaPipe và WiLoR trên cùng video khó</h1><p>{html.escape(plan["video_stem"])}
 · validation · {plan["frames"]} khung · {plan["fps"]:g} FPS gốc.
Trái: MediaPipe CPU/VIDEO. Phải: WiLoR GPU/FP32. Xanh dương: tay trái; xanh lá: tay phải.</p>
<video id="v" src="comparison.mp4" controls preload="metadata" poster="contact_sheet.jpg"></video>
<div><button onclick="step(-1)">← 1 khung</button><button onclick="step(1)">1 khung →</button>
<button onclick="v.playbackRate=.25">0,25×</button><button onclick="v.playbackRate=1">1×</button></div>
<p>Video được dựng offline và phát theo tốc độ video gốc; đây không phải tốc độ suy luận thời gian thực.
Không nội suy hoặc làm mượt. Dấu * ở MediaPipe: sửa slot trái/phải khi hai detection trùng nhãn.</p>
<table><tr><th>Bộ trích xuất</th><th>0 tay</th><th>1 tay</th><th>2 tay</th><th>&gt;2 tay</th>
<th>Khung có ≥1 detection</th><th>TB suy luận/khung</th></tr>{table_rows}</table>
<p>Video được chọn vì MediaPipe mất dấu nhiều trong cache baseline, không phải mẫu đại diện ngẫu nhiên.
Số detection không phải độ chính xác khớp. Hai model dùng ngưỡng mặc định khác nhau và phần cứng khác nhau;
điểm handedness của MediaPipe không tương đương điểm detector WiLoR.</p>
<p><a href="summary.json">Thống kê JSON</a> · <a href="mediapipe.json">MediaPipe raw</a> ·
<a href="wilor.json">WiLoR raw</a> · <a href="comparison.mp4">Video H.264</a></p>
<img src="hand_count_timeline.png" alt="Số detection qua thời gian">
<h2>6 thời điểm cách đều trong khoảng có nhãn động tác WHO</h2>
<p>Các thời điểm được lấy theo thời gian, không chọn theo model nào thắng.</p>
<img src="contact_sheet.jpg" alt="Các khung so sánh">
<script>const v=document.getElementById('v');function step(n){{v.pause();v.currentTime=Math.max(0,v.currentTime+n/{plan["fps"]});}}</script>
</html>"""
    (out / "index.html").write_text(page, encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    print(f"Saved video, HTML viewer, contact sheet and timeline in {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare_parser = sub.add_parser("prepare")
    prepare_parser.add_argument("--out", type=Path, required=True)
    prepare_parser.add_argument("--stem")
    for name in ("mediapipe", "wilor", "render"):
        sub.add_parser(name).add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    if args.command == "prepare":
        prepare(args.out, args.stem)
    else:
        {"mediapipe": run_mediapipe, "wilor": run_wilor, "render": render}[args.command](args.plan)


if __name__ == "__main__":
    main()
