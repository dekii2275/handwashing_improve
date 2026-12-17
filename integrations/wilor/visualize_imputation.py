"""Render a saved WiLoR cache before/after the exact baseline 3D interpolation.

Interpolated camera translations are display-only, used to project filled joints
over RGB. The training cache and baseline preprocessing are never modified.
"""

import argparse
import hashlib
import html
import json
import subprocess
from pathlib import Path

import numpy as np

from integrations.wilor.export_cache import atomic_json, validate_cache
from reproduction.common import load_split, sha256_file, video_paths
from reproduction.data import HAND_BONES, impute, norm_loc


def gap_runs(flags, observed=None):
    gaps = []
    for slot in range(2):
        changes = np.diff(np.r_[0, flags[:, slot], 0].astype(int))
        for start, end in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
            left, right = int(start - 1), int(end)
            if observed is not None:
                left = int(np.flatnonzero(observed[:start, slot])[-1])
                right = int(end + np.flatnonzero(observed[end:, slot])[0])
            gaps.append(
                {
                    "slot": slot,
                    "side": ("Left", "Right")[slot],
                    "start": int(start),
                    "end": int(end - 1),
                    "frames": int(end - start),
                    "left_anchor": left,
                    "right_anchor": right,
                }
            )
    return sorted(gaps, key=lambda g: (-g["frames"], g["start"], g["slot"]))


def display_projection(arrays, coords, presence, flags, focal_ratio):
    """Preserve observed 2D exactly; project filled 3D with a display-only camera."""
    camera = arrays["camera_translation_estimated"].astype(np.float64, copy=True)
    for slot in range(2):
        valid = np.flatnonzero(arrays["presence"][:, slot])
        missing = np.flatnonzero(flags[:, slot])
        for axis in range(3):
            if len(missing):
                camera[missing, slot, axis] = np.interp(missing, valid, camera[valid, slot, axis])
    points = arrays["keypoints_2d_pixels"].astype(np.float64, copy=True)
    xyz = coords.reshape(-1, 2, 21, 3).astype(np.float64) + camera[:, :, None, :]
    filled = flags.astype(bool)
    size = arrays["image_size_wh"]
    if np.any(xyz[filled, :, 2] <= 0):
        raise ValueError("Display-only projection has nonpositive camera depth")
    points[filled] = xyz[filled, :, :2] / xyz[filled, :, 2:3] * focal_ratio * max(size) + size / 2
    if not np.isfinite(points[presence.astype(bool)]).all():
        raise ValueError("Nonfinite display projection")
    observed = arrays["presence"].astype(bool)
    np.testing.assert_array_equal(points[observed], arrays["keypoints_2d_pixels"][observed])
    return points


def draw_panel(frame, points, observed, filled, index, fps, label, after=False):
    import cv2

    image = frame.copy()
    header = np.full((142, image.shape[1], 3), 248, np.uint8)
    title = "AFTER: fill missing hand only if 1 observed" if after else "BEFORE: observed WiLoR v4"
    lines = [
        title,
        f"frame {index} | {index / fps:.4f}s | action label {label}",
    ]
    for slot, side in enumerate(("Left", "Right")):
        is_fill = after and bool(filled[slot])
        status = "INTERPOLATED" if is_fill else ("OBSERVED" if observed[slot] else "MISSING")
        lines.append(f"{side}: {status}")
    for row, text in enumerate(lines):
        color = (25, 105, 210) if "INTERPOLATED" in text else (35, 35, 35)
        cv2.putText(
            header, text, (10, 24 + row * 25), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA
        )
    cv2.putText(
        header,
        "Orange = filled; blue/green = observed",
        (10, 127),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.47,
        (65, 65, 65),
        1,
        cv2.LINE_AA,
    )
    for slot in range(2):
        is_fill = after and bool(filled[slot])
        if not (observed[slot] or is_fill):
            continue
        color = (0, 145, 245) if is_fill else ((225, 105, 30) if slot == 0 else (50, 175, 60))
        joints = np.rint(points[slot]).astype(int)
        for a, b in HAND_BONES:
            pa, pb = joints[a], joints[b]
            if is_fill:
                for t in np.arange(0, 1, 0.16):
                    start = np.rint(pa + t * (pb - pa)).astype(int)
                    end = np.rint(pa + min(1, t + 0.09) * (pb - pa)).astype(int)
                    cv2.line(image, tuple(start), tuple(end), color, 2, cv2.LINE_AA)
            else:
                cv2.line(image, tuple(pa), tuple(pb), color, 2, cv2.LINE_AA)
        for point in joints:
            cv2.circle(image, tuple(point), 3, color, 1 if is_fill else -1, cv2.LINE_AA)
    return np.vstack((header, image))


def encoder(path, width, height, fps):
    import imageio_ffmpeg

    return subprocess.Popen(
        [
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
            str(fps),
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
            str(path),
        ],
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def verify_video(path, expected_frames, fps):
    import cv2

    capture = cv2.VideoCapture(str(path))
    decoded = 0
    while capture.read()[0]:
        decoded += 1
    actual_fps = capture.get(cv2.CAP_PROP_FPS)
    capture.release()
    if decoded != expected_frames or abs(actual_fps - fps) > 1e-5:
        raise ValueError("Encoded visualization has an incorrect frame count or FPS")
    return {"decoded_frames": decoded, "fps": actual_fps}


def main():
    import cv2

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--stem", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output directory; existing results are preserved")
    manifest = json.loads((args.cache / "manifest.json").read_text(encoding="utf-8"))
    meta = manifest["videos"][args.stem]
    path = args.cache / f"{args.stem}.npz"
    cache_hash = sha256_file(path)
    if cache_hash != meta["landmarks_sha256"]:
        raise ValueError("Cache differs from its manifest")
    with np.load(path, allow_pickle=False) as loaded:
        arrays = {key: loaded[key] for key in loaded.files}
    validate_cache(arrays)
    records = [r for part in ("train", "val", "test") for r in load_split()[part]]
    record = next(r for r in records if r["video_stem"] == args.stem)
    source, annotation = video_paths(record)
    if (
        sha256_file(source) != meta["video_sha256"]
        or sha256_file(annotation) != meta["annotation_sha256"]
    ):
        raise ValueError("Source video/annotations differ from the cache manifest")
    policy = "single_observed_hand"
    coords, presence, flags = impute(arrays["coords"], arrays["presence"], policy=policy)
    _, _, baseline_flags = impute(arrays["coords"], arrays["presence"], policy="baseline")
    original_gaps = gap_runs(baseline_flags, arrays["presence"])
    gaps = gap_runs(flags, arrays["presence"])
    if not original_gaps:
        raise ValueError("This video has no interior missing intervals to interpolate")
    longest = original_gaps[0]
    empty = ~arrays["presence"].any(axis=1)
    assert not flags[empty].any() and not presence[empty].any()
    assert not coords[empty].any()
    assert np.all(arrays["presence"].sum(axis=1)[flags.any(axis=1)] == 1)
    fps, n = float(arrays["fps"]), len(coords)
    first = max(0, longest["start"] - round(2 * fps))
    last = min(n - 1, longest["end"] + round(2 * fps))
    projected = display_projection(
        arrays, coords, presence, flags, manifest["settings"]["projection_focal_ratio"]
    )
    observed_mask = arrays["presence"].repeat(63, axis=1).astype(bool)
    np.testing.assert_array_equal(coords[observed_mask], arrays["coords"][observed_mask])
    normalized = norm_loc(coords, presence)
    args.out.mkdir(parents=True)
    # Small, direct trace of the exact CNN-side coordinates over the long gap.
    slot = longest["slot"]
    trace_start, trace_end = longest["left_anchor"], longest["right_anchor"] + 1
    atomic_json(
        args.out / "cnn_coordinate_trace.json",
        {
            "joint_order": arrays["joint_names"].tolist(),
            "side": longest["side"],
            "frame_indices": list(range(trace_start, trace_end)),
            "imputed": flags[trace_start:trace_end, slot].tolist(),
            "model_xyz": coords.reshape(n, 2, 21, 3)[trace_start:trace_end, slot].tolist(),
            "wrist_centered_xyz": normalized[trace_start:trace_end, slot].tolist(),
            "camera_translation_included": False,
        },
    )
    width, height = int(arrays["image_size_wh"][0]) * 2, int(arrays["image_size_wh"][1]) + 142
    full_path, focus_path = args.out / "comparison.mp4", args.out / "long_gap.mp4"
    full, focus = encoder(full_path, width, height, fps), encoder(focus_path, width, height, fps)
    snapshots = sorted(
        set(np.linspace(longest["left_anchor"], longest["right_anchor"], 6, dtype=int).tolist())
    )
    tiles = []
    capture = cv2.VideoCapture(str(source))
    try:
        for index in range(n):
            ok, frame = capture.read()
            if (
                not ok
                or hashlib.sha256(frame.tobytes()).hexdigest().encode()
                != arrays["frame_sha256"][index]
            ):
                raise ValueError(f"Frame {index}: video pixels differ from cached inference")
            combined = np.hstack(
                [
                    draw_panel(
                        frame,
                        arrays["keypoints_2d_pixels"][index],
                        arrays["presence"][index],
                        flags[index],
                        index,
                        fps,
                        arrays["labels"][index],
                    ),
                    draw_panel(
                        frame,
                        projected[index],
                        arrays["presence"][index],
                        flags[index],
                        index,
                        fps,
                        arrays["labels"][index],
                        True,
                    ),
                ]
            )
            full.stdin.write(combined.tobytes())
            if first <= index <= last:
                focus.stdin.write(combined.tobytes())
            if index in snapshots:
                cv2.imwrite(str(args.out / f"frame_{index:06d}.jpg"), combined)
                tiles.append(cv2.resize(combined, (768, height * 768 // width)))
            if (index + 1) % 250 == 0:
                print(f"Rendered {index + 1}/{n} frames", flush=True)
        if capture.read()[0]:
            raise ValueError("Source video has unexpected extra frames")
        for process in (full, focus):
            process.stdin.close()
            error = process.stderr.read().decode(errors="replace")
            if process.wait() != 0:
                raise RuntimeError(error)
    finally:
        capture.release()
        for process in (full, focus):
            if process.poll() is None:
                process.kill()
                process.wait()
    sheet = np.vstack(tiles)
    cv2.imwrite(str(args.out / "contact_sheet.jpg"), sheet)
    if sha256_file(path) != cache_hash:
        raise ValueError("Observed-only training cache changed during visualization")
    summary = {
        "video_stem": args.stem,
        "source_cache_sha256": cache_hash,
        "frames": n,
        "fps": fps,
        "longest_gap": {**longest, "seconds": longest["frames"] / fps},
        "gaps": gaps,
        "focus_start_frame": first,
        "focus_end_frame": last,
        "snapshots": snapshots,
        "interpolation_function": "reproduction.data.impute",
        "imputation_policy": policy,
        "focus_gap_kind": "original_missing_interval",
        "longest_filled_run": gaps[0] if gaps else None,
        "zero_observed_frames_preserved": int(empty.sum()),
        "filled_hand_frames": int(flags.sum()),
        "display_camera": "linear interpolation between same-side observed anchors; display only",
        "cnn_coordinate_trace": "cnn_coordinate_trace.json",
        "cache_modified": False,
        "verification": {
            "input_pixel_hashes": n,
            "observed_3d_unchanged": True,
            "observed_2d_unchanged": True,
            "zero_observed_frames_unchanged": True,
            "fills_only_original_one_hand_frames": True,
            "full_video": verify_video(full_path, n, fps),
            "focus_video": verify_video(focus_path, last - first + 1, fps),
        },
    }
    atomic_json(args.out / "summary.json", summary)
    rows = "".join(
        f"<tr><td>{g['side']}</td><td>{g['start']}–{g['end']}</td><td>{g['frames']}</td><td>{g['frames'] / fps:.3f}</td></tr>"
        for g in gaps[:10]
    )
    page = f"""<!doctype html><html lang="vi"><meta charset="utf-8">
<title>WiLoR — xem khoảng nội suy dài</title><style>
body{{font:16px system-ui;max-width:1320px;margin:24px auto;padding:0 16px;line-height:1.6;color:#203047;background:#f5f7fa}}
video,img{{width:100%;background:white;border-radius:8px}}button{{padding:9px 13px;margin:3px;cursor:pointer}}
table{{border-collapse:collapse;background:white}}td,th{{padding:8px 18px;border-bottom:1px solid #ddd;text-align:left}}
a{{color:#1760a8}}.note{{padding:12px 16px;background:#fff3d6;border-left:4px solid #e89b17}}</style>
<h1>Chỉ nội suy tay thiếu khi quan sát được đúng một tay</h1>
<p>{html.escape(args.stem)} · {n} khung · {fps:g} FPS. Khoảng thiếu ban đầu dài nhất: {longest["side"]},
khung <strong>{longest["start"]}–{longest["end"]}</strong>, từ {longest["start"] / fps:.3f}s đến trước {(longest["end"] + 1) / fps:.3f}s.
Hai mốc quan sát: khung {longest["left_anchor"]} và {longest["right_anchor"]}.</p>
<p><strong>Trái:</strong> quan sát thật sau lọc v4. <strong>Phải:</strong> áp dụng quy tắc mới.
Xanh dương = Left quan sát, xanh lá = Right quan sát; <strong>cam nét đứt = khớp nội suy</strong>.</p>
<p class="note"><strong>0 tay: giữ trống. 1 tay: chỉ nội suy tay còn thiếu nếu đủ hai mốc quan sát. 2 tay: giữ nguyên.</strong>
Đã giữ nguyên {int(empty.sum())}/{int(empty.sum())} khung không có detection trong toàn video.
Đoạn cận cảnh vẫn giữ khoảng thiếu ban đầu để đối chiếu với bản cũ.</p>
<h2>Đoạn cận cảnh — có hai giây ngữ cảnh trước/sau</h2>
<video id="focus" src="long_gap.mp4" controls loop preload="metadata" poster="frame_{snapshots[2]:06d}.jpg"></video>
<p><button onclick="step(-1)">← 1 khung</button><button onclick="step(1)">1 khung →</button>
<button onclick="v.playbackRate=.25">0,25×</button><button onclick="v.playbackRate=.5">0,5×</button>
<button onclick="v.playbackRate=1">1×</button><button onclick="jump({longest["left_anchor"]})">Mốc trước</button>
<button onclick="jump({longest["start"]})">Bắt đầu thiếu</button><button onclick="jump({longest["end"]})">Cuối thiếu</button>
<button onclick="jump({longest["right_anchor"]})">Mốc sau</button> <span id="position"></span></p>
<p class="note">Tọa độ 3D nội suy được lấy đúng từ hàm dùng trước CNN. Để đặt phần nội suy lên ảnh,
camera ước lượng được nội suy thêm <strong>chỉ để vẽ</strong>; camera không phải đặc trưng CNN.
Vì vậy vị trí khớp cam trên ảnh là minh họa, không phải detection mới hay ground truth.
Nội suy này dùng cả mốc tương lai; chuyển động mượt không chứng minh đúng tư thế.</p>
<details><summary>Toàn bộ video {n / fps:.2f} giây</summary><video src="comparison.mp4" controls preload="metadata"></video></details>
<h2>Hai mốc quan sát và bốn khung trong khoảng thiếu</h2><img src="contact_sheet.jpg" alt="Trước/sau nội suy tại sáu thời điểm">
<h2>Mười đoạn thực sự được nội suy dài nhất</h2><table><tr><th>Tay</th><th>Khung</th><th>Số khung được bù</th><th>Giây</th></tr>{rows}</table>
<p><a href="summary.json">Thống kê và kiểm tra</a> · <a href="cnn_coordinate_trace.json">Tọa độ 3D thực đưa vào tiền xử lý CNN</a></p>
<script>const v=document.getElementById('focus'),fps={fps},offset={first},last={last};v.playbackRate=.5;
function jump(i){{v.pause();v.currentTime=(Math.max(offset,Math.min(last,i))-offset+.05)/fps}}
function step(n){{jump(offset+Math.floor(v.currentTime*fps)+n)}}
v.addEventListener('timeupdate',()=>{{let i=Math.min(last,offset+Math.floor(v.currentTime*fps));document.getElementById('position').textContent='Khung '+i+' · '+(i/fps).toFixed(3)+'s';}});
</script></html>"""
    (args.out / "index.html").write_text(page, encoding="utf-8")
    print(
        json.dumps({k: v for k, v in summary.items() if k != "gaps"}, ensure_ascii=False, indent=2)
    )


if __name__ == "__main__":
    main()
