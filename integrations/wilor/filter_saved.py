"""Filter a saved full-frame WiLoR comparison run and render an audit viewer.

Usage: python -m integrations.wilor.filter_saved --plan .../plan.json --out ...
Reads saved detections only. Never loads WiLoR, changes its poses, or trains.
"""

import argparse
import csv
import hashlib
import html
import json
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from integrations.wilor.hand_filter import FilterConfig, TwoHandFilter

ROOT = Path(__file__).resolve().parents[2]
RAW_COLORS = [(0, 165, 255), (225, 80, 200), (230, 210, 0), (80, 210, 70)]
EDGES = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (0, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (0, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), "utf-8")


def panel(frame, record, index, fps, filtered=False):
    import cv2

    image = frame.copy()
    header = np.full((156, frame.shape[1], 3), 248, np.uint8)
    title = (
        ("AFTER: filter >2" if record["filter_applied"] else "AFTER: UNCHANGED (0-2)")
        if filtered
        else "BEFORE: raw WiLoR"
    )
    lines = [
        f"{title} | frame {index} | {index / fps:.4f}s",
        f"observed={len(record['hands'])}"
        + (" | original labels preserved" if filtered else " | color=detection ID"),
    ]
    for row, line in enumerate(lines):
        cv2.putText(
            header,
            line,
            (10, 24 + row * 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.53,
            (30, 30, 30),
            1,
            cv2.LINE_AA,
        )
    hands = record["hands"]
    for i, hand in enumerate(hands):
        y = 74 + 23 * i
        source = record["source_indices"][i] if filtered else i
        color = RAW_COLORS[source % 4]
        label = f"#{source + 1} {hand['side']} | detector={hand['detector_score']:.3f}"
        cv2.putText(header, label, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.51, color, 1, cv2.LINE_AA)
        box = np.asarray(hand["bbox_xyxy"])
        points = np.asarray(hand["keypoints_2d_pixels"])
        if not np.isfinite(box).all() or not np.isfinite(points).all():
            continue
        box = np.rint(box).astype(int)
        points = np.rint(points).astype(int)
        cv2.rectangle(image, tuple(box[:2]), tuple(box[2:]), color, 2, cv2.LINE_AA)
        for a, b in EDGES:
            cv2.line(image, tuple(points[a]), tuple(points[b]), color, 2, cv2.LINE_AA)
        for p in points:
            cv2.circle(image, tuple(p), 3, color, -1, cv2.LINE_AA)
        anchor = (
            int(np.clip(box[0], 0, frame.shape[1] - 35)),
            int(np.clip(box[1] - 8, 22, frame.shape[0] - 8)),
        )
        cv2.putText(
            image,
            f"#{source + 1}",
            anchor,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            image, f"#{source + 1}", anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA
        )
    return np.vstack([header, image])


def render(out, plan, raw, records, example_frames):
    import cv2
    import imageio_ffmpeg

    frames = np.load(ROOT / plan["frames_cache"], mmap_mode="r")
    expected = (plan["frames"], plan["height"], plan["width"], 3)
    if frames.shape != expected:
        raise ValueError(f"Frame cache shape {frames.shape} != {expected}")
    width, height = plan["width"] * 2, plan["height"] + 156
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
        str(out / "comparison.mp4"),
    ]
    tiles = []
    with subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE) as encoder:
        try:
            for index, record in enumerate(records):
                frame = frames[index].copy()
                digest = hashlib.sha256(frame.tobytes()).hexdigest()
                if digest != plan["frame_sha256"][index] or digest != raw["frame_sha256"][index]:
                    raise ValueError(f"Frame {index}: cached pixels differ from inference input")
                combined = np.hstack(
                    [
                        panel(frame, raw["frames"][index], index, plan["fps"]),
                        panel(frame, record, index, plan["fps"], True),
                    ]
                )
                encoder.stdin.write(combined.tobytes())
                if index in example_frames:
                    if not cv2.imwrite(
                        str(out / f"frame_{index:06d}.jpg"),
                        combined,
                        [cv2.IMWRITE_JPEG_QUALITY, 95],
                    ):
                        raise OSError("Could not save audit image")
                if len(raw["frames"][index]["hands"]) > 2:
                    tiles.append(cv2.resize(combined, (768, height * 768 // width)))
            encoder.stdin.close()
            error = encoder.stderr.read().decode(errors="replace")
            if encoder.wait() != 0:
                raise RuntimeError(error)
        except BaseException:
            encoder.kill()
            raise
    if tiles:
        if len(tiles) % 2:
            tiles.append(np.full_like(tiles[0], 248))
        sheet = np.vstack([np.hstack(tiles[i : i + 2]) for i in range(0, len(tiles), 2)])
        cv2.imwrite(str(out / "contact_sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 95])
    # Verify encoded output rather than assuming the encoder wrote every frame.
    capture = cv2.VideoCapture(str(out / "comparison.mp4"))
    decoded = 0
    while True:
        ok, _ = capture.read()
        if not ok:
            break
        decoded += 1
    fps = capture.get(cv2.CAP_PROP_FPS)
    capture.release()
    if decoded != len(records) or abs(fps - plan["fps"]) > 1e-5:
        raise RuntimeError("Encoded audit video has wrong frame count or FPS")
    return {"verified_pixel_hashes": len(records), "decoded_video_frames": decoded, "fps": fps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--input", type=Path, help="Default: wilor.json next to plan")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="Optional JSON FilterConfig overrides")
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output directory; existing results are preserved")
    if not args.no_render:
        # Fail before writing outputs when the current environment cannot render.
        import importlib.util

        for module in ("cv2", "imageio_ffmpeg"):
            if importlib.util.find_spec(module) is None:
                parser.error(f"Missing {module}; use the WiLoR environment or --no-render")
    plan = json.loads(args.plan.read_text("utf-8"))
    source = args.input or args.plan.with_name("wilor.json")
    raw = json.loads(source.read_text("utf-8"))
    if (
        raw["video_sha256"] != plan["video_sha256"]
        or raw["frame_sha256"] != plan["frame_sha256"]
        or [r["frame"] for r in raw["frames"]] != list(range(plan["frames"]))
    ):
        raise ValueError("Expected a complete run on the exact frames from this plan")
    config = FilterConfig(**(json.loads(args.config.read_text("utf-8")) if args.config else {}))
    tracker = TwoHandFilter(plan["fps"], config)
    start = time.perf_counter()
    records = [tracker.update(r["frame"], r["hands"]) for r in raw["frames"]]
    elapsed = time.perf_counter() - start
    # Check provenance and that every emitted landmark comes from a unique input.
    for original, result in zip(raw["frames"], records):
        ids = result["source_indices"]
        assert len(ids) == len(set(ids)) <= 2
        assert result["hands"] == [original["hands"][i] for i in ids]
        if len(original["hands"]) <= 2:
            assert result["hands"] == original["hands"] and not result["rejected"]
    duplicates = [r for frame in records for r in frame["rejected"] if r["reason"] == "duplicate"]
    extra_frames = [r["frame"] for r in records if r["raw_count"] > 2]
    collisions = [
        r["frame"]
        for r in raw["frames"]
        if len(r["hands"]) == 2 and r["hands"][0]["side"] == r["hands"][1]["side"]
    ]
    suppressed_frames = [r["frame"] for r in records if r["rejected"]]
    ambiguous_frames = [
        r["frame"]
        for r in records
        if r["filter_applied"] and any(h["identity_ambiguous"] for h in r["slots"] if h is not None)
    ]
    preserved_examples = [
        i for i in (78, 90, 107, 157, 493) if i < len(records) and not records[i]["filter_applied"]
    ]
    review_frames = sorted(set(extra_frames + ambiguous_frames + preserved_examples))
    summary = {
        "video_stem": plan["video_stem"],
        "frames": len(records),
        "fps": plan["fps"],
        "filter_seconds": elapsed,
        "mean_filter_ms": 1000 * elapsed / len(records),
        "raw_detections": sum(r["raw_count"] for r in records),
        "selected_detections": sum(len(r["hands"]) for r in records),
        "selection_policy": "only_frames_with_more_than_two_detections",
        "passthrough_frames": sum(not r["filter_applied"] for r in records),
        "passthrough_frames_verified_unchanged": sum(
            not r["filter_applied"] and r["hands"] == raw["frames"][r["frame"]]["hands"]
            for r in records
        ),
        "changed_frames": [
            r["frame"] for r in records if r["hands"] != raw["frames"][r["frame"]]["hands"]
        ],
        "suppressed_duplicates": len(duplicates),
        "duplicate_rule_counts": {
            rule: sum(r["rule"] == rule for r in duplicates)
            for rule in sorted({r["rule"] for r in duplicates})
        },
        "unassigned_detections": sum(
            r["reason"] == "unassigned" for f in records for r in f["rejected"]
        ),
        "invalid_detections": sum(
            r["reason"] == "invalid_detection" for f in records for r in f["rejected"]
        ),
        "raw_frames_with_more_than_two": len(extra_frames),
        "filtered_frames_with_more_than_two": sum(len(r["hands"]) > 2 for r in records),
        "filtered_hand_count": {
            str(n): sum(len(r["hands"]) == n for r in records) for n in range(3)
        },
        "detector_side_overrides": 0,
        "ambiguous_slot_assignments": sum(
            h["identity_ambiguous"]
            for r in records
            if r["filter_applied"]
            for h in r["slots"]
            if h is not None
        ),
        "track_generations": tracker.next_track_id,
        "extra_detection_frames": extra_frames,
        "same_side_pair_frames": collisions,
        "suppressed_frames": suppressed_frames,
        "ambiguous_frames": ambiguous_frames,
        "review_frames": review_frames,
        "notice": "Heuristic selection; counts are not accuracy. No keypoint or identity ground truth.",
    }
    args.out.mkdir(parents=True)
    write_json(
        args.out / "filtered.json",
        {
            "schema_version": 2,
            "selection_policy": summary["selection_policy"],
            "source_file": str(source),
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "filter_code_sha256": hashlib.sha256(
                Path(__file__).with_name("hand_filter.py").read_bytes()
            ).hexdigest(),
            "video_sha256": plan["video_sha256"],
            "fps": plan["fps"],
            "config": asdict(config),
            "slot_order": ["Left", "Right"],
            "tracking": "internal_causal_metadata_only",
            "detector_labels_modified": False,
            "interpolation": False,
            "landmarks_modified": False,
            "frames": records,
        },
    )
    with (args.out / "decisions.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "frame_zero_based",
                "seconds",
                "raw_count",
                "selected_count",
                "left_source_1based",
                "right_source_1based",
                "left_track",
                "right_track",
                "rejections",
            ]
        )
        for r in records:
            writer.writerow(
                [
                    r["frame"],
                    r["frame"] / plan["fps"],
                    r["raw_count"],
                    len(r["hands"]),
                    *[h["source_index"] + 1 if h else "" for h in r["slots"]],
                    *[h["track_id"] if h else "" for h in r["slots"]],
                    json.dumps(r["rejected"], ensure_ascii=False),
                ]
            )
    if not args.no_render:
        summary["render_verification"] = render(args.out, plan, raw, records, review_frames)
    write_json(args.out / "summary.json", summary)
    rows = []
    for i in extra_frames:
        r = records[i]
        selected = ", ".join(
            f"#{i + 1} ({h['side']})" for i, h in zip(r["source_indices"], r["hands"])
        )
        dropped = ", ".join(f"#{d['source_index'] + 1}: {d['reason']}" for d in r["rejected"])
        rows.append(f"| {i} | {r['raw_count']} | {selected or 'missing'} | {dropped} |")
    report = (
        f"""# Bộ lọc hai tay WiLoR — {plan["video_stem"]}

Đã xử lý {len(records)} khung từ kết quả lưu; không chạy lại WiLoR.
**Chỉ lọc các khung ban đầu có hơn 2 detection. Khung có 0–2 detection giữ nguyên.**
Thời gian lọc: {elapsed:.3f} giây, {summary["mean_filter_ms"]:.3f} ms/khung (chưa gồm render).

- Đã xác minh {summary["passthrough_frames_verified_unchanged"]}/{summary["passthrough_frames"]} khung có 0–2 detection giữ nguyên toàn bộ detection, thứ tự, nhãn và tọa độ.
- Detection gốc: {summary["raw_detections"]}; được chọn: {summary["selected_detections"]}.
- Loại trùng: {len(duplicates)}; không gán được: {summary["unassigned_detections"]}.
- Số khung sau lọc: 0 tay = {summary["filtered_hand_count"]["0"]}, 1 tay = {summary["filtered_hand_count"]["1"]}, 2 tay = {summary["filtered_hand_count"]["2"]}.
- Không đổi nhãn detector. Tracking chỉ cung cấp thông tin để chọn trên khung >2.
- Gán slot nội bộ có biên chi phí thấp, riêng khung >2: {summary["ambiguous_slot_assignments"]}.

## Những khung ban đầu có hơn hai detection

| Khung (từ 0) | Trước | Giữ (ID detection gốc từ 1) | Loại |
|---|---:|---|---|
"""
        + "\n".join(rows)
        + """

## Cách đọc và giới hạn

Giữ nguyên bbox, điểm detector và toàn bộ tọa độ của detection được chọn.
`hands` giữ nguyên từng dict detection gốc và thứ tự; `source_indices` chỉ vị trí gốc từ 0.
`side` luôn là nhãn detector gốc, kể cả khi hai detection cùng nhãn.
`slots` là metadata tracking riêng: `slot_side` là ước lượng, không sửa `hands`.
Số # trong ảnh/CSV bắt đầu từ 1. Track ID đổi khi khởi tạo lại.
Slot thiếu là null với presence=0, không sao chép tay kia hoặc xuất khớp dự đoán.
Mỗi video cần một tracker mới. Tham số không sử dụng nhãn động tác hoặc test set.

Chỉ với khung >2, đây là bộ lọc heuristic: hai tay thật che nhau vẫn có nguy cơ
bị gộp; khớp WiLoR sai có thể làm sót trùng hoặc sai danh tính. Nhánh hộp gần trùng
khác nhãn có lý do riêng trong JSON để rà soát. `identity_ambiguous` phản ánh biên quyết định thấp,
không phải xác suất đã hiệu chuẩn. Slot trái/phải ban đầu dựa vào detector, chưa có
ground truth xác nhận danh tính giải phẫu. Số tay giảm về ≤2 không chứng minh chọn đúng.

Các ngưỡng mặc định là điểm khởi đầu kỹ thuật, chưa được xác nhận trên tập có nhãn
tay vật lý. Không kết luận cải thiện Macro-F1 trước khi đánh giá mô hình downstream.

Xem index.html, comparison.mp4, contact_sheet.jpg, filtered.json và decisions.csv.
"""
    )
    (args.out / "REPORT.md").write_text(report, "utf-8")
    if not args.no_render:
        buttons = " ".join(f'<button onclick="jump({i})">{i}</button>' for i in extra_frames)
        examples = "".join(
            f"<details><summary>Khung {i} · {i / plan['fps']:.4f}s</summary>"
            f'<a href="frame_{i:06d}.jpg"><img src="frame_{i:06d}.jpg"></a></details>'
            for i in review_frames
        )
        page = f"""<!doctype html><html lang="vi"><meta charset="utf-8">
<title>WiLoR — trước/sau lọc hai tay</title><style>
body{{font:16px system-ui;background:#f4f6f8;color:#203047;max-width:1320px;margin:24px auto;padding:0 16px}}
video,img{{width:100%;border-radius:8px;background:white}}button,summary{{padding:10px;cursor:pointer}}
p{{line-height:1.6}}details{{margin:14px 0}}a{{color:#1760a8}}</style>
<h1>WiLoR: chỉ lọc khung có hơn 2 detection</h1><p>{html.escape(plan["video_stem"])} · {len(records)} khung · {plan["fps"]:g} FPS.
Trái: detection gốc. Phải: sau lọc. Hai bên dùng cùng màu và ID cho cùng detection.
Khung có 0–2 detection giữ nguyên toàn bộ, kể cả nhãn trái/phải và thứ tự.
Tracking chỉ cung cấp thông tin nội bộ để chọn khi khung có hơn 2 detection.</p>
<video id="v" src="comparison.mp4" controls preload="metadata"></video>
<p><button onclick="step(-1)">← 1 khung</button><button onclick="step(1)">1 khung →</button>
<button onclick="v.playbackRate=.25">0,25×</button><button onclick="v.playbackRate=1">1×</button>
<span id="position"></span></p><p>Đến khung có hơn hai detection: {buttons}</p>
<p>Lọc bỏ {len(duplicates)} detection theo tiêu chí trùng; {summary["unassigned_detections"]} detection không được gán slot.
Đã kiểm tra {summary["passthrough_frames_verified_unchanged"]}/{summary["passthrough_frames"]} khung 0–2 detection giữ nguyên.
Mức giảm detection không phải độ chính xác: cần kiểm tra các ca tay che nhau.
Video dựng offline theo FPS gốc. Đã xác minh hash pixel của đủ {len(records)} khung.</p>
<p><a href="REPORT.md">Báo cáo</a> · <a href="summary.json">Thống kê</a> ·
<a href="filtered.json">Kết quả và lý do loại</a> · <a href="decisions.csv">CSV từng khung</a></p>
<h2>Các khung 3–4 detection</h2><img src="contact_sheet.jpg">
<h2>Khung được lọc và các ví dụ 2 detection được giữ nguyên (78, 90, 107, 157, 493)</h2>{examples}
<script>const v=document.getElementById('v');const fps={plan["fps"]};
function jump(i){{v.pause();v.currentTime=(i+.05)/fps}}
function step(n){{jump(Math.max(0,Math.min({len(records) - 1},Math.round(v.currentTime*fps)+n)))}}
v.addEventListener('timeupdate',()=>document.getElementById('position').textContent='Khung ≈ '+Math.round(v.currentTime*fps));
</script></html>"""
        (args.out / "index.html").write_text(page, "utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
