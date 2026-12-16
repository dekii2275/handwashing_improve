"""Plot per-frame detection counts from the saved paired run and filtered output.

Usage: run_wilor.bat -m integrations.wilor.plot_detection_timeline --out ...
No inference, interpolation or modification of saved detections is performed.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Existing filtered run directory")
    args = parser.parse_args()
    plan = read_json(args.plan)
    raw_path = args.plan.with_name("wilor.json")
    media, raw, filtered = (
        read_json(path)
        for path in (args.plan.with_name("mediapipe.json"), raw_path, args.out / "filtered.json")
    )
    n, fps = plan["frames"], plan["fps"]
    runs = [media, raw, filtered]
    for run in runs:
        if run["video_sha256"] != plan["video_sha256"]:
            raise ValueError("Results refer to a different source video")
        if [r["frame"] for r in run["frames"]] != list(range(n)):
            raise ValueError("Expected every consecutive frame in the paired run")
    for run in (media, raw):
        if run["frame_sha256"] != plan["frame_sha256"]:
            raise ValueError("Input pixel hashes differ between methods")
    if filtered["source_sha256"] != hashlib.sha256(raw_path.read_bytes()).hexdigest():
        raise ValueError("Filtered output was not generated from this raw WiLoR run")
    for original, result in zip(raw["frames"], filtered["frames"]):
        if result["hands"] != [original["hands"][i] for i in result["source_indices"]]:
            raise ValueError("Filtered landmarks do not match their recorded sources")

    names = ["MediaPipe", "WiLoR gốc", "WiLoR sau lọc v4"]
    counts = [np.array([len(r["hands"]) for r in run["frames"]]) for run in runs]
    changed = np.flatnonzero(counts[1] != counts[2])
    statistics = []
    for name, values in zip(names, counts):
        distribution = [int(np.sum(values == i)) for i in range(3)]
        distribution.append(int(np.sum(values > 2)))
        statistics.append(
            {
                "method": name,
                "frames_by_detection_count": dict(zip(["0", "1", "2", ">2"], distribution)),
                "at_least_one_frames": int(np.sum(values > 0)),
                "at_least_one_pct": float(100 * np.mean(values > 0)),
            }
        )
    if not all(sum(s["frames_by_detection_count"].values()) == n for s in statistics):
        raise ValueError("Distribution does not sum to the source frame count")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "svg.fonttype": "none"})
    fig = plt.figure(figsize=(15, 9.5), facecolor="#f8fafc")
    grid = fig.add_gridspec(
        4,
        1,
        height_ratios=[1, 1, 1, 1.25],
        left=0.15,
        right=0.97,
        top=0.84,
        bottom=0.12,
        hspace=0.95,
    )
    fig.text(0.15, 0.965, "Detection tay theo từng khung hình", fontsize=20, weight="bold")
    fig.text(
        0.15,
        0.928,
        f"{plan['video_stem']}  ·  {n} khung  ·  {fps:g} FPS  ·  {n / fps:.2f} giây",
        color="#475569",
        fontsize=11,
    )
    fig.text(
        0.15,
        0.89,
        f"Mỗi bậc là một khung, không làm mượt. Vạch cam: {len(changed)} khung giảm detection sau lọc.",
        fontsize=10,
        color="#475569",
    )
    colors = ["#2563eb", "#8b5cf6", "#0f766e"]
    edges = np.arange(n + 1)
    for row, (name, values, color, stats) in enumerate(zip(names, counts, colors, statistics)):
        ax = fig.add_subplot(grid[row])
        ax.set_facecolor("white")
        ax.stairs(values, edges, color=color, linewidth=1.05, zorder=3)
        ax.stairs(values, edges, color=color, fill=True, alpha=0.10, zorder=2)
        ax.set(xlim=(0, n), ylim=(-0.28, 4.35), yticks=[0, 1, 2, 3, 4])
        ax.set_ylabel("Detection", color="#475569", fontsize=10)
        ax.set_xticks(np.arange(0, n, 100))
        ax.grid(axis="y", color="#e2e8f0", zorder=0)
        ax.set_title(name, loc="left", fontsize=12, weight="bold", color=color, pad=7)
        ax.text(
            1,
            1.08,
            f"Có ≥1: {stats['at_least_one_frames']}/{n} khung ({stats['at_least_one_pct']:.2f}%)",
            transform=ax.transAxes,
            ha="right",
            fontsize=10,
            color="#334155",
        )
        if row == 2:
            ax.vlines(changed + 0.5, -0.25, -0.08, color="#d97706", linewidth=1.2)
            ax.set_xlabel("Chỉ số khung hình (bắt đầu từ 0)", fontsize=10)
        else:
            ax.tick_params(axis="x", labelbottom=False)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.spines["left"].set_color("#cbd5e1")
        ax.spines["bottom"].set_color("#cbd5e1")

    ax = fig.add_subplot(grid[3])
    ax.set_facecolor("white")
    category_colors = ["#cbd5e1", "#fbbf24", "#0f766e", "#a855f7"]
    categories = ["0 detection", "1 detection", "2 detection", ">2 detection"]
    left = np.zeros(3, dtype=int)
    for cat, color in zip(["0", "1", "2", ">2"], category_colors):
        values = np.array([s["frames_by_detection_count"][cat] for s in statistics])
        ax.barh(np.arange(3), values, left=left, color=color, height=0.58)
        for row, value in enumerate(values):
            if value:
                ax.text(
                    left[row] + value / 2,
                    row,
                    str(value),
                    ha="center",
                    va="center",
                    color="white" if cat in ("2", ">2") else "#0f172a",
                    fontsize=10,
                )
        left += values
    ax.set(yticks=np.arange(3), yticklabels=names, xlim=(0, n), xlabel="Số khung hình")
    ax.invert_yaxis()
    ax.legend(
        handles=[
            Patch(color=color, label=label) for color, label in zip(category_colors, categories)
        ],
        loc="lower left",
        bbox_to_anchor=(0, 1.02),
        ncol=4,
        frameon=False,
        fontsize=10,
    )
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.tick_params(axis="y", length=0)
    fig.text(
        0.15,
        0.052,
        "Số detection phản ánh mức có đầu ra, chưa xác nhận đúng tay hoặc đúng khớp. "
        "Video được chọn vì MediaPipe mất dấu nhiều.",
        fontsize=9,
        color="#475569",
    )
    for extension in ("png", "svg"):
        fig.savefig(
            args.out / f"detection_timeline.{extension}", dpi=190, facecolor=fig.get_facecolor()
        )
    plt.close(fig)

    with (args.out / "detection_timeline.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["frame_zero_based", "seconds", "mediapipe", "wilor_raw", "wilor_v4", "filtered"]
        )
        for i in range(n):
            writer.writerow([i, i / fps, *[int(values[i]) for values in counts], int(i in changed)])
    summary = {
        "video_stem": plan["video_stem"],
        "frames": n,
        "fps": fps,
        "identical_input_frame_hashes": True,
        "methods": statistics,
        "changed_frames": changed.tolist(),
    }
    (args.out / "detection_timeline_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    page_path = args.out / "index.html"
    if page_path.exists():
        page = page_path.read_text(encoding="utf-8")
        marker = '<section id="detection-timeline">'
        section = (
            f"{marker}<h2>Detection tay theo từng khung hình</h2>"
            '<a href="detection_timeline.png"><img src="detection_timeline.png" '
            'alt="Số detection từng khung của MediaPipe, WiLoR gốc và WiLoR sau lọc v4"></a>'
            '<p><a href="detection_timeline.svg">Ảnh vector</a> · '
            '<a href="detection_timeline.csv">CSV từng khung</a></p></section>'
        )
        if marker in page:
            start = page.index(marker)
            end = page.index("</section>", start) + len("</section>")
            page = page[:start] + section + page[end:]
        else:
            page = page.replace('<video id="v"', section + '\n<video id="v"', 1)
        page_path.write_text(page, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
