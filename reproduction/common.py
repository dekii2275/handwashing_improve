"""Hằng số và đường dẫn dùng chung cho bộ tái lập Ivanovs & Ivanova (Baltic DB&IS 2026)."""

import hashlib
import json
import os
from pathlib import Path

# Thư mục dự án (chứa data/); có thể đổi bằng biến môi trường HW_ROOT.
ROOT = Path(os.environ.get("HW_ROOT", Path(__file__).resolve().parents[1]))
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
SPLIT_FILE = DATA_DIR / "split_info.json"
LANDMARK_DIR = DATA_DIR / "landmarks_repro"  # cache mới, tách khỏi cache cũ
MODEL_ASSET = DATA_DIR / "hand_landmarker.task"
RESULTS_DIR = ROOT / "results_repro"

NUM_CLASSES = 7  # lớp 0 (khác) + 6 bước WHO
LANDMARKS = 21
HAND_DIM = LANDMARKS * 3  # 63
RAW_DIM = 2 * HAND_DIM  # 126, thứ tự [tay trái | tay phải]
NOMINAL_FPS = 16.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_split(path: Path = SPLIT_FILE) -> dict:
    split = json.loads(Path(path).read_text(encoding="utf-8"))
    stems = [r["video_stem"] for p in ("train", "val", "test") for r in split[p]]
    if len(stems) != len(set(stems)):
        raise ValueError("Một video xuất hiện ở nhiều tập con")
    return split


def video_paths(record: dict) -> tuple[Path, Path]:
    loc, stem = record["location"], record["video_stem"]
    video = RAW_DIR / loc / "Videos" / record["filename"]
    annotation = RAW_DIR / loc / "Annotations" / "Annotator_1" / f"{stem}.json"
    return video, annotation
