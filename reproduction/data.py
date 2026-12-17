"""Bước 2 - Tiền xử lý và tạo cửa sổ (Mục 3.3-3.5 bài báo).

Thứ tự xử lý mỗi video:
  1. (tùy chọn) nội suy tuyến tính các khoảng mất tay ở giữa chuỗi, từng tay riêng;
     khung nội suy được bật cờ có tay và có cờ imputation; khoảng đầu/cuối giữ 0, cờ = 0.
     Cache WiLoR tự dùng quy tắc chỉ bù tay thiếu ở khung gốc có đúng 1 tay quan sát.
  2. chuẩn hóa / tạo biểu diễn đặc trưng (6 biểu diễn, xem FEATURE_SETS).
  3. StandardScaler fit trên MỌI khung của tập train, áp cho val/test.
  4. cửa sổ trượt độ dài T, stride 1, nhãn = nhãn khung cuối; chỉ giữ cửa sổ mà
     mọi khung có ít nhất một tay (theo cờ có tay sau bước 1).
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from reproduction.common import HAND_DIM, LANDMARKS, NUM_CLASSES

# 20 xương / tay theo cấu trúc MediaPipe
HAND_BONES = [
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
FINGERTIPS = [4, 8, 12, 16, 20]
# cổ tay–đầu ngón (5) + các cặp đầu ngón (10) = 15 khoảng cách / tay
DIST_PAIRS = [(0, t) for t in FINGERTIPS] + [
    (a, b) for i, a in enumerate(FINGERTIPS) for b in FINGERTIPS[i + 1 :]
]

# 6 biểu diễn -> 96 cấu hình / kiến trúc (xem README, mục "Giả định").
FEATURE_SETS = {
    "raw": "126 tọa độ gốc, không chuẩn hóa",
    "norm_loc": "126 tọa độ trừ cổ tay (từng tay)",
    "norm_zoom": "norm_loc rồi chia max |tọa độ| (từng tay, từng khung)",
    "bones": "120 vectơ xương (20 xương x 3 x 2 tay)",
    "distances": "30 khoảng cách (15 cặp x 2 tay)",
    "all": "norm_loc + bones + distances (276 chiều)",
}

IMPUTATION_POLICIES = ("baseline", "single_observed_hand", "short_gap")
# short_gap: only interior gaps of at most this many frames (0.5 s at the 16 fps of METC).
SHORT_GAP_FRAMES = 8


def resolve_imputation_policy(landmark_dir, policy="auto"):
    """Use the single-observation rule for WiLoR; retain reproduced MediaPipe behavior."""
    if policy != "auto":
        if policy not in IMPUTATION_POLICIES:
            raise ValueError(f"Unknown imputation policy: {policy}")
        return policy
    manifest = Path(landmark_dir) / "manifest.json"
    if manifest.is_file():
        settings = json.loads(manifest.read_text(encoding="utf-8")).get("settings", {})
        if settings.get("coordinate_source") == "joints_3d_model":
            return "single_observed_hand"
    return "baseline"


def impute(coords: np.ndarray, presence: np.ndarray, *, policy="baseline"):
    """Interpolate between real observations; optionally require one observed hand.

    single_observed_hand fills only the missing slot of originally one-hand
    frames. Zero-hand frames remain empty; eligibility and anchors are frozen
    before filling either side. baseline preserves the reproduced experiments.
    short_gap fills, per hand, only interior runs of at most SHORT_GAP_FRAMES
    missing frames (zero-hand frames included); longer runs stay empty.
    """
    if policy not in IMPUTATION_POLICIES:
        raise ValueError(f"Unknown imputation policy: {policy}")
    coords = coords.astype(np.float32, copy=True)
    presence = presence.astype(np.uint8, copy=True)
    flags = np.zeros_like(presence)
    observed = presence > 0
    eligible = observed.sum(axis=1) == 1
    t = np.arange(len(coords))
    for h in range(2):
        valid = observed[:, h]
        if valid.sum() < 2 or valid.all():
            continue
        first, last = np.flatnonzero(valid)[[0, -1]]
        gap = (~valid) & (t > first) & (t < last)
        if policy == "single_observed_hand":
            gap &= eligible
        elif policy == "short_gap":
            gap &= _run_lengths(~valid) <= SHORT_GAP_FRAMES
        if not gap.any():
            continue
        block = coords[:, h * HAND_DIM : (h + 1) * HAND_DIM]
        for j in range(HAND_DIM):
            block[gap, j] = np.interp(t[gap], t[valid], block[valid, j])
        presence[gap, h] = 1
        flags[gap, h] = 1
    return coords, presence, flags


def _run_lengths(mask):
    """Length of the consecutive True run each element belongs to (0 where False)."""
    mask = np.asarray(mask, bool)
    lengths = np.zeros(len(mask), np.int64)
    if not mask.any():
        return lengths
    edges = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    for start, stop in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        lengths[start:stop] = stop - start
    return lengths


def _hands(coords):
    return coords.reshape(len(coords), 2, LANDMARKS, 3)


def norm_loc(coords, presence):
    h = _hands(coords).copy()
    h -= h[:, :, :1, :]
    h *= presence[:, :, None, None]  # tay vắng giữ 0
    return h


def featurize(coords: np.ndarray, presence: np.ndarray, feature: str) -> np.ndarray:
    pres = presence.astype(np.float32)
    if feature == "raw":
        out = coords
    elif feature in ("norm_loc", "norm_zoom", "all"):
        h = norm_loc(coords, pres)
        if feature == "norm_zoom":
            s = np.abs(h).max(axis=(2, 3), keepdims=True)
            h = h / np.where(s > 1e-8, s, 1.0)
        out = h.reshape(len(coords), -1)
        if feature == "all":
            out = np.concatenate(
                [
                    out,
                    featurize(coords, presence, "bones"),
                    featurize(coords, presence, "distances"),
                ],
                axis=1,
            )
    elif feature == "bones":
        h = _hands(coords)
        out = np.stack([h[:, :, b] - h[:, :, a] for a, b in HAND_BONES], axis=2)
        out = (out * pres[:, :, None, None]).reshape(len(coords), -1)
    elif feature == "distances":
        h = _hands(coords)
        out = np.stack(
            [np.linalg.norm(h[:, :, b] - h[:, :, a], axis=-1) for a, b in DIST_PAIRS], axis=2
        )
        out = (out * pres[:, :, None]).reshape(len(coords), -1)
    else:
        raise ValueError(f"Biểu diễn không hợp lệ: {feature}")
    return np.ascontiguousarray(out, dtype=np.float32)


@dataclass
class SplitData:
    stems: list
    frames: list  # list[(N_i, D)] đã chuẩn hóa StandardScaler
    presence: list  # list[(N_i, 2)] cờ dùng cho bộ lọc cửa sổ
    labels: list  # list[(N_i,)]


def load_dataset(
    landmark_dir: Path,
    split: dict,
    feature: str,
    use_imputation: bool,
    flags_as_features: bool = False,
    imputation_policy: str = "auto",
):
    """Load features; auto selects one-observed-hand filling for WiLoR manifests."""
    from sklearn.preprocessing import StandardScaler

    policy = resolve_imputation_policy(landmark_dir, imputation_policy)
    raw = {}
    for part in ("train", "val", "test"):
        stems, feats, pres, labs = [], [], [], []
        for r in split[part]:
            stem = r["video_stem"]
            with np.load(Path(landmark_dir) / f"{stem}.npz") as d:
                c, p, y = d["coords"], d["presence"].astype(np.uint8), d["labels"].astype(np.int64)
            if not (len(c) == len(p) == len(y)) or c.shape[1] != 126:
                raise ValueError(f"Kích thước landmark không hợp lệ: {stem}")
            if use_imputation:
                c, p, flags = impute(c, p, policy=policy)
            else:
                flags = np.zeros_like(p)
            x = featurize(c, p, feature)
            if flags_as_features:
                x = np.concatenate([x, flags.astype(np.float32)], axis=1)
            stems.append(stem)
            feats.append(x)
            pres.append(p)
            labs.append(y)
        raw[part] = SplitData(stems, feats, pres, labs)

    scaler = StandardScaler().fit(np.concatenate(raw["train"].frames))
    for part in raw.values():
        part.frames = [scaler.transform(x).astype(np.float32) for x in part.frames]
    return raw, scaler


def window_starts(presence: np.ndarray, labels: np.ndarray, T: int) -> np.ndarray:
    """Vị trí bắt đầu các cửa sổ hợp lệ trong một video (stride 1)."""
    n = len(labels)
    if n < T:
        return np.zeros(0, np.int64)
    ok = presence.any(axis=1).astype(np.int64)
    full = np.convolve(ok, np.ones(T, np.int64), mode="valid") == T
    last = labels[T - 1 :]
    keep = full & (last >= 0) & (last < NUM_CLASSES)
    return np.flatnonzero(keep).astype(np.int64)


class WindowTensor:
    """Giữ toàn bộ khung trên thiết bị, chỉ dựng cửa sổ của batch hiện tại."""

    def __init__(self, data: SplitData, T: int, device):
        import torch

        offsets = np.cumsum([0] + [len(x) for x in data.frames[:-1]])
        starts, vids, ys = [], [], []
        for i, (p, y) in enumerate(zip(data.presence, data.labels)):
            s = window_starts(p, y, T)
            starts.append(offsets[i] + s)
            vids.append(np.full(len(s), i, np.int64))
            ys.append(y[s + T - 1])
        self.global_start = np.concatenate(starts)
        self.video_index = np.concatenate(vids)
        self.local_end = self.global_start + T - 1 - offsets[self.video_index]
        self.frames = torch.from_numpy(np.concatenate(data.frames)).to(device)
        self.starts = torch.from_numpy(self.global_start).to(device)
        self.targets = torch.from_numpy(np.concatenate(ys)).to(device)
        self.steps = torch.arange(T, device=device)
        self.T = T

    def __len__(self):
        return len(self.starts)

    def batches(self, batch_size=256, shuffle=False, generator=None):
        import torch

        n = len(self.starts)
        order = (
            torch.randperm(n, device=self.starts.device, generator=generator)
            if shuffle
            else torch.arange(n, device=self.starts.device)
        )
        for idx in order.split(batch_size):
            yield self.frames[self.starts[idx, None] + self.steps], self.targets[idx]
