"""Training-cache contract regressions; no WiLoR model or CUDA needed."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from integrations.wilor.export_cache import (
    JOINT_NAMES,
    pack_frame,
    validate_cache,
    verify_joint_order,
)
from integrations.wilor.hand_filter import TwoHandFilter
from reproduction.data import featurize, impute, window_starts


def detection(side="Left", score=0.8, offset=0):
    joints = np.arange(63, dtype=np.float32).reshape(21, 3) / 100
    joints[:, 0] = -joints[:, 0] if side == "Left" else joints[:, 0]
    joints += offset
    return {
        "side": side,
        "detector_score": score,
        "joints_3d_model": joints.tolist(),
        "keypoints_2d_pixels": (np.arange(42).reshape(21, 2) + offset).tolist(),
        "bbox_xyxy": [offset, 0, offset + 100, 100],
        "camera_translation_estimated": [0.1, 0.2, 2.0],
    }


UPSTREAM_MANO = (
    Path(__file__).resolve().parents[3] / "third_party/WiLoR/wilor/models/mano_wrapper.py"
)


@pytest.mark.skipif(
    not UPSTREAM_MANO.is_file(), reason="WiLoR submodule not checked out (CI without submodules)"
)
def test_upstream_joint_order_and_finger_chains():
    assert len(verify_joint_order()) == 64
    assert len(JOINT_NAMES) == 21
    assert [JOINT_NAMES[i] for i in [0, 4, 8, 12, 16, 20]] == [
        "wrist",
        "thumb_tip",
        "index_tip",
        "middle_tip",
        "ring_tip",
        "pinky_tip",
    ]


def test_cache_uses_original_side_even_when_tracking_slots_disagree():
    left, right = detection(), detection("Right", offset=200)
    result = {
        "hands": [right, left],
        "source_indices": [0, 2],
        "slots": [{**right, "slot_side": "Left"}, {**left, "slot_side": "Right"}],
    }
    original = deepcopy(result)
    packed = pack_frame(result)
    np.testing.assert_array_equal(
        packed["coords"][:63], np.asarray(left["joints_3d_model"], np.float32).ravel()
    )
    np.testing.assert_array_equal(
        packed["coords"][63:], np.asarray(right["joints_3d_model"], np.float32).ravel()
    )
    assert packed["source_indices"].tolist() == [2, 0]
    assert packed["coords"][3] < 0  # Never reflect the restored left X a second time.
    assert packed["coords"][0] == 0  # Camera translation must not be added.
    assert result == original


def test_same_side_filter_and_missing_slot_are_observations_only():
    low, high = detection("Right", 0.4), detection("Right", 0.9, offset=2)
    result = TwoHandFilter(16).update(0, [low, high])
    packed = pack_frame(result)
    assert packed["presence"].tolist() == [0, 1]
    assert packed["source_indices"].tolist() == [-1, 1]
    assert np.all(packed["coords"][:63] == 0)
    assert packed["confidence"][0] == 0
    np.testing.assert_array_equal(
        packed["coords"][63:], np.asarray(high["joints_3d_model"], np.float32).ravel()
    )
    assert np.all(pack_frame({"hands": [], "source_indices": []})["coords"] == 0)


@pytest.mark.parametrize("bad", ["nan", "shape", "duplicate_side", "duplicate_source"])
def test_invalid_selected_detections_cannot_enter_training_cache(bad):
    hands, indices = [detection()], [0]
    if bad == "nan":
        hands[0]["joints_3d_model"][0][0] = float("nan")
    elif bad == "shape":
        hands[0]["joints_3d_model"] = [[0, 0, 0]]
    elif bad == "duplicate_side":
        hands.append(detection(offset=200))
        indices.append(1)
    else:
        hands.append(detection("Right", offset=200))
        indices.append(0)
    with pytest.raises(ValueError):
        pack_frame({"hands": hands, "source_indices": indices})


def test_npz_roundtrip_and_existing_preprocessing(tmp_path):
    tracker = TwoHandFilter(16)
    rows = [
        pack_frame(tracker.update(i, hands))
        for i, hands in enumerate(
            [
                [detection(offset=1)],
                [],
                [detection(offset=3)],
                [detection("Right", offset=4)],
            ]
        )
    ]
    arrays = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    arrays.update(
        labels=np.array([0, 1, 2, 3], np.int64), fps=np.float32(16), frame_index=np.arange(4)
    )
    path = tmp_path / "cache.npz"
    np.savez_compressed(path, **arrays)
    with np.load(path, allow_pickle=False) as loaded:
        validate_cache(loaded, arrays["labels"])
        normalized = featurize(loaded["coords"], loaded["presence"], "norm_loc").reshape(
            4, 2, 21, 3
        )
        assert np.all(normalized[:, :, 0] == 0)
        assert loaded["presence"][1].tolist() == [0, 0]
        assert window_starts(loaded["presence"], loaded["labels"], 2).tolist() == [2]
        _, presence_imputed, flags = impute(loaded["coords"], loaded["presence"])
        assert presence_imputed[1, 0] == flags[1, 0] == 1
        assert loaded["presence"][1, 0] == 0  # Cached observation remains missing.
    with pytest.raises(ValueError, match="labels differ"):
        validate_cache(arrays, np.array([3, 2, 1, 0]))
    arrays["coords"][1, 0] = 1
    with pytest.raises(ValueError, match="inconsistent"):
        validate_cache(arrays)


def test_audit_counts_observed_and_interpolated_windows_separately():
    from integrations.wilor.audit_cache import cache_statistics

    tracker = TwoHandFilter(16)
    rows = [
        pack_frame(tracker.update(i, [] if i in (24, 25) else [detection(offset=i)]))
        for i in range(50)
    ]
    arrays = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    arrays.update(labels=np.zeros(50, np.int64), fps=np.float32(16), frame_index=np.arange(50))
    stats = cache_statistics(arrays)
    assert stats["windows_no_imputation"] == 0
    assert stats["windows_with_baseline_imputation"] == 3
    assert stats["windows_with_imputation"] == 0
    assert stats["imputed_hand_frames"] == 0
    assert stats["longest_imputed_gap_frames"] == [0, 0]
    assert stats["zero_observed_frames_preserved"] == 2
    assert arrays["presence"][24].tolist() == [0, 0]


def test_identity_review_flags_crossed_matches_without_changing_cache():
    from integrations.wilor.audit_cache import identity_candidates

    tracker = TwoHandFilter(16)
    hands = [detection(offset=0), detection("Right", offset=200)]
    rows = [pack_frame(tracker.update(0, hands))]
    swapped = [detection(offset=200), detection("Right", offset=0)]
    rows.append(pack_frame(tracker.update(1, swapped)))
    arrays = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    original = deepcopy(arrays)
    assert [r["frame"] for r in identity_candidates(arrays)] == [1]
    for key in arrays:
        np.testing.assert_array_equal(arrays[key], original[key])


@pytest.mark.parametrize("case", ["metadata", "truncated", "extra"])
def test_frame_annotation_mismatch_never_writes_a_partial_cache(tmp_path, monkeypatch, case):
    import json
    import sys
    from types import SimpleNamespace

    from integrations.wilor import export_cache
    from reproduction.common import sha256_file

    video, annotation = tmp_path / "video.mp4", tmp_path / "annotation.json"
    video.write_bytes(b"synthetic video source")
    annotation.write_text(json.dumps({"labels": [{"code": 0}, {"code": 1}]}), encoding="utf-8")
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "videos": {
                    "sample": {
                        "video_sha256": sha256_file(video),
                        "annotation_sha256": sha256_file(annotation),
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    class Capture:
        def __init__(self):
            self.index, self.released = 0, False

        def get(self, prop):
            return 16 if prop == 1 else (3 if case == "metadata" else 2)

        def read(self):
            self.index += 1
            total = 1 if case == "truncated" else 3
            return (True, np.zeros((2, 2, 3), np.uint8)) if self.index <= total else (False, None)

        def release(self):
            self.released = True

    capture = Capture()
    monkeypatch.setitem(
        sys.modules,
        "cv2",
        SimpleNamespace(
            VideoCapture=lambda _: capture,
            CAP_PROP_FPS=1,
            CAP_PROP_FRAME_COUNT=2,
        ),
    )
    monkeypatch.setattr(export_cache, "LANDMARK_DIR", tmp_path)
    monkeypatch.setattr(export_cache, "video_paths", lambda _: (video, annotation))
    with pytest.raises(ValueError, match="mismatch|decode failure|extra video frames"):
        export_cache.export_video({"video_stem": "sample"}, "train", tmp_path, lambda _: ([], 0.1))
    assert capture.released
    assert not list(tmp_path.glob("*.npz*"))
