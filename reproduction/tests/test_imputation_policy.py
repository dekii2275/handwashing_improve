"""Single-observation interpolation must never invent presence in empty frames."""

import json

import numpy as np
import pytest

from reproduction.data import impute, load_dataset, resolve_imputation_policy, window_starts
from reproduction.train import PAPER_BEST, TRAIN_DEFAULTS, run_id


def test_only_missing_slot_in_original_one_hand_frames_is_filled():
    presence = np.array([[1, 1], [0, 1], [0, 0], [1, 0], [1, 1]], np.uint8)
    coords = np.zeros((5, 2, 63), np.float32)
    for i, slot in zip(*np.nonzero(presence)):
        coords[i, slot] = 100 * slot + 10 * i + np.arange(63) / 100
    raw = coords.reshape(5, 126)
    filled, present, flags = impute(raw, presence, policy="single_observed_hand")
    assert flags.tolist() == [[0, 0], [1, 0], [0, 0], [0, 1], [0, 0]]
    assert present.tolist() == [[1, 1], [1, 1], [0, 0], [1, 1], [1, 1]]
    np.testing.assert_allclose(filled[1, :63], 10 + np.arange(63) / 100, atol=1e-5)
    np.testing.assert_allclose(filled[3, 63:], 130 + np.arange(63) / 100, atol=1e-5)
    assert np.all(filled[2] == 0)
    observed = presence.repeat(63, axis=1).astype(bool)
    np.testing.assert_array_equal(filled[observed], raw[observed])
    _, old_presence, old_flags = impute(raw, presence)
    assert old_flags[2].tolist() == [1, 1]
    assert len(window_starts(old_presence, np.zeros(5), 3)) == 3
    assert len(window_starts(present, np.zeros(5), 3)) == 0
    assert presence[1].tolist() == [0, 1]


def test_one_observed_hand_does_not_remove_two_anchor_requirement():
    presence = np.array([[0, 1], [0, 0], [1, 0], [0, 1]], np.uint8)
    coords = presence.repeat(63, axis=1).astype(np.float32)
    filled, present, flags = impute(coords, presence, policy="single_observed_hand")
    assert flags.tolist() == [[0, 0], [0, 0], [0, 1], [0, 0]]
    assert np.all(filled[1] == 0) and present[1].tolist() == [0, 0]


def test_wilor_loader_auto_policy_and_run_provenance(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"settings": {"coordinate_source": "joints_3d_model"}}), encoding="utf-8"
    )
    assert resolve_imputation_policy(tmp_path) == "single_observed_hand"
    assert resolve_imputation_policy(tmp_path, "baseline") == "baseline"
    presence = np.array([[1, 1], [0, 1], [0, 0], [1, 1]], np.uint8)
    coords = presence.repeat(63, axis=1).astype(np.float32)
    np.savez(
        tmp_path / "sample.npz", coords=coords, presence=presence, labels=np.zeros(4, np.int64)
    )
    split = {"train": [{"video_stem": "sample"}], "val": [], "test": []}
    current, _ = load_dataset(tmp_path, split, "norm_loc", True)
    old, _ = load_dataset(tmp_path, split, "norm_loc", True, imputation_policy="baseline")
    assert current["train"].presence[0][1].tolist() == [1, 1]
    assert current["train"].presence[0][2].tolist() == [0, 0]
    assert old["train"].presence[0][2].tolist() == [1, 1]
    cfg = {**TRAIN_DEFAULTS, **PAPER_BEST["cnn"]}
    original_id = run_id(cfg)
    assert run_id({**cfg, "imputation_policy": "baseline"}) == original_id
    assert run_id({**cfg, "imputation_policy": "single_observed_hand"}) != original_id
    manifest.write_text('{"settings": {"mediapipe_version": "1.2.0"}}', encoding="utf-8")
    assert resolve_imputation_policy(tmp_path) == "baseline"
    with pytest.raises(ValueError):
        impute(coords, presence, policy="typo")


def test_short_gap_fills_only_runs_up_to_eight_frames_including_empty_frames():
    from reproduction.data import SHORT_GAP_FRAMES

    assert SHORT_GAP_FRAMES == 8
    n = 1 + 8 + 1 + 9 + 1
    presence = np.zeros((n, 2), np.uint8)
    presence[[0, 9, 19], 0] = 1  # hand 0: gap of 8 frames, then a gap of 9 frames
    coords = np.zeros((n, 126), np.float32)
    coords[presence[:, 0] == 1, :63] = np.arange(n)[presence[:, 0] == 1, None]
    filled, present, flags = impute(coords, presence, policy="short_gap")
    assert present[1:9, 0].all() and flags[1:9, 0].all()
    assert not present[10:19, 0].any() and not flags[10:19, 0].any()
    np.testing.assert_allclose(filled[4, :63], 4.0, atol=1e-5)
    assert not present[:, 1].any()
    _, base_present, _ = impute(coords, presence, policy="baseline")
    assert base_present[10:19, 0].all()
    np.testing.assert_array_equal(
        impute(coords, presence, policy="baseline")[0][presence.repeat(63, axis=1) == 1],
        coords[presence.repeat(63, axis=1) == 1],
    )
