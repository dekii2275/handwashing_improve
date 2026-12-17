"""Ensure the visualization uses baseline 3D filling without changing CNN data."""

from copy import deepcopy

import numpy as np

from integrations.wilor.visualize_imputation import display_projection, gap_runs
from reproduction.data import impute


def test_display_camera_is_separate_from_exact_cnn_interpolation():
    coords = np.zeros((5, 2, 21, 3), np.float32)
    coords[[0, 4], 0, :, 2] = 0.1
    coords[4, 0, :, 0] = 0.4
    camera = np.zeros((5, 2, 3), np.float32)
    camera[[0, 4], 0, 2] = 2
    camera[4, 0, 0] = 0.4
    coords[1:4, 1, :, 2] = 0.1
    camera[1:4, 1, 2] = 2
    presence = np.zeros((5, 2), np.uint8)
    presence[[0, 4], 0] = 1
    presence[1:4, 1] = 1
    points = np.zeros((5, 2, 21, 2), np.float32)
    for i in (0, 4):
        xyz = coords[i, 0] + camera[i, 0]
        points[i, 0] = xyz[:, :2] / xyz[:, 2:] * 100 + 50
    points[1:4, 1] = 50
    arrays = {
        "camera_translation_estimated": camera,
        "presence": presence,
        "keypoints_2d_pixels": points,
        "image_size_wh": np.array([100, 100]),
    }
    original = deepcopy(arrays)
    filled, present, flags = impute(coords.reshape(5, 126), presence, policy="single_observed_hand")
    expected = filled.copy()
    projected = display_projection(arrays, filled, present, flags, 1)
    np.testing.assert_allclose(projected[2, 0, :, 0], 50 + 0.4 / 2.1 * 100, atol=1e-5)
    np.testing.assert_array_equal(projected[[0, 4]], points[[0, 4]])
    np.testing.assert_array_equal(filled, expected)
    for key in arrays:
        np.testing.assert_array_equal(arrays[key], original[key])
    assert gap_runs(flags) == [
        {
            "slot": 0,
            "side": "Left",
            "start": 1,
            "end": 3,
            "frames": 3,
            "left_anchor": 0,
            "right_anchor": 4,
        }
    ]


def test_no_interpolation_without_two_observed_anchors():
    coords = np.zeros((5, 126), np.float32)
    presence = np.zeros((5, 2), np.uint8)
    presence[2, 0] = 1
    _, present, flags = impute(coords, presence, policy="single_observed_hand")
    np.testing.assert_array_equal(present, presence)
    assert gap_runs(flags) == []


def test_split_fill_runs_keep_real_observed_anchors_across_empty_frames():
    presence = np.array([[1, 0], [0, 1], [0, 0], [0, 0], [0, 1], [1, 0]], np.uint8)
    _, _, flags = impute(np.zeros((6, 126)), presence, policy="single_observed_hand")
    runs = gap_runs(flags, presence)
    left = [r for r in runs if r["slot"] == 0]
    assert [(r["start"], r["end"]) for r in left] == [(1, 1), (4, 4)]
    assert all((r["left_anchor"], r["right_anchor"]) == (0, 5) for r in left)
