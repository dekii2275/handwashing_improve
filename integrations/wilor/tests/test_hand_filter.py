"""Physical-hand selection regressions, without loading WiLoR or CUDA."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from integrations.wilor.hand_filter import FilterConfig, TwoHandFilter, suppress_duplicates


def hand(x=0, side="Left", score=0.8):
    points = np.column_stack([np.linspace(20, 80, 21) + x, np.linspace(10, 90, 21)])
    return {
        "side": side,
        "detector_score": score,
        "bbox_xyxy": [x, 0, x + 100, 100],
        "keypoints_2d_pixels": points.tolist(),
        "joints_3d_model": np.zeros((21, 3)).tolist(),
    }


def test_duplicate_reduction_keeps_lower_confidence_distinct_hand():
    hands = [hand(score=0.9), hand(2, score=0.8), hand(220, "Right", 0.4)]
    original = deepcopy(hands)
    result = TwoHandFilter(16).update(0, hands)
    assert result["source_indices"] == [0, 2]
    assert result["presence"] == [1, 1]
    assert result["rejected"][0]["kept_source_index"] == 0
    assert hands == original


def test_conflicting_sides_do_not_protect_duplicate():
    kept, rejected = suppress_duplicates([hand(score=0.4), hand(1, "Right", 0.7)])
    assert kept == [1] and rejected[0]["source_index"] == 0


def test_conflicting_side_duplicate_with_different_finger_reconstruction():
    a, b = hand(), hand(side="Right", score=0.5)
    points = np.asarray(b["keypoints_2d_pixels"])
    points[[i for i in range(21) if i not in [0, 5, 9, 13, 17]], 0] += 40
    b["keypoints_2d_pixels"] = points.tolist()
    kept, rejected = suppress_duplicates([a, b])
    assert kept == [0]
    assert rejected[0]["rule"] == "near_identical_box_conflicting_side"


def test_overlapping_boxes_alone_do_not_suppress_real_second_hand():
    a, b = hand(), hand(side="Right")
    # Identical boxes but distinct absolute palm/joint positions.
    b["keypoints_2d_pixels"] = (np.array(b["keypoints_2d_pixels"]) + [45, 0]).tolist()
    assert suppress_duplicates([a, b])[0] == [0, 1]


def test_suppressed_intermediate_cannot_bridge_two_groups():
    cfg = FilterConfig(duplicate_joint_distance=0.10)
    kept, rejected = suppress_duplicates(
        [hand(0, score=0.9), hand(12, score=0.8), hand(24, score=0.7)], cfg
    )
    assert kept == [0, 2] and len(rejected) == 1


def test_tracking_metadata_does_not_relabel_or_reorder_passthrough_hands():
    tracker = TwoHandFilter(16)
    first = tracker.update(0, [hand(), hand(200, "Right")])
    detections = [hand(200, "Left"), hand(0, "Right")]
    second = tracker.update(1, detections)
    assert second["hands"] == detections
    assert [h["source_index"] for h in second["slots"]] == [1, 0]
    assert all(h["slot_disagrees_with_detector"] for h in second["slots"])
    assert not any(h["side_reassigned"] for h in second["slots"])
    assert [h["track_id"] for h in first["slots"]] == [h["track_id"] for h in second["slots"]]


def test_crossing_hands_do_not_use_image_left_right_order():
    tracker = TwoHandFilter(16)
    for frame, (left_x, right_x) in enumerate([(0, 200), (60, 140), (140, 60)]):
        result = tracker.update(frame, [hand(right_x, "Right"), hand(left_x, "Left")])
        assert [h["source_index"] for h in result["slots"]] == [1, 0]


def test_missing_slot_never_filled_by_prediction_or_copy():
    tracker = TwoHandFilter(16)
    tracker.update(0, [hand(), hand(200, "Right")])
    one = tracker.update(1, [hand(2)])
    assert one["presence"] == [1, 0] and one["slots"][1] is None
    assert tracker.update(2, [])["slots"] == [None, None]


@pytest.mark.parametrize("side", ["Left", "Right"])
@pytest.mark.parametrize("scores,winner", [([0.3, 0.9], 1), ([0.9, 0.3], 0), ([0.8, 0.8], 0)])
def test_two_same_side_keep_highest_confidence_even_with_distinct_geometry(side, scores, winner):
    detections = [hand(side=side, score=scores[0]), hand(200, side, scores[1])]
    original = deepcopy(detections)
    result = TwoHandFilter(16).update(0, detections)
    assert result["hands"] == [detections[winner]]
    assert result["source_indices"] == [winner]
    assert sum(result["presence"]) == 1
    assert result["filter_applied"]
    rejection = result["rejected"][0]
    assert rejection["source_index"] == 1 - winner
    assert rejection["kept_source_index"] == winner
    assert rejection["rule"] == "same_side_lower_confidence"
    assert detections == original


def test_tracking_cannot_prefer_lower_confidence_same_side_detection():
    tracker = TwoHandFilter(16)
    tracker.update(0, [hand()])
    detections = [hand(score=0.7), hand(2000, score=0.9), hand(4000, "Right", 0.2)]
    result = tracker.update(1, detections)
    assert result["source_indices"] == [1, 2]
    assert result["hands"] == detections[1:]


def test_track_reacquisition_and_timeout():
    tracker = TwoHandFilter(4, FilterConfig(max_missing_seconds=0.5))
    identity = tracker.update(0, [hand()])["slots"][0]["track_id"]
    tracker.update(1, [])
    tracker.update(2, [])
    assert tracker.update(3, [hand()])["slots"][0]["track_id"] == identity
    for frame in [4, 5, 6]:
        tracker.update(frame, [])
    assert tracker.update(7, [hand()])["slots"][0]["track_id"] != identity


def test_far_detection_preserved_but_restarts_track():
    tracker = TwoHandFilter(16)
    first = tracker.update(0, [hand()])
    detections = [hand(2000)]
    result = tracker.update(1, detections)
    assert result["hands"] == detections and result["presence"] == [1, 0]
    assert result["slots"][0]["track_id"] != first["slots"][0]["track_id"]


def test_invalid_input_is_auditable_and_no_nonfinite_output():
    a = hand()
    a["keypoints_2d_pixels"][0][0] = float("nan")
    with pytest.raises(ValueError):
        TwoHandFilter(16).update(0, [a])
    result = TwoHandFilter(16).update(0, [a, hand(200), hand(400, "Right")])
    assert result["rejected"][0]["reason"] == "invalid_detection"
    json.dumps(result, allow_nan=False)
    tracker = TwoHandFilter(16)
    tracker.update(0, [])
    with pytest.raises(ValueError, match="consecutive"):
        tracker.update(2, [])
    with pytest.raises(ValueError):
        TwoHandFilter(0)


def test_recorded_304_duplicate_without_discarding_real_other_hand():
    source = (
        Path(__file__).resolve().parents[3] / "results_wilor/comparison_hard_validation/wilor.json"
    )
    if not source.exists():
        pytest.skip("Optional recorded WiLoR run is unavailable")
    record = json.loads(source.read_text("utf-8"))["frames"][304]
    result = TwoHandFilter(16).update(304, record["hands"])
    assert [h["source_index"] for h in result["slots"]] == [0, 2]
    assert any(r["source_index"] == 1 and r["reason"] == "duplicate" for r in result["rejected"])


def test_recorded_sequence_removes_same_side_pairs_and_preserves_other_small_frames():
    source = (
        Path(__file__).resolve().parents[3] / "results_wilor/comparison_hard_validation/wilor.json"
    )
    if not source.exists():
        pytest.skip("Optional recorded WiLoR run is unavailable")
    raw = json.loads(source.read_text("utf-8"))["frames"]
    tracker = TwoHandFilter(16)
    results = [tracker.update(r["frame"], r["hands"]) for r in raw]
    assert results[304]["source_indices"] == [0, 2]
    assert sum(r["filter_applied"] for r in results) == 33
    for original, result in zip(raw, results):
        sources = result["source_indices"]
        assert len(sources) == len(set(sources)) <= 2
        assert result["presence"] == [int(h is not None) for h in result["slots"]]
        assert len(sources) + len(result["rejected"]) == len(original["hands"])
        assert result["hands"] == [original["hands"][i] for i in sources]
        assert len({h["side"] for h in result["hands"]}) == len(sources)
        same_side = len({h["side"] for h in original["hands"]}) < len(original["hands"])
        if len(original["hands"]) <= 2 and not same_side:
            assert result["hands"] == original["hands"]
            assert not result["filter_applied"] and result["rejected"] == []
        elif len(original["hands"]) == 2:
            winner = max(range(2), key=lambda i: original["hands"][i]["detector_score"])
            assert sources == [winner]
            assert result["rejected"][0]["rule"] == "same_side_lower_confidence"
    assert results[78]["hands"] == raw[78]["hands"]  # User-reported two-hand case.


@pytest.mark.parametrize("detections", [[], [hand()], [hand(), hand(1, "Right")]])
def test_passthrough_unique_sides_even_when_two_hands_match_duplicate_geometry(detections):
    tracker = TwoHandFilter(16)
    tracker.update(0, [hand(200), hand(400, "Right")])
    result = tracker.update(1, detections)
    assert result["hands"] == detections
    assert result["source_indices"] == list(range(len(detections)))
    assert result["rejected"] == [] and not result["filter_applied"]
