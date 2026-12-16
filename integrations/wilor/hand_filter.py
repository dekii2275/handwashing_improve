"""Keep the highest-confidence detection per side; deduplicate overflow geometry.

Tracking runs internally to provide temporal slot metadata. Public hands
always retain their original detector labels, order, scores and coordinates.
Estimated slot identities are separate metadata, not verified anatomical labels.
"""

import math
from copy import deepcopy
from dataclasses import asdict, dataclass
from itertools import product

import numpy as np

SIDES = ("Left", "Right")
PALM = [0, 5, 9, 13, 17]


@dataclass(frozen=True)
class FilterConfig:
    # Distances below are fractions of the mean bbox diagonal, not pixels.
    duplicate_iou: float = 0.45
    duplicate_containment: float = 0.85
    duplicate_joint_distance: float = 0.10
    duplicate_palm_distance: float = 0.15
    # Near-identical boxes with conflicting sides can produce different fingers.
    conflicting_iou: float = 0.90
    conflicting_joint_distance: float = 0.30
    conflicting_palm_distance: float = 0.12
    conflicting_wrist_distance: float = 0.30
    max_missing_seconds: float = 0.5
    match_box_gate: float = 0.70
    match_palm_gate: float = 0.65
    match_joint_gate: float = 0.90
    handedness_penalty: float = 0.25
    missing_cost: float = 0.85
    ambiguity_margin: float = 0.10

    def __post_init__(self):
        for name, value in asdict(self).items():
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("duplicate_iou", "duplicate_containment", "conflicting_iou"):
            if getattr(self, name) > 1:
                raise ValueError(f"{name} must be <= 1")


def _geometry(hand):
    box = np.asarray(hand["bbox_xyxy"], dtype=float)
    points = np.asarray(hand["keypoints_2d_pixels"], dtype=float)
    score = float(hand["detector_score"])
    if (
        box.shape != (4,)
        or points.shape != (21, 2)
        or not np.isfinite(box).all()
        or not np.isfinite(points).all()
        or np.any(box[2:] <= box[:2])
        or not math.isfinite(score)
        or not 0 <= score <= 1
        or hand["side"] not in SIDES
    ):
        raise ValueError("Invalid bbox, 21 projected joints, score, or side")
    return box, points


def pair_metrics(a, b):
    """Keep absolute pose locations: similar finger shape alone is insufficient."""
    ba, pa = _geometry(a)
    bb, pb = _geometry(b)
    intersection = np.maximum(0, np.minimum(ba[2:], bb[2:]) - np.maximum(ba[:2], bb[:2]))
    intersection = float(np.prod(intersection))
    area_a, area_b = float(np.prod(ba[2:] - ba[:2])), float(np.prod(bb[2:] - bb[:2]))
    scale = max(1.0, (np.linalg.norm(ba[2:] - ba[:2]) + np.linalg.norm(bb[2:] - bb[:2])) / 2)
    distances = np.linalg.norm(pa - pb, axis=1) / scale
    return {
        "iou": intersection / (area_a + area_b - intersection),
        "containment": intersection / min(area_a, area_b),
        "joint_distance": float(np.median(distances)),
        "palm_distance": float(np.linalg.norm(pa[PALM].mean(0) - pb[PALM].mean(0)) / scale),
        "wrist_distance": float(distances[0]),
    }


def duplicate_reason(a, b, metrics, config):
    overlap = (
        metrics["iou"] >= config.duplicate_iou
        or metrics["containment"] >= config.duplicate_containment
    )
    if (
        overlap
        and metrics["joint_distance"] <= config.duplicate_joint_distance
        and metrics["palm_distance"] <= config.duplicate_palm_distance
    ):
        return "overlap_and_matching_joints"
    if (
        a["side"] != b["side"]
        and metrics["iou"] >= config.conflicting_iou
        and metrics["joint_distance"] <= config.conflicting_joint_distance
        and metrics["palm_distance"] <= config.conflicting_palm_distance
        and metrics["wrist_distance"] <= config.conflicting_wrist_distance
    ):
        return "near_identical_box_conflicting_side"
    return None


def suppress_duplicates(hands, config=None, *, unique_sides=False, geometry=True):
    """Confidence-ordered suppression, independent of detector Left/Right classes.

    Compare to retained detections only: a suppressed intermediate detection must
    not transitively suppress another physical hand. Return source indices and
    auditable reasons. Invalid detections are explicitly rejected.
    With unique_sides=True, choose the highest score per detector side before
    geometry suppression; input order breaks score ties. geometry=False skips
    spatial suppression while retaining the optional per-side selection.
    """
    config = config or FilterConfig()
    valid, rejected = [], []
    for index, hand in enumerate(hands):
        try:
            _geometry(hand)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            rejected.append(
                {"source_index": index, "reason": "invalid_detection", "detail": str(exc)}
            )
        else:
            valid.append(index)
    ordered = sorted(valid, key=lambda i: (-hands[i]["detector_score"], i))
    if unique_sides:
        winners, candidates = {}, []
        for index in ordered:
            side = hands[index]["side"]
            if side in winners:
                winner = winners[side]
                rejected.append(
                    {
                        "source_index": index,
                        "reason": "duplicate",
                        "rule": "same_side_lower_confidence",
                        "kept_source_index": winner,
                        "detector_score": float(hands[index]["detector_score"]),
                        "kept_detector_score": float(hands[winner]["detector_score"]),
                    }
                )
            else:
                winners[side] = index
                candidates.append(index)
        ordered = candidates
    kept = []
    for index in ordered:
        for winner in kept:
            if not geometry:
                continue
            metrics = pair_metrics(hands[winner], hands[index])
            reason = duplicate_reason(hands[winner], hands[index], metrics, config)
            if reason:
                rejected.append(
                    {
                        "source_index": index,
                        "reason": "duplicate",
                        "rule": reason,
                        "kept_source_index": winner,
                        "metrics": metrics,
                    }
                )
                break
        else:
            kept.append(index)
    return kept, rejected


@dataclass
class _Track:
    track_id: int
    frame: int
    hand: dict
    velocity: np.ndarray


class TwoHandFilter:
    """Create one instance per video. Call update for consecutive source frames.

    No future frames, interpolation, pose smoothing, or left-to-right image sort.
    Repeated detector labels keep only their highest-confidence detection, with
    input order breaking ties. Geometry suppression additionally runs on >2-hand
    frames. Empty, single-hand and Left+Right frames pass through unchanged.
    slot_side is separate metadata for temporal matching, not a detector relabel.
    """

    def __init__(self, fps, config=None):
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("fps must be finite and positive")
        self.fps = float(fps)
        self.config = config or FilterConfig()
        self.tracks = [None, None]
        self.last_frame = None
        self.next_track_id = 0

    def _cost(self, slot, hand, frame):
        track = self.tracks[slot]
        confidence_cost = 0.08 * (1 - hand["detector_score"])
        if track is None:
            return (
                0.35
                + confidence_cost
                + self.config.handedness_penalty * (hand["side"] != SIDES[slot])
            )
        old_box, old_points = _geometry(track.hand)
        box, points = _geometry(hand)
        # Short extrapolation helps crossing hands; never extrapolate a long gap.
        predicted = old_points + min(frame - track.frame, 2) * track.velocity
        old_center = (old_box[:2] + old_box[2:]) / 2
        center = (box[:2] + box[2:]) / 2
        predicted_center = old_center + min(frame - track.frame, 2) * track.velocity
        scale = max(
            1.0, (np.linalg.norm(box[2:] - box[:2]) + np.linalg.norm(old_box[2:] - old_box[:2])) / 2
        )
        palm = np.linalg.norm(points[PALM].mean(0) - predicted[PALM].mean(0)) / scale
        joint = np.median(np.linalg.norm(points - predicted, axis=1)) / scale
        wrist = np.linalg.norm(points[0] - predicted[0]) / scale
        box_distance = np.linalg.norm(center - predicted_center) / scale
        allowance = min(0.20, 0.03 * (frame - track.frame - 1))
        if box_distance > self.config.match_box_gate + allowance or (
            palm > self.config.match_palm_gate + allowance
            and joint > self.config.match_joint_gate + allowance
        ):
            return math.inf
        size = abs(math.log(np.prod(box[2:] - box[:2]) / np.prod(old_box[2:] - old_box[:2])))
        side_cost = self.config.handedness_penalty * (hand["side"] != SIDES[slot])
        return float(
            0.35 * box_distance
            + 0.30 * palm
            + 0.20 * joint
            + 0.05 * wrist
            + 0.05 * min(size, 3)
            + side_cost
            + confidence_cost
        )

    def update(self, frame, hands):
        if not isinstance(frame, (int, np.integer)) or frame < 0:
            raise ValueError("frame must be a nonnegative integer")
        if self.last_frame is not None and frame != self.last_frame + 1:
            raise ValueError(
                "Pass consecutive frames, including empty frames; reset for a new video"
            )
        overflow = len(hands) > 2
        if not overflow:
            # Malformed small-frame input remains an explicit error.
            for hand in hands:
                _geometry(hand)
        self.last_frame = int(frame)
        for slot, track in enumerate(self.tracks):
            # Number of intervening absent frames (a detection may return now).
            if track and (frame - track.frame - 1) / self.fps > self.config.max_missing_seconds:
                self.tracks[slot] = None
        kept, rejected = suppress_duplicates(
            hands, self.config, unique_sides=True, geometry=overflow
        )
        filter_applied = overflow or bool(rejected)
        geometry_costs = {
            (slot, i): self._cost(slot, hands[i], frame) for slot in range(2) for i in kept
        }
        # Association failure must not drop a valid retained detection. Start a
        # new track when it cannot be matched to either prior track instead.
        costs = {
            (slot, i): cost
            if math.isfinite(cost)
            else (
                0.50
                + self.config.handedness_penalty * (hands[i]["side"] != SIDES[slot])
                + 0.08 * (1 - hands[i]["detector_score"])
            )
            for (slot, i), cost in geometry_costs.items()
        }
        # Associate every retained detection when <=2 remain. Only an overflowing
        # frame can need selection between more than two retained candidates.
        best, best_cost = (None, None), math.inf
        alternatives = []
        for assignment in product([None] + kept, repeat=2):
            if sum(i is not None for i in assignment) != min(2, len(kept)):
                continue
            if assignment[0] is not None and assignment[0] == assignment[1]:
                continue
            cost = sum(
                self.config.missing_cost if i is None else costs[slot, i]
                for slot, i in enumerate(assignment)
            )
            alternatives.append((assignment, cost))
            if cost < best_cost:
                best, best_cost = assignment, cost
        slots = [None, None]
        for slot, index in enumerate(best):
            if index is None:
                continue
            source = hands[index]
            old = self.tracks[slot] if math.isfinite(geometry_costs[slot, index]) else None
            box, points = _geometry(source)
            velocity = np.zeros(2)
            if old is not None:
                previous_box, _ = _geometry(old.hand)
                # Bbox centers are less affected by hallucinated wrist/finger poses.
                movement = ((box[:2] + box[2:]) - (previous_box[:2] + previous_box[2:])) / (
                    2 * (frame - old.frame)
                )
                limit = 0.25 * np.linalg.norm(box[2:] - box[:2])
                movement *= min(1.0, limit / max(float(np.linalg.norm(movement)), 1e-9))
                velocity = 0.25 * old.velocity + 0.75 * movement
                track_id = old.track_id
            else:
                track_id = self.next_track_id
                self.next_track_id += 1
            hand = deepcopy(source)
            margin = (
                min(
                    (cost for assignment, cost in alternatives if assignment[slot] != index),
                    default=best_cost + self.config.missing_cost,
                )
                - best_cost
            )
            hand.update(
                slot_side=SIDES[slot],
                detector_side=source["side"],
                source_index=int(index),
                track_id=track_id,
                side_reassigned=False,
                slot_disagrees_with_detector=source["side"] != SIDES[slot],
                assignment_cost=costs[slot, index],
                assignment_margin=float(margin),
                identity_ambiguous=margin < self.config.ambiguity_margin,
                observed=True,
            )
            slots[slot] = hand
            self.tracks[slot] = _Track(track_id, frame, deepcopy(source), velocity)
        for index in kept:
            if index not in best:
                rejected.append(
                    {
                        "source_index": index,
                        "reason": "unassigned",
                        "slot_costs": [
                            costs[s, index] if math.isfinite(costs[s, index]) else None
                            for s in range(2)
                        ],
                    }
                )
        selected_indices = sorted(i for i in best if i is not None)
        return {
            "frame": int(frame),
            "raw_count": len(hands),
            "slots": slots,
            "presence": [int(h is not None) for h in slots],
            "hands": [deepcopy(hands[i]) for i in selected_indices],
            "source_indices": selected_indices,
            "filter_applied": filter_applied,
            "rejected": rejected,
        }
