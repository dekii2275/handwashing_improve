"""Scoring rules of the shared-window protocol; pure NumPy, no training."""

import numpy as np
import pytest

from integrations.wilor.policy_grid import apply_rule, bootstrap, confusion, scores
from reproduction.data import _run_lengths


def test_abstain_counts_as_error_without_false_positives():
    metrics = pytest.importorskip("sklearn.metrics")  # not installed in the minimal 3.10 CI job
    accuracy_score, f1_score = metrics.accuracy_score, metrics.f1_score
    rng = np.random.default_rng(0)
    y = rng.integers(0, 7, 500)
    pred = np.where(rng.random(500) < 0.6, y, rng.integers(0, 7, 500))
    pred[rng.random(500) < 0.2] = -1
    acc, f1 = scores(confusion(y, pred))
    assert np.isclose(acc, accuracy_score(y, pred))
    assert np.isclose(
        f1, f1_score(y, pred, labels=list(range(7)), average="macro", zero_division=0)
    )


def test_fallback_uses_reference_then_majority():
    pred = np.array([3, -1, -1, 2])
    reference = np.array([1, 4, -1, -1])
    out, mask = apply_rule(pred, "fallback", reference, majority=0)
    assert out.tolist() == [3, 4, 0, 2] and mask is None
    out, mask = apply_rule(pred, "covered", reference, majority=0)
    assert mask.tolist() == [True, False, False, True]


def test_bootstrap_point_estimate_is_mean_of_seed_differences():
    rng = np.random.default_rng(1)
    videos = np.repeat(np.array([f"v{i}" for i in range(6)]), 50)
    y = rng.integers(0, 7, 300)
    preds_b = [np.where(rng.random(300) < 0.7, y, -1) for _ in range(3)]
    preds_a = [np.where(rng.random(300) < 0.5, y, (y + 1) % 7) for _ in range(3)]
    result = bootstrap(videos, y, preds_b, preds_a, repeats=500)
    expected = np.mean(
        [scores(confusion(y, b))[1] - scores(confusion(y, a))[1] for b, a in zip(preds_b, preds_a)]
    )
    assert np.isclose(result["point_diff_macro_f1"], expected)
    lo, hi = result["ci95_macro_f1"]
    assert lo <= hi


def test_run_lengths():
    assert _run_lengths(np.array([0, 1, 1, 0, 1, 1, 1], bool)).tolist() == [0, 2, 2, 0, 3, 3, 3]
