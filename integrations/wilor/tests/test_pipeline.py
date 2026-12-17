"""High-impact experiment gates: avoid test leakage, wrong joins and unsafe resume."""

import json

import numpy as np
import pytest

from integrations.wilor.cnn_experiment import paired_indices, prediction_keys, smoke_gate
from integrations.wilor.pipeline import Job, quarantine_incomplete
from reproduction.common import sha256_file
from reproduction.data import SplitData
from reproduction.train import train_one


def test_prediction_join_uses_video_and_frame_not_array_order():
    first = prediction_keys(["a", "b", "a"], [3, 3, 4])
    second = prediction_keys(["b", "a", "c"], [3, 4, 3])
    a, b = paired_indices(first, second)
    assert a.tolist() == [1, 2] and b.tolist() == [0, 1]
    with pytest.raises(ValueError, match="Duplicate"):
        prediction_keys(["a", "a"], [3, 3])


def test_smoke_requires_finite_decreasing_loss():
    assert smoke_gate([{"train_loss": 2}, {"train_loss": 1}])["passed"]
    for losses in ([1, 2], [1, float("nan")], [1]):
        with pytest.raises(RuntimeError):
            smoke_gate([{"train_loss": x} for x in losses])


def test_resume_keeps_completed_files_and_quarantines_only_unregistered_video(
    tmp_path, monkeypatch
):
    import integrations.wilor.pipeline as pipeline

    monkeypatch.setattr(pipeline, "ROOT", tmp_path)
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "done.npz").write_bytes(b"complete")
    (cache / "partial.npz").write_bytes(b"interrupted")
    (cache / "partial.audit.json.part").write_bytes(b"audit")
    moved = quarantine_incomplete(cache, {"done", "partial"}, {"done"})
    assert (cache / "done.npz").read_bytes() == b"complete"
    assert not (cache / "partial.npz").exists()
    assert len(moved) == 2
    assert any((cache / name).read_bytes() == b"interrupted" for name in moved)
    assert quarantine_incomplete(cache, {"done", "partial"}, {"done"}) == []
    with pytest.raises(ValueError, match="inside the workspace"):
        quarantine_incomplete(tmp_path.parent / "outside", {"partial"}, set())


def test_running_job_refuses_changed_code(tmp_path, monkeypatch):
    import integrations.wilor.pipeline as pipeline

    monkeypatch.setattr(pipeline, "ROOT", tmp_path)
    source = tmp_path / "source.py"
    source.write_text("original", encoding="utf-8")
    job = Job(tmp_path, tmp_path / "cache", {"code_sha256": {"source.py": sha256_file(source)}})
    job.frozen_check()
    source.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="Code changed"):
        job.frozen_check()


def test_validation_only_training_never_reads_or_predicts_test(tmp_path):
    torch = pytest.importorskip("torch")  # not installed in the minimal Python 3.10 CI job

    torch.set_num_threads(1)
    rng = np.random.default_rng(42)
    sample = SplitData(
        ["synthetic"],
        [rng.normal(size=(8, 6)).astype(np.float32)],
        [np.ones((8, 2), np.uint8)],
        [np.arange(8) % 7],
    )
    cfg = {
        "arch": "cnn",
        "feature": "raw",
        "impute": False,
        "T": 3,
        "filters": 4,
        "kernel": 3,
        "layers": 2,
        "pooling": "avg",
        "seed": 42,
        "epochs": 2,
        "lr": 0.001,
        "batch_size": 4,
    }
    result = train_one(
        cfg,
        {"train": sample, "val": sample},
        tmp_path,
        torch.device("cpu"),
        verbose=False,
        evaluate_test=False,
    )
    assert result["evaluate_test"] is False and "test" not in result
    directory = tmp_path / result["run_id"]
    assert not (directory / "probs_test.npz").exists()
    with np.load(directory / "probs_val.npz", allow_pickle=False) as predictions:
        assert predictions["pred"].shape == predictions["y"].shape
    assert json.loads((directory / "config.json").read_text())["evaluate_test"] is False
    with pytest.raises(ValueError, match="different test-evaluation"):
        train_one(
            cfg, {"train": sample, "val": sample}, tmp_path, torch.device("cpu"), evaluate_test=True
        )
