"""Pure-file packaging tests; no torch, CUDA, model execution or training."""

import hashlib
import importlib.util
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from integrations.wilor import kaggle_runtime as runtime

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("bootstrap", ROOT / "kaggle/bootstrap.py")
bootstrap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bootstrap)


class PackagingTests(unittest.TestCase):
    def test_balancing_does_not_drop_or_repeat_videos(self):
        rows = [{"video_stem": str(i)} for i in range(7)]
        groups, loads = runtime.balanced_shards(rows, {str(i): i + 1 for i in range(7)}, 4)
        self.assertEqual(sum(loads), 28)
        self.assertEqual(
            sorted(r["video_stem"] for group in groups for r in group), [str(i) for i in range(7)]
        )
        self.assertLessEqual(max(loads) - min(loads), 1)

    def test_archive_path_escape_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            archive = path / "bad.zip"
            with zipfile.ZipFile(archive, "w") as target:
                target.writestr("../escape.txt", "bad")
            with self.assertRaises(ValueError):
                bootstrap.safe_extract(archive, path / "out")
            self.assertFalse((path / "escape.txt").exists())

    def test_checkpoint_roundtrip_checks_payload_hashes_and_conflicts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            cache.mkdir()
            payloads = {"video.npz": b"array bytes", "video.audit.json": b"{}"}
            for name, data in payloads.items():
                (cache / name).write_bytes(data)
            meta = {
                "landmarks_sha256": hashlib.sha256(payloads["video.npz"]).hexdigest(),
                "audit_sha256": hashlib.sha256(payloads["video.audit.json"]).hexdigest(),
            }
            runtime.atomic_json(
                cache / "manifest.json", {"settings": {}, "videos": {"video": meta}}
            )
            archive = root / "wilor-cache-part-00.zip"
            runtime.checkpoint(cache, archive, {"shard_index": 0})
            destination = root / "restored"
            with patch.object(runtime, "validate_settings", return_value=None):
                self.assertEqual(runtime.restore_source(archive, destination, root, {"video"}), 1)
                self.assertEqual((destination / "video.npz").read_bytes(), b"array bytes")
                runtime.restore_source(archive, destination, root, {"video"})
                (destination / "video.npz").write_bytes(b"corrupt")
                with self.assertRaises(ValueError):
                    runtime.restore_source(archive, destination, root, {"video"})

    def test_manifest_serialization_is_mount_and_order_independent(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime.atomic_json(
                root / "a.json", {"videos": {"b": 2, "a": 1}, "settings": {"z": 1, "a": 2}}
            )
            runtime.atomic_json(
                root / "b.json", {"settings": {"a": 2, "z": 1}, "videos": {"a": 1, "b": 2}}
            )
            self.assertEqual(runtime.digest(root / "a.json"), runtime.digest(root / "b.json"))

    def test_slots_spread_work_over_both_gpus(self):
        self.assertEqual(
            bootstrap.assign_slots([0, 1, 2, 3], 2, 2), [(0, [0]), (1, [1]), (0, [2]), (1, [3])]
        )
        self.assertEqual(bootstrap.assign_slots([0, 1, 2, 3], 2, 1), [(0, [0, 2]), (1, [1, 3])])
        seeds = bootstrap.assign_slots([42, 100, 2026, 7, 1234], 2, 2)
        self.assertEqual(sorted(s for _, chunk in seeds for s in chunk), [7, 42, 100, 1234, 2026])
        self.assertEqual({gpu for gpu, _ in seeds}, {0, 1})

    def test_training_checkpoint_skips_unfinished_seed_and_survives_parallel_writers(self):
        import concurrent.futures

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            project, experiment, cache = root / "project", root / "experiment", root / "cache"
            for name in runtime.TRAINING_FILES:
                (project / name).parent.mkdir(parents=True, exist_ok=True)
                (project / name).write_text(name)
            cache.mkdir()
            (cache / "manifest.json").write_text("{}")
            finished = experiment / "runs/cnn__s42"
            running = experiment / "runs/cnn__s100"
            for folder in (finished, running):
                folder.mkdir(parents=True)
                (folder / "history.json").write_text("[]")
            (finished / "done.json").write_text("{}")
            (experiment / "runs/scaler.npz").write_bytes(b"scaler")
            (experiment / "runs/scaler.123.part.npz").write_bytes(b"partial")
            names = {
                p.relative_to(experiment).as_posix()
                for p in runtime.finished_training_files(experiment)
            }
            self.assertEqual(
                names, {"runs/cnn__s42/done.json", "runs/cnn__s42/history.json", "runs/scaler.npz"}
            )
            archive = root / "wilor-cnn-results.zip"

            def save(_):
                (running / "history.json").write_text("[" + "1," * 50 + "1]")
                runtime.save_training(experiment, archive, cache, project)

            with concurrent.futures.ThreadPoolExecutor(4) as pool:
                list(pool.map(save, range(8)))
            restored = root / "restored"
            runtime.restore_training(archive, restored, cache, project)
            self.assertTrue((restored / "runs/cnn__s42/done.json").exists())
            self.assertFalse((restored / "runs/cnn__s100").exists())
            self.assertEqual(list(root.glob("*.part")), [])

    def test_setup_and_models_are_blocked_outside_kaggle(self):
        with patch.object(runtime.os, "name", "nt"):
            with self.assertRaises(RuntimeError):
                runtime.require_kaggle()
        with patch.object(bootstrap.os, "name", "nt"):
            with self.assertRaises(RuntimeError):
                bootstrap.setup_environment(None)


if __name__ == "__main__":
    unittest.main()
