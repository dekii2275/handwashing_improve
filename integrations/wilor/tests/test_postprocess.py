"""Unit tests for temporal post-processing on wilor__baseline probabilities."""

import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

from integrations.wilor import postprocess as pp
from integrations.wilor.policy_grid import SEEDS, configuration
from reproduction.common import NUM_CLASSES
from reproduction.train import run_id


class PostprocessTests(unittest.TestCase):
    def _dummy_log_trans(self):
        return pp.sticky_log_transition(0.95)

    def test_online_methods_are_strictly_causal(self):
        rng = np.random.default_rng(123)
        n = 60
        probs_a = rng.dirichlet(np.ones(NUM_CLASSES), size=n)
        probs_b = probs_a.copy()
        split_at = 25
        # Mutate strictly future frames t > split_at
        probs_b[split_at + 1 :] = rng.dirichlet(np.ones(NUM_CLASSES), size=n - split_at - 1)
        cov = np.ones(n, dtype=bool)
        segs = pp.contiguous_segments(np.array(["v1"] * n), np.arange(n), cov)
        log_t = self._dummy_log_trans()

        for method, params in pp.ONLINE_CANDIDATES:
            pred_a = pp.apply_postprocess(probs_a, cov, segs, method, params, log_t)
            pred_b = pp.apply_postprocess(probs_b, cov, segs, method, params, log_t)
            np.testing.assert_array_equal(
                pred_a[: split_at + 1],
                pred_b[: split_at + 1],
                err_msg=f"Future leakage detected in online method {method} {params}",
            )

    def test_segments_never_leak_across_videos_or_uncovered_gaps(self):
        videos = np.array(["v1"] * 10 + ["v2"] * 10)
        frames = np.concatenate([np.arange(47, 57), np.arange(47, 57)])
        cov = np.ones(20, dtype=bool)
        cov[4] = False  # uncovered gap inside v1
        segs = pp.contiguous_segments(videos, frames, cov)
        self.assertEqual(
            [s.tolist() for s in segs], [[0, 1, 2, 3], [5, 6, 7, 8, 9], list(range(10, 20))]
        )

        rng = np.random.default_rng(7)
        probs_a = rng.dirichlet(np.ones(NUM_CLASSES), size=20)
        probs_b = probs_a.copy()
        # Mutate v2 and post-gap segment of v1
        probs_b[5:] = rng.dirichlet(np.ones(NUM_CLASSES), size=15)
        log_t = self._dummy_log_trans()

        for method, params in pp.ONLINE_CANDIDATES + pp.OFFLINE_CANDIDATES:
            pred_a = pp.apply_postprocess(probs_a, cov, segs, method, params, log_t)
            pred_b = pp.apply_postprocess(probs_b, cov, segs, method, params, log_t)
            # Uncovered frame must stay -1 (ABSTAIN)
            self.assertEqual(pred_a[4], -1)
            self.assertEqual(pred_b[4], -1)
            # Pre-gap segment [0..3] must be completely unaffected by anything at index >= 5
            np.testing.assert_array_equal(pred_a[:4], pred_b[:4], err_msg=f"Leakage in {method}")

    def test_smoothing_removes_isolated_spikes_without_nan(self):
        # 40 frames of class 2, 40 frames of class 5, with isolated 1-frame spikes
        y_true = np.array([2] * 40 + [5] * 40, dtype=np.int64)
        probs = np.full((80, NUM_CLASSES), 0.02, dtype=np.float64)
        probs[np.arange(80), y_true] = 0.88
        for spike in (10, 20, 30, 50, 60, 70):
            probs[spike] = 0.05
            probs[spike, 1] = 0.70
        cov = np.ones(80, dtype=bool)
        segs = pp.contiguous_segments(np.array(["v"] * 80), np.arange(47, 127), cov)
        log_t = self._dummy_log_trans()

        raw = pp.apply_postprocess(probs, cov, segs, "raw", {}, log_t)
        raw_acc = float((raw == y_true).mean())
        for method, params in (
            ("ema", {"alpha": 0.20}),
            ("causal_ma", {"window": 9}),
            ("centered_ma", {"window": 15}),
            ("majority_vote", {"window": 9}),
            ("viterbi_sticky", {"p_stay": 0.98}),
        ):
            pred = pp.apply_postprocess(probs, cov, segs, method, params, log_t)
            self.assertGreater(float((pred == y_true).mean()), raw_acc, method)

        # Exact 0.0 / 1.0 probabilities (float16 underflow) must stay finite and valid
        hard = np.zeros((12, NUM_CLASSES), dtype=np.float64)
        hard[:, 0] = 1.0
        segs_hard = pp.contiguous_segments(
            np.array(["v"] * 12), np.arange(12), np.ones(12, dtype=bool)
        )
        for method, params in pp.ONLINE_CANDIDATES + pp.OFFLINE_CANDIDATES:
            pred = pp.apply_postprocess(
                hard, np.ones(12, dtype=bool), segs_hard, method, params, log_t
            )
            self.assertTrue(np.all((pred >= 0) & (pred < NUM_CLASSES)), method)

    def test_end_to_end_run_evaluation_from_zip(self):
        rng = np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            landmarks = root / "landmarks"
            landmarks.mkdir()
            split = {"train": [], "val": [], "test": []}
            for part, stems in (
                ("train", ["tr1", "tr2"]),
                ("val", ["va1", "va2"]),
                ("test", ["te1", "te2", "te3"]),
            ):
                for stem in stems:
                    split[part].append({"video_stem": stem})
                    # 100 frames per video -> 53 windows in U (frames 47..99)
                    labels = np.repeat(np.arange(NUM_CLASSES), 15)[:100].astype(np.int64)
                    np.savez(landmarks / f"{stem}.npz", labels=labels)

            archive = root / "policy-grid-results.zip"
            with zipfile.ZipFile(archive, "w") as zf:
                for seed in SEEDS:
                    cfg = configuration("baseline", seed, epochs=100)
                    rid = run_id(cfg)
                    for part in ("val", "test"):
                        vids, frms, ys, probs = [], [], [], []
                        for rec in split[part]:
                            stem = rec["video_stem"]
                            labels = np.load(landmarks / f"{stem}.npz")["labels"]
                            for f in range(47, 100):
                                if stem == "te1" and f == 50:
                                    continue  # simulate 1 uncovered frame
                                p = rng.dirichlet(np.ones(NUM_CLASSES) * 0.5)
                                p[labels[f]] += 2.0
                                p /= p.sum()
                                vids.append(stem)
                                frms.append(f)
                                ys.append(labels[f])
                                probs.append(p)
                        buf_path = root / f"tmp_{seed}_{part}.npz"
                        np.savez_compressed(
                            buf_path,
                            prob=np.asarray(probs, dtype=np.float16),
                            pred=np.asarray(probs).argmax(1).astype(np.int16),
                            video=np.asarray(vids),
                            frame=np.asarray(frms, dtype=np.int64),
                            y=np.asarray(ys, dtype=np.int64),
                        )
                        zf.write(
                            buf_path, f"experiment/runs/wilor__baseline/{rid}/probs_{part}.npz"
                        )

            out_dir = root / "out"
            with patch.object(pp, "load_split", return_value=split):
                res = pp.run_evaluation(archive, landmarks, out_dir, epochs=100, repeats=200)

            self.assertTrue((out_dir / "selection.json").is_file())
            self.assertTrue((out_dir / "results.json").is_file())
            self.assertTrue((out_dir / "val_grid.csv").is_file())
            self.assertTrue((out_dir / "REPORT.md").is_file())
            sel = json.loads((out_dir / "selection.json").read_text(encoding="utf-8"))
            self.assertFalse(sel["test_metrics_computed_before_selection"])
            self.assertEqual(set(res["confirmatory"].keys()), {"P1", "P2", "P3"})
            # Coverage must reflect the 1 missing test frame out of 3*53 = 159
            self.assertAlmostEqual(res["coverage"]["test"], 158 / 159)


if __name__ == "__main__":
    unittest.main()
