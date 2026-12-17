"""Unit tests for Step 6 temporal architecture & exact mirror augmentation."""

import importlib.util
import unittest

import numpy as np

from integrations.wilor import arch_ablation as aa
from integrations.wilor import feature_ablation as fa

HAS_TORCH = importlib.util.find_spec("torch") is not None


def _raw_video(n=25):
    rng = np.random.default_rng(99)
    w, h = 640.0, 480.0
    coords = rng.normal(0.0, 0.1, size=(n, 126)).astype(np.float32)
    presence = np.ones((n, 2), dtype=np.uint8)
    presence[0:2, 0] = 0
    presence[8:10, 1] = 0
    coords[presence[:, 0] == 0, :63] = 0.0
    coords[presence[:, 1] == 0, 63:] = 0.0

    k2d = rng.uniform(50.0, 400.0, size=(n, 2, 21, 2)).astype(np.float32)
    k2d[presence == 0] = 0.0
    bbox = np.zeros((n, 2, 4), dtype=np.float32)
    bbox[:, 0] = [80, 100, 240, 290]
    bbox[:, 1] = [200, 130, 380, 310]
    bbox[presence == 0] = 0.0
    conf = np.where(presence > 0, rng.uniform(0.5, 0.99, size=(n, 2)), 0.0).astype(np.float32)
    return {
        "coords": coords,
        "presence": presence,
        "confidence": conf,
        "keypoints_2d_pixels": k2d,
        "bbox_xyxy": bbox,
        "image_size_wh": np.array([w, h], dtype=np.int32),
        "labels": np.zeros(n, dtype=np.int64),
    }


def _physically_mirror_raw_video(vid):
    """Mirror the raw video horizontally BEFORE feature extraction (ground-truth reference)."""
    w = float(vid["image_size_wh"][0])
    coords = vid["coords"].reshape(len(vid["coords"]), 2, 21, 3).copy()
    # Swap Left <-> Right and flip 3D X
    coords = coords[:, ::-1, :, :].copy()
    coords[:, :, :, 0] *= -1.0
    pres = vid["presence"][:, ::-1].copy()
    conf = vid["confidence"][:, ::-1].copy()

    k2d = vid["keypoints_2d_pixels"][:, ::-1, :, :].copy()
    k2d[:, :, :, 0] = np.where(pres[:, :, None] > 0, w - k2d[:, :, :, 0], 0.0)

    bbox_in = vid["bbox_xyxy"][:, ::-1, :].copy()
    bbox = np.zeros_like(bbox_in)
    valid = pres > 0
    bbox[valid, 0] = w - bbox_in[valid, 2]
    bbox[valid, 1] = bbox_in[valid, 1]
    bbox[valid, 2] = w - bbox_in[valid, 0]
    bbox[valid, 3] = bbox_in[valid, 3]

    return {
        "coords": coords.reshape(len(coords), 126),
        "presence": pres,
        "confidence": conf,
        "keypoints_2d_pixels": k2d,
        "bbox_xyxy": bbox,
        "image_size_wh": vid["image_size_wh"].copy(),
        "labels": vid["labels"].copy(),
    }


class ArchAblationTests(unittest.TestCase):
    def test_mirror_spec_matches_physical_video_mirror_before_and_after_scaling(self):
        vid = _raw_video(25)
        vid_mir = _physically_mirror_raw_video(vid)

        x_orig, _, _ = fa.build_video_features(vid, "base_vel_inter")
        x_mir_true, _, _ = fa.build_video_features(vid_mir, "base_vel_inter")

        perm, sign = aa.base_vel_inter_mirror_spec()
        x_mir_fast = x_orig[:, perm] * sign
        np.testing.assert_allclose(x_mir_fast, x_mir_true, atol=1e-5, rtol=1e-5)

        # Involution: mirroring twice returns exact original features
        x_twice = x_mir_fast[:, perm] * sign
        np.testing.assert_allclose(x_twice, x_orig, atol=1e-6)

        # Verify scaled affine map matches scaling after physical mirror
        class _DummyScaler:
            mean_ = x_orig.mean(axis=0) + 0.13
            scale_ = np.where(x_orig.std(axis=0) > 1e-6, x_orig.std(axis=0), 1.0)

        scaler = _DummyScaler()
        z_orig = (x_orig - scaler.mean_) / scaler.scale_
        z_mir_true = (x_mir_true - scaler.mean_) / scaler.scale_
        p, a, b = aa.scaled_mirror_affine(scaler)
        z_mir_fast = z_orig[:, p] * a + b
        np.testing.assert_allclose(z_mir_fast, z_mir_true, atol=1e-4, rtol=1e-4)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this environment")
    def test_all_five_architectures_forward_and_backward(self):
        import torch

        x = torch.randn(4, aa.T, 290)
        y = torch.tensor([0, 1, 3, 6], dtype=torch.long)
        for name in aa.ARCHS:
            model = aa.build_arch_model(name, 290)
            logits = model(x)
            self.assertEqual(tuple(logits.shape), (4, 7), name)
            self.assertTrue(torch.isfinite(logits).all(), name)
            loss = torch.nn.functional.cross_entropy(logits, y)
            loss.backward()
            has_grad = any(
                p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
            )
            self.assertTrue(has_grad, name)


if __name__ == "__main__":
    unittest.main()
