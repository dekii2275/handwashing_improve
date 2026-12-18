"""Unit tests for Step 4 feature-engineering ablation on WiLoR baseline."""

import unittest

import numpy as np

from integrations.wilor import feature_ablation as fa

EXPECTED_DIMS = {
    "base": 126,
    "base_vel": 240,
    "base_inter": 148,
    "base_vel_inter": 290,
    "geom_full": 418,
}


def _synthetic_video(n=40):
    rng = np.random.default_rng(7)
    coords = rng.normal(0.0, 0.1, size=(n, 126)).astype(np.float32)
    presence = np.ones((n, 2), dtype=np.uint8)
    # Leading missing frames (not interpolated), interior missing frames (interpolated)
    presence[:3, 0] = 0
    presence[10:13, 1] = 0
    presence[20:22, :] = 0
    coords_masked = coords.copy()
    coords_masked[presence[:, 0] == 0, :63] = 0.0
    coords_masked[presence[:, 1] == 0, 63:] = 0.0

    k2d = rng.uniform(100.0, 500.0, size=(n, 2, 21, 2)).astype(np.float32)
    k2d[presence == 0] = 0.0
    bbox = np.zeros((n, 2, 4), dtype=np.float32)
    bbox[:, 0] = [100, 100, 260, 280]
    bbox[:, 1] = [180, 120, 340, 300]
    bbox[presence == 0] = 0.0
    conf = np.where(presence > 0, 0.9, 0.0).astype(np.float32)
    labels = np.zeros(n, dtype=np.int64)
    return {
        "coords": coords_masked,
        "presence": presence,
        "confidence": conf,
        "keypoints_2d_pixels": k2d,
        "bbox_xyxy": bbox,
        "image_size_wh": np.array([640, 480], dtype=np.int32),
        "labels": labels,
    }


class FeatureAblationTests(unittest.TestCase):
    def test_all_variants_have_expected_dimensions_and_finite_values(self):
        vid = _synthetic_video(40)
        base_pres = None
        for variant, dim in EXPECTED_DIMS.items():
            x, pres, labels = fa.build_video_features(vid, variant)
            self.assertEqual(x.shape, (40, dim), variant)
            self.assertEqual(x.dtype, np.float32)
            self.assertTrue(np.isfinite(x).all(), variant)
            self.assertEqual(len(labels), 40)
            if base_pres is None:
                base_pres = pres
            else:
                # Coverage mask must be 100% identical across all variants
                np.testing.assert_array_equal(pres, base_pres)

    def test_velocity_is_zero_at_hand_onset_and_inter_hand_zero_when_missing(self):
        vid = _synthetic_video(30)
        # Left hand is absent on frames 0, 1, 2 -> appears at frame 3
        x_vel, _, _ = fa.build_video_features(vid, "base_vel")
        # Left hand velocity is indices 120..180; must be 0 at frame 3 (onset)
        np.testing.assert_array_equal(x_vel[3, 120:180], np.zeros(60, dtype=np.float32))
        # And nonzero at frame 4 (both frame 3 and frame 4 have left hand)
        self.assertGreater(float(np.abs(x_vel[4, 120:180]).sum()), 0.0)

        # Inter-hand features in base_inter are indices 120..142; must be 0 on frames 0..2
        x_inter, _, _ = fa.build_video_features(vid, "base_inter")
        np.testing.assert_array_equal(x_inter[:3, 120:142], np.zeros((3, 22), dtype=np.float32))
        # On frame 11 (interior missing right hand -> interpolated -> both hands present),
        # inter-hand features are populated and imputed flag for right hand (idx 145) == 1
        self.assertGreater(float(np.abs(x_inter[11, 120:142]).sum()), 0.0)
        self.assertEqual(x_inter[11, 145], 1.0)
        # Observed flag for right hand (idx 143) == 0 and confidence (idx 147) == 0
        self.assertEqual(x_inter[11, 143], 0.0)
        self.assertEqual(x_inter[11, 147], 0.0)

    def test_bbox_iou_exact(self):
        box_l = np.array([[0, 0, 10, 10], [0, 0, 10, 10]], dtype=np.float32)
        box_r = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float32)
        iou = fa._bbox_iou(box_l, box_r)
        np.testing.assert_allclose(iou, [1.0, 0.0], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
