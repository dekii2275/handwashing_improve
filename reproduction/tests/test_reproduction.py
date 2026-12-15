"""Kiểm thử các quy tắc tiền xử lý và kiến trúc theo bài báo.  Chạy: pytest reproduction/tests -q"""

import numpy as np
import pytest
import torch

from reproduction.data import featurize, impute, window_starts
from reproduction.extract import assign_hands
from reproduction.models import PaperCNN, PaperGRU, PaperLSTM
from reproduction.run_grid import full_grid
from reproduction.train import run_id


def _video(n=10):
    rng = np.random.default_rng(0)
    c = rng.random((n, 126)).astype(np.float32)
    p = np.ones((n, 2), np.uint8)
    return c, p


def test_impute_interior_only():
    c, p = _video()
    p[[0, 4, 5, 9], 0] = 0
    c[p[:, 0] == 0, :63] = 0
    ci, pi, flags = impute(c, p)
    # khoảng giữa (4,5) được nội suy tuyến tính giữa khung 3 và 6
    np.testing.assert_allclose(ci[4, :63], c[3, :63] + (c[6, :63] - c[3, :63]) / 3, rtol=1e-5)
    assert pi[4, 0] == 1 and flags[4, 0] == 1 and flags[5, 0] == 1
    # đầu/cuối không nội suy được: giữ 0, cờ = 0
    assert pi[0, 0] == 0 and pi[9, 0] == 0 and np.all(ci[[0, 9], :63] == 0)
    assert flags[:, 1].sum() == 0  # tay phải không thiếu


def test_feature_dims_and_norms():
    c, p = _video()
    p[2, 1] = 0
    c[2, 63:] = 0
    dims = {
        "raw": 126,
        "norm_loc": 126,
        "norm_zoom": 126,
        "bones": 120,
        "distances": 30,
        "all": 276,
    }
    for f, d in dims.items():
        x = featurize(c, p, f)
        assert x.shape == (10, d), f
        assert np.all(np.isfinite(x))
    loc = featurize(c, p, "norm_loc").reshape(10, 2, 21, 3)
    assert np.allclose(loc[:, :, 0], 0)  # cổ tay về gốc
    assert np.all(loc[2, 1] == 0)  # tay vắng giữ 0
    zoom = featurize(c, p, "norm_zoom").reshape(10, 2, 21, 3)
    assert np.allclose(np.abs(zoom[0]).max(axis=(1, 2)), 1.0)


def test_windows_filter_and_last_label():
    p = np.ones((10, 2), np.uint8)
    p[5] = 0  # khung 5 không có tay nào
    y = np.arange(10) % 7
    s = window_starts(p, y, 3)
    assert list(s) == [0, 1, 2, 6, 7]  # mọi cửa sổ chứa khung 5 bị loại
    p1 = p.copy()
    p1[5, 0] = 1  # chỉ cần một tay
    assert len(window_starts(p1, y, 3)) == 8
    assert len(window_starts(p, y, 11)) == 0


def test_handedness_collision_fix():
    a = np.full(63, 1.0, np.float32)
    b = np.full(63, 2.0, np.float32)
    c, p, s, col = assign_hands([("Right", 0.6, a), ("Right", 0.9, b)])
    assert col and p.tolist() == [1, 1]
    assert np.all(c[63:] == 2.0) and np.all(c[:63] == 1.0)  # điểm cao giữ nhãn Right


@pytest.mark.parametrize(
    "model", [PaperLSTM(126, 64, 2), PaperGRU(126, 128, 2), PaperCNN(126, 64, 3, 2)]
)
def test_models_output(model):
    out = model(torch.randn(4, 48, 126))
    assert out.shape == (4, 7)


def test_cnn_matches_paper_text():
    m = PaperCNN(126, 64, 3, 2)
    assert not any(isinstance(x, torch.nn.BatchNorm1d) for x in m.modules())
    assert sum(isinstance(x, torch.nn.Conv1d) for x in m.modules()) == 2


def test_grid_is_96_per_arch_and_unique():
    for arch in ("lstm", "gru", "cnn"):
        g = full_grid([arch], seed=42)
        assert len(g) == 96
        assert len({run_id(c) for c in g}) == 96
