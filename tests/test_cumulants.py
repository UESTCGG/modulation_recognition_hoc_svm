"""修正版累积量模块的验证测试。"""

import numpy as np
import pytest

from src.feature_extraction.cumulants import (
    compute_cumulants,
    extract_cumulant_features,
    extract_cumulant_features_iq,
)


def _square_qam(m: int) -> np.ndarray:
    """构造标准方形 M-QAM 的星座点（M 为 4/16/64/256）。"""
    side = int(np.sqrt(m))
    levels = np.arange(-(side - 1), side, 2)
    i, q = np.meshgrid(levels, levels)
    return (i + 1j * q).ravel()


def _psk(m: int) -> np.ndarray:
    return np.exp(2j * np.pi * np.arange(m) / m)


def _repeat_constellation(points: np.ndarray, n: int = 2000) -> np.ndarray:
    return np.tile(points, n)


def _norm(c: dict, key: str) -> float:
    order = int(key[0])
    return float(np.abs(c[key]) / np.abs(c['21']) ** (order / 2.0))


def test_16qam_theoretical_cumulants():
    x = _repeat_constellation(_square_qam(16))
    c = compute_cumulants(x)
    assert _norm(c, '42') == pytest.approx(0.68, abs=1e-9)
    assert _norm(c, '63') == pytest.approx(2.08, abs=1e-9)
    assert _norm(c, '40') == pytest.approx(0.68, abs=1e-9)
    assert _norm(c, '60') == pytest.approx(0.0, abs=1e-9)


def test_64qam_theoretical_cumulants():
    x = _repeat_constellation(_square_qam(64))
    c = compute_cumulants(x)
    assert _norm(c, '42') == pytest.approx(0.619047619, abs=1e-8)
    assert _norm(c, '63') == pytest.approx(1.797214124, abs=1e-8)
    assert _norm(c, '40') == pytest.approx(0.619047619, abs=1e-8)


def test_qpsk_theoretical_cumulants():
    x = _repeat_constellation(_psk(4))
    c = compute_cumulants(x)
    assert _norm(c, '40') == pytest.approx(1.0, abs=1e-9)
    assert _norm(c, '42') == pytest.approx(1.0, abs=1e-9)
    assert _norm(c, '63') == pytest.approx(4.0, abs=1e-9)


def test_8psk_theoretical_cumulants():
    x = _repeat_constellation(_psk(8))
    c = compute_cumulants(x)
    assert _norm(c, '40') == pytest.approx(0.0, abs=1e-9)
    assert _norm(c, '42') == pytest.approx(1.0, abs=1e-9)
    assert _norm(c, '63') == pytest.approx(4.0, abs=1e-9)
    assert _norm(c, '80') == pytest.approx(1.0, abs=1e-9)


def test_circular_gaussian_high_order_cumulants_vanish():
    rng = np.random.RandomState(0)
    # 单次估计方差较大，用多个独立批次的平均值验证无偏性
    vals = {key: [] for key in ['40', '41', '42', '60', '61', '63', '80']}
    for _ in range(20):
        n = 100_000
        x = (rng.randn(n) + 1j * rng.randn(n)) / np.sqrt(2)
        c = compute_cumulants(x)
        for key in vals:
            vals[key].append(c[key])
    # 圆对称复高斯的 4/6 阶累积量理论上为 0
    for key in ['40', '41', '42', '60', '61', '63']:
        assert abs(np.mean(vals[key])) < 0.05, key
    # C80 的估计方差更大，单独放宽
    assert abs(np.mean(vals['80'])) < 0.2


def test_batch_and_single_sample_consistency():
    rng = np.random.RandomState(1)
    x = rng.randn(5, 2048) + 1j * rng.randn(5, 2048)
    single = [compute_cumulants(x[i])['42'] for i in range(5)]
    batch = compute_cumulants(x)['42']
    np.testing.assert_allclose(batch, np.array(single), rtol=1e-12, atol=1e-12)


def test_feature_extraction_shapes():
    rng = np.random.RandomState(2)
    x = rng.randn(4, 1024) + 1j * rng.randn(4, 1024)
    feats = extract_cumulant_features(x)
    assert feats.shape == (4, 7)
    assert np.all(np.isfinite(feats))

    iq = np.stack([x.real, x.imag], axis=1)
    feats_iq = extract_cumulant_features_iq(iq)
    np.testing.assert_allclose(feats_iq, feats, rtol=1e-12, atol=1e-12)


def test_corrected_c63_differs_from_legacy_on_iq_imbalance():
    """非对称信号下，旧 hoc.py 的 C63 公式缺少交叉项，应与修正版不同。"""
    from src.feature_extraction.hoc import compute_cumulants as legacy

    rng = np.random.RandomState(3)
    pts = _square_qam(16)
    a = pts[rng.randint(0, len(pts), 4096)]
    # IQ 增益不平衡 -> M20/M30/M12 等非零
    x = a.real + 0.7j * a.imag
    c_new = compute_cumulants(x)
    c_old = legacy(np.stack([x.real, x.imag], axis=0))
    assert abs(c_new['63'] - c_old['63']) > 1e-3
    assert abs(c_new['61'] - c_old['61']) > 1e-3