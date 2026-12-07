"""符号同步模块的验证测试。"""

import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from src.preprocessing.symbol_sync import (
    estimate_symbol_rate,
    rrc_filter,
    synchronize,
)


def _square_qam(m: int) -> np.ndarray:
    side = int(np.sqrt(m))
    levels = np.arange(-(side - 1), side, 2)
    i, q = np.meshgrid(levels, levels)
    return (i + 1j * q).ravel()


def _make_signal(m=16, rs=0.0625, sps=16, n_sym=1500, beta=0.35,
                 timing=3.37, cfo=0.001, snr=20.0, seed=0):
    """生成带定时偏移和 CFO 的 RRC-QAM 测试信号。"""
    rng = np.random.RandomState(seed)
    pts = _square_qam(m)
    a = pts[rng.randint(0, len(pts), n_sym)]
    a = a / np.sqrt(np.mean(np.abs(a) ** 2))

    up = np.zeros(n_sym * sps, dtype=complex)
    up[::sps] = a
    h = rrc_filter(beta, sps, span=16)
    y = np.convolve(up, h, mode='same')

    # 分数定时偏移
    t = np.arange(len(y)) - timing
    valid = (t >= 0) & (t <= len(y) - 1)
    y = CubicSpline(np.arange(len(y)), y)(t[valid])

    # CFO
    n = np.arange(len(y))
    y = y * np.exp(2j * np.pi * cfo * n)

    # 噪声
    p = np.mean(np.abs(y) ** 2)
    noise = (rng.randn(len(y)) + 1j * rng.randn(len(y))) / np.sqrt(2)
    y = y + noise * np.sqrt(p / 10 ** (snr / 10))

    # 去掉边缘
    return y[4 * sps:-4 * sps]


def test_estimate_symbol_rate():
    y = _make_signal(m=16, rs=0.0625, cfo=0.0, snr=40.0)
    rs = estimate_symbol_rate(y)
    assert rs == pytest.approx(0.0625, abs=0.002)


@pytest.mark.parametrize('m,expected_c42,expected_c63', [
    (16, 0.68, 2.08),
    (64, 0.619048, 1.797214),
])
def test_synchronize_recovers_symbol_cumulants(m, expected_c42,
                                               expected_c63):
    y = _make_signal(m=m, rs=0.0625, cfo=0.001, snr=30.0)
    result = synchronize(y, sps=8, beta=0.35, do_cfo=True)
    assert result['rs'] == pytest.approx(0.0625, abs=0.003)
    assert result['features'][0] == pytest.approx(expected_c42, abs=0.06)
    assert result['features'][1] == pytest.approx(expected_c63, abs=0.20)
    assert result['quality'] is True


def test_synchronize_without_cfo_still_works_for_cumulants():
    # C42/C63 对恒定 CFO 不敏感；关闭 CFO 校正也应接近理论值
    y = _make_signal(m=16, rs=0.0625, cfo=0.002, snr=40.0)
    result = synchronize(y, sps=8, beta=0.35, do_cfo=False)
    assert result['features'][0] == pytest.approx(0.68, abs=0.07)
    assert result['features'][1] == pytest.approx(2.08, abs=0.25)


def test_quality_flag_rejects_noise():
    rng = np.random.RandomState(0)
    noise = (rng.randn(4096) + 1j * rng.randn(4096)) / np.sqrt(2)
    result = synchronize(noise, sps=8, beta=0.35, do_cfo=False)
    # 纯噪声不应通过 QAM 质量门限（|C42|/|C63| 接近 0）
    assert result['quality'] is False