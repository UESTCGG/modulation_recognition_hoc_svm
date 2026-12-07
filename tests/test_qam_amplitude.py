"""QAM 幅度 Rice 混合判决与固定/盲同步路径的验证测试。"""

import numpy as np
import pytest
from scipy.interpolate import CubicSpline
from scipy.special import logsumexp
from scipy.stats import rice

from src.classification.qam_amplitude import (
    QAMAmplitudeDecider,
    aggregate_order_scores,
    build_default_candidates,
    cross_qam_points,
    iter_symbol_blocks,
    rectangular_qam_points,
    rice_logpdf,
    rice_mixture_logpdf,
    square_qam_points,
)
from src.preprocessing.qam_capture import prepare_capture
from src.preprocessing.symbol_sync import rrc_filter


EXPECTED_COUNTS = {
    '16QAM-square': 16,
    '32QAM-rect': 32,
    '32QAM-cross': 32,
    '64QAM-square': 64,
    '128QAM-rect': 128,
    '128QAM-cross': 128,
}


def _candidate(name):
    for candidate in build_default_candidates():
        if candidate.name == name:
            return candidate
    raise KeyError(name)


def _direct_symbols(candidate, n_symbols, snr_db, rng):
    """从候选星座等概率取点并加复高斯噪声。"""
    points = candidate.points
    tx = points[rng.randint(0, points.size, n_symbols)]
    noise_power = 10.0 ** (-snr_db / 10.0)
    sigma = np.sqrt(noise_power / 2.0)  # 每个实维度的标准差
    noise = sigma * (rng.randn(n_symbols) + 1j * rng.randn(n_symbols))
    return tx + noise


def _make_rrc_signal(
    points,
    sps,
    n_symbols=2500,
    beta=0.35,
    timing=2.37,
    snr_db=25.0,
    seed=0,
):
    """生成带分数定时偏移的 RRC-QAM 基带信号。

    符号率由 1/sps 决定；例如 sps=5 对应 Rs=0.2 cycles/sample。
    """
    rng = np.random.RandomState(seed)
    points = np.asarray(points, dtype=complex)
    symbols = points[rng.randint(0, points.size, n_symbols)]
    symbols = symbols / np.sqrt(np.mean(np.abs(symbols) ** 2))

    upsampled = np.zeros(n_symbols * sps, dtype=complex)
    upsampled[::sps] = symbols
    pulse = rrc_filter(beta, sps, span=16)
    waveform = np.convolve(upsampled, pulse, mode='same')

    # 分数定时偏移
    t = np.arange(waveform.size) - timing
    valid = (t >= 0) & (t <= waveform.size - 1)
    waveform = CubicSpline(np.arange(waveform.size), waveform)(t[valid])

    # 加噪（信号平均功率为 1）
    noise_power = 10.0 ** (-snr_db / 10.0)
    sigma = np.sqrt(noise_power / 2.0)
    noise = sigma * (rng.randn(waveform.size) + 1j * rng.randn(waveform.size))
    waveform = waveform + noise
    return waveform[4 * sps:-4 * sps]


# ----------------------------------------------------------------------
# 星座构造
# ----------------------------------------------------------------------

def test_default_candidate_point_counts_and_energy():
    candidates = build_default_candidates()
    assert [c.name for c in candidates] == list(EXPECTED_COUNTS)
    for candidate in candidates:
        assert candidate.n_points == EXPECTED_COUNTS[candidate.name]
        assert candidate.points.size == candidate.order
        assert np.mean(np.abs(candidate.points) ** 2) == pytest.approx(
            1.0, abs=1e-12)
        assert candidate.ring_counts.sum() == candidate.order
        assert candidate.weights.sum() == pytest.approx(1.0, abs=1e-12)
        assert candidate.radii.size == candidate.ring_counts.size
        assert np.all(np.diff(candidate.radii) > 0.0)
        assert np.all(candidate.ring_counts > 0)


def test_square_rectangular_and_cross_geometry():
    assert square_qam_points(16).size == 16
    assert square_qam_points(64).size == 64
    assert rectangular_qam_points(4, 8).size == 32
    assert rectangular_qam_points(8, 16).size == 128
    assert cross_qam_points(6, 1).size == 32
    assert cross_qam_points(12, 2).size == 128

    # 32 十字去掉 6x6 网格的四个单点角；128 十字去掉四个 2x2 角块。
    cross32 = cross_qam_points(6, 1)
    assert np.min(np.abs(cross32 - (5.0 + 5.0j))) > 1e-9
    assert np.min(np.abs(cross32 - (3.0 + 5.0j))) < 1e-9

    cross128 = cross_qam_points(12, 2)
    for corner in (11.0 + 11.0j, 9.0 + 11.0j, 11.0 + 9.0j,
                   9.0 + 9.0j):
        assert np.min(np.abs(cross128 - corner)) > 1e-9
    assert np.min(np.abs(cross128 - (7.0 + 11.0j))) < 1e-9

    # 16/64 方形与 32/128 候选的环数应有明显差异。
    assert _candidate('16QAM-square').n_rings == 3
    assert _candidate('64QAM-square').n_rings == 9
    assert _candidate('32QAM-cross').n_rings == 5
    assert _candidate('128QAM-cross').n_rings == 16


# ----------------------------------------------------------------------
# Rice 似然
# ----------------------------------------------------------------------

def test_rice_logpdf_matches_scipy():
    z = np.array([0.05, 0.2, 0.5, 1.0, 2.0, 4.5, 5.0, 5.5])
    radius = 2.5
    sigma = 0.4
    actual = rice_logpdf(z, radius, sigma)
    # scipy.stats.rice 的 b 参数是 radius/sigma，scale 是 sigma。
    # t 接近分段门限时两种实现有约 1e-9 的数值差异。
    expected = rice.logpdf(z, radius / sigma, scale=sigma)
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-8)

    # 大 t 渐近分支（t=z*r/sigma^2 远大于 50）。
    z_large = np.linspace(4.5, 5.5, 11)
    radius_large = 5.0
    sigma_large = 0.1
    actual_large = rice_logpdf(z_large, radius_large, sigma_large)
    expected_large = rice.logpdf(
        z_large, radius_large / sigma_large, scale=sigma_large)
    np.testing.assert_allclose(
        actual_large, expected_large, rtol=1e-9, atol=1e-9)


def test_rice_mixture_logpdf_uses_ring_weights():
    candidate = _candidate('16QAM-square')
    z = np.array([0.35, 0.45, 0.9, 1.0, 1.25, 1.5])
    gain = 1.0
    sigma = 0.15
    component_logpdfs = []
    for radius, weight in zip(candidate.radii, candidate.weights):
        component_logpdfs.append(
            np.log(weight) + rice_logpdf(z, gain * radius, sigma))
    expected = logsumexp(np.stack(component_logpdfs, axis=0), axis=0)
    actual = rice_mixture_logpdf(z, candidate, gain, sigma)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


# ----------------------------------------------------------------------
# 同阶形状处理
# ----------------------------------------------------------------------

def test_same_order_shape_marginalization_definition():
    candidates = build_default_candidates()
    scores = {
        '16QAM-square': -10.0,
        '32QAM-rect': -20.0,
        '32QAM-cross': -22.0,
        '64QAM-square': -30.0,
        '128QAM-rect': -40.0,
        '128QAM-cross': -41.0,
    }
    aggregated = aggregate_order_scores(scores, candidates)
    assert aggregated[16] == pytest.approx(-10.0)
    assert aggregated[64] == pytest.approx(-30.0)
    assert aggregated[32] == pytest.approx(
        logsumexp([-20.0, -22.0]) - np.log(2.0))
    assert aggregated[128] == pytest.approx(
        logsumexp([-40.0, -41.0]) - np.log(2.0))

    # 同阶两形状得分相同时，阶数得分与单形状得分相同：
    # 等先验边缘化不会因为形状数量多而系统性加分。
    equal_scores = {
        '16QAM-square': -5.0,
        '32QAM-rect': -5.0,
        '32QAM-cross': -5.0,
        '64QAM-square': -5.0,
        '128QAM-rect': -5.0,
        '128QAM-cross': -5.0,
    }
    equal_aggregated = aggregate_order_scores(equal_scores, candidates)
    for order in (16, 32, 64, 128):
        assert equal_aggregated[order] == pytest.approx(-5.0)


# ----------------------------------------------------------------------
# 相位旋转不变性与合成阶数/形状恢复
# ----------------------------------------------------------------------

def test_amplitude_likelihood_phase_rotation_invariance():
    candidate = _candidate('64QAM-square')
    rng = np.random.RandomState(7)
    train = _direct_symbols(candidate, 1200, 30.0, rng)
    test = _direct_symbols(candidate, 256, 30.0, rng)

    decider = QAMAmplitudeDecider().fit(train)
    base = decider.score(test)
    rotated = decider.score(test * np.exp(1j * 0.731))

    assert rotated.order == base.order
    assert rotated.shape == base.shape
    assert rotated.candidate == base.candidate
    for order, value in base.order_logliks.items():
        assert rotated.order_logliks[order] == pytest.approx(
            value, rel=1e-10, abs=1e-8)
    for name, value in base.shape_logliks.items():
        assert rotated.shape_logliks[name] == pytest.approx(
            value, rel=1e-10, abs=1e-8)

    rotated_decider = QAMAmplitudeDecider().fit(
        train * np.exp(1j * 0.731))
    for candidate_name, fit in decider.fits_.items():
        rotated_fit = rotated_decider.fits_[candidate_name]
        assert rotated_fit.gain == pytest.approx(fit.gain, rel=1e-7)
        assert rotated_fit.sigma == pytest.approx(fit.sigma, rel=1e-7)


@pytest.mark.parametrize('true_name', list(EXPECTED_COUNTS))
def test_synthetic_order_and_shape_recovery(true_name):
    candidate = _candidate(true_name)
    rng = np.random.RandomState(11 + candidate.order)
    train = _direct_symbols(candidate, 1600, 25.0, rng)
    test = _direct_symbols(candidate, 512, 25.0, rng)

    decider = QAMAmplitudeDecider().fit(
        train,
        gain_starts=(0.9, 1.0, 1.1),
        sigma_starts=(0.03, 0.1, 0.25),
    )
    decision = decider.score(test)

    assert decision.order == candidate.order
    if candidate.order in (32, 128):
        assert decision.shape == candidate.shape
        assert decision.candidate == candidate.name
        assert decision.shape_posterior[candidate.name] > 0.9


# ----------------------------------------------------------------------
# 固定/盲同步路径
# ----------------------------------------------------------------------

@pytest.mark.parametrize('true_name', list(EXPECTED_COUNTS))
def test_synthetic_rrc_pipeline_recovers_order_and_shape(true_name):
    """完整预处理链（RRC + Oerder–Meyr + 插值）的合成端到端验证。

    32/128 没有实采录波，本测试用合成 RRC-QAM 覆盖其星座构造、
    同阶形状判决和完整同步/幅度拟合链路。
    """
    candidate = _candidate(true_name)
    waveform = _make_rrc_signal(
        candidate.points, sps=4, n_symbols=1600,
        snr_db=25.0, seed=31 + candidate.order)
    prepared = prepare_capture(
        waveform, mode='fixed', reference_rs=0.25, sps=4, beta=0.35)
    decider = QAMAmplitudeDecider().fit(
        prepared['first_symbols'],
        gain_starts=(0.9, 1.0, 1.1),
        sigma_starts=(0.03, 0.1, 0.25),
    )
    decision = decider.score(prepared['second_symbols'][:512])

    assert decision.order == candidate.order
    assert decision.candidate == candidate.name
    if candidate.order in (32, 128):
        assert decision.shape == candidate.shape


def test_fixed_and_blind_paths_on_non_reference_symbol_rate():
    # 真实 Rs=1/5=0.2，故意与参考 0.25 不同。
    points = _candidate('16QAM-square').points
    waveform = _make_rrc_signal(points, sps=5, n_symbols=2500,
                                snr_db=25.0, seed=3)

    fixed = prepare_capture(
        waveform, mode='fixed', reference_rs=0.25, sps=4, beta=0.35)
    blind = prepare_capture(
        waveform, mode='blind', reference_rs=None, sps=4, beta=0.35)

    assert fixed['rs'] == pytest.approx(0.25, abs=1e-12)
    assert fixed['rs_info']['source'] == 'reference'
    assert blind['rs_info']['source'] == 'blind_first_half'
    assert blind['rs'] == pytest.approx(0.2, abs=0.002)

    # 固定模式按错误参考 Rs 每 4 个原始样点取一个符号；
    # 盲模式先重采样到 0.2*4=0.8 倍长度再取符号。
    n_total = len(waveform)
    expected_fixed = 0.25 * (n_total / 2.0)
    expected_blind = 0.20 * (n_total / 2.0)
    assert fixed['n_second_symbols'] == pytest.approx(
        expected_fixed, rel=0.03, abs=12)
    assert blind['n_second_symbols'] == pytest.approx(
        expected_blind, rel=0.03, abs=12)
    assert fixed['n_second_symbols'] > blind['n_second_symbols']

    for result in (fixed, blind):
        assert 0.0 <= result['timing_phase'] < 4.0
        assert result['phase_estimator'] == 'oerder_meyr'
        assert result['cfo_applied'] is False
        assert result['carrier_phase_used'] is False
        assert result['filter_type'] == 'rrc'


def test_blind_estimate_depends_only_on_first_half():
    points = _candidate('16QAM-square').points
    waveform = _make_rrc_signal(points, sps=4, n_symbols=3000,
                                snr_db=25.0, seed=5)
    half = len(waveform) // 2
    rng = np.random.RandomState(99)

    first = prepare_capture(
        waveform, mode='blind', sps=4, beta=0.35)
    mutated = waveform.copy()
    power = np.mean(np.abs(mutated[half:]) ** 2)
    mutated[half:] = np.sqrt(power / 2.0) * (
        rng.randn(len(mutated) - half)
        + 1j * rng.randn(len(mutated) - half))
    second = prepare_capture(
        mutated, mode='blind', sps=4, beta=0.35)

    assert second['rs'] == pytest.approx(first['rs'], abs=0.0)
    assert second['timing_phase'] == pytest.approx(
        first['timing_phase'], abs=1e-12)
    np.testing.assert_allclose(
        second['first_symbols'], first['first_symbols'],
        rtol=0.0, atol=0.0)
    assert not np.allclose(
        second['second_symbols'], first['second_symbols'])


def test_first_half_is_isolated_with_nonunit_resampling():
    """后半段变化不得改变训练半段相位/符号（非单位重采样回归）。

    复现要点：固定 Rs=0.2 时重采样比例为 4/5；若先整段重采样再切
    前半段，后半段会经重采样器/滤波器卷积支撑泄漏到前半段。这里
    把后半段整体乘 12，要求相位和训练符号逐位不变。
    """
    points = _candidate('16QAM-square').points
    waveform = _make_rrc_signal(points, sps=5, n_symbols=1200,
                                snr_db=30.0, seed=17)
    half = len(waveform) // 2
    base = prepare_capture(
        waveform, mode='fixed', reference_rs=0.2, sps=4, beta=0.35)
    mutated = waveform.copy()
    mutated[half:] *= 12.0
    changed = prepare_capture(
        mutated, mode='fixed', reference_rs=0.2, sps=4, beta=0.35)

    assert base['resample_fraction'].numerator != (
        base['resample_fraction'].denominator)
    assert changed['rs'] == pytest.approx(base['rs'], abs=0.0)
    assert changed['timing_phase'] == pytest.approx(
        base['timing_phase'], abs=0.0)
    np.testing.assert_allclose(
        changed['first_symbols'], base['first_symbols'],
        rtol=0.0, atol=0.0)
    assert not np.allclose(
        changed['second_symbols'], base['second_symbols'])


def test_timing_phase_invariant_to_carrier_rotation():
    points = _candidate('64QAM-square').points
    waveform = _make_rrc_signal(points, sps=4, n_symbols=2000,
                                snr_db=30.0, seed=13)
    base = prepare_capture(
        waveform, mode='fixed', reference_rs=0.25, sps=4, beta=0.35)
    rotated = prepare_capture(
        waveform * np.exp(1j * 0.7),
        mode='fixed', reference_rs=0.25, sps=4, beta=0.35)
    assert rotated['timing_phase'] == pytest.approx(
        base['timing_phase'], abs=1e-12)
    np.testing.assert_allclose(
        np.abs(rotated['first_symbols']),
        np.abs(base['first_symbols']),
        rtol=1e-14, atol=1e-15)


# ----------------------------------------------------------------------
# 块划分与不足块处理
# ----------------------------------------------------------------------

def test_non_overlapping_blocks_drop_incomplete_tail():
    symbols = np.arange(300, dtype=complex)
    blocks = list(iter_symbol_blocks(symbols, 128))
    assert len(blocks) == 2
    assert [index for index, _ in blocks] == [0, 1]
    assert blocks[0][1].size == 128
    assert blocks[1][1].size == 128
    np.testing.assert_array_equal(blocks[1][1], symbols[128:256])

    assert list(iter_symbol_blocks(symbols, 512)) == []


def test_decider_rejects_empty_block():
    candidate = _candidate('16QAM-square')
    rng = np.random.RandomState(21)
    train = _direct_symbols(candidate, 600, 30.0, rng)
    decider = QAMAmplitudeDecider().fit(
        train,
        gain_starts=(0.9, 1.0, 1.1),
        sigma_starts=(0.03, 0.1, 0.25),
    )
    with pytest.raises(ValueError):
        decider.score(np.array([], dtype=complex))