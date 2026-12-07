"""从零生成的 RRC-QAM 合成信号（仅用于定时压力测试）。

本模块不读取任何实采文件，也不参与正式树/部署；它只用于给
``qam_timing_85`` 的盲定时跟踪提供已知真值的合成压力测试。

生成模型
--------
- 随机 QAM 符号按平均能量归一化；
- 每个符号用一个截断 RRC 脉冲成形，脉冲中心放在
  ``t_k = tau0 + sum_{j<k} T*(1 + eps_j)``；
- ``eps_j`` 可以是常数时钟误差（ppm）或随符号序号变化的漂移
  （用于测试分段跟踪）；
- 加复高斯噪声，按中心区域 RMS 归一化到目标样本 SNR；
- 可选固定载波相位旋转（幅度判决不需要相位，但可用于核对）。

注意：``symbol_times`` 是生成器的真实符号中心时间，单位为原始
采样点；它只在评分/诊断时用于计算定时误差，不参与任何估计。
"""

from typing import Dict, Optional, Sequence, Tuple

import numpy as np


def rrc_pulse(t: np.ndarray, beta: float = 0.35) -> np.ndarray:
    """连续时间 RRC 脉冲（t 以符号周期为单位）。"""
    t = np.asarray(t, dtype=float)
    out = np.empty_like(t)

    at_zero = np.abs(t) < 1e-12
    out[at_zero] = 1.0 - beta + 4.0 * beta / np.pi

    special = (~at_zero) & (np.abs(np.abs(t) - 1.0 / (4.0 * beta)) < 1e-9)
    out[special] = (beta / np.sqrt(2.0)) * (
        (1.0 + 2.0 / np.pi) * np.sin(np.pi / (4.0 * beta))
        + (1.0 - 2.0 / np.pi) * np.cos(np.pi / (4.0 * beta)))

    rest = (~at_zero) & (~special)
    tt = t[rest]
    out[rest] = (
        np.sin(np.pi * tt * (1.0 - beta))
        + 4.0 * beta * tt * np.cos(np.pi * tt * (1.0 + beta))
    ) / (np.pi * tt * (1.0 - (4.0 * beta * tt) ** 2))
    return out


def _drift_profile(
    n_symbols: int,
    drift_ppm: float,
    drift_ramp_ppm: Optional[Tuple[float, float]],
    drift_ppm_profile: Optional[Sequence[float]],
) -> np.ndarray:
    """返回每个符号的时钟误差（ppm）。"""
    if drift_ppm_profile is not None:
        profile = np.asarray(drift_ppm_profile, dtype=float).ravel()
        if profile.size != n_symbols:
            raise ValueError(
                f'drift_ppm_profile 长度 {profile.size} != {n_symbols}')
        return profile
    if drift_ramp_ppm is not None:
        start, stop = (float(v) for v in drift_ramp_ppm)
        return np.linspace(start, stop, int(n_symbols))
    return np.full(int(n_symbols), float(drift_ppm))


def generate_rrc_qam(
    points: np.ndarray,
    *,
    rs: float = 0.2,
    n_symbols: int = 4096,
    drift_ppm: float = 0.0,
    drift_ramp_ppm: Optional[Tuple[float, float]] = None,
    drift_ppm_profile: Optional[Sequence[float]] = None,
    timing_offset: float = 2.37,
    snr_db: float = 25.0,
    seed: int = 0,
    span: int = 16,
    beta: float = 0.35,
    carrier_phase: float = 0.0,
) -> Dict:
    """生成带分数定时偏移/时钟漂移的 RRC-QAM 基带信号。

    参数
    ----
    points : 星座点（内部按平均能量归一化）。
    rs : 标称符号率（cycles/sample）。0.2 对 8192 点 FFT 不是整数栅格。
    drift_ppm : 常数时钟误差（ppm）；正表示符号周期变长。
    drift_ramp_ppm : ``(start_ppm, stop_ppm)`` 线性漂移剖面；优先于
        ``drift_ppm``。
    drift_ppm_profile : 直接给定每个符号的 ppm 剖面；优先级最高。
    timing_offset : 第一个符号中心相对原始采样 0 的偏移（采样点）。
    snr_db : 中心区域样本信噪比（dB）。
    seed : 随机种子。
    span : RRC 脉冲截断半宽（符号数）。
    carrier_phase : 固定载波相位（弧度）。
    """
    rng = np.random.RandomState(int(seed))
    pts = np.asarray(points, dtype=complex).ravel()
    if pts.size == 0:
        raise ValueError('星座点不能为空')
    pts = pts / np.sqrt(np.mean(np.abs(pts) ** 2))
    if not np.isfinite(rs) or rs <= 0.0:
        raise ValueError(f'rs 必须为正有限值：{rs}')
    if n_symbols < 32:
        raise ValueError(f'n_symbols 过少：{n_symbols}')

    symbols = pts[rng.randint(0, pts.size, int(n_symbols))]
    period = 1.0 / float(rs)
    eps_ppm = _drift_profile(
        int(n_symbols), drift_ppm, drift_ramp_ppm, drift_ppm_profile)
    periods = period * (1.0 + eps_ppm * 1.0e-6)

    # 符号中心时间：t_k = tau0 + sum_{j<k} period_j。
    symbol_times = float(timing_offset) + np.concatenate(
        ([0.0], np.cumsum(periods[:-1])))

    n_total = int(np.ceil(symbol_times[-1] + span * period)) + 2
    waveform = np.zeros(n_total, dtype=complex)
    for k in range(int(n_symbols)):
        lo = max(0, int(np.floor(symbol_times[k] - span * period)))
        hi = min(n_total - 1,
                 int(np.ceil(symbol_times[k] + span * period)))
        sample_index = np.arange(lo, hi + 1)
        samples = sample_index.astype(float)
        waveform[sample_index] += symbols[k] * rrc_pulse(
            (samples - symbol_times[k]) / period, beta=beta)

    # 中心区域归一化，避免首尾脉冲截断影响 SNR 定义。
    edge = int(span * period)
    core = waveform[edge:n_total - edge]
    core_rms = float(np.sqrt(np.mean(np.abs(core) ** 2)))
    if not np.isfinite(core_rms) or core_rms <= 0.0:
        raise RuntimeError('合成信号中心区域 RMS 无效')
    waveform = waveform / core_rms

    if carrier_phase:
        waveform = waveform * np.exp(1j * float(carrier_phase))

    noise_sigma = float(np.sqrt(10.0 ** (-snr_db / 10.0) / 2.0))
    waveform = waveform + noise_sigma * (
        rng.randn(n_total) + 1j * rng.randn(n_total))

    return {
        'waveform': waveform,
        'symbols': symbols,
        'symbol_times': symbol_times,
        'rs': float(rs),
        'n_symbols': int(n_symbols),
        'drift_ppm_profile': eps_ppm,
        'timing_offset': float(timing_offset),
        'snr_db': float(snr_db),
        'seed': int(seed),
        'span': int(span),
        'beta': float(beta),
        'carrier_phase': float(carrier_phase),
        'n_samples': int(n_total),
        'data_type': 'synthetic_rrc_qam',
    }