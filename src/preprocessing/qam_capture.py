"""实采 QAM 录波的符号同步预处理（幅度判决专用）。

设计约束（与实验方案一致）：

1. 固定参考模式只使用外部给定的参考符号率 Rs（本实验为 0.25
   cycles/sample），相位、幅度尺度和噪声参数仍只用前半段估计；
2. 盲模式只从前半段估计符号率 Rs 与定时相位，不接收参考 Rs 或
   调制标签；
3. 两种模式使用相同的 RRC 匹配滤波（默认 beta=0.35）、相同的
   目标 sps、相同的符号插值方式；
4. 不做 CFO/载波相位校正——幅度 Rice 似然对公共相位旋转和恒定
   CFO 不敏感，评估中也不使用 C42 最大化来挑选定时相位；
5. 定时相位使用 Oerder–Meyr 谱线法，直接复用
   `src/preprocessing/symbol_sync.py` 中的实现，不使用
   `refine_timing_phase`/`synchronize_search` 的 |C42| 搜索。

前半段在原始域先切出，再单独重采样和滤波，用于 Rs 盲估计、定时
相位、幅度拟合；这样后半段样本不会通过重采样器或匹配滤波器的
卷积支撑泄漏到训练半段。后半段符号用整段重采样/滤波后的结果切片，
避免人为的内部边界瞬态，并用 Fraction 计算半段边界在重采样坐标中的
精确位置。两段使用同一 RRC 滤波器、同一 sps、同一插值器。
"""

from fractions import Fraction
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.signal import resample_poly

from src.preprocessing.symbol_sync import (
    estimate_symbol_rate,
    estimate_symbol_rate_autocorr,
    estimate_timing_phase,
    interpolate_symbols,
    rrc_filter,
)


def load_interleaved_iq(path: str, dtype: str = '>i2') -> np.ndarray:
    """读取大端 int16 交织 IQ（I0,Q0,I1,Q1,...），返回复基带信号。"""
    raw = np.fromfile(path, dtype=dtype)
    if raw.size % 2 != 0:
        raise ValueError(f'{path} 的 int16 数量为奇数，无法组成 IQ 对')
    return raw[0::2].astype(np.float64) + 1j * raw[1::2].astype(np.float64)


def estimate_blind_symbol_rate(first_half: np.ndarray) -> Dict:
    """只用前半段估计符号率。

    复用 `symbol_sync.estimate_symbol_rate`：先由自相关拟合给出粗锚点，
    再吸附到平方包络谱峰。这里额外记录自相关粗估值，便于审计盲估计
    过程。函数不接收任何参考 Rs 或调制标签。
    """
    x = np.asarray(first_half, dtype=complex).ravel()
    if x.size < 256:
        raise ValueError(f'前半段过短，无法盲估计符号率：{x.size}')
    rs_autocorr = estimate_symbol_rate_autocorr(x)
    rs = estimate_symbol_rate(x)
    return {
        'source': 'blind_first_half',
        'rs': float(rs),
        'rs_autocorr': (None if rs_autocorr is None
                        else float(rs_autocorr)),
        'estimator': 'autocorr_coarse + square_envelope_spectrum_snap',
    }


def _resample_to_target_sps(x: np.ndarray, rs: float, sps: int
                            ) -> Tuple[np.ndarray, Fraction]:
    """按 Rs 重采样，使每个符号恰好 sps 个采样点。"""
    if sps <= 0:
        raise ValueError(f'sps 必须为正：{sps}')
    if not np.isfinite(rs) or rs <= 0.0:
        raise ValueError(f'符号率必须为正有限值：{rs}')
    factor = sps * float(rs)
    frac = Fraction(factor).limit_denominator(1000)
    if frac.numerator <= 0 or frac.denominator <= 0:
        raise ValueError(f'重采样比例无效：{frac}')
    if frac.numerator == frac.denominator:
        return np.array(x, dtype=complex, copy=True), frac
    y = resample_poly(np.asarray(x, dtype=complex),
                      frac.numerator, frac.denominator)
    return y, frac


def _symbol_positions(segment_len: int, sps: int, phase: float,
                      trim: int) -> np.ndarray:
    """复现 interpolate_symbols 的位置选择，返回保留符号的采样位置。"""
    if segment_len < 2 * sps:
        return np.empty(0, dtype=float)
    n_sym = int((segment_len - phase) / sps)
    if n_sym <= 2 * trim + 2:
        return np.empty(0, dtype=float)
    positions = phase + np.arange(n_sym, dtype=float) * sps
    positions = positions[(positions >= 0) & (positions < segment_len - 1)]
    if positions.size > 2 * trim:
        positions = positions[trim:-trim]
    return positions


def prepare_capture(
    x: np.ndarray,
    mode: str = 'fixed',
    reference_rs: Optional[float] = None,
    sps: int = 4,
    beta: float = 0.35,
    trim: int = 4,
) -> Dict:
    """对一条录波做固定/盲符号同步，返回两段符号及元数据。

    参数
    ----
    x : 复基带录波（整段）。
    mode : 'fixed' 或 'blind'。
        - fixed：Rs 使用 reference_rs（参考值），不调用盲估计算法；
        - blind：Rs 只用前半段盲估计，忽略 reference_rs。
    reference_rs : 固定模式的参考符号率（cycles/sample），fixed 模式必填；
        blind 模式不读取该参数（应为 None）。
    sps : 重采样后的每符号采样数（固定 4）。
    beta : RRC 滚降系数（固定 0.35）。
    trim : 每段两端丢弃的符号数（沿用 interpolate_symbols 的语义）。

    返回
    ----
    dict，包含 rs、相位、两段符号、符号采样位置、重采样信息等。
    """
    x = np.asarray(x, dtype=complex).ravel()
    if x.size < 8 * sps:
        raise ValueError(f'录波过短，无法同步：{x.size}')
    if mode not in ('fixed', 'blind'):
        raise ValueError(f'未知模式：{mode}')

    n_sample = int(x.size)
    half = n_sample // 2
    if half < 4 * sps:
        raise ValueError(f'前半段过短：{half}')

    if mode == 'fixed':
        if reference_rs is None:
            raise ValueError('fixed 模式必须提供 reference_rs')
        rs = float(reference_rs)
        rs_info = {
            'source': 'reference',
            'rs': rs,
            'rs_autocorr': None,
            'estimator': 'external_reference',
        }
    else:
        # 关键隔离：盲估计只看到前半段，reference_rs 不参与。
        rs_info = estimate_blind_symbol_rate(x[:half])
        rs = float(rs_info['rs'])

    # 关键隔离：先在原始域切出前半段，再单独重采样和滤波。
    # 若先对整条录波重采样再切前半段，非单位重采样器的 FIR 卷积
    # 支撑会把后半段样本带入前半段，改变定时相位和训练符号。
    y_first_resampled, frac = _resample_to_target_sps(x[:half], rs, sps)

    # 后半段使用整段处理，保留滤波上下文；半段边界用 Fraction 映射，
    # 不依赖浮点长度比，避免重采样后边界偏移。
    y_full, frac_full = _resample_to_target_sps(x, rs, sps)
    if frac != frac_full:
        raise RuntimeError(f'前后两次重采样比例不一致：{frac} vs {frac_full}')
    resample_ratio = float(y_full.size) / float(n_sample)
    resample_ratio_first = float(y_first_resampled.size) / float(half)
    half_res_exact = Fraction(half) * frac
    half_res = int(round(float(half_res_exact)))
    half_res = max(1, min(half_res, y_full.size - 1))

    h = rrc_filter(beta, sps)

    # ---- 前半段：独立重采样 + 滤波，用于定时相位、幅度拟合 ----
    y_first_filt = np.convolve(y_first_resampled, h, mode='same')
    phase = float(estimate_timing_phase(y_first_filt, sps))
    first_symbols = interpolate_symbols(
        y_first_filt, sps, phase, trim=trim)
    first_positions = _symbol_positions(
        y_first_filt.size, sps, phase, trim)

    # ---- 后半段：整段滤波后按精确边界切片 ----
    y_full_filt = np.convolve(y_full, h, mode='same')
    phase_second = float((phase - half_res) % sps)
    second_segment = y_full_filt[half_res:]
    second_symbols = interpolate_symbols(
        second_segment, sps, phase_second, trim=trim)
    second_positions_local = _symbol_positions(
        second_segment.size, sps, phase_second, trim)
    second_positions = half_res + second_positions_local

    if first_symbols.size != first_positions.size:
        raise RuntimeError(
            f'前半段符号数与位置数不一致：{first_symbols.size} vs '
            f'{first_positions.size}')
    if second_symbols.size != second_positions.size:
        raise RuntimeError(
            f'后半段符号数与位置数不一致：{second_symbols.size} vs '
            f'{second_positions.size}')

    return {
        'mode': mode,
        'n_samples': n_sample,
        'split_sample': half,
        'rs': rs,
        'rs_info': rs_info,
        'sps': int(sps),
        'beta': float(beta),
        'trim': int(trim),
        'resample_fraction': frac,
        'resample_ratio': resample_ratio,
        'resample_ratio_first_half': resample_ratio_first,
        'first_half_resampled_size': int(y_first_resampled.size),
        'half_resampled': int(half_res),
        'half_resampled_exact': float(half_res_exact),
        'timing_phase': phase,
        'phase_second': phase_second,
        'phase_estimator': 'oerder_meyr',
        'symbol_extractor': 'cubic_spline',
        'filter_type': 'rrc',
        'cfo_applied': False,
        'carrier_phase_used': False,
        'first_symbols': first_symbols,
        'second_symbols': second_symbols,
        'first_positions': first_positions,
        'second_positions': second_positions,
        'n_first_symbols': int(first_symbols.size),
        'n_second_symbols': int(second_symbols.size),
    }