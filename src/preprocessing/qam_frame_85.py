"""完全独立的 1024 点 QAM 帧估计接口（统一入口对照用）。

每个 1024 原始复样点窗口独立处理，不接收任何录波级上下文：

1. 只用该帧估计符号率（自相关粗锚 + 平方包络谱峰插值）；
2. 只用该帧做 RRC 匹配滤波和 Oerder–Meyr 定时线；
3. 帧内有效符号按时间分前/后半：
   - 前半拟合全部候选的 Rice 幅度 (gain, sigma)；
   - 后半用同一组参数打分；
   - 每候选同参数、阶数等先验、同阶形状等先验；
4. 不读取录波前半段、其他帧、录波级 Rs 或幅度尺度。

该接口用于和 RadioML 相同的 1024 点输入做对照；长录波 128 符号
结果仍是主实采结果，不因本接口改变。

所有估计只使用无标签 IQ；真实标签只在调用方计分时使用。
"""

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import resample_poly

from src.classification.qam_amplitude import (
    ConstellationCandidate,
    QAMAmplitudeDecider,
)
from src.preprocessing.qam_timing_85 import (
    estimate_phase_blocks,
    estimate_symbol_rate_fft_interp,
    extract_symbols_with_phase,
    fit_phase_line,
    phase_line_callable,
    resample_to_target_sps,
)
from src.preprocessing.symbol_sync import rrc_filter


DEFAULT_SPS = 4
DEFAULT_BETA = 0.35
DEFAULT_TRIM = 4
DEFAULT_BLOCK_SYMBOLS = 32
DEFAULT_MAX_DENOMINATOR = 1000
DEFAULT_EDGE_TRIM = 1
DEFAULT_SEARCH_HALFWIDTH = 0.02
MIN_FIT_SYMBOLS = 32
MIN_SCORE_SYMBOLS = 32


def prepare_frame_85(
    x_frame: np.ndarray,
    *,
    sps: int = DEFAULT_SPS,
    beta: float = DEFAULT_BETA,
    trim: int = DEFAULT_TRIM,
    block_symbols: int = DEFAULT_BLOCK_SYMBOLS,
    max_denominator: int = DEFAULT_MAX_DENOMINATOR,
    edge_trim: int = DEFAULT_EDGE_TRIM,
    search_halfwidth: float = DEFAULT_SEARCH_HALFWIDTH,
) -> Dict:
    """对一个 1024 点原始复样点帧做完全独立的同步和分半。

    返回 ``fit_symbols`` / ``score_symbols`` 以及帧级 Rs、定时线、
    锁相质量、有效符号数等审计字段。调用方用它们做候选拟合/打分。
    """
    x = np.asarray(x_frame, dtype=complex).ravel()
    if x.size < 256:
        raise ValueError(f'帧过短，无法独立估计：{x.size}')
    if sps <= 0:
        raise ValueError(f'sps 必须为正：{sps}')
    if trim < 0:
        raise ValueError(f'trim 不能为负：{trim}')
    if block_symbols <= 0:
        raise ValueError(f'block_symbols 必须为正：{block_symbols}')

    # 关键：只用本帧数据估计 Rs，不接收录波级锚点。
    rate = estimate_symbol_rate_fft_interp(
        x, coarse_rs=None, search_halfwidth=float(search_halfwidth))
    rs = float(rate.rs_refined)

    y_res, frac = resample_to_target_sps(
        x, rs, sps, max_denominator=int(max_denominator))
    y = np.convolve(y_res, rrc_filter(beta, sps), mode='same')

    blocks = estimate_phase_blocks(
        y, sps, block_symbols=block_symbols, start_symbol=0,
        end_symbol=None, window='hann')
    if not blocks:
        raise ValueError(f'帧内没有可用的相位块：{x.size}')
    line = fit_phase_line(blocks, sps, edge_trim=edge_trim, robust=True)
    phase_fn = phase_line_callable(line)
    symbols, positions, indices = extract_symbols_with_phase(
        y, sps, phase_fn, start_sample=0, stop_sample=y.size - 1,
        trim=trim)

    n_symbols = int(symbols.size)
    n_fit = n_symbols // 2
    fit_symbols = symbols[:n_fit]
    score_symbols = symbols[n_fit:]
    qualities = np.asarray([b.quality for b in blocks], dtype=float)
    raw_positions = (positions * float(frac.denominator)
                     / float(frac.numerator))

    return {
        'n_samples': int(x.size),
        'rs': rs,
        'rs_info': rate.to_dict(),
        'rs_effective': float(rs / (1.0 + line.slope / float(sps))),
        'sps': int(sps),
        'beta': float(beta),
        'trim': int(trim),
        'block_symbols': int(block_symbols),
        'edge_trim_blocks': int(edge_trim),
        'resample_fraction': frac,
        'resample_ratio': float(y_res.size) / float(x.size),
        'n_phase_blocks': int(len(blocks)),
        'phase_line': line.to_dict(),
        'phase_block_quality_mean': (
            float(np.mean(qualities)) if qualities.size else None),
        'phase_block_quality_min': (
            float(np.min(qualities)) if qualities.size else None),
        'phase_estimator': 'oerder_meyr_block_hann',
        'phase_reference': 'block_center',
        'uses_recording_context': False,
        'uses_label_for_estimation': False,
        'n_symbols': n_symbols,
        'n_fit_symbols': int(fit_symbols.size),
        'n_score_symbols': int(score_symbols.size),
        'fit_symbols': fit_symbols,
        'score_symbols': score_symbols,
        'symbol_indices': indices,
        'resampled_positions': positions,
        'raw_positions': raw_positions,
    }


def score_frame_85(
    x_frame: np.ndarray,
    candidates: Sequence[ConstellationCandidate],
    fit_params: Dict,
    **prepare_kwargs,
) -> Dict:
    """完全独立帧的拟合/打分入口。

    前半有效符号拟合所有候选的 Rice 幅度参数，后半打分；每个候选
    使用同一套参数化（gain,sigma）和等先验。返回可直接 JSON 化的
    判决与无标签质量字段。
    """
    prepared = prepare_frame_85(x_frame, **prepare_kwargs)
    n_fit = int(prepared['n_fit_symbols'])
    n_score = int(prepared['n_score_symbols'])
    base = {
        'n_samples': int(prepared['n_samples']),
        'n_symbols': int(prepared['n_symbols']),
        'n_fit_symbols': n_fit,
        'n_score_symbols': n_score,
        'rs': float(prepared['rs']),
        'rs_effective': float(prepared['rs_effective']),
        'rs_info': prepared['rs_info'],
        'phase_line': prepared['phase_line'],
        'phase_block_quality_mean': prepared[
            'phase_block_quality_mean'],
        'phase_block_quality_min': prepared[
            'phase_block_quality_min'],
        'n_phase_blocks': int(prepared['n_phase_blocks']),
        'resample_fraction': prepared['resample_fraction'],
        'resample_ratio': float(prepared['resample_ratio']),
        'uses_recording_context': False,
        'uses_label_for_estimation': False,
        'fit_region': 'first_half_of_frame_symbols',
        'score_region': 'second_half_of_frame_symbols',
    }

    if n_fit < MIN_FIT_SYMBOLS or n_score < MIN_SCORE_SYMBOLS:
        base.update({
            'predicted_order': None,
            'predicted_shape': None,
            'predicted_candidate': None,
            'insufficient_symbols': True,
            'amplitude_top1_minus_top2_nats': None,
            'amplitude_top1_minus_top2_per_symbol': None,
            'best_candidate_sigma_over_gain': None,
            'best_candidate_gain_norm': None,
            'best_candidate_sigma_norm': None,
            'candidate_fits': [],
            'symbol_indices': prepared['symbol_indices'].tolist(),
            'raw_positions': prepared['raw_positions'].tolist(),
            'fit_amplitude_scale': None,
        })
        return base

    decider = QAMAmplitudeDecider(list(candidates)).fit(
        prepared['fit_symbols'], **fit_params)
    decision = decider.score(prepared['score_symbols'])
    record = decision.to_dict()
    record.update(base)
    record.update({
        'predicted_order': int(decision.order),
        'predicted_shape': decision.shape,
        'predicted_candidate': decision.candidate,
        'insufficient_symbols': False,
        'amplitude_top1_minus_top2_nats': float(decision.margin),
        'amplitude_top1_minus_top2_per_symbol': float(
            decision.margin_per_symbol),
        'fit_amplitude_scale': float(decider.amplitude_scale_),
        'symbol_indices': prepared['symbol_indices'].tolist(),
        'raw_positions': prepared['raw_positions'].tolist(),
    })

    fits = []
    for name, fit in decider.fits_.items():
        fits.append({
            'candidate': name,
            'order': int(fit.order),
            'shape': fit.shape,
            'gain_norm': float(fit.gain_norm),
            'sigma_norm': float(fit.sigma_norm),
            'sigma_over_gain': float(fit.sigma_over_gain),
            'gain': float(fit.gain),
            'sigma': float(fit.sigma),
            'train_loglik_per_symbol': float(fit.train_loglik_per_symbol),
        })
    best_fit = decider.fits_.get(decision.candidate)
    record.update({
        'best_candidate_sigma_over_gain': (
            None if best_fit is None
            else float(best_fit.sigma_over_gain)),
        'best_candidate_gain_norm': (
            None if best_fit is None else float(best_fit.gain_norm)),
        'best_candidate_sigma_norm': (
            None if best_fit is None else float(best_fit.sigma_norm)),
        'best_candidate_gain': (
            None if best_fit is None else float(best_fit.gain)),
        'best_candidate_sigma': (
            None if best_fit is None else float(best_fit.sigma)),
        'candidate_fits': fits,
    })
    return record