# -*- coding: utf-8 -*-
"""digital80 的 Q15 量化、连续重采样与 1024 点分帧。

评分模式（评分前登记）
----------------------
- grid    : 生成时钟下非重叠 1024 点分帧（主入口/主指标）；
- oracle  : 用生成时钟 rho 与训练域参考速率计算倍率后重采样分帧；
- fixed2p4: 固定 2.4 倍重采样（诊断）；
- blind   : 用 qam_timing_85 的盲估原型在帧前半估 rho，再重采样（诊断）。

所有模式复用同一批 8192 点原始录波（同一时间范围），每个输出窗都
记录回映射到原始采样点的起点/终点；输出末尾不足 1024 点的尾窗被
显式丢弃并记录尾长。
"""

from __future__ import annotations

import hashlib
from fractions import Fraction
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import resample_poly

from src.preprocessing.qam_timing_85 import estimate_symbol_rate_fft_interp

from . import config as C


# ============================================================
# Q15 量化
# ============================================================

def quantize_q15(x: np.ndarray, scale: float = C.Q15_SCALE) -> Dict:
    """按 Q15（int16/32768）往返量化复基带信号。

    主数据使用与发布包默认转换一致的 ``int16/32768`` 约定。``scale``
    是量化前模拟增益；量化误差与 SNR 必须以 ``scale*x``（Q15 模拟
    参考）与 ``y`` 作差，不能拿未缩放的 ``x`` 作参考，否则会少算
    20*log10(scale)。

    调用约定：
    - 生成时钟下的原始录波：``scale=C.Q15_SCALE``；
    - 重采样后的波形已经处于 Q15 模拟尺度：``scale=1.0``，禁止再次
      乘 Q15_SCALE，否则诊断模式会被额外固定衰减。
    """
    x = np.asarray(x, dtype=complex).ravel()
    full = float(C.Q15_FULL_SCALE)
    x_scaled = x * float(scale)
    i_raw = x_scaled.real * full
    q_raw = x_scaled.imag * full
    i_int = np.rint(i_raw)
    q_int = np.rint(q_raw)
    clip_mask_i = (i_int > 32767) | (i_int < -32768)
    clip_mask_q = (q_int > 32767) | (q_int < -32768)
    i_int = np.clip(i_int, -32768, 32767)
    q_int = np.clip(q_int, -32768, 32767)
    i16 = np.stack([i_int, q_int], axis=0).astype(np.int16)
    y = (i16[0].astype(np.float64)
         + 1j * i16[1].astype(np.float64)) / full

    input_power = float(np.mean(np.abs(x) ** 2))
    pre_power = float(np.mean(np.abs(x_scaled) ** 2))
    post_power = float(np.mean(np.abs(y) ** 2))
    err_power = float(np.mean(np.abs(x_scaled - y) ** 2))
    quant_snr = (10.0 * np.log10(pre_power / err_power)
                 if err_power > 0.0 else float("inf"))
    return {
        "y": y,
        "int16": i16,
        "stats": {
            "q15_scale": float(scale),
            "input_complex_rms": float(np.sqrt(input_power)),
            "pre_complex_rms": float(np.sqrt(pre_power)),
            "post_complex_rms": float(np.sqrt(post_power)),
            "peak_abs_complex_input": float(np.max(np.abs(x))),
            "peak_abs_iq_scaled": float(max(
                np.max(np.abs(i_raw)), np.max(np.abs(q_raw)))) / full,
            "clip_count_i": int(np.count_nonzero(clip_mask_i)),
            "clip_count_q": int(np.count_nonzero(clip_mask_q)),
            "clip_total": int(np.count_nonzero(clip_mask_i)
                              + np.count_nonzero(clip_mask_q)),
            "quant_error_rms": float(np.sqrt(err_power)),
            "quant_snr_db": float(quant_snr),
        },
    }


# ============================================================
# 重采样与盲估
# ============================================================

def _resample_ratio(multiplier: float) -> Fraction:
    if not np.isfinite(multiplier) or multiplier <= 0.0:
        raise ValueError(f"重采样倍率必须为正有限值: {multiplier}")
    return Fraction(float(multiplier)).limit_denominator(1000)


def resample_by(x: np.ndarray, multiplier: float) -> Tuple[np.ndarray, Fraction]:
    """用 resample_poly 对连续波形做有理倍率重采样。

    返回 ``(y, ratio)``；倍率为 1 时不改变波形。
    """
    ratio = _resample_ratio(multiplier)
    if ratio.numerator == ratio.denominator:
        return np.asarray(x, dtype=complex), ratio
    y = resample_poly(np.asarray(x, dtype=complex),
                      ratio.numerator, ratio.denominator)
    return np.asarray(y, dtype=complex), ratio


def blind_rho_estimate(x: np.ndarray,
                       max_denominator: int = 1000) -> Dict:
    """复用 qam_timing_85 的盲估原型：只用前一半录波估计 rho。"""
    x = np.asarray(x, dtype=complex).ravel()
    half = x[: max(256, x.size // 2)]
    rate = estimate_symbol_rate_fft_interp(
        half, coarse_rs=None, max_nfft=65536)
    return {
        "rho_hat": float(rate.rs_refined),
        "rho_fraction": str(
            Fraction(float(rate.rs_refined)).limit_denominator(
                max_denominator)),
        "method": rate.method,
        "info": rate.to_dict(),
        "half_len": int(half.size),
    }


# ============================================================
# 分帧
# ============================================================

def _frame_windows(x: np.ndarray, multiplier: float,
                   mode_stage_stats: Dict) -> Tuple[np.ndarray, List[Dict], Dict]:
    """把连续波形切成非重叠 1024 点窗，并记录原始时间映射。"""
    x = np.asarray(x, dtype=complex).ravel()
    n_win = int(x.size // C.FRAME_LEN)
    frames = np.empty((n_win, 2, C.FRAME_LEN), dtype=np.float32)
    windows: List[Dict] = []
    for k in range(n_win):
        seg = x[k * C.FRAME_LEN:(k + 1) * C.FRAME_LEN]
        frames[k, 0, :] = seg.real.astype(np.float32)
        frames[k, 1, :] = seg.imag.astype(np.float32)
        windows.append({
            "window_index": int(k),
            "mode_start_sample": int(k * C.FRAME_LEN),
            "mode_end_sample": int((k + 1) * C.FRAME_LEN),
            "orig_start_sample": float(k * C.FRAME_LEN / multiplier),
            "orig_end_sample": float(
                (k + 1) * C.FRAME_LEN / multiplier),
            "resample_multiplier": float(multiplier),
            "window_sha256": hashlib.sha256(
                frames[k].tobytes(order="C")).hexdigest(),
        })
    meta = {
        "source_len_samples": int(x.size),
        "n_windows": int(n_win),
        "tail_samples": int(x.size - n_win * C.FRAME_LEN),
        "tail_discarded": True,
        "denominator_rule":
            "all full non-overlapping 1024-point windows; tail <1024 dropped",
        **mode_stage_stats,
    }
    return frames, windows, meta


def build_mode_frames(
    x_quantized: np.ndarray,
    *,
    mode_name: str,
    mode_cfg: Dict,
    rho: float,
    source_quant_stats: Dict,
) -> Dict:
    """对一条原始录波按指定模式产生全部 1024 点窗。

    ``x_quantized`` 是生成时钟下已做 Q15 往返的复波形；所有模式共用
    它，保证同一批原始时间范围。
    """
    x_q = np.asarray(x_quantized, dtype=complex).ravel()
    blind: Optional[Dict] = None

    if mode_name == "grid":
        multiplier = 1.0
        y = x_q
        stage_stats = {
            "mode_quantization": "source_q15_roundtrip",
            **source_quant_stats,
        }
    else:
        if mode_name == "oracle":
            multiplier = C.oracle_multiplier(rho)
        elif mode_name == "fixed2p4":
            multiplier = 2.4
        elif mode_name == "blind":
            blind = blind_rho_estimate(x_q)
            multiplier = float(blind["rho_hat"]) / C.RATE_REF_CYCLES_PER_SAMPLE
        else:
            raise ValueError(f"未知评分模式: {mode_name}")
        y_float, ratio = resample_by(x_q, multiplier)
        # 重采样后的波形已经处于 Q15 模拟尺度（复 RMS≈Q15_SCALE），
        # 这里只做 int16 往返，禁止再次乘 Q15_SCALE。
        quant = quantize_q15(y_float, 1.0)
        y = quant["y"]
        stage_stats = {
            "mode_quantization": "post_resample_q15_roundtrip_scale_1p0",
            "post_resample_scale": 1.0,
            "resample_ratio_fraction": f"{ratio.numerator}/{ratio.denominator}",
            "resample_output_len": int(y_float.size),
            **quant["stats"],
        }
        multiplier = float(ratio.numerator) / float(ratio.denominator)

    frames, windows, meta = _frame_windows(y, multiplier, stage_stats)
    meta.update({
        "mode": mode_name,
        "mode_label": mode_cfg.get("label", mode_name),
        "uses_oracle_rs": bool(mode_cfg.get("uses_oracle_rs", False)),
        "blind": blind,
    })
    return {
        "frames": frames,
        "windows": windows,
        "meta": meta,
    }