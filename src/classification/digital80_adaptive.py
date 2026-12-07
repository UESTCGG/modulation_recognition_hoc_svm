# -*- coding: utf-8 -*-
"""digital80 同窗自适应速率预处理（只读 IQ、可旁路、固定裁剪）。

本模块只服务整改候选的开发对照，不进入 ``src/digital80`` 的正式
评分口径。每个 1024 点窗独立处理：

1. 用项目既有盲估器 ``estimate_symbol_rate_fft_interp`` 在同一窗上
   估计归一化符号率 rho_hat；
2. 计算可靠性特征：全窗/两半窗估计一致性、平方包络谱峰显著度、
   竞争峰比、99% 占用带宽与 rho_hat 的比值；
3. 只有通过预登记门控且重采样后长度 >= 1024 时，才按
   ``rho_hat / RATE_REF`` 重采样到训练域参考速率，并从固定偏移
   裁出 1024 点；否则原样走 raw 路径；
4. 不使用相邻窗、真值、工况或测试窗。

已知生成时钟的同窗版本只作为诊断入口，单独记录，不进入任何
可发布推理路径。
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import resample_poly

from src.digital80 import config as C
from src.preprocessing.qam_timing_85 import estimate_symbol_rate_fft_interp

# 训练域参考归一化符号率（与 src/digital80/config.py 一致）
RATE_REF = float(C.RATE_REF_CYCLES_PER_SAMPLE)
FRAME_LEN = int(C.FRAME_LEN)

# 预登记可靠性门控（在 D2/SNR18 独立诊断切片上冻结）
GATE_CONFIG: Dict = {
    "version": 1,
    "rho_ref": RATE_REF,
    "prominence_min": 4.5,
    "half_consistency_max": 0.05,
    "bw99_ratio_min": 1.10,
    "bw99_ratio_max": 1.80,
    "rho_hat_min": 0.05,
    "rho_hat_max": 0.45,
    "competing_ratio_min": 0.0,   # 只记录，不作为硬门控
    "require_upsample": True,     # 降采样后不足 1024 点时回退 raw
    "crop_offset": 64,            # 重采样后固定从第 64 点开始裁剪
    "target_len": FRAME_LEN,
    "method_must_be_spectral": True,
    "note": ("估计与门控只使用当前 1024 点窗 IQ；阈值在更新版"
             "样点 SNR 生成器的 D1/D3/D5、18 dB、index 19 开发"
             "切片上预登记，评分阶段不再改动；GMSK/OQPSK 与 "
             "AM/FM 在诊断切片上均不触发。"),
}


# ============================================================
# 基础工具
# ============================================================

def _as_complex_frame(frame: np.ndarray) -> np.ndarray:
    """接受 (2,N) 或 (N,) 的复/实帧，返回 1 维 complex128。"""
    x = np.asarray(frame)
    if x.ndim == 2 and x.shape[0] == 2:
        return (x[0].astype(np.float64)
                + 1j * x[1].astype(np.float64)).ravel()
    if np.iscomplexobj(x):
        return np.asarray(x, dtype=np.complex128).ravel()
    raise ValueError(f"不支持的帧形状: {x.shape}")


def occupied_bandwidth(x: np.ndarray, frac: float = 0.99) -> float:
    """Hann 窗功率谱的双侧占用带宽（cycles/sample）。"""
    x = np.asarray(x, dtype=np.complex128).ravel()
    w = np.hanning(x.size)
    spec = np.abs(np.fft.fftshift(np.fft.fft(x * w))) ** 2
    freqs = np.fft.fftshift(np.fft.fftfreq(x.size))
    order = np.argsort(freqs)
    spec = spec[order]
    freqs = freqs[order]
    cdf = np.cumsum(spec)
    if not np.isfinite(cdf[-1]) or cdf[-1] <= 0.0:
        return float("nan")
    cdf = cdf / cdf[-1]
    lo = float(freqs[np.searchsorted(cdf, (1.0 - frac) / 2.0)])
    hi = float(freqs[np.searchsorted(cdf, 1.0 - (1.0 - frac) / 2.0)])
    return float(hi - lo)


def _top_two_peaks(x: np.ndarray, rho_hat: float,
                   search_low: float = 0.05,
                   search_high: float = 0.45,
                   min_sep: float = 0.01) -> Dict:
    """平方包络谱前两个竞争峰（freq, magnitude）。"""
    x = np.asarray(x, dtype=np.complex128).ravel()
    u = np.abs(x) ** 2
    u = u - float(np.mean(u))
    w = np.hanning(u.size)
    nfft = 16384
    spec = np.abs(np.fft.rfft(u * w, n=nfft))
    freqs = np.fft.rfftfreq(nfft)
    band = (freqs >= search_low) & (freqs <= search_high)
    idx = np.flatnonzero(band)
    if idx.size < 3:
        return {"peak1_freq": float("nan"), "peak1_mag": 0.0,
                "peak2_freq": float("nan"), "peak2_mag": 0.0,
                "competing_ratio": float("nan")}
    local = spec[idx]
    order = np.argsort(local)[::-1]
    p1 = int(idx[order[0]])
    p2 = -1
    for k in order[1:]:
        f = int(idx[k])
        if abs(freqs[f] - freqs[p1]) >= min_sep:
            p2 = f
            break
    m1 = float(spec[p1])
    m2 = float(spec[p2]) if p2 >= 0 else 0.0
    return {
        "peak1_freq": float(freqs[p1]),
        "peak1_mag": m1,
        "peak2_freq": (float(freqs[p2]) if p2 >= 0 else float("nan")),
        "peak2_mag": m2,
        "competing_ratio": float(m2 / m1) if m1 > 0.0 else float("nan"),
        "peak1_to_rho": (float(freqs[p1] / rho_hat)
                         if rho_hat and rho_hat > 0 else float("nan")),
    }


def estimate_window(x: np.ndarray,
                    gate: Optional[Dict] = None) -> Dict:
    """估计单窗的 rho_hat 并计算可靠性特征（不读任何外部信息）。"""
    cfg = dict(GATE_CONFIG if gate is None else gate)
    x = np.asarray(x, dtype=np.complex128).ravel()
    out: Dict = {
        "rho_hat": float("nan"),
        "rho_coarse": float("nan"),
        "peak_prominence": float("nan"),
        "method": "error",
        "half1": float("nan"),
        "half2": float("nan"),
        "half_consistency": float("nan"),
        "half_diff": float("nan"),
        "bw99": float("nan"),
        "bw99_ratio": float("nan"),
        "competing_ratio": float("nan"),
        "peak1_freq": float("nan"),
        "peak2_freq": float("nan"),
        "trigger": False,
        "reason": "",
        "multiplier": float("nan"),
        "resampled_len": 0,
        "aligned": False,
    }
    if x.size != FRAME_LEN:
        out["reason"] = f"frame_len_{x.size}"
        return out
    try:
        est = estimate_symbol_rate_fft_interp(x)
    except Exception as exc:  # pragma: no cover - 估计器异常诊断
        out["reason"] = f"estimate_error:{type(exc).__name__}"
        return out
    rho_hat = float(est.rs_refined)
    out.update({
        "rho_hat": rho_hat,
        "rho_coarse": (float(est.rs_coarse)
                       if est.rs_coarse is not None else float("nan")),
        "peak_prominence": float(est.peak_prominence),
        "method": str(est.method),
    })
    if not np.isfinite(rho_hat) or rho_hat <= 0.0:
        out["reason"] = "invalid_rho"
        return out

    # 先用低成本特征拒绝，再做两半窗估计（省掉大量无谓 FFT）。
    bw99 = occupied_bandwidth(x, 0.99)
    out["bw99"] = float(bw99)
    out["bw99_ratio"] = (float(bw99 / rho_hat)
                         if np.isfinite(bw99) and rho_hat > 0 else
                         float("nan"))
    peaks = _top_two_peaks(x, rho_hat)
    out.update({
        "competing_ratio": float(peaks["competing_ratio"]),
        "peak1_freq": float(peaks["peak1_freq"]),
        "peak2_freq": float(peaks["peak2_freq"]),
    })

    # 逐条门控（顺序固定，便于记录首个拒绝原因）
    if cfg["method_must_be_spectral"] and "fallback" in out["method"]:
        out["reason"] = "unreliable_method"
        return out
    if not (cfg["rho_hat_min"] <= rho_hat <= cfg["rho_hat_max"]):
        out["reason"] = "rho_out_of_range"
        return out
    if out["peak_prominence"] < cfg["prominence_min"]:
        out["reason"] = "low_prominence"
        return out
    if not np.isfinite(out["bw99_ratio"]) or \
            not (cfg["bw99_ratio_min"] <= out["bw99_ratio"]
                 <= cfg["bw99_ratio_max"]):
        out["reason"] = "bandwidth_mismatch"
        return out
    if cfg.get("competing_ratio_min", 0.0) > 0.0:
        if (not np.isfinite(out["competing_ratio"])
                or out["competing_ratio"] > cfg["competing_ratio_min"]):
            out["reason"] = "competing_peak"
            return out

    # 两半窗估计一致性（只对通过低成本门控的窗做）
    try:
        e1 = estimate_symbol_rate_fft_interp(x[: FRAME_LEN // 2])
        e2 = estimate_symbol_rate_fft_interp(x[FRAME_LEN // 2:])
        h1 = float(e1.rs_refined)
        h2 = float(e2.rs_refined)
        out["half1"] = h1
        out["half2"] = h2
        out["half_consistency"] = float(max(
            abs(h1 / rho_hat - 1.0), abs(h2 / rho_hat - 1.0)))
        out["half_diff"] = (float(abs(h1 / h2 - 1.0))
                            if h2 > 0.0 else float("inf"))
    except Exception:
        out["half_consistency"] = float("inf")
    if not np.isfinite(out["half_consistency"]) or \
            out["half_consistency"] > cfg["half_consistency_max"]:
        out["reason"] = "half_inconsistent"
        return out

    multiplier = float(rho_hat) / float(cfg["rho_ref"])
    out["multiplier"] = multiplier
    if cfg.get("require_upsample", True) and multiplier < 1.0:
        out["reason"] = "downsample_would_shorten_frame"
        return out
    out["trigger"] = True
    out["reason"] = "ok"
    return out


def resample_window(x: np.ndarray, multiplier: float,
                    gate: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
    """按固定倍率重采样单窗，并从固定偏移裁出 1024 点。

    返回 ``(y, meta)``；当输出长度不足或倍率非法时返回原始窗并
    标记 ``aligned=False``。
    """
    cfg = dict(GATE_CONFIG if gate is None else gate)
    x = np.asarray(x, dtype=np.complex128).ravel()
    target = int(cfg["target_len"])
    offset = int(cfg["crop_offset"])
    meta = {
        "multiplier": float(multiplier),
        "resampled_len": 0,
        "crop_start": 0,
        "aligned": False,
        "reason": "",
    }
    if not np.isfinite(multiplier) or multiplier <= 0.0:
        meta["reason"] = "invalid_multiplier"
        return x, meta
    ratio = Fraction(float(multiplier)).limit_denominator(1000)
    if ratio.numerator == ratio.denominator:
        meta["resampled_len"] = int(x.size)
        meta["aligned"] = True
        meta["reason"] = "multiplier_one"
        return x, meta
    y = resample_poly(x, ratio.numerator, ratio.denominator)
    meta["resampled_len"] = int(y.size)
    start = offset if y.size >= offset + target else 0
    if y.size < start + target:
        meta["reason"] = "resampled_too_short"
        return x, meta
    meta["crop_start"] = int(start)
    meta["aligned"] = True
    meta["reason"] = "ok"
    return np.asarray(y[start:start + target], dtype=np.complex128), meta


def frame_complex_to_iq(y: np.ndarray) -> np.ndarray:
    out = np.empty((2, y.size), dtype=np.float32)
    out[0] = y.real.astype(np.float32)
    out[1] = y.imag.astype(np.float32)
    return out


def align_frames_adaptive(frames: np.ndarray,
                          gate: Optional[Dict] = None,
                          verbose: bool = False) -> Tuple[np.ndarray, List[Dict]]:
    """对一组 (n,2,1024) 原始窗做可靠性门控盲对齐。

    只读取当前窗 IQ；未触发或裁剪不足时保留原始窗。
    """
    frames = np.asarray(frames)
    if frames.ndim != 3 or frames.shape[1] != 2:
        raise ValueError(f"frames 形状必须是 (n,2,N)，实际 {frames.shape}")
    cfg = dict(GATE_CONFIG if gate is None else gate)
    out = np.empty_like(frames)
    metas: List[Dict] = []
    for i in range(frames.shape[0]):
        x = _as_complex_frame(frames[i])
        feat = estimate_window(x, cfg)
        if feat["trigger"]:
            y, rmeta = resample_window(x, feat["multiplier"], cfg)
            feat.update(rmeta)
            if feat.get("aligned"):
                out[i] = frame_complex_to_iq(y)
            else:
                out[i] = frames[i]
        else:
            out[i] = frames[i]
        metas.append(feat)
        if verbose and (i + 1) % 500 == 0:
            print(f"[adaptive] {i + 1}/{frames.shape[0]}", flush=True)
    return out, metas


def align_frames_oracle(frames: np.ndarray, rho_true: float,
                        gate: Optional[Dict] = None) -> Tuple[np.ndarray, List[Dict]]:
    """已知生成时钟的同窗诊断重采样（只用于诊断，不进入发布路径）。"""
    frames = np.asarray(frames)
    cfg = dict(GATE_CONFIG if gate is None else gate)
    out = np.empty_like(frames)
    metas: List[Dict] = []
    multiplier = float(rho_true) / float(cfg["rho_ref"])
    for i in range(frames.shape[0]):
        x = _as_complex_frame(frames[i])
        y, rmeta = resample_window(x, multiplier, cfg)
        meta = {"rho_true": float(rho_true), **rmeta}
        if meta["aligned"]:
            out[i] = frame_complex_to_iq(y)
        else:
            out[i] = frames[i]
        metas.append(meta)
    return out, metas


def summarize_alignment(metas: Sequence[Dict]) -> Dict:
    """汇总触发率、估计分布与拒绝原因（逐窗元数据聚合）。"""
    n = len(metas)
    trig = [m for m in metas if m.get("trigger")]
    aligned = [m for m in metas if m.get("aligned")]
    reasons: Dict[str, int] = {}
    for m in metas:
        r = str(m.get("reason", ""))
        reasons[r] = reasons.get(r, 0) + 1
    rhos = np.asarray([m["rho_hat"] for m in metas
                       if np.isfinite(m.get("rho_hat", float("nan")))])
    return {
        "n": int(n),
        "trigger": int(len(trig)),
        "trigger_rate": float(len(trig) / n) if n else 0.0,
        "aligned": int(len(aligned)),
        "reasons": reasons,
        "rho_hat_mean": float(np.mean(rhos)) if rhos.size else None,
        "rho_hat_p10": float(np.percentile(rhos, 10)) if rhos.size else None,
        "rho_hat_p90": float(np.percentile(rhos, 90)) if rhos.size else None,
        "multiplier_mean": float(np.mean(
            [m["multiplier"] for m in trig])) if trig else None,
        "gate_config": {k: v for k, v in GATE_CONFIG.items()
                        if k != "note"},
    }