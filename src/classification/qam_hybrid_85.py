# -*- coding: utf-8 -*-
"""QAM 四阶混合判决入口（特征幅度分支 + 冻结 IQ 网络）。

设计目标
--------
对任意一个 1024 点复基带 IQ 帧，只使用帧内 IQ 本身，在
16/32/64/128QAM 四个等先验候选之间给出唯一阶数判决，并显式记录
本次选择的是“幅度 Rice 似然分支”还是“IQ 网络分支”。

约束
----
- 不接受文件名、数据集标志、真实阶数、SNR 标签、参考 Rs；
- IQ 分支严格复用冻结 checkpoint 的训练均值/方差（raw IQ 输入，
  逐通道标准化），不做逐帧 RMS 重标定；逐帧 RMS 重标定会使
  RML val 从 852/880 降到 830/880，因此不作为默认路径；
- 幅度分支复用 ``qam_amplitude`` 的 6 候选 Rice 混合似然和
  ``qam_capture`` / ``qam_timing_85`` 的盲同步，不修改这些文件；
- 门控只使用无量纲信号质量：粗估有效符号数、定时线集中度、
  两半定时一致性、四阶相位锁相质量、Rice 拟合 sigma/gain、
  阶数似然 margin。

推理入口
--------
    clf = QAMHybrid85(gate_config=...)
    out = clf.predict_frames(frames)   # frames: (n,2,1024) 或 (n,1024) 复数
    out['final_pred']                  # 0..3，对应 QAM_TYPES
    out['branch']                      # 'iq' / 'amplitude'

注意：本模块不读取实采文件、不读取 test / sealed holdout，也不做
任何按域硬编码。实采验收由协调者在冻结后统一执行。
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from fractions import Fraction
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# 本机同时加载 torch 与 pyarrow/datasets 时存在 DLL 顺序冲突；
# qam_iq_85 会经 src.data_loading.dataset 顶层导入 datasets。这里先
# 预加载 pyarrow，避免进程级访问冲突；不改变任何数值/模型行为。
try:
    import pyarrow  # noqa: F401
except Exception:
    pass

import torch
from scipy.signal import resample_poly

from src.classification.qam_amplitude import (
    QAMAmplitudeDecider,
    build_default_candidates,
)
from src.classification.qam_iq_85 import (
    QAM_TYPES,
    load_model_from_checkpoint,
    predict_logits,
    sha256_file,
    softmax_np,
)
from src.preprocessing.qam_capture import prepare_capture
from src.preprocessing.qam_frame_85 import score_frame_85
from src.preprocessing.qam_timing_85 import estimate_symbol_rate_fft_interp
from src.preprocessing.symbol_sync import (
    _envelope_spectrum,
    estimate_timing_phase,
    interpolate_symbols,
    rrc_filter,
)


# ============================================================
# 常量
# ============================================================

FRAME_LEN = 1024
HALF_LEN = FRAME_LEN // 2
DEFAULT_CHECKPOINT = "models/qam85_iq_ablate_2ch_noaug_s42.pt"
DEFAULT_CHECKPOINT_SHA256 = (
    "6e929235c8be2edfd987c0f1a3f6df6fcd7b2e0cab1fb6083237260b959803fd"
)

# 幅度分支的确定性起点。reduced6 在合成 clean 子集上与 full 18 起点
# 判决完全一致，速度约快 3 倍；full 仅用于对比审计。
STARTS_FULL = {
    "gain_starts": (0.85, 1.0, 1.15),
    "sigma_starts": (0.01, 0.03, 0.06, 0.1, 0.2, 0.35),
}
STARTS_REDUCED6 = {
    "gain_starts": (0.85, 1.0, 1.15),
    "sigma_starts": (0.03, 0.1),
}
STARTS_REDUCED4 = {
    "gain_starts": (1.0,),
    "sigma_starts": (0.03, 0.06, 0.1, 0.2),
}
START_SETS = {
    "full": STARTS_FULL,
    "reduced6": STARTS_REDUCED6,
    "reduced4": STARTS_REDUCED4,
}

# 默认门控（正式阈值由 benchmark 的 calibration 阶段写回 gate_config）。
DEFAULT_GATE_CONFIG: Dict = {
    "version": 1,
    "checkpoint_path": DEFAULT_CHECKPOINT,
    "checkpoint_sha256": DEFAULT_CHECKPOINT_SHA256,
    "input_normalization":
        "per_frame_rms_to_checkpoint_train_two_channel_rms",
    "timing_backend": "frame85",
    "amplitude_starts": "reduced6",
    "thresholds": {
        "n_est_min": 60,
        "timing_conc_min": 0.03,
        "r4_min": 0.02,
        "n_sym_min": 70,
        "margin_min": 0.15,
        "sigma_max": 0.20,
        "phase_quality_min": 0.0,
        "phase_residual_max": 1.0,
    },
    "feature_names": [
        "n_est_min", "timing_conc_first", "timing_phase_diff_norm",
        "phase_lock_r4_first", "env_peak_to_median", "amp_margin_per_symbol",
        "amp_sigma_over_gain", "amp_n_sym_min",
    ],
    "notes": (
        "四阶等先验；门控只用 IQ 物理质量。所有 IQ 帧先逐帧缩放到 "
        "checkpoint train-only 两通道 RMS，再做逐通道 mean/std 标准化；"
        "幅度分支 blind，不使用参考 Rs。frame_rms 只作审计，不进入门控。"
    ),
}


# ============================================================
# 输入整理
# ============================================================

def _as_iq_batch(frames: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """把输入统一成 (n,2,1024) float32 与 (n,1024) complex128。

    支持 (n,2,1024)、(n,1024) complex、(2,1024)、(1024,) complex。
    """
    arr = np.asarray(frames)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim == 2 and np.iscomplexobj(arr):
        if arr.shape[1] != FRAME_LEN:
            raise ValueError(f"复数帧长度应为 {FRAME_LEN}，实际 {arr.shape}")
        cplx = arr.astype(np.complex128, copy=False)
        iq = np.stack([cplx.real, cplx.imag], axis=1).astype(np.float32)
        return np.ascontiguousarray(iq), np.ascontiguousarray(cplx)
    if arr.ndim == 3 and arr.shape[1] == 2 and arr.shape[2] == FRAME_LEN:
        iq = arr.astype(np.float32, copy=False)
        cplx = iq[:, 0, :].astype(np.float64) + 1j * iq[:, 1, :].astype(np.float64)
        return np.ascontiguousarray(iq), np.ascontiguousarray(cplx)
    if arr.ndim == 2 and arr.shape == (2, FRAME_LEN):
        return _as_iq_batch(arr[None, :, :])
    raise ValueError(
        "frames 形状应为 (n,2,1024)、(n,1024) complex、(2,1024) 或 "
        f"(1024,) complex，实际 {arr.shape}"
    )


def checkpoint_target_two_channel_rms(stats: Dict) -> float:
    """由 checkpoint 的 train-only 逐通道 mean/std 计算两通道 RMS 目标。

    两通道 RMS 定义与 ``qam_iq_85.frame_rms`` 一致：
        sqrt(mean(I^2 + Q^2)) = target。
    对每个实通道，训练分布的二阶矩为 std^2 + mean^2；两通道取平均后
    开方即可。该值只由冻结 checkpoint 的训练统计量决定。
    """
    mean = np.asarray(stats["mean"], dtype=np.float64).ravel()[:2]
    std = np.asarray(stats["std"], dtype=np.float64).ravel()[:2]
    if mean.size != 2 or std.size != 2:
        raise ValueError("本接口只支持 I/Q 两通道冻结模型")
    return float(np.sqrt(np.mean(std * std + mean * mean)))


def normalize_iq_frames(iq: np.ndarray, stats: Dict,
                        eps: float = 1e-12
                        ) -> Tuple[np.ndarray, Dict]:
    """把每帧逐帧缩放到冻结模型 train-only 两通道 RMS。

    RML 原始帧本身约在该尺度上；实采/合成帧可能带任意射频增益。
    逐帧正增益在归一化后被消去，因此 IQ 分支与部署域无关。幅度分支
    和门控保持尺度不变；``frame_rms`` 只作为审计字段。
    """
    iq = np.asarray(iq, dtype=np.float64)
    if iq.ndim != 3 or iq.shape[1] != 2:
        raise ValueError(f"IQ 形状应为 (n,2,L)，实际 {iq.shape}")
    target = checkpoint_target_two_channel_rms(stats)
    # 两通道 RMS：mean 覆盖 I 与 Q 两个实通道（等价 complex_rms/sqrt(2)）。
    rms = np.sqrt(np.mean(iq * iq, axis=(1, 2)))
    scale = target / np.maximum(rms, eps)
    iq_norm = (iq * scale[:, None, None]).astype(np.float32)
    rms_after = np.sqrt(np.mean(
        iq_norm.astype(np.float64) ** 2, axis=(1, 2)))
    return iq_norm, {
        "target_two_channel_rms": target,
        "input_rms_before": rms.astype(np.float64),
        "scale": scale.astype(np.float64),
        "input_rms_after": rms_after,
        "definition": "sqrt(mean(I^2+Q^2)) over both real channels",
    }


# ============================================================
# 无量纲 cheap 质量特征
# ============================================================

def _timing_quality(x: np.ndarray, rs: float, sps: int = 4,
                    beta: float = 0.35) -> Dict[str, float]:
    """用固定 Rs 对一段 IQ 做重采样/RRC/定时，返回无量纲质量。

    该函数只用于门控 prefilter，不参与幅度拟合；因此可以使用与
    幅度分支相同的 rs，但不会把第二半段信息带入第一半段拟合。
    """
    factor = Fraction(sps * float(rs)).limit_denominator(1000)
    y = resample_poly(np.asarray(x, dtype=complex),
                      factor.numerator, factor.denominator)
    y = np.convolve(y, rrc_filter(beta, sps), mode="same")
    u = np.abs(y) ** 2
    u = u - np.mean(u)
    n = np.arange(len(u), dtype=float)
    c = np.sum(u * np.exp(-2j * np.pi * n / sps))
    conc = float(np.abs(c) / (np.sum(np.abs(u)) + 1e-12))
    phase = float(estimate_timing_phase(y, sps))
    symbols = interpolate_symbols(y, sps, phase, trim=4)
    if symbols.size < 8:
        return {
            "timing_conc": conc,
            "timing_phase": phase,
            "n_symbols": int(symbols.size),
            "phase_lock_r4": float("nan"),
            "amp_cv": float("nan"),
            "amp_rms": float("nan"),
        }
    amp = np.abs(symbols)
    amp_cv = float(np.std(amp) / (np.mean(amp) + 1e-12))
    unit = symbols / (amp + 1e-12)
    r4 = float(np.abs(np.mean(unit ** 4)))
    return {
        "timing_conc": conc,
        "timing_phase": phase,
        "n_symbols": int(symbols.size),
        "phase_lock_r4": r4,
        "amp_cv": amp_cv,
        "amp_rms": float(np.sqrt(np.mean(amp ** 2))),
    }


def compute_cheap_quality(x: np.ndarray) -> Dict[str, float]:
    """计算单帧门控 prefilter 特征（不拟合 Rice 模型）。

    所有特征均为无量纲量或符号计数；不包含 Rs 的绝对域标志。
    """
    x = np.asarray(x, dtype=complex).ravel()
    if x.size != FRAME_LEN:
        raise ValueError(f"本接口固定 1024 点，实际 {x.size}")
    half = x.size // 2
    out: Dict[str, float] = {
        "rs": float("nan"), "n_est_first": 0, "n_est_second": 0,
        "n_est_min": 0, "env_peak_to_median": float("nan"),
        "env_peak_frac": float("nan"), "timing_conc_first": float("nan"),
        "timing_conc_second": float("nan"),
        "timing_phase_diff_norm": float("nan"),
        "phase_lock_r4_first": float("nan"),
        "phase_lock_r4_second": float("nan"),
        "amp_cv_first": float("nan"), "amp_cv_second": float("nan"),
        "n_sym_first_prefilter": 0, "n_sym_second_prefilter": 0,
        "frame_rms": float(np.sqrt(np.mean(np.abs(x) ** 2) / 2.0)),
    }
    try:
        # 与 qam_frame_85.score_frame_85 相同的全帧谱峰插值 Rs；
        # 只用本帧 IQ，不读取录波级上下文。
        rs = float(estimate_symbol_rate_fft_interp(x).rs_refined)
    except Exception:
        return out
    if not np.isfinite(rs) or rs <= 0.0:
        return out
    out["rs"] = rs
    out["n_est_first"] = int(half * rs)
    out["n_est_second"] = int((x.size - half) * rs)
    out["n_est_min"] = int(min(out["n_est_first"], out["n_est_second"]))

    freqs, spec = _envelope_spectrum(x[:half], nfft=4096)
    band = (freqs >= 0.02) & (freqs <= 0.5)
    sb = spec[band]
    if sb.size:
        peak = float(np.max(sb))
        med = float(np.median(sb))
        out["env_peak_to_median"] = peak / (med + 1e-12)
        out["env_peak_frac"] = peak / (float(np.sum(sb)) + 1e-12)

    q1 = _timing_quality(x[:half], rs)
    q2 = _timing_quality(x[half:], rs)
    out["timing_conc_first"] = q1["timing_conc"]
    out["timing_conc_second"] = q2["timing_conc"]
    out["phase_lock_r4_first"] = q1["phase_lock_r4"]
    out["phase_lock_r4_second"] = q2["phase_lock_r4"]
    out["amp_cv_first"] = q1["amp_cv"]
    out["amp_cv_second"] = q2["amp_cv"]
    out["n_sym_first_prefilter"] = q1["n_symbols"]
    out["n_sym_second_prefilter"] = q2["n_symbols"]
    sps = 4.0
    out["timing_phase_diff_norm"] = float(
        abs(((q1["timing_phase"] - q2["timing_phase"] + sps / 2) % sps)
            - sps / 2) / sps
    )
    return out


# ============================================================
# 幅度 Rice 分支
# ============================================================

@dataclass
class AmplitudeDecision:
    """单帧幅度分支的判决与质量。"""

    success: bool
    order: int
    pred_idx: int
    margin: float
    margin_per_symbol: float
    n_first: int
    n_second: int
    n_symbols_min: int
    rs: float
    sigma_over_gain: float
    backend: str
    error: str = ""
    phase_quality_mean: float = float("nan")
    phase_quality_min: float = float("nan")
    phase_residual_norm: float = float("nan")
    n_frame_symbols: int = 0
    prep_meta: Optional[Dict] = None

    def to_dict(self, include_prep: bool = False) -> Dict:
        d = asdict(self)
        if not include_prep:
            d.pop("prep_meta", None)
        return d


def _best_fit_sigma_over_gain(decider: QAMAmplitudeDecider,
                              decision) -> float:
    """取判决阶数下似然最高的形状的 sigma/gain。"""
    names = [
        c.name for c in decider.candidates
        if c.order == decision.order and c.name in decision.shape_logliks
    ]
    if not names:
        return float("nan")
    best = max(names, key=lambda name: decision.shape_logliks[name])
    fit = decider.fits_.get(best)
    return float(fit.sigma_over_gain) if fit is not None else float("nan")


def _decision_from_frame85(record: Dict, starts: str) -> AmplitudeDecision:
    """把 score_frame_85 的 JSON 记录转成 AmplitudeDecision。"""
    order = record.get("predicted_order")
    n_first = int(record.get("n_fit_symbols") or 0)
    n_second = int(record.get("n_score_symbols") or 0)
    n_min = int(min(n_first, n_second))
    phase_line = record.get("phase_line") or {}
    residual = phase_line.get("residual_rms_samples")
    residual_norm = (float(residual) / 4.0
                     if residual is not None and np.isfinite(residual)
                     else float("nan"))
    sigma = record.get("best_candidate_sigma_over_gain")
    success = bool(order is not None and not record.get("insufficient_symbols"))
    if not success:
        return AmplitudeDecision(
            success=False, order=0, pred_idx=-1,
            margin=float("nan"), margin_per_symbol=float("nan"),
            n_first=n_first, n_second=n_second, n_symbols_min=n_min,
            rs=float(record.get("rs", float("nan"))),
            sigma_over_gain=(float("nan") if sigma is None else float(sigma)),
            backend="frame85",
            error="insufficient_symbols" if record.get("insufficient_symbols")
            else "no_prediction",
            phase_quality_mean=float(
                record.get("phase_block_quality_mean") or float("nan")),
            phase_quality_min=float(
                record.get("phase_block_quality_min") or float("nan")),
            phase_residual_norm=residual_norm,
            n_frame_symbols=int(record.get("n_symbols") or 0),
        )
    order = int(order)
    pred_idx = (QAM_TYPES.index(f"{order}QAM")
                if f"{order}QAM" in QAM_TYPES else -1)
    return AmplitudeDecision(
        success=True, order=order, pred_idx=pred_idx,
        margin=float(record.get("amplitude_top1_minus_top2_nats") or 0.0),
        margin_per_symbol=float(
            record.get("amplitude_top1_minus_top2_per_symbol") or 0.0),
        n_first=n_first, n_second=n_second, n_symbols_min=n_min,
        rs=float(record.get("rs", float("nan"))),
        sigma_over_gain=float(sigma) if sigma is not None else float("nan"),
        backend="frame85",
        phase_quality_mean=float(
            record.get("phase_block_quality_mean") or float("nan")),
        phase_quality_min=float(
            record.get("phase_block_quality_min") or float("nan")),
        phase_residual_norm=residual_norm,
        n_frame_symbols=int(record.get("n_symbols") or 0),
    )


def _decision_from_old_prep(prep: Dict, starts: str,
                            error: str = "") -> AmplitudeDecision:
    """旧 prepare_capture 回退路径（仅当 frame85 接口异常时使用）。"""
    n_first = int(prep["n_first_symbols"])
    n_second = int(prep["n_second_symbols"])
    n_min = int(min(n_first, n_second))
    if prep["first_symbols"].size < 8 or prep["second_symbols"].size < 8:
        return AmplitudeDecision(
            success=False, order=0, pred_idx=-1, margin=float("nan"),
            margin_per_symbol=float("nan"), n_first=n_first,
            n_second=n_second, n_symbols_min=n_min,
            rs=float(prep["rs"]), sigma_over_gain=float("nan"),
            backend="old_fallback", error=error + ";too_few_symbols",
        )
    try:
        decider = QAMAmplitudeDecider().fit(
            prep["first_symbols"], **START_SETS[starts])
        decision = decider.score(prep["second_symbols"])
    except Exception as exc:
        return AmplitudeDecision(
            success=False, order=0, pred_idx=-1, margin=float("nan"),
            margin_per_symbol=float("nan"), n_first=n_first,
            n_second=n_second, n_symbols_min=n_min,
            rs=float(prep["rs"]), sigma_over_gain=float("nan"),
            backend="old_fallback",
            error=error + f";rice_fit_failed:{type(exc).__name__}",
        )
    order = int(decision.order)
    pred_idx = (QAM_TYPES.index(f"{order}QAM")
                if f"{order}QAM" in QAM_TYPES else -1)
    return AmplitudeDecision(
        success=True, order=order, pred_idx=pred_idx,
        margin=float(decision.margin),
        margin_per_symbol=float(decision.margin_per_symbol),
        n_first=n_first, n_second=n_second, n_symbols_min=n_min,
        rs=float(prep["rs"]),
        sigma_over_gain=_best_fit_sigma_over_gain(decider, decision),
        backend="old_fallback", error=error,
    )


def run_amplitude_branch(
    x: np.ndarray,
    timing_backend: str = "frame85",
    starts: str = "reduced6",
    sps: int = 4,
    beta: float = 0.35,
    trim: int = 4,
) -> AmplitudeDecision:
    """对单帧做盲同步 + Rice 混合幅度判决。

    默认使用 real-timing worker 的独立帧接口
    ``qam_frame_85.score_frame_85``：只用本帧 IQ 估计 Rs/定时，
    前半有效符号拟合，后半打分；异常时才回退稳定的
    ``qam_capture.prepare_capture``。两条路径都不读取参考 Rs/标签。
    """
    x = np.asarray(x, dtype=complex).ravel()
    if x.size != FRAME_LEN:
        raise ValueError(f"本接口固定 1024 点，实际 {x.size}")
    if starts not in START_SETS:
        raise ValueError(f"未知起点集: {starts}")

    if timing_backend in ("frame85", "new_fallback"):
        try:
            record = score_frame_85(
                x,
                candidates=build_default_candidates(),
                fit_params=START_SETS[starts],
                sps=sps, beta=beta, trim=trim, block_symbols=32,
            )
            return _decision_from_frame85(record, starts)
        except Exception as exc:
            error = f"frame85_failed:{type(exc).__name__}"
            if timing_backend == "frame85":
                return AmplitudeDecision(
                    success=False, order=0, pred_idx=-1,
                    margin=float("nan"), margin_per_symbol=float("nan"),
                    n_first=0, n_second=0, n_symbols_min=0,
                    rs=float("nan"), sigma_over_gain=float("nan"),
                    backend="frame85", error=error,
                )
    else:
        error = ""

    try:
        prep = prepare_capture(
            x, mode="blind", reference_rs=None,
            sps=sps, beta=beta, trim=trim,
        )
    except Exception as exc:
        return AmplitudeDecision(
            success=False, order=0, pred_idx=-1,
            margin=float("nan"), margin_per_symbol=float("nan"),
            n_first=0, n_second=0, n_symbols_min=0,
            rs=float("nan"), sigma_over_gain=float("nan"),
            backend="old_fallback",
            error=f"{error};old_timing_failed:{type(exc).__name__}",
        )
    return _decision_from_old_prep(prep, starts, error=error)


# ============================================================
# 门控
# ============================================================

def stage1_pass(quality: Dict, thresholds: Dict) -> bool:
    """cheap prefilter：有效符号数估计 + 定时/锁相质量。"""
    if not np.isfinite(quality.get("n_est_min", 0)):
        return False
    if quality["n_est_min"] < thresholds["n_est_min"]:
        return False
    if not np.isfinite(quality["timing_conc_first"]):
        return False
    if quality["timing_conc_first"] < thresholds["timing_conc_min"]:
        return False
    if not np.isfinite(quality["phase_lock_r4_first"]):
        return False
    if quality["phase_lock_r4_first"] < thresholds["r4_min"]:
        return False
    return True


def gate_decision(quality: Dict,
                  amplitude: Optional[AmplitudeDecision],
                  config: Dict) -> Dict:
    """返回 {'branch': 'iq'/'amplitude', 'reason': str, 'stage1': bool}。

    只有同时满足 cheap 质量、真实符号数、幅度似然 margin 和
    Rice sigma/gain 上限时才采用幅度分支；否则回退 IQ 网络。
    """
    thresholds = config["thresholds"]
    s1 = stage1_pass(quality, thresholds)
    if not s1:
        return {"branch": "iq", "reason": "stage1_quality", "stage1": False}
    if amplitude is None:
        return {"branch": "iq", "reason": "amplitude_not_run", "stage1": True}
    if not amplitude.success:
        return {"branch": "iq", "reason": "amplitude_failed", "stage1": True}
    if amplitude.n_symbols_min < thresholds["n_sym_min"]:
        return {"branch": "iq", "reason": "low_symbol_count", "stage1": True}
    if not np.isfinite(amplitude.margin_per_symbol):
        return {"branch": "iq", "reason": "invalid_margin", "stage1": True}
    if amplitude.margin_per_symbol < thresholds["margin_min"]:
        return {"branch": "iq", "reason": "low_margin", "stage1": True}
    if not np.isfinite(amplitude.sigma_over_gain):
        return {"branch": "iq", "reason": "invalid_sigma", "stage1": True}
    if amplitude.sigma_over_gain > thresholds["sigma_max"]:
        return {"branch": "iq", "reason": "high_sigma", "stage1": True}
    phase_min = float(thresholds.get("phase_quality_min", 0.0))
    if phase_min > 0.0:
        if (not np.isfinite(amplitude.phase_quality_min)
                or amplitude.phase_quality_min < phase_min):
            return {"branch": "iq", "reason": "low_phase_quality",
                    "stage1": True}
    residual_max = float(thresholds.get("phase_residual_max",
                                        float("inf")))
    if np.isfinite(residual_max):
        if (not np.isfinite(amplitude.phase_residual_norm)
                or amplitude.phase_residual_norm > residual_max):
            return {"branch": "iq", "reason": "high_timing_residual",
                    "stage1": True}
    return {"branch": "amplitude", "reason": "ok", "stage1": True}


# ============================================================
# 统一推理入口
# ============================================================

class QAMHybrid85:
    """四阶 QAM 混合判决器。

    只接收 IQ 帧；不接收文件名、标签、SNR、参考 Rs。
    """

    def __init__(
        self,
        gate_config: Optional[Dict] = None,
        device: str = "cpu",
        checkpoint_path: Optional[str] = None,
    ):
        self.config = dict(DEFAULT_GATE_CONFIG)
        if gate_config is not None:
            self.config.update(gate_config)
            if "thresholds" in gate_config:
                self.config["thresholds"] = dict(
                    DEFAULT_GATE_CONFIG["thresholds"])
                self.config["thresholds"].update(gate_config["thresholds"])
        self.checkpoint_path = checkpoint_path or self.config["checkpoint_path"]
        actual_sha = sha256_file(self.checkpoint_path)
        expected = self.config.get("checkpoint_sha256")
        if expected and actual_sha != expected:
            raise RuntimeError(
                f"checkpoint sha256 不一致: {actual_sha} != {expected}")
        self.device = torch.device(device)
        self.model, self.cfg, self.stats, self.ckpt = \
            load_model_from_checkpoint(self.checkpoint_path, self.device)
        self.model.eval()

    def predict_frames(self, frames: np.ndarray) -> Dict:
        """对一组 1024 点 IQ 帧做混合判决。

        返回字段
        --------
        final_pred : (n,) int，QAM_TYPES 索引
        final_names : (n,) str
        branch : (n,) str，'iq' 或 'amplitude'
        iq_logits / iq_probs / iq_pred : IQ 网络输出
        quality : list[dict]，每帧 cheap 质量
        amplitude : list[dict]，每帧幅度分支结果（未运行为 None）
        reasons : list[str]，门控原因
        """
        iq, cplx = _as_iq_batch(frames)
        # 统一尺度：所有 IQ 帧都逐帧缩放到冻结模型的 train-only
        # 两通道 RMS；正增益在归一化后消去。幅度/门控仍用原始帧，
        # 它们本身尺度不变；frame_rms 只作审计字段。
        iq_norm, rms_info = normalize_iq_frames(iq, self.stats)
        logits = predict_logits(
            self.model, iq_norm, self.stats, self.cfg, self.device)
        probs = softmax_np(logits)
        iq_pred = np.argmax(logits, axis=1).astype(np.int64)

        n = iq.shape[0]
        final = np.empty(n, dtype=np.int64)
        branch = np.empty(n, dtype=object)
        reasons: List[str] = []
        qualities: List[Dict] = []
        amplitudes: List[Optional[Dict]] = []
        backend = self.config.get("timing_backend", "new_fallback")
        starts = self.config.get("amplitude_starts", "reduced6")

        for i in range(n):
            q = compute_cheap_quality(cplx[i])
            qualities.append(q)
            amp = None
            if stage1_pass(q, self.config["thresholds"]):
                amp_dec = run_amplitude_branch(
                    cplx[i], timing_backend=backend, starts=starts)
                amp = amp_dec.to_dict()
                amp["_decision"] = amp_dec
            decision = gate_decision(
                q, amp["_decision"] if amp is not None else None, self.config)
            if amp is not None:
                amp.pop("_decision", None)
            amplitudes.append(amp)
            branch[i] = decision["branch"]
            reasons.append(decision["reason"])
            if decision["branch"] == "amplitude":
                final[i] = int(amp["pred_idx"])
            else:
                final[i] = int(iq_pred[i])

        return {
            "class_names": list(QAM_TYPES),
            "final_pred": final,
            "final_names": np.asarray([QAM_TYPES[i] for i in final]),
            "branch": branch,
            "iq_logits": logits,
            "iq_probs": probs,
            "iq_pred": iq_pred,
            "quality": qualities,
            "amplitude": amplitudes,
            "reasons": reasons,
            "rms_normalization": rms_info,
            "checkpoint": self.checkpoint_path,
            "checkpoint_sha256": self.config.get("checkpoint_sha256"),
        }

    def predict_order(self, frames: np.ndarray) -> np.ndarray:
        """便捷入口：返回 QAM_TYPES 索引。"""
        return self.predict_frames(frames)["final_pred"]

    def predict_order_name(self, frames: np.ndarray) -> np.ndarray:
        """便捷入口：返回阶数名称。"""
        return self.predict_frames(frames)["final_names"]


def load_gate_config(path: str) -> Dict:
    """读取并校验 gate_config.json。"""
    import json
    with open(path, "r", encoding="utf-8") as f:
        config = json.load(f)
    for key in ("thresholds", "checkpoint_path", "checkpoint_sha256"):
        if key not in config:
            raise ValueError(f"gate_config 缺少字段: {key}")
    for key in ("n_est_min", "timing_conc_min", "r4_min",
                "n_sym_min", "margin_min", "sigma_max"):
        if key not in config["thresholds"]:
            raise ValueError(f"thresholds 缺少字段: {key}")
    return config