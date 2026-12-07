# -*- coding: utf-8 -*-
"""13 类双域发布包的单帧盲符号速率估计。

设计约束
--------
- 只读取当前 1024 点 IQ 帧本身，不读取参考符号率、采样率、SNR、
  标签、文件名或录波上下文；
- 归一化符号率 ``rho = Rs / Fs``（cycles/sample）完全由 IQ 盲估；
- 预测调制类别只用于选择估计器和判定模拟调制，**不参与数值计算**；
- 估计不可靠时返回 ``rho=None``，由调用方输出 JSON ``null``；
- 与冻结分类源码解耦：本模块是新增文件，不修改 dual-domain-v1
  冻结源码闭包，也不改变分类、门控或模型权重。

估计器
------
1. 线性 RRC 家族（ASK / PSK / QAM / OQPSK）：
   复自相关 ``R(tau)`` 在 ``rho*tau`` 处符合 RRC 脉冲自相关模型。
   以首零点给出粗锚点，再对 ``(rho, beta)`` 做带尺度/偏置的
   最小二乘拟合；对单极性 ASK 的残余载波偏置由偏置项吸收。
2. GMSK：
   GMSK 为恒包络 CPM，包络谱没有可靠符号率线。这里用复自相关
   对 GMSK 相位模型做拟合：对 i.i.d. 双极性比特，
   ``E[x(t+tau)x*(t)] = <prod_k cos(pi*(q(u+tau-kT)-q(u-kT)))>``。
   该模型只依赖归一化高斯频率脉冲和 ``rho``，与数据、载波相位
   和 CFO 无关；AWGN 只在 tau=0 引入偏置，拟合从 tau>=1 开始。
   另用复自相关半衰宽度 ``rho_hw ~= 1/width`` 做交叉校验。

可靠性门控
----------
全帧拟合的 R2、尺度 A、两半帧估计一致性和（GMSK）半衰宽度
一致性必须同时通过；阈值按家族在合成开发集上预登记，估计阶段
不再读取真值调参。任何一项失败都返回 ``None``。

单位格式
--------
调用方提供实际复 IQ 采样率 ``fs_khz``（kHz）。物符号率为
``rho * fs_khz * 1000`` Hz，按 1000 自动选择
``sample/s``、``ksample/s``、``Msample/s``、``Gsample/s``，
输出“数字 空格 单位”的字符串，例如 ``250 ksample/s``。
"""

from __future__ import annotations

import math
import threading
from typing import Dict, Optional

import numpy as np

try:  # 打包环境已有 scipy；纯 Python 回退只用于诊断
    from scipy.special import erfc as _erfc
except ImportError:  # pragma: no cover
    from math import erfc as _math_erfc

    _erfc = np.vectorize(_math_erfc, otypes=[float])


# ============================================================
# 公共常量
# ============================================================

FRAME_LEN = 1024

ANALOG_CLASSES = frozenset(("AM-DSB-WC", "FM"))

FAMILY_BY_CLASS: Dict[str, str] = {
    "4ASK": "ask", "8ASK": "ask",
    "BPSK": "psk", "QPSK": "psk", "8PSK": "psk",
    "16QAM": "qam", "32QAM": "qam", "64QAM": "qam", "128QAM": "qam",
    "GMSK": "gmsk", "OQPSK": "oqpsk",
}

# 预登记可靠性门控。阈值只在开发集上确定，估计阶段不读取真值。
GATE_CONFIG: Dict[str, Dict[str, float]] = {
    "ask": {
        "r2_min": 0.70, "half_rel_max": 0.40,
        "a_min": 0.30, "a_max": 1.80,
        "rho_min": 0.05, "rho_max": 0.45,
    },
    "psk": {
        "r2_min": 0.70, "half_rel_max": 0.40,
        "a_min": 0.30, "a_max": 1.80,
        "rho_min": 0.05, "rho_max": 0.45,
    },
    "qam": {
        "r2_min": 0.70, "half_rel_max": 0.35,
        "a_min": 0.30, "a_max": 1.80,
        "rho_min": 0.05, "rho_max": 0.45,
    },
    "oqpsk": {
        "r2_min": 0.70, "half_rel_max": 0.40,
        "a_min": 0.30, "a_max": 1.80,
        "rho_min": 0.05, "rho_max": 0.45,
    },
    "gmsk": {
        "r2_min": 0.85, "half_rel_max": 0.25,
        "a_min": 0.30, "a_max": 1.80,
        "rho_min": 0.05, "rho_max": 0.45,
        # 半衰宽度交叉校验的相对容差（BT 0.2~0.5 的模型系数范围）
        "halfwidth_rel_max": 0.20,
    },
}

# 内部搜索范围略宽于接受范围，避免边界信号被硬裁到栅格端点。
_SEARCH_RHO_MIN = 0.03
_SEARCH_RHO_MAX = 0.48

_LINEAR_MAX_LAG = 64
_GMSK_MAX_LAG = 48
# 典型 RRC 滚降范围；过大的 beta 会在低归一化速率下吸收噪声并
# 产生 20% 以上的符号率偏差，因此上限取 0.50。
_BETAS = np.arange(0.10, 0.51, 0.02)


# ============================================================
# 输入整理
# ============================================================

def _as_complex_frame(frame) -> np.ndarray:
    """接受 (2, N) 或一维复数组，返回 complex128 一维数组。"""
    arr = np.asarray(frame)
    if arr.ndim == 2 and arr.shape[0] == 2:
        out = (arr[0].astype(np.float64)
               + 1j * arr[1].astype(np.float64)).ravel()
    elif arr.ndim == 1 and np.iscomplexobj(arr):
        out = np.asarray(arr, dtype=np.complex128).ravel()
    else:
        raise ValueError(
            "帧形状必须是 (2, N) 或一维复数组，实际为 %r" % (arr.shape,))
    if out.size < 256:
        raise ValueError("符号率估计至少需要 256 个采样点：%d" % out.size)
    if not np.isfinite(out.real).all() or not np.isfinite(out.imag).all():
        raise ValueError("IQ 帧包含 NaN 或无穷值")
    return out


# ============================================================
# 复自相关
# ============================================================

def _complex_acf(x: np.ndarray, max_lag: int) -> np.ndarray:
    """零均值复自相关实部，归一化到 lag 0。返回 lag=1..L。"""
    x = np.asarray(x, dtype=np.complex128).ravel()
    x = x - x.mean()
    n = x.size
    lag_count = int(min(int(max_lag), max(4, n // 3)))
    power = float(np.mean(np.abs(x) ** 2))
    if not np.isfinite(power) or power <= 0.0:
        raise ValueError("IQ 帧功率为零")
    out = np.empty(lag_count, dtype=float)
    for k in range(1, lag_count + 1):
        out[k - 1] = float(np.real(np.mean(x[:n - k] * np.conj(x[k:]))))
    return out / power


def _first_zero_crossing(r: np.ndarray) -> float:
    """首零点（线性插值）；没有零点时用首个局部极小，仍无则 NaN。"""
    for k in range(1, r.size):
        if r[k - 1] > 0.0 and r[k] <= 0.0:
            return float(k - 1 + r[k - 1] / (r[k - 1] - r[k] + 1e-30))
    for k in range(1, r.size - 1):
        if r[k] < r[k - 1] and r[k] <= r[k + 1]:
            return float(k + 1)
    return float("nan")


# ============================================================
# 线性 RRC 自相关模型
# ============================================================

def _rrc_autocorr(tau: np.ndarray, beta: float) -> np.ndarray:
    """RRC 脉冲自相关（归一化，tau 以符号为单位）。"""
    tau = np.asarray(tau, dtype=float)
    return (np.sinc(tau) * np.cos(np.pi * beta * tau)
            / (1.0 - (2.0 * beta * tau) ** 2 + 1e-12))


def _fit_linear_rrc(x: np.ndarray) -> Dict[str, float]:
    """复自相关 RRC 模型拟合；返回 rho、R2、尺度与 beta。"""
    r = _complex_acf(x, _LINEAR_MAX_LAG)
    lag_count = r.size
    lags = np.arange(1, lag_count + 1, dtype=float)
    zero = _first_zero_crossing(r)
    note = "zero"
    if not np.isfinite(zero) or zero < 0.5:
        coarse_lo, coarse_hi = _SEARCH_RHO_MIN, _SEARCH_RHO_MAX
        note = "no_zero"
    else:
        rho0 = 1.0 / zero
        coarse_lo = max(_SEARCH_RHO_MIN,
                        min(_SEARCH_RHO_MAX, 0.70 * rho0))
        coarse_hi = min(_SEARCH_RHO_MAX,
                        max(coarse_lo + 0.01, 1.40 * rho0))

    r_centered = r - float(np.mean(r))
    r_energy = float(np.mean(r_centered ** 2)) + 1e-30

    def score(rhos: np.ndarray, beta: float):
        pred = _rrc_autocorr(rhos[:, None] * lags[None, :], beta)
        pred_c = pred - pred.mean(axis=1, keepdims=True)
        denom = np.sum(pred_c * pred_c, axis=1) + 1e-30
        scale = np.sum(pred_c * r_centered[None, :], axis=1) / denom
        offset = float(np.mean(r)) - scale * pred.mean(axis=1)
        residual = (pred * scale[:, None] + offset[:, None]
                    - r[None, :])
        err = np.mean(residual ** 2, axis=1)
        return err, scale, offset

    coarse = np.arange(coarse_lo, coarse_hi + 1e-9, 0.001)
    if coarse.size < 2:
        coarse = np.linspace(_SEARCH_RHO_MIN, _SEARCH_RHO_MAX, 451)
    best = None
    for beta in _BETAS:
        err, scale, offset = score(coarse, float(beta))
        j = int(np.argmin(err))
        if best is None or err[j] < best[0]:
            best = (float(err[j]), float(coarse[j]), float(beta),
                    float(scale[j]), float(offset[j]))
    _, rho_coarse, beta_best, _, _ = best

    fine = np.arange(
        max(_SEARCH_RHO_MIN, rho_coarse - 0.002),
        min(_SEARCH_RHO_MAX, rho_coarse + 0.002) + 1e-9, 0.0001)
    if fine.size < 2:
        fine = np.array([rho_coarse])
    err, scale, offset = score(fine, beta_best)
    j = int(np.argmin(err))
    r2 = 1.0 - float(err[j]) / r_energy
    return {
        "rho": float(fine[j]),
        "r2": float(r2),
        "a": float(scale[j]),
        "beta": float(beta_best),
        "offset": float(offset[j]),
        "zero": float(zero),
        "method": "rrc_acf",
        "note": note,
    }


# ============================================================
# GMSK 复自相关模型
# ============================================================

# 模型表只依赖 BT，预计算一次后缓存；单位高斯脉冲 q(t) 以符号为时间单位。
_GMSK_BTS = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50)
_GMSK_DU = 0.002
_GMSK_UQ = np.arange(-8.0, 8.0001, _GMSK_DU)
_GMSK_TAU = np.arange(0.0, 3.0001, 0.02)
_GMSK_US = np.linspace(0.0, 1.0, 17, endpoint=False)
_GMSK_KS = np.arange(-3, 4)
_GMSK_TABLE: Optional[Dict[float, np.ndarray]] = None
_GMSK_LOCK = threading.Lock()


def _gaussian_freq_pulse(u: np.ndarray, bt: float) -> np.ndarray:
    """高斯滤波矩形频率脉冲（时间单位：符号）。"""
    c = 2.0 * math.pi * float(bt) / math.sqrt(math.log(2.0))
    q1 = 0.5 * _erfc(c * (u - 0.5) / math.sqrt(2.0))
    q2 = 0.5 * _erfc(c * (u + 0.5) / math.sqrt(2.0))
    return q1 - q2


def _gmsk_model_table() -> Dict[float, np.ndarray]:
    """构造 BT -> R(tau) 表；R(tau)=E[x(t+tau)x*(t)]，tau 以符号为单位。"""
    table: Dict[float, np.ndarray] = {}
    for bt in _GMSK_BTS:
        g = _gaussian_freq_pulse(_GMSK_UQ, bt)
        q = 0.5 * np.cumsum(g) * _GMSK_DU
        q = q - q[0]
        out = np.empty(_GMSK_TAU.size, dtype=float)
        for j, tau in enumerate(_GMSK_TAU):
            accum = 0.0
            for u in _GMSK_US:
                prod = 1.0
                for k in _GMSK_KS:
                    a = np.interp(u + tau - k, _GMSK_UQ, q)
                    b = np.interp(u - k, _GMSK_UQ, q)
                    prod *= np.cos(math.pi * (a - b))
                accum += prod
            out[j] = accum / _GMSK_US.size
        table[float(bt)] = out
    return table


def _gmsk_table() -> Dict[float, np.ndarray]:
    """线程安全的惰性表缓存；只有出现 GMSK 帧时才构建。"""
    global _GMSK_TABLE
    if _GMSK_TABLE is None:
        with _GMSK_LOCK:
            if _GMSK_TABLE is None:
                _GMSK_TABLE = _gmsk_model_table()
    return _GMSK_TABLE


def _interp_gmsk_model(table: Dict[float, np.ndarray], bt: float,
                       tau: np.ndarray) -> np.ndarray:
    arr = table[float(bt)]
    idx = np.clip(np.asarray(tau) / 0.02, 0, arr.size - 1)
    i0 = np.floor(idx).astype(int)
    frac = idx - i0
    i1 = np.clip(i0 + 1, 0, arr.size - 1)
    return arr[i0] * (1.0 - frac) + arr[i1] * frac


def _fit_gmsk(x: np.ndarray) -> Dict[str, float]:
    """复自相关 GMSK 模型拟合；返回 rho、R2、尺度与 BT。"""
    r = _complex_acf(x, _GMSK_MAX_LAG)
    lags = np.arange(1, r.size + 1, dtype=float)
    r_centered = r - float(np.mean(r))
    r_energy = float(np.mean(r_centered ** 2)) + 1e-30
    table = _gmsk_table()

    def score(rhos: np.ndarray, bt: float):
        pred = _interp_gmsk_model(table, bt,
                                  rhos[:, None] * lags[None, :])
        pred_c = pred - pred.mean(axis=1, keepdims=True)
        denom = np.sum(pred_c * pred_c, axis=1) + 1e-30
        scale = np.sum(pred_c * r_centered[None, :], axis=1) / denom
        offset = float(np.mean(r)) - scale * pred.mean(axis=1)
        residual = (pred * scale[:, None] + offset[:, None]
                    - r[None, :])
        err = np.mean(residual ** 2, axis=1)
        return err, scale, offset

    coarse = np.arange(_SEARCH_RHO_MIN, _SEARCH_RHO_MAX + 1e-9, 0.001)
    best = None
    for bt in _GMSK_BTS:
        err, scale, offset = score(coarse, float(bt))
        j = int(np.argmin(err))
        if best is None or err[j] < best[0]:
            best = (float(err[j]), float(coarse[j]), float(bt),
                    float(scale[j]), float(offset[j]))
    _, rho_coarse, bt_best, _, _ = best

    fine = np.arange(max(_SEARCH_RHO_MIN, rho_coarse - 0.002),
                     min(_SEARCH_RHO_MAX, rho_coarse + 0.002) + 1e-9,
                     0.0001)
    if fine.size < 2:
        fine = np.array([rho_coarse])
    err, scale, offset = score(fine, bt_best)
    j = int(np.argmin(err))
    r2 = 1.0 - float(err[j]) / r_energy
    return {
        "rho": float(fine[j]),
        "r2": float(r2),
        "a": float(scale[j]),
        "bt": float(bt_best),
        "offset": float(offset[j]),
        "method": "gmsk_acf",
    }


def _half_decay_rate(x: np.ndarray) -> Optional[float]:
    """GMSK 复自相关幅度首次降到 0.5 的宽度，返回 1/width。"""
    x = np.asarray(x, dtype=np.complex128).ravel()
    x = x - x.mean()
    n = x.size
    max_lag = int(min(100, max(8, n // 3)))
    power = float(np.mean(np.abs(x) ** 2))
    if not np.isfinite(power) or power <= 0.0:
        return None
    mag = np.empty(max_lag + 1, dtype=float)
    mag[0] = 1.0
    for k in range(1, max_lag + 1):
        mag[k] = float(abs(np.mean(x[:n - k] * np.conj(x[k:])))) / power
    for k in range(1, max_lag + 1):
        if mag[k] < 0.5:
            frac = (mag[k - 1] - 0.5) / (mag[k - 1] - mag[k] + 1e-30)
            width = (k - 1) + frac
            if width > 0.0 and np.isfinite(width):
                return float(1.0 / width)
            return None
    return None


# ============================================================
# 门控与公共入口
# ============================================================

def _gate_fit(full: Dict[str, float],
              half1: Dict[str, float],
              half2: Dict[str, float],
              family: str,
              rho_hw: Optional[float] = None) -> Dict:
    """按预登记阈值判定；返回公共结果字典。"""
    cfg = GATE_CONFIG[family]
    rho = float(full["rho"])
    reasons = []
    if not np.isfinite(rho) or not (cfg["rho_min"] <= rho <= cfg["rho_max"]):
        reasons.append("rho_range")
    if not np.isfinite(full["r2"]) or full["r2"] < cfg["r2_min"]:
        reasons.append("r2")
    if not np.isfinite(full["a"]) or not (cfg["a_min"] <= full["a"]
                                           <= cfg["a_max"]):
        reasons.append("scale")
    rel = float("inf")
    if rho > 0.0:
        h1 = float(half1["rho"])
        h2 = float(half2["rho"])
        if not np.isfinite(h1) or not np.isfinite(h2):
            reasons.append("half_nan")
        else:
            rel = max(abs(h1 / rho - 1.0), abs(h2 / rho - 1.0))
            if not np.isfinite(rel) or rel > cfg["half_rel_max"]:
                reasons.append("half_inconsistent")
    else:
        rel = float("inf")
    if family == "gmsk":
        if (rho_hw is None or not np.isfinite(rho_hw) or rho_hw <= 0.0
                or abs(rho / rho_hw - 1.0) > cfg["halfwidth_rel_max"]):
            reasons.append("halfwidth_inconsistent")
    quality = {
        "r2": float(full["r2"]),
        "a": float(full["a"]),
        "half_rel": float(rel) if np.isfinite(rel) else None,
        "beta": full.get("beta"),
        "bt": full.get("bt"),
        "rho_hw": rho_hw,
        "note": full.get("note"),
    }
    if reasons:
        return {
            "rho": None,
            "method": full["method"],
            "reason": "+".join(reasons),
            "quality": quality,
        }
    return {
        "rho": rho,
        "method": full["method"],
        "reason": "ok",
        "quality": quality,
    }


def estimate_symbol_rate(frame, predicted_class: str) -> Dict:
    """估计单帧归一化符号率。

    参数
    ----
    frame : (2, N) 实数数组或一维复数组；N 通常为 1024。
    predicted_class : 冻结分类器的预测类别名。

    返回
    ----
    dict，键 ``rho`` 为归一化符号率（cycles/sample）或 None；
    另有 ``method``、``reason`` 和 ``quality`` 诊断字段。
    模拟调制或任何门控失败时 ``rho=None``。
    """
    result = {
        "rho": None,
        "method": None,
        "reason": "",
        "quality": {},
        "family": None,
        "class": str(predicted_class),
    }
    if predicted_class in ANALOG_CLASSES:
        result["reason"] = "analog"
        return result
    family = FAMILY_BY_CLASS.get(predicted_class, "psk")
    result["family"] = family
    try:
        x = _as_complex_frame(frame)
        if family == "gmsk":
            full = _fit_gmsk(x)
            half = x.size // 2
            half1 = _fit_gmsk(x[:half])
            half2 = _fit_gmsk(x[half:])
            rho_hw = _half_decay_rate(x)
        else:
            full = _fit_linear_rrc(x)
            half = x.size // 2
            half1 = _fit_linear_rrc(x[:half])
            half2 = _fit_linear_rrc(x[half:])
            rho_hw = None
        return _gate_fit(full, half1, half2, family, rho_hw=rho_hw)
    except Exception as exc:  # 单帧估计失败不应中断整批推理
        result["reason"] = "error:%s" % type(exc).__name__
        return result


# ============================================================
# 单位格式化
# ============================================================

def _format_number(value: float) -> str:
    """最多 6 位小数，去掉尾零；整数值不带小数点。

    对小于 1e-4 的正数使用科学计数法，避免极端采样率被格式化
    成 ``0 sample/s``。常规 RF 采样率仍输出十进制。
    """
    value = float(value)
    if 0.0 < value < 1.0e-4:
        mantissa, exponent = ("%.6e" % value).split("e")
        mantissa = mantissa.rstrip("0").rstrip(".")
        return "%se%d" % (mantissa, int(exponent))
    rounded = round(value, 6)
    if abs(rounded - round(rounded)) < 1e-9:
        return str(int(round(rounded)))
    text = "%.6f" % rounded
    return text.rstrip("0").rstrip(".")


def _format_rate_hz(rate_hz: float) -> Optional[str]:
    """按 1000 自动选择 sample/s、ksample/s、Msample/s、Gsample/s。"""
    value = float(rate_hz)
    if not np.isfinite(value) or value <= 0.0:
        return None
    units = (
        (1.0e9, "Gsample/s"),
        (1.0e6, "Msample/s"),
        (1.0e3, "ksample/s"),
        (1.0, "sample/s"),
    )
    index = len(units) - 1
    for i, (factor, _) in enumerate(units):
        if value >= factor:
            index = i
            break
    factor, unit = units[index]
    text = _format_number(value / factor)
    # 四舍五入后跨到 1000 时提升一级单位，避免出现 "1000 ksample/s"。
    if float(text) >= 1000.0 and index > 0:
        factor, unit = units[index - 1]
        text = _format_number(value / factor)
    return "%s %s" % (text, unit)


def format_symbol_rate(rho: Optional[float],
                       sample_rate_khz: Optional[float]) -> Optional[str]:
    """把归一化符号率与实际采样率转换成“数字 空格 单位”字符串。

    ``symbol_rate_hz = rho * sample_rate_khz * 1000``。参数非法或
    ``rho`` 为 None 时返回 None（JSON null）。
    """
    if rho is None or sample_rate_khz is None:
        return None
    try:
        rho_value = float(rho)
        fs_khz = float(sample_rate_khz)
    except (TypeError, ValueError):
        return None
    if (not np.isfinite(rho_value) or rho_value <= 0.0
            or not np.isfinite(fs_khz) or fs_khz <= 0.0):
        return None
    rate_hz = rho_value * fs_khz * 1000.0
    if not np.isfinite(rate_hz) or rate_hz <= 0.0:
        return None
    return _format_rate_hz(rate_hz)