"""
符号同步（前馈 Oerder–Meyr + 插值）

适用场景：
  - 短帧/突发 QAM 信号（RML2018 每帧约 100 个符号）；
  - 无前导码、非数据辅助；
  - 需要同时估计符号率 Rs 和定时相位 τ。

处理链：
  1. 平方包络谱估计符号率（1/T 处的谱线）；
  2. 四次方非线性粗估 CFO（方形 QAM）；
  3. 重采样到整数 samples/symbol；
  4. RRC 匹配滤波；
  5. Oerder–Meyr 相位估计；
  6. 三次样条插值输出符号；
  7. 在符号上计算累积量并给出质量标志。

说明：
  - 32QAM/128QAM 不是 90° 旋转对称，四次方 CFO 估计可能失效；
    质量门限会跳过不可靠的 CFO 校正。
  - 如果平方包络谱线太弱，估计器会回退到自相关拟合。
"""

from fractions import Fraction
from typing import Dict, Optional

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import find_peaks, resample_poly

from src.feature_extraction.cumulants import extract_cumulant_features


# ---------------------------------------------------------------
# 滤波器
# ---------------------------------------------------------------

def rrc_filter(beta: float, sps: int, span: int = 12) -> np.ndarray:
    """根升余弦滤波器（单位能量，奇数长度）。"""
    n = span * sps
    t = np.arange(-n, n + 1) / sps
    h = np.zeros_like(t)
    for i, ti in enumerate(t):
        if abs(ti) < 1e-12:
            h[i] = 1 - beta + 4 * beta / np.pi
        elif beta > 0 and abs(abs(ti) - 1 / (4 * beta)) < 1e-9:
            h[i] = (beta / np.sqrt(2)) * (
                (1 + 2 / np.pi) * np.sin(np.pi / (4 * beta))
                + (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta)))
        else:
            h[i] = (np.sin(np.pi * ti * (1 - beta))
                    + 4 * beta * ti * np.cos(np.pi * ti * (1 + beta))) / (
                        np.pi * ti * (1 - (4 * beta * ti) ** 2))
    return h / np.sqrt(np.sum(h ** 2))


# ---------------------------------------------------------------
# 符号率估计
# ---------------------------------------------------------------

def _envelope_spectrum(x: np.ndarray, nfft: int = 8192):
    u = np.abs(x) ** 2
    u = u - u.mean()
    window = np.hanning(len(u))
    spec = np.abs(np.fft.rfft(u * window, n=nfft))
    freqs = np.fft.rfftfreq(nfft)
    return freqs, spec


def envelope_peak_candidates(
    x: np.ndarray,
    fmin: float = 0.02,
    fmax: float = 0.5,
    nfft: int = 8192,
    min_prominence: float = 2.0,
) -> list:
    """返回平方包络谱在 [fmin, fmax] 内的候选峰频率。"""
    freqs, spec = _envelope_spectrum(x, nfft)
    mask = (freqs >= fmin) & (freqs <= fmax)
    f = freqs[mask]
    s = spec[mask]
    if len(s) < 8:
        return []
    peaks, _ = find_peaks(s, prominence=np.median(s) * min_prominence)
    return [float(v) for v in f[peaks]]


def estimate_symbol_rate_spectral(
    x: np.ndarray,
    fmin: float = 0.02,
    fmax: float = 0.5,
    nfft: int = 8192,
    min_prominence: float = 5.0,
) -> Optional[float]:
    """平方包络谱最强峰估计符号率（cycles/sample）。"""
    cands = envelope_peak_candidates(x, fmin, fmax, nfft, min_prominence)
    if not cands:
        return None
    freqs, spec = _envelope_spectrum(x, nfft)
    return float(max(cands, key=lambda f: spec[int(np.argmin(
        np.abs(freqs - f)))]))


def estimate_symbol_rate_autocorr(
    x: np.ndarray,
    max_lag: int = 8,
    rs_min: float = 0.02,
    rs_max: float = 0.30,
) -> Optional[float]:
    """自相关拟合估计 Rs（粗搜 + 细搜）。"""
    x = x - x.mean()
    power = np.mean(np.abs(x) ** 2)
    if power < 1e-12:
        return None
    obs = np.array([np.mean(x[k:] * np.conj(x[:-k])).real / power
                    for k in range(1, max_lag + 1)])

    def rc(tau, beta):
        tau = np.asarray(tau, float)
        return (np.sinc(tau) * np.cos(np.pi * beta * tau)
                / (1 - (2 * beta * tau) ** 2 + 1e-12))

    def search(grid):
        best = None
        for rs in grid:
            for beta in np.arange(0.05, 0.96, 0.05):
                pred = rc(np.arange(1, max_lag + 1) * rs, beta)
                err = np.sum((pred - obs) ** 2)
                if best is None or err < best[0]:
                    best = (err, rs)
        return best

    coarse = search(np.arange(rs_min, rs_max + 1e-9, 0.001))
    if coarse is None:
        return None
    # 局部细化到 1e-4，降低长帧的定时漂移
    lo = max(rs_min, coarse[1] - 0.003)
    hi = min(rs_max, coarse[1] + 0.003)
    fine = search(np.arange(lo, hi + 1e-9, 0.0001))
    return float(fine[1]) if fine is not None else float(coarse[1])


def estimate_symbol_rate(x: np.ndarray) -> float:
    """自相关拟合给出粗锚点，再吸附到最近的平方包络谱峰。

    平方包络谱有时在 Rs/2、Rs/3 处出现更强的次谐波线。自相关
    拟合对 RRC/RC 脉冲更稳健，但网格精度有限；谱峰可以把 Rs
    细化到 1/nfft。两者相差太远时以自相关为准。
    """
    rs = estimate_symbol_rate_autocorr(x)
    if rs is None:
        rs = estimate_symbol_rate_spectral(x)
    if rs is None:
        raise ValueError('无法估计符号率')

    cands = envelope_peak_candidates(x, min_prominence=3.0)
    if cands:
        tolerance = max(0.005, 0.10 * rs)
        near = [f for f in cands if abs(f - rs) <= tolerance]
        if near:
            freqs, spec = _envelope_spectrum(x)
            def peak_mag(f):
                return spec[int(np.argmin(np.abs(freqs - f)))]
            return float(max(near, key=peak_mag))
    return float(rs)


# ---------------------------------------------------------------
# CFO 估计
# ---------------------------------------------------------------

def estimate_cfo_square_qam(x: np.ndarray, m: int = 4) -> tuple:
    """四次方非线性估计 CFO（cycles/sample）与可靠度。"""
    z = x ** m
    prod = z[1:] * np.conj(z[:-1])
    mean_prod = np.mean(prod)
    quality = float(np.abs(mean_prod) / (np.mean(np.abs(z) ** 2) + 1e-12))
    fc = float(np.angle(mean_prod) / (2 * np.pi * m))
    return fc, quality


def apply_cfo(x: np.ndarray, fc: float) -> np.ndarray:
    n = np.arange(len(x))
    return x * np.exp(-2j * np.pi * fc * n)


# ---------------------------------------------------------------
# 定时相位与插值
# ---------------------------------------------------------------

def estimate_timing_phase(y: np.ndarray, sps: int) -> float:
    """Oerder–Meyr 定时相位估计（返回 0..sps 的采样偏移）。"""
    u = np.abs(y) ** 2
    u = u - u.mean()
    n = np.arange(len(u))
    c = np.sum(u * np.exp(-2j * np.pi * n / sps))
    if np.abs(c) < 1e-12:
        return 0.0
    tau = -np.angle(c) * sps / (2 * np.pi)
    return float(tau % sps)


def interpolate_symbols(y: np.ndarray, sps: int, phase: float,
                        trim: int = 4) -> np.ndarray:
    """在 phase + k*sps 处插值输出符号。"""
    if len(y) < 2 * sps:
        return np.array([], dtype=complex)
    n_sym = int((len(y) - phase) / sps)
    if n_sym <= 2 * trim + 2:
        return np.array([], dtype=complex)
    pos = phase + np.arange(n_sym) * sps
    pos = pos[(pos >= 0) & (pos < len(y) - 1)]
    cs = CubicSpline(np.arange(len(y)), y)
    symbols = cs(pos)
    if len(symbols) > 2 * trim:
        symbols = symbols[trim:-trim]
    return symbols


def _c42_metric(s: np.ndarray) -> float:
    """归一化 |C42|，作为盲定时质量指标。"""
    s = s - s.mean()
    m20 = np.mean(s ** 2)
    m02 = np.mean(np.conj(s) ** 2)
    m11 = np.mean(np.abs(s) ** 2)
    m22 = np.mean(np.abs(s) ** 4)
    if m11 < 1e-12:
        return 0.0
    return float(np.abs(m22 - m02 * m20 - 2 * m11 ** 2) / m11 ** 2)


def _c40_metric(s: np.ndarray) -> float:
    """归一化 |C40|，用于区分方形/十字 QAM 的星座质量。"""
    s = s - s.mean()
    m20 = np.mean(s ** 2)
    m40 = np.mean(s ** 4)
    m11 = np.mean(np.abs(s) ** 2)
    if m11 < 1e-12:
        return 0.0
    return float(np.abs(m40 - 3 * m20 ** 2) / m11 ** 2)


def refine_timing_phase(y: np.ndarray, sps: int, phase0: float,
                        span_symbols: float = 0.5,
                        steps: int = 17) -> tuple:
    """在 Oerder–Meyr 相位附近做局部搜索，最大化归一化 |C42|。

    |C42| 对载波相位和恒定 CFO 不敏感，是 QAM 的常用盲定时指标。
    该指标与后续分类特征相关，因此只用于相位细化，不用于分类判决。
    """
    span = span_symbols * sps
    best = None
    for delta in np.linspace(-span, span, steps):
        phase = (phase0 + delta) % sps
        s = interpolate_symbols(y, sps, phase)
        if len(s) < 20:
            continue
        metric = _c42_metric(s)
        if best is None or metric > best[0]:
            best = (metric, phase, s)
    if best is None:
        raise ValueError('定时细化失败')
    return best[1], best[2]


# ---------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------

def synchronize(
    x: np.ndarray,
    sps: int = 8,
    beta: float = 0.35,
    do_cfo: bool = True,
    cfo_quality_threshold: float = 0.05,
    filter_type: str = 'rrc',
) -> Dict:
    """对单帧复基带信号做符号同步。

    Parameters
    ----------
    x : np.ndarray
        复基带信号，1 维。
    sps : int
        目标每符号采样数。
    beta : float
        RRC 滚降系数。
    do_cfo : bool
        是否做四次方 CFO 粗校正。
    cfo_quality_threshold : float
        四次方谱线可靠度门限；低于门限时跳过 CFO 校正。

    Returns
    -------
    result : dict
        包含 symbols、rs、cfo、phase、features、quality。
    """
    x = np.asarray(x, dtype=complex).ravel()
    if len(x) < 64:
        raise ValueError('信号太短，无法同步')

    rs = estimate_symbol_rate(x)
    cfo = 0.0
    cfo_quality = 0.0
    if do_cfo:
        cfo, cfo_quality = estimate_cfo_square_qam(x)
        if cfo_quality >= cfo_quality_threshold:
            x = apply_cfo(x, cfo)
        else:
            cfo = 0.0

    factor = sps * rs
    frac = Fraction(factor).limit_denominator(1000)
    y = resample_poly(x, frac.numerator, frac.denominator)
    if filter_type == 'rrc':
        h = rrc_filter(beta, sps)
        y = np.convolve(y, h, mode='same')
    elif filter_type != 'none':
        raise ValueError(f'未知滤波类型：{filter_type}')

    phase0 = estimate_timing_phase(y, sps)
    phase, symbols = refine_timing_phase(y, sps, phase0)
    if len(symbols) < 20:
        raise ValueError(f'符号数不足：{len(symbols)}')

    features = extract_cumulant_features(symbols, keys=['42', '63', '40', '60'])
    c42, c63 = float(features[0]), float(features[1])
    quality = bool(0.45 <= c42 <= 0.85 and 1.2 <= c63 <= 2.6)

    return {
        'symbols': symbols,
        'rs': rs,
        'cfo': cfo,
        'cfo_quality': cfo_quality,
        'phase': phase,
        'features': features,
        'quality': quality,
    }


def synchronize_search(
    x: np.ndarray,
    sps: int = 8,
    betas=(0.2, 0.35),
    do_cfo: bool = False,
    scale_range: float = 0.05,
    scale_steps: int = 21,
    phase_steps: int = 8,
) -> Dict:
    """联合搜索 Rs 微调、定时相位和匹配滤波器。

    先用自相关/谱峰给出粗 Rs，再在 ±scale_range 内细调，并尝试
    [none, RRC(beta)...] 滤波器组。选择标准为
    |C42| + 0.25|C40|，两者都是盲统计量。

    该模式比 `synchronize` 慢，适合离线特征提取和 QAM 专家训练。
    """
    x = np.asarray(x, dtype=complex).ravel()
    if len(x) < 64:
        raise ValueError('信号太短，无法同步')

    rs0 = estimate_symbol_rate(x)
    cfo = 0.0
    cfo_quality = 0.0
    if do_cfo:
        cfo, cfo_quality = estimate_cfo_square_qam(x)
        if cfo_quality >= 0.05:
            x = apply_cfo(x, cfo)
        else:
            cfo = 0.0

    factor = sps * rs0
    frac = Fraction(factor).limit_denominator(1000)
    base = resample_poly(x, frac.numerator, frac.denominator)
    n = len(base)

    filters = [('none', None)]
    for beta in betas:
        filters.append(('rrc', beta))

    best = None
    for ftype, beta in filters:
        if ftype == 'rrc':
            y = np.convolve(base, rrc_filter(beta, sps), mode='same')
        else:
            y = base
        cs = CubicSpline(np.arange(n), y)
        for scale in np.linspace(1 - scale_range, 1 + scale_range,
                                 scale_steps):
            step = sps * scale
            n_sym = int((n - 2 * sps) / step)
            if n_sym < 20:
                continue
            for k in range(phase_steps):
                phase = k * step / phase_steps
                pos = phase + np.arange(n_sym) * step
                pos = pos[(pos >= 0) & (pos < n - 1)]
                if len(pos) < 30:
                    continue
                s = cs(pos)[4:-4]
                if len(s) < 20:
                    continue
                c42 = _c42_metric(s)
                metric = c42
                if best is None or metric > best[0]:
                    best = (metric, s, ftype, beta, scale, phase, c42)
    if best is None:
        raise ValueError('联合同步搜索失败')

    metric, symbols, ftype, beta, scale, phase, c42 = best
    features = extract_cumulant_features(symbols, keys=['42', '63', '40', '60'])
    c63 = float(features[1])
    quality = bool(0.45 <= c42 <= 0.85 and 1.2 <= c63 <= 2.6)

    return {
        'symbols': symbols,
        'rs': rs0 * scale,
        'rs_coarse': rs0,
        'cfo': cfo,
        'cfo_quality': cfo_quality,
        'phase': phase,
        'filter_type': ftype,
        'beta': beta,
        'scale': scale,
        'features': features,
        'quality': quality,
    }