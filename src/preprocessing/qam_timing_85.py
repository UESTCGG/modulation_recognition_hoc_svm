"""长录波 QAM 盲定时跟踪（实采 85% 复核专用）。

设计目标
--------
在不修改原始录波、不使用调制标签、不把评估块得分用于调参的前提下，
把当前 ``qam_capture.prepare_capture`` 中“只用前半段一个常数
Oerder–Meyr 相位”的做法，扩展为：

1. 平方包络谱峰插值，细化盲符号率，降低 FFT 栅格量化误差在长录波
   上的累积；
2. 连续短块的 Oerder–Meyr 相位估计，拟合成定时线（line）或分段
   定时轨迹（piecewise），用于后半段符号抽取；
3. 幅度 Rice 混合模型参数仍只在前半段符号上拟合；本模块不拟合
   幅度参数，也不读取任何调制标签。

定时使用范围
------------
- ``line_first_half``：只用前半段短块拟合相位线，再外推到后半段，
  保持严格的前/后半段隔离；
- ``line_full``：用整段无标签 IQ 的短块拟合一条全局定时线；
- ``piecewise_full``：用整段无标签 IQ 的短块相位做分段线性轨迹，
  可跟踪时钟漂移斜率变化。

``line_full`` / ``piecewise_full`` 只把后半段用于**定时相位**，不用于
幅度拟合；报告里单独标注 ``timing_uses_eval_half_iq``。这与
“定时策略只能取无标签 IQ 或先验模板”的约束一致。

数值约定
--------
- 相位单位是重采样后的采样点；重采样目标为 ``sps`` 点/符号；
- 块相位使用 Hann 窗，相位参考为块的样本中心；
- 定时线：``tau(k) = intercept + slope * k``，k 为符号序号；
- 抽取位置：``pos(k) = k * sps + tau(k)``；
- 斜率 ``slope`` 的单位是“重采样采样点/符号”，除以 ``sps`` 即
  相对时钟误差。
"""

from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.fft import next_fast_len
from scipy.interpolate import CubicSpline
from scipy.signal import resample_poly

from src.preprocessing.symbol_sync import (
    estimate_symbol_rate_autocorr,
    estimate_symbol_rate_spectral,
    rrc_filter,
)


# 默认参数（与现有 qam_capture 路径保持一致，便于对照）。
DEFAULT_SPS = 4
DEFAULT_BETA = 0.35
DEFAULT_TRIM = 4
DEFAULT_BLOCK_SYMBOLS = 64
DEFAULT_MAX_DENOMINATOR = 1000
DEFAULT_EDGE_TRIM_BLOCKS = 1
DEFAULT_PAD_FACTOR = 32
DEFAULT_MAX_NFFT = 1 << 20

# 定时线斜率的物理合理上限：0.25 采样点/符号 = 6.25% 时钟误差。
# 超过该值通常说明相位去卷绕失败，回退为常数相位并标记。
_MAX_ABS_SLOPE = 0.25


def _as_complex_1d(x: np.ndarray, name: str = 'x') -> np.ndarray:
    """把输入整理为一维复数组，并检查非空。"""
    arr = np.asarray(x, dtype=complex).ravel()
    if arr.size == 0:
        raise ValueError(f'{name} 不能为空')
    return arr


def _quadratic_peak_delta(y0: float, y1: float, y2: float) -> float:
    """三点对数幅度抛物线插值，返回峰相对中间点的偏移（单位：格点）。"""
    denom = y0 - 2.0 * y1 + y2
    if not np.isfinite(denom) or abs(denom) < 1e-30:
        return 0.0
    delta = 0.5 * (y0 - y2) / denom
    # 数值异常时不让插值跑出相邻格点。
    if not np.isfinite(delta):
        return 0.0
    return float(np.clip(delta, -0.5, 0.5))


def _envelope_spectrum(x: np.ndarray, nfft: int) -> Tuple[np.ndarray, np.ndarray]:
    """平方包络谱（去均值 + Hann 窗 + 零填充 FFT）。"""
    u = np.abs(_as_complex_1d(x)) ** 2
    u = u - float(np.mean(u))
    window = np.hanning(u.size)
    spectrum = np.abs(np.fft.rfft(u * window, n=nfft))
    freqs = np.fft.rfftfreq(nfft)
    return freqs, spectrum


@dataclass(frozen=True)
class RateEstimate:
    """盲符号率细化结果。"""

    rs_refined: float
    rs_coarse: Optional[float]
    rs_spectral_bin: float
    peak_delta_bins: float
    nfft: int
    search_low: float
    search_high: float
    peak_prominence: float
    method: str

    def to_dict(self) -> Dict:
        return {
            'rs_refined': float(self.rs_refined),
            'rs_coarse': (None if self.rs_coarse is None
                          else float(self.rs_coarse)),
            'rs_spectral_bin': float(self.rs_spectral_bin),
            'peak_delta_bins': float(self.peak_delta_bins),
            'nfft': int(self.nfft),
            'search_low': float(self.search_low),
            'search_high': float(self.search_high),
            'peak_prominence': float(self.peak_prominence),
            'method': self.method,
        }


def estimate_symbol_rate_fft_interp(
    x: np.ndarray,
    coarse_rs: Optional[float] = None,
    search_halfwidth: Optional[float] = None,
    pad_factor: int = DEFAULT_PAD_FACTOR,
    max_nfft: int = DEFAULT_MAX_NFFT,
) -> RateEstimate:
    """平方包络谱峰插值细化符号率（不读取参考 Rs 或标签）。

    先用自相关拟合给出粗锚点，再在锚点附近做零填充谱峰搜索，最后
    用三点对数幅度抛物线插值得到亚栅格频率。短帧自相关粗锚可能
    偏差较大，因此按“窄窗 -> 宽窗 -> 通用 [0.05, 0.45] 范围”逐级
    回退到可靠谱峰；仍不可靠时回退到粗锚点。

    参数
    ----
    x : 复基带信号（调用方应只传前半段，保证留出隔离）。
    coarse_rs : 可选粗锚点；为 None 时由自相关估计给出。
    search_halfwidth : 谱峰搜索半宽（cycles/sample）。默认取
        ``max(0.005, 0.05*coarse_rs)``，足以覆盖自相关网格误差，
        同时避开 Rs/2、2Rs 等次谐波/谐波线。
    pad_factor : 零填充倍数；越大谱峰插值越细，但 FFT 越慢。
    max_nfft : FFT 长度上限，防止超长录波占用过多内存。
    """
    x = _as_complex_1d(x)
    if x.size < 256:
        raise ValueError(f'符号率细化至少需要 256 个采样点：{x.size}')

    if coarse_rs is None:
        coarse_rs = estimate_symbol_rate_autocorr(x)
        if coarse_rs is None:
            coarse_rs = estimate_symbol_rate_spectral(x)
    if coarse_rs is None or not np.isfinite(coarse_rs) or coarse_rs <= 0.0:
        raise ValueError('无法得到有效的粗符号率锚点')

    coarse_rs = float(coarse_rs)
    if search_halfwidth is None:
        search_halfwidth = max(0.005, 0.05 * coarse_rs)
    search_halfwidth = float(search_halfwidth)

    nfft = int(next_fast_len(min(max_nfft, int(x.size * pad_factor))))
    nfft = max(nfft, 8192)
    freqs, spectrum = _envelope_spectrum(x, nfft)

    # 粗锚点可能来自短帧自相关，误差可达 10% 以上；这里按“窄窗 ->
    # 宽窗 -> 通用范围全局峰”逐级放宽。每级都只选择窗内最强峰，
    # 不使用标签、文件路径或录波级 Rs 锚点。
    min_prominence = 3.0
    search_windows = [
        (coarse_rs, float(search_halfwidth)),
        (coarse_rs, max(3.0 * float(search_halfwidth),
                        0.15 * coarse_rs)),
        (0.25, 0.20),  # 通用 QAM 符号率范围 [0.05, 0.45]
    ]

    chosen = None
    for center, halfwidth in search_windows:
        low = max(0.0, float(center) - float(halfwidth))
        high = min(0.5, float(center) + float(halfwidth))
        mask = (freqs >= low) & (freqs <= high)
        indices = np.flatnonzero(mask)
        if indices.size < 3:
            continue
        local = spectrum[indices]
        best_local = int(np.argmax(local))
        peak_index = int(indices[best_local])
        median_value = float(np.median(local))
        prominence = (float(spectrum[peak_index]) / median_value
                      if median_value > 0.0 else float('inf'))
        at_edge = best_local in (0, indices.size - 1)
        chosen = (peak_index, prominence, low, high, at_edge)
        if not at_edge and prominence >= min_prominence:
            break

    if chosen is None:
        raise ValueError('谱峰搜索窗内格点不足，无法插值')

    peak_index, prominence, low, high, at_edge = chosen
    if (at_edge or prominence < min_prominence
            or peak_index <= 0 or peak_index >= spectrum.size - 1):
        # 仍找不到可靠峰：回退到粗锚点，避免把错误频率写进重采样。
        return RateEstimate(
            rs_refined=coarse_rs,
            rs_coarse=coarse_rs,
            rs_spectral_bin=coarse_rs,
            peak_delta_bins=0.0,
            nfft=nfft,
            search_low=float(low),
            search_high=float(high),
            peak_prominence=float(prominence),
            method='autocorr_fallback_unreliable_peak',
        )

    y0 = float(np.log(spectrum[peak_index - 1] + 1e-30))
    y1 = float(np.log(spectrum[peak_index] + 1e-30))
    y2 = float(np.log(spectrum[peak_index + 1] + 1e-30))
    delta = _quadratic_peak_delta(y0, y1, y2)
    bin_width = float(freqs[1] - freqs[0])
    rs_refined = float(freqs[peak_index] + delta * bin_width)

    return RateEstimate(
        rs_refined=rs_refined,
        rs_coarse=coarse_rs,
        rs_spectral_bin=float(freqs[peak_index]),
        peak_delta_bins=float(delta),
        nfft=nfft,
        search_low=float(low),
        search_high=float(high),
        peak_prominence=float(prominence),
        method='autocorr_coarse + layered_envelope_peak + log_parabola',
    )


def estimate_timing_phase_block(
    segment: np.ndarray,
    sps: int,
    window: str = 'hann',
) -> Tuple[float, float, float]:
    """单块 Oerder–Meyr 相位估计。

    返回 ``(phase, quality, magnitude)``。加 Hann 窗后，DFT 相位参考
    是块的样本中心；这样定时线可以直接用块的连续符号坐标做自变量。

    ``quality = |c| / (sum(window) * RMS(|seg|^2 - mean))``，归一化后
    对接收增益不敏感；它只反映该块定时谱线的强度，不包含任何
    标签信息，可用于未来质量门控。
    """
    if sps <= 0:
        raise ValueError(f'sps 必须为正：{sps}')
    seg = _as_complex_1d(segment, 'segment')
    if seg.size < sps:
        raise ValueError(f'相位块至少需要 {sps} 个采样点：{seg.size}')

    u = np.abs(seg) ** 2
    u = u - float(np.mean(u))
    if window == 'hann':
        w = np.hanning(u.size)
    elif window in ('rect', 'none'):
        w = np.ones(u.size)
    else:
        raise ValueError(f'未知窗类型：{window}')

    n = np.arange(u.size, dtype=float)
    c = np.sum(u * w * np.exp(-2j * np.pi * n / float(sps)))
    weight_sum = float(np.sum(w))
    if weight_sum <= 0.0 or not np.isfinite(weight_sum):
        return 0.0, 0.0, 0.0
    phase = float((-np.angle(c) * sps / (2.0 * np.pi)) % sps)
    # 归一化锁相质量：|c| 与零均值平方包络的 RMS 同量纲，归一化后
    # 对接收增益不敏感，便于作为无标签质量门控特征。
    u_rms = float(np.sqrt(np.mean(u * u)))
    quality = (float(np.abs(c) / (weight_sum * u_rms))
               if u_rms > 0.0 else 0.0)
    return phase, quality, float(np.abs(c))


@dataclass
class PhaseBlock:
    """一个短块的定时相位记录。"""

    start_symbol: int
    center_symbol: float
    phase: float
    quality: float
    magnitude: float

    def to_dict(self) -> Dict:
        return {
            'start_symbol': int(self.start_symbol),
            'center_symbol': float(self.center_symbol),
            'phase': float(self.phase),
            'quality': float(self.quality),
            'magnitude': float(self.magnitude),
        }


def estimate_phase_blocks(
    y: np.ndarray,
    sps: int,
    block_symbols: int = DEFAULT_BLOCK_SYMBOLS,
    start_symbol: int = 0,
    end_symbol: Optional[int] = None,
    window: str = 'hann',
) -> List[PhaseBlock]:
    """在重采样/滤波后的信号上按连续短块估计 Oerder–Meyr 相位。

    块边界取在 ``sps`` 的整数倍处；块相位参考为块的样本中心。这样
    不同块之间的相位可以直接去卷绕并拟合定时线。
    """
    y = _as_complex_1d(y, 'y')
    if sps <= 0:
        raise ValueError(f'sps 必须为正：{sps}')
    if block_symbols <= 0:
        raise ValueError(f'block_symbols 必须为正：{block_symbols}')

    block_len = int(block_symbols) * int(sps)
    if y.size < block_len:
        return []

    max_start_symbol = int(np.floor((y.size - block_len) / float(sps)))
    last_symbol = max_start_symbol if end_symbol is None else min(
        max_start_symbol, int(end_symbol) - int(block_symbols))
    if last_symbol < start_symbol:
        return []

    blocks: List[PhaseBlock] = []
    for symbol0 in range(int(start_symbol), last_symbol + 1,
                         int(block_symbols)):
        sample0 = symbol0 * sps
        segment = y[sample0:sample0 + block_len]
        phase, quality, magnitude = estimate_timing_phase_block(
            segment, sps, window=window)
        center_symbol = (sample0 + (block_len - 1) / 2.0) / float(sps)
        blocks.append(PhaseBlock(
            start_symbol=int(symbol0),
            center_symbol=float(center_symbol),
            phase=float(phase),
            quality=float(quality),
            magnitude=float(magnitude),
        ))
    return blocks


@dataclass
class PhaseLine:
    """定时线 ``tau(k) = intercept + slope * k``。"""

    intercept: float
    slope: float
    slope_stderr: float
    n_blocks: int
    residual_rms: float
    n_outliers: int
    period: float
    fallback: bool = False

    @property
    def drift_ppm(self) -> float:
        """相对符号率的时钟误差（ppm）。"""
        if self.period <= 0.0:
            return float('nan')
        return float(self.slope / self.period * 1.0e6)

    @property
    def drift_ppm_stderr(self) -> float:
        if self.period <= 0.0 or not np.isfinite(self.slope_stderr):
            return float('nan')
        return float(self.slope_stderr / self.period * 1.0e6)

    def phase_at(self, symbol_indices: np.ndarray) -> np.ndarray:
        k = np.asarray(symbol_indices, dtype=float)
        return self.intercept + self.slope * k

    def to_dict(self) -> Dict:
        return {
            'intercept': float(self.intercept),
            'slope_samples_per_symbol': float(self.slope),
            'drift_ppm': self.drift_ppm,
            'slope_stderr': float(self.slope_stderr),
            'drift_ppm_stderr': self.drift_ppm_stderr,
            'n_blocks': int(self.n_blocks),
            'residual_rms_samples': float(self.residual_rms),
            'n_outliers': int(self.n_outliers),
            'period_samples': float(self.period),
            'fallback': bool(self.fallback),
        }


def _unwrap_block_phases(
    centers: np.ndarray,
    phases: np.ndarray,
    period: float,
) -> np.ndarray:
    """按周期去卷绕；锚定第一块，避免大相位跳变被误判为异常。"""
    if phases.size == 0:
        return phases.copy()
    relative = np.unwrap(phases - phases[0], period=period)
    return phases[0] + relative


def _weighted_line_fit(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
) -> Tuple[float, float, float, float]:
    """加权最小二乘拟合并返回 ``(intercept, slope, slope_stderr, rms)``。"""
    if x.size < 2:
        return float(y[0]) if y.size else 0.0, 0.0, float('nan'), 0.0

    w = np.asarray(weights, dtype=float)
    w = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
    if not np.any(w > 0.0):
        w = np.ones_like(w)
    w = w / float(np.mean(w))

    design = np.vstack([np.ones_like(x), x]).T
    sqrt_w = np.sqrt(w)
    coef, _, _, _ = np.linalg.lstsq(
        design * sqrt_w[:, None], y * sqrt_w, rcond=None)
    intercept, slope = float(coef[0]), float(coef[1])

    residual = y - (intercept + slope * x)
    dof = max(1, int(x.size) - 2)
    sigma2 = float(np.sum(w * residual ** 2) / dof)
    try:
        cov = sigma2 * np.linalg.inv(
            (design * w[:, None]).T @ design)
        slope_stderr = float(np.sqrt(max(cov[1, 1], 0.0)))
    except np.linalg.LinAlgError:
        slope_stderr = float('nan')
    rms = float(np.sqrt(np.mean(residual ** 2)))
    return intercept, slope, slope_stderr, rms


def fit_phase_line(
    blocks: Sequence[PhaseBlock],
    sps: int,
    edge_trim: int = DEFAULT_EDGE_TRIM_BLOCKS,
    robust: bool = True,
) -> PhaseLine:
    """由短块相位拟合一条定时线。

    - 先去卷绕，再按 ``quality`` 加权最小二乘；
    - 用 MAD 做一次离群块剔除（只依据无标签相位残差）；
    - 块数不足 2 或斜率超出物理上限时回退为常数相位。
    """
    if sps <= 0:
        raise ValueError(f'sps 必须为正：{sps}')

    usable = list(blocks)
    if edge_trim > 0 and len(usable) > 2 * edge_trim:
        usable = usable[int(edge_trim):-int(edge_trim)]
    if not usable:
        raise ValueError('没有可用的相位块')

    centers = np.asarray([b.center_symbol for b in usable], dtype=float)
    phases = np.asarray([b.phase for b in usable], dtype=float)
    qualities = np.asarray([b.quality for b in usable], dtype=float)

    unwrapped = _unwrap_block_phases(centers, phases, float(sps))
    intercept, slope, slope_stderr, rms = _weighted_line_fit(
        centers, unwrapped, qualities)

    n_outliers = 0
    if robust and centers.size >= 5:
        residual = unwrapped - (intercept + slope * centers)
        median = float(np.median(residual))
        mad = float(np.median(np.abs(residual - median)))
        if mad > 0.0:
            threshold = 3.0 * 1.4826 * mad
            keep = np.abs(residual - median) <= threshold
            n_outliers = int(np.sum(~keep))
            if 2 <= int(np.sum(keep)) < centers.size:
                intercept, slope, slope_stderr, rms = _weighted_line_fit(
                    centers[keep], unwrapped[keep], qualities[keep])

    fallback = False
    if not np.isfinite(intercept) or not np.isfinite(slope):
        fallback = True
        intercept = float(np.angle(np.mean(
            np.exp(1j * 2.0 * np.pi * phases / float(sps)))))
        intercept = float((-intercept * sps / (2.0 * np.pi)) % sps)
        slope = 0.0
        slope_stderr = float('nan')
        rms = float('nan')
    elif abs(slope) > _MAX_ABS_SLOPE:
        # 去卷绕失败或信号异常：宁可退回常数相位，不把错误斜率
        # 带进后半段。
        fallback = True
        slope = 0.0
        slope_stderr = float('nan')
        # 常数相位用圆周平均，避免相位在 0/sps 边界处失平均。
        mean_vector = np.mean(
            qualities * np.exp(2j * np.pi * unwrapped / float(sps)))
        angle = float(np.angle(mean_vector))
        intercept = float((-angle * sps / (2.0 * np.pi)) % sps)
        rms = float(np.sqrt(np.mean(
            (unwrapped - intercept) ** 2)))

    return PhaseLine(
        intercept=float(intercept),
        slope=float(slope),
        slope_stderr=float(slope_stderr),
        n_blocks=int(centers.size),
        residual_rms=float(rms),
        n_outliers=int(n_outliers),
        period=float(sps),
        fallback=bool(fallback),
    )


@dataclass
class PhaseTrack:
    """分段定时轨迹（块中心去卷绕相位 + 线性插值/端点外推）。"""

    centers: np.ndarray
    phases: np.ndarray
    qualities: np.ndarray
    global_line: PhaseLine
    period: float

    def phase_at(self, symbol_indices: np.ndarray) -> np.ndarray:
        k = np.asarray(symbol_indices, dtype=float)
        if self.centers.size == 0:
            return np.full(k.shape, self.global_line.intercept, dtype=float)
        if self.centers.size == 1:
            return np.full(k.shape, float(self.phases[0]), dtype=float)

        out = np.interp(k, self.centers, self.phases)
        low = k < self.centers[0]
        high = k > self.centers[-1]
        if np.any(low):
            slope = ((self.phases[1] - self.phases[0])
                     / (self.centers[1] - self.centers[0]))
            out[low] = self.phases[0] + slope * (k[low] - self.centers[0])
        if np.any(high):
            slope = ((self.phases[-1] - self.phases[-2])
                     / (self.centers[-1] - self.centers[-2]))
            out[high] = self.phases[-1] + slope * (
                k[high] - self.centers[-1])
        return out

    def local_slopes(self) -> np.ndarray:
        """相邻块中心之间的局部斜率（采样点/符号）。"""
        if self.centers.size < 2:
            return np.empty(0, dtype=float)
        return np.diff(self.phases) / np.diff(self.centers)

    def to_dict(self) -> Dict:
        slopes = self.local_slopes()
        return {
            'n_blocks': int(self.centers.size),
            'first_center_symbol': (float(self.centers[0])
                                    if self.centers.size else None),
            'last_center_symbol': (float(self.centers[-1])
                                   if self.centers.size else None),
            'phase_min': (float(np.min(self.phases))
                          if self.phases.size else None),
            'phase_max': (float(np.max(self.phases))
                          if self.phases.size else None),
            'quality_mean': (float(np.mean(self.qualities))
                             if self.qualities.size else None),
            'global_line': self.global_line.to_dict(),
            'local_slope_min': (float(np.min(slopes))
                                if slopes.size else None),
            'local_slope_max': (float(np.max(slopes))
                                if slopes.size else None),
            'local_drift_ppm_min': (float(np.min(slopes) / self.period
                                          * 1.0e6)
                                    if slopes.size else None),
            'local_drift_ppm_max': (float(np.max(slopes) / self.period
                                          * 1.0e6)
                                    if slopes.size else None),
        }


def build_phase_track(
    blocks: Sequence[PhaseBlock],
    sps: int,
    edge_trim: int = DEFAULT_EDGE_TRIM_BLOCKS,
) -> PhaseTrack:
    """由短块相位构造分段定时轨迹。

    端点外推使用最靠近端点的两块的局部斜率；轨迹内部用线性插值。
    轨迹只用无标签相位块，不涉及幅度拟合或标签。
    """
    if sps <= 0:
        raise ValueError(f'sps 必须为正：{sps}')
    usable = list(blocks)
    if edge_trim > 0 and len(usable) > 2 * edge_trim:
        usable = usable[int(edge_trim):-int(edge_trim)]
    if not usable:
        raise ValueError('没有可用的相位块')

    centers = np.asarray([b.center_symbol for b in usable], dtype=float)
    phases = np.asarray([b.phase for b in usable], dtype=float)
    qualities = np.asarray([b.quality for b in usable], dtype=float)
    unwrapped = _unwrap_block_phases(centers, phases, float(sps))
    global_line = fit_phase_line(usable, sps, edge_trim=0, robust=True)
    return PhaseTrack(
        centers=centers,
        phases=unwrapped,
        qualities=qualities,
        global_line=global_line,
        period=float(sps),
    )


def phase_line_callable(line: PhaseLine) -> Callable[[np.ndarray], np.ndarray]:
    """把 PhaseLine 包装成 ``phase_fn(k)``。"""
    return lambda k: line.phase_at(k)


def phase_track_callable(track: PhaseTrack
                         ) -> Callable[[np.ndarray], np.ndarray]:
    """把 PhaseTrack 包装成 ``phase_fn(k)``。"""
    return lambda k: track.phase_at(k)


def extract_symbols_with_phase(
    y: np.ndarray,
    sps: int,
    phase_fn: Callable[[np.ndarray], np.ndarray],
    start_sample: int,
    stop_sample: Optional[int] = None,
    trim: int = DEFAULT_TRIM,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按 ``pos(k) = k*sps + tau(k)`` 抽取符号。

    返回 ``(symbols, positions, symbol_indices)``。``symbol_indices`` 是
    相对于整条重采样信号的全局符号序号，便于审计和与真实符号时间
    对齐。两端各丢弃 ``trim`` 个符号。
    """
    y = _as_complex_1d(y, 'y')
    if sps <= 0:
        raise ValueError(f'sps 必须为正：{sps}')
    if trim < 0:
        raise ValueError(f'trim 不能为负：{trim}')
    stop = (y.size - 1) if stop_sample is None else int(stop_sample)
    start = int(start_sample)
    if start < 0 or stop >= y.size or start >= stop:
        raise ValueError(
            f'抽取范围无效：start={start}, stop={stop}, len={y.size}')

    # 相位斜率很小，先用 sps 粗估 k 范围，再多留 3 个符号的余量。
    k0 = int(np.floor(start / float(sps))) - 3
    k1 = int(np.ceil(stop / float(sps))) + 3
    k = np.arange(k0, k1 + 1, dtype=int)
    tau = np.asarray(phase_fn(k), dtype=float)
    if tau.shape != k.shape:
        raise ValueError('phase_fn 返回的相位形状与符号序号不一致')
    positions = k * float(sps) + tau

    keep = (positions >= start) & (positions <= stop)
    k = k[keep]
    positions = positions[keep]
    if k.size < 2 * trim + 2:
        raise ValueError(f'可用符号过少：{k.size}')

    spline = CubicSpline(np.arange(y.size, dtype=float), y)
    symbols = spline(positions)

    if k.size > 2 * trim:
        symbols = symbols[trim:-trim]
        positions = positions[trim:-trim]
        k = k[trim:-trim]
    return symbols, positions, k


def resample_to_target_sps(
    x: np.ndarray,
    rs: float,
    sps: int,
    max_denominator: int = DEFAULT_MAX_DENOMINATOR,
) -> Tuple[np.ndarray, Fraction]:
    """按盲/参考符号率重采样到 ``sps`` 点/符号。

    使用有理近似 ``sps*rs`` 调用 ``resample_poly``；分母上限默认 1000，
    避免高阶多相滤波器过慢。残余的符号率误差由后面的 Oerder–Meyr
    定时线跟踪，不依赖这个有理近似的精度。
    """
    x = _as_complex_1d(x, 'x')
    if sps <= 0:
        raise ValueError(f'sps 必须为正：{sps}')
    if not np.isfinite(rs) or rs <= 0.0:
        raise ValueError(f'符号率必须为正有限值：{rs}')

    factor = Fraction(sps * float(rs)).limit_denominator(
        int(max_denominator))
    if factor.numerator <= 0 or factor.denominator <= 0:
        raise ValueError(f'重采样比例无效：{factor}')
    if factor.numerator == factor.denominator:
        return np.array(x, dtype=complex, copy=True), factor
    y = resample_poly(x, factor.numerator, factor.denominator)
    return np.asarray(y, dtype=complex), factor


def _make_rate_info(
    rs_source: str,
    rs: float,
    reference_rs: Optional[float],
    estimate: Optional[RateEstimate],
) -> Dict:
    """整理符号率来源信息（JSON 友好）。"""
    if rs_source == 'blind':
        if estimate is None:
            raise ValueError('blind 模式缺少 RateEstimate')
        info = estimate.to_dict()
        info['source'] = 'blind_first_half'
        return info
    if reference_rs is None:
        raise ValueError('reference 模式必须提供 reference_rs')
    return {
        'source': 'reference',
        'rs': float(reference_rs),
        'method': 'external_reference',
    }


def prepare_capture_85(
    x: np.ndarray,
    rs_source: str = 'blind',
    reference_rs: Optional[float] = None,
    timing_model: str = 'line_first_half',
    sps: int = DEFAULT_SPS,
    beta: float = DEFAULT_BETA,
    trim: int = DEFAULT_TRIM,
    block_symbols: int = DEFAULT_BLOCK_SYMBOLS,
    max_denominator: int = DEFAULT_MAX_DENOMINATOR,
    edge_trim: int = DEFAULT_EDGE_TRIM_BLOCKS,
) -> Dict:
    """对一条录波做“细化 Rs + 短块 Oerder–Meyr 定时”预处理。

    关键隔离
    --------
    - 盲符号率只用前半段估计；
    - 幅度拟合符号只来自**独立重采样/滤波的前半段**，后半段样本
      不会通过重采样器或匹配滤波器卷积支撑进入训练半段；
    - ``line_first_half`` 的定时线也只用前半段；``line_full`` /
      ``piecewise_full`` 的定时轨迹使用整段无标签 IQ，但只用于后
      半段符号抽取，不参与幅度拟合。

    返回字段与 ``qam_capture.prepare_capture`` 保持兼容：两段符号、
    两段位置、重采样比例、Rs/相位信息等；额外字段以 ``85`` 相关
    命名，便于在基准 JSON 中审计。
    """
    x = _as_complex_1d(x, 'x')
    if sps <= 0:
        raise ValueError(f'sps 必须为正：{sps}')
    if trim < 0:
        raise ValueError(f'trim 不能为负：{trim}')
    if rs_source not in ('blind', 'reference'):
        raise ValueError(f'未知 rs_source：{rs_source}')
    if timing_model not in ('line_first_half', 'line_full',
                            'piecewise_full'):
        raise ValueError(f'未知 timing_model：{timing_model}')

    n_sample = int(x.size)
    half = n_sample // 2
    if half < 8 * sps:
        raise ValueError(f'前半段过短：{half}')

    # ---- 1. 符号率：盲估计只用前半段 ----
    estimate: Optional[RateEstimate] = None
    if rs_source == 'blind':
        estimate = estimate_symbol_rate_fft_interp(x[:half])
        rs = float(estimate.rs_refined)
    else:
        if reference_rs is None:
            raise ValueError('reference 模式必须提供 reference_rs')
        rs = float(reference_rs)
    if not np.isfinite(rs) or rs <= 0.0:
        raise ValueError(f'符号率无效：{rs}')
    rs_info = _make_rate_info(rs_source, rs, reference_rs, estimate)

    # ---- 2. 前半段独立重采样/滤波（幅度拟合隔离） ----
    y1_res, frac = resample_to_target_sps(
        x[:half], rs, sps, max_denominator=max_denominator)
    y_full_res, frac_full = resample_to_target_sps(
        x, rs, sps, max_denominator=max_denominator)
    if frac != frac_full:
        raise RuntimeError(
            f'前后两次重采样比例不一致：{frac} vs {frac_full}')

    half_res_exact = Fraction(half) * frac
    half_res = int(round(float(half_res_exact)))
    half_res = max(1, min(half_res, y_full_res.size - 1))

    h = rrc_filter(beta, sps)
    y1 = np.convolve(y1_res, h, mode='same')
    y_full = np.convolve(y_full_res, h, mode='same')

    # ---- 3. 前半段短块相位线（幅度拟合与严格留出共用） ----
    blocks_first = estimate_phase_blocks(
        y1, sps, block_symbols=block_symbols, start_symbol=0,
        end_symbol=None, window='hann')
    if not blocks_first:
        raise ValueError('前半段没有可用的相位块')
    line_first = fit_phase_line(
        blocks_first, sps, edge_trim=edge_trim, robust=True)
    first_phase_fn = phase_line_callable(line_first)

    first_symbols, first_positions, first_indices = (
        extract_symbols_with_phase(
            y1, sps, first_phase_fn, start_sample=0,
            stop_sample=y1.size - 1, trim=trim))

    # ---- 4. 后半段定时模型 ----
    line_eval: Optional[PhaseLine] = None
    track_eval: Optional[PhaseTrack] = None
    blocks_full: List[PhaseBlock] = []
    uses_eval_iq = False
    if timing_model == 'line_first_half':
        eval_phase_fn = first_phase_fn
        line_eval = line_first
    else:
        blocks_full = estimate_phase_blocks(
            y_full, sps, block_symbols=block_symbols, start_symbol=0,
            end_symbol=None, window='hann')
        if not blocks_full:
            raise ValueError('整段信号没有可用的相位块')
        uses_eval_iq = True
        if timing_model == 'line_full':
            line_eval = fit_phase_line(
                blocks_full, sps, edge_trim=edge_trim, robust=True)
            eval_phase_fn = phase_line_callable(line_eval)
        else:
            track_eval = build_phase_track(
                blocks_full, sps, edge_trim=edge_trim)
            eval_phase_fn = phase_track_callable(track_eval)

    second_symbols, second_positions, second_indices = (
        extract_symbols_with_phase(
            y_full, sps, eval_phase_fn, start_sample=half_res,
            stop_sample=y_full.size - 1, trim=trim))

    # ---- 5. 等效符号率（含定时线残余斜率） ----
    if line_eval is not None:
        rs_effective = float(rs / (1.0 + line_eval.slope / float(sps)))
    else:
        rs_effective = float(
            rs / (1.0 + line_first.slope / float(sps)))
    rs_effective_global = None
    if track_eval is not None:
        rs_effective_global = float(
            rs / (1.0 + track_eval.global_line.slope / float(sps)))

    return {
        'mode': timing_model,
        'rs_source': rs_source,
        'timing_model': timing_model,
        'n_samples': n_sample,
        'split_sample': int(half),
        'rs': float(rs),
        'rs_info': rs_info,
        'rs_effective': rs_effective,
        'rs_effective_global': rs_effective_global,
        'sps': int(sps),
        'beta': float(beta),
        'trim': int(trim),
        'block_symbols': int(block_symbols),
        'edge_trim_blocks': int(edge_trim),
        'resample_fraction': frac,
        'resample_ratio': float(y_full_res.size) / float(n_sample),
        'resample_ratio_first_half': (float(y1_res.size)
                                      / float(half)),
        'first_half_resampled_size': int(y1_res.size),
        'half_resampled': int(half_res),
        'half_resampled_exact': float(half_res_exact),
        'phase_estimator': 'oerder_meyr_block_hann',
        'phase_reference': 'block_center',
        'timing_uses_eval_half_iq': bool(uses_eval_iq),
        'amplitude_fit_region': 'first_half_only',
        'carrier_phase_used': False,
        'cfo_applied': False,
        'phase_line_first_half': line_first.to_dict(),
        'phase_line_used_for_eval': (
            None if line_eval is None else line_eval.to_dict()),
        'phase_track_used_for_eval': (
            None if track_eval is None else track_eval.to_dict()),
        'n_phase_blocks_first_half': int(len(blocks_first)),
        # 无标签锁相质量：块相位谱线强度均值/最小值；只用于诊断和
        # 未来的质量门控，不参与判决。
        'phase_block_quality_mean_first_half': (
            float(np.mean([b.quality for b in blocks_first]))
            if blocks_first else None),
        'phase_block_quality_min_first_half': (
            float(np.min([b.quality for b in blocks_first]))
            if blocks_first else None),
        'phase_block_quality_mean_eval': (
            float(np.mean([b.quality for b in blocks_full]))
            if blocks_full else None),
        'first_symbols': first_symbols,
        'second_symbols': second_symbols,
        'first_positions': first_positions,
        'second_positions': second_positions,
        'first_symbol_indices': first_indices,
        'second_symbol_indices': second_indices,
        'n_first_symbols': int(first_symbols.size),
        'n_second_symbols': int(second_symbols.size),
    }