"""
ΔPhase 相位差分特征提取模块 —— PSK 子节点专用

PSK 调制（BPSK/QPSK/8PSK/32PSK）之间的区分主要依赖相位信息。
本模块从相位差分信号中提取高分辨率特征，专门优化分离性能。

设计原理：
  - BPSK:   ΔPhase 集中于 0 和 ±π（两簇），翻转明显
  - QPSK:   ΔPhase 集中于 0, ±π/2, ±π（四簇），对称性好
  - 8PSK:   ΔPhase 集中于 8 个等间距角度（间隔 π/4）
  - 32PSK:  ΔPhase 分布较均匀（间隔 π/16 = 11.25°），
            直方图趋于连续，但细粒度统计量可捕捉残留结构

特征构成（48 维）：
  A. 高分辨率 ΔPhase 直方图（36 维）
  B. ΔPhase 精细统计（12 维）

纯 NumPy 实现，与项目中其它特征模块风格一致。
"""

import numpy as np
from typing import Optional, Tuple


def _to_complex(iq_sequence: np.ndarray) -> np.ndarray:
    """
    将 I/Q 两通道信号转换为复基带信号

    参数
    ----------
    iq_sequence : np.ndarray, shape (2, N) 或 (batch_size, 2, N)
        I/Q 采样序列

    返回
    -------
    complex_signal : np.ndarray
        复基带信号, shape (N,) 或 (batch_size, N)
    """
    if iq_sequence.ndim == 2:
        return iq_sequence[0] + 1j * iq_sequence[1]
    elif iq_sequence.ndim == 3:
        return iq_sequence[:, 0, :] + 1j * iq_sequence[:, 1, :]
    else:
        raise ValueError(f"输入维度不支持：{iq_sequence.ndim}，期望 2 或 3 维")


def _compute_delta_phase(z: np.ndarray) -> np.ndarray:
    """
    计算相位差分 ΔPhase = angle(z[n] * conj(z[n-1]))

    相位差分消除初始相位偏移和载波频偏的影响，
    保留相邻符号间的相位跳变信息，是区分 PSK 阶数的关键。

    参数
    ----------
    z : np.ndarray, shape (N,) 或 (batch_size, N)
        复基带信号

    返回
    -------
    delta_phase : np.ndarray, shape (N-1,) 或 (batch_size, N-1)
        相位差分序列，值域 (-π, π]
    """
    if z.ndim == 1:
        return np.angle(z[1:] * np.conj(z[:-1]))
    else:
        return np.angle(z[:, 1:] * np.conj(z[:, :-1]))


def _skewness(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """计算偏度（三阶标准化矩）"""
    mean = np.mean(x, axis=axis, keepdims=True)
    std = np.std(x, axis=axis, ddof=0)
    std = np.where(std < 1e-12, 1e-12, std)
    return np.mean((x - mean) ** 3, axis=axis) / (std ** 3)


def _kurtosis(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """计算峰度（四阶标准化矩 - 3，即 excess kurtosis）"""
    mean = np.mean(x, axis=axis, keepdims=True)
    std = np.std(x, axis=axis, ddof=0)
    std = np.where(std < 1e-12, 1e-12, std)
    return np.mean((x - mean) ** 4, axis=axis) / (std ** 4) - 3.0


def _batch_histogram(
    data: np.ndarray,
    bins: int,
    range_tuple: Tuple[float, float],
    density: bool = True,
) -> np.ndarray:
    """
    批量计算直方图（避免逐样本 for 循环）

    参数
    ----------
    data : np.ndarray, shape (B, N)
    bins : int
        bin 数量
    range_tuple : (min, max)
        直方图范围
    density : bool, default=True
        是否归一化为概率密度

    返回
    -------
    hist : np.ndarray, shape (B, bins)
    """
    B, N = data.shape
    bin_edges = np.linspace(range_tuple[0], range_tuple[1], bins + 1)

    indices = np.digitize(data, bins=bin_edges) - 1
    valid_mask = (indices >= 0) & (indices < bins)
    safe_indices = indices * valid_mask

    hist = np.zeros((B, bins), dtype=np.float64)
    np.add.at(hist, (np.arange(B)[:, None], safe_indices), valid_mask.astype(np.float64))

    if density:
        bin_width = bin_edges[1] - bin_edges[0]
        N_valid = valid_mask.sum(axis=-1, keepdims=True)
        N_valid = np.where(N_valid < 1, 1.0, N_valid.astype(np.float64))
        hist = hist / (N_valid * bin_width)

    return hist


def _count_peaks(hist: np.ndarray, prominence_threshold: float = 0.02) -> np.ndarray:
    """
    统计 ΔPhase 直方图中的显著峰数量

    峰数量直接对应 PSK 的相位态数（或其倍数）：
      BPSK → 约 2 个峰, QPSK → 约 4 个峰, 8PSK → 约 8 个峰, 32PSK → 峰较多或趋于平坦

    使用简单的一维峰值检测：峰 = 比左右邻居都大，且超过阈值。
    支持批量输入。

    参数
    ----------
    hist : np.ndarray, shape (n_bins,) 或 (batch_size, n_bins)
        密度直方图
    prominence_threshold : float, default=0.02
        峰值最小显著度（低于该值的峰值视为噪声）

    返回
    -------
    n_peaks : np.ndarray
        峰数量，shape () 或 (batch_size,)
    """
    if hist.ndim == 1:
        hist = hist[np.newaxis, :]
        single = True
    else:
        single = False

    B, nb = hist.shape
    peak_counts = np.zeros(B, dtype=np.int32)

    for b in range(B):
        h = hist[b]
        # 左右邻居比较：峰必须严格比左右邻居都大
        # 对于内部 bin i (1..nb-2)：h[i] > h[i-1] 且 h[i] > h[i+1]
        left_greater = h[1:-1] > h[:-2]   # shape (nb-2,)
        right_greater = h[1:-1] > h[2:]   # shape (nb-2,)
        above_thresh = h[1:-1] > prominence_threshold
        is_peak_inner = left_greater & right_greater & above_thresh  # (nb-2,)

        # 构建完整 is_peak 数组 (nb,)，初始全 False
        is_peak = np.zeros(nb, dtype=bool)
        is_peak[1:-1] = is_peak_inner

        # 检查 bin 0（环形边界：邻居是 bin 1 和 bin nb-1）
        if h[0] > h[1] and h[0] > h[-1] and h[0] > prominence_threshold:
            is_peak[0] = True

        # 检查 bin nb-1（环形边界：邻居是 bin nb-2 和 bin 0）
        if h[-1] > h[-2] and h[-1] > h[0] and h[-1] > prominence_threshold:
            is_peak[-1] = True

        peak_counts[b] = int(np.sum(is_peak))

    if single:
        return peak_counts[0]
    return peak_counts


def extract_psk_features(X: np.ndarray) -> np.ndarray:
    """
    提取 PSK 专用 ΔPhase 相位差分特征（48 维）

    专为 PSK 子节点（BPSK/QPSK/8PSK/32PSK）设计，利用高分辨率相位差分信息
    提升 8PSK 和 32PSK 的分离性能。

    特征组成：
      A. 高分辨率 ΔPhase 直方图（36 维）
         - 32-bin 直方图：细致刻画 ΔPhase 的分布形态
         - 4 个统计量：mean, std, skewness, kurtosis
      B. ΔPhase 精细统计（12 维）
         - ZCR, 自相关, 方差比, |ΔPhase| 统计, 窄带能量, 翻转检测, 对称性, 峰计数

    参数
    ----------
    X : np.ndarray
        输入 I/Q 信号，shape (2, N) 或 (batch_size, 2, N)

    返回
    -------
    features : np.ndarray
        特征向量，shape (48,) 或 (batch_size, 48)
    """
    is_batch = X.ndim == 3

    # 转换为复基带信号
    z = _to_complex(X)  # shape: (N,) 或 (B, N)

    # 计算相位差分
    delta_phase = _compute_delta_phase(z)  # shape: (N-1,) 或 (B, N-1)

    # =====================================================================
    # A. 高分辨率 ΔPhase 直方图（36 维）
    # =====================================================================

    # A1. 32-bin ΔPhase 直方图（32 维）
    #   PSK 调制每种都有固定的 ΔPhase 集合：
    #     BPSK:   {0, ±π}         → 2 个峰
    #     QPSK:   {0, ±π/2, π}    → 4 个峰
    #     8PSK:   {0, ±π/4, ±π/2, ±3π/4, π} → 8 个峰
    #     32PSK:  32 个等间距角 → 直方图趋于均匀，但细节可区分
    #   32 bins 确保 32PSK 的 11.25° 间隔也能被分辨
    if is_batch:
        hist_32 = _batch_histogram(
            delta_phase, bins=32, range_tuple=(-np.pi, np.pi), density=True
        )  # (B, 32)
    else:
        hist_32, _ = np.histogram(
            delta_phase, bins=32, range=(-np.pi, np.pi), density=True
        )  # (32,)
        hist_32 = hist_32.astype(np.float64)

    # A2. ΔPhase 基本统计量（4 维）
    #   mean: 零均值 → 对称性好；偏均值 → BPSK 的 ±π 翻转引入偏差
    #   std:  BPSK 的 ΔPhase 分布宽（含 ±π），QPSK 较集中
    if is_batch:
        dp_mean = np.mean(delta_phase, axis=-1)
        dp_std = np.std(delta_phase, axis=-1, ddof=0)
        dp_skew = _skewness(delta_phase, axis=-1)
        dp_kurt = _kurtosis(delta_phase, axis=-1)
        stats_a = np.stack([dp_mean, dp_std, dp_skew, dp_kurt], axis=-1)  # (B, 4)
    else:
        dp_mean = np.mean(delta_phase)
        dp_std = np.std(delta_phase, ddof=0)
        dp_skew = _skewness(delta_phase)
        dp_kurt = _kurtosis(delta_phase)
        stats_a = np.array([dp_mean, dp_std, dp_skew, dp_kurt])  # (4,)

    # =====================================================================
    # B. ΔPhase 精细统计（12 维）
    # =====================================================================

    # 为批量/单样本模式准备中间变量
    if is_batch:
        if delta_phase.ndim == 1:
            dp_1d = delta_phase[np.newaxis, :]
        else:
            dp_1d = delta_phase
    else:
        dp_1d = delta_phase[np.newaxis, :]

    B, Ndp = dp_1d.shape

    # B1. ΔPhase 过零率 (Zero Crossing Rate)
    #   BPSK: 相位在 0 和 ±π 之间跳转，ZCR 低（连续跨 0 少）
    #   32PSK: 频繁的小角度跳变，ZCR 高
    #   物理意义：ΔPhase 序列正负交替的速率，反映相位状态切换频率
    signs = np.sign(dp_1d)
    zcr = np.mean(np.abs(signs[:, 1:] - signs[:, :-1]) > 0.5, axis=-1)  # (B,)

    # B2. ΔPhase 一阶自相关系数 (lag-1 autocorrelation)
    #   BPSK: 翻转模式 (π, 0, π, ...) 的 ΔPhase 序列负相关性强
    #   高阶 PSK: 相邻 ΔPhase 趋于独立，相关性弱
    dp_centered = dp_1d - np.mean(dp_1d, axis=-1, keepdims=True)
    dp_var = np.var(dp_centered, axis=-1, ddof=1)
    # 避免除零
    dp_var_safe = np.where(dp_var < 1e-12, 1e-12, dp_var)
    autocorr_lag1 = np.mean(
        dp_centered[:, :-1] * dp_centered[:, 1:], axis=-1
    ) / dp_var_safe  # (B,)

    # B3. 相位差分方差比 var(Δ²φ) / var(Δφ)
    #   Δ²φ = 二阶差分，反映相位变化的"平滑度"
    #   8PSK 的 ΔPhase 间隔约 45°，二阶差分呈现规律性，方差比高
    #   32PSK 的 ΔPhase 间隔仅 11.25°，二阶差分小，方差比低
    delta2 = dp_1d[:, 2:] - dp_1d[:, 1:-1]  # 二阶差分
    var_dp = np.var(dp_1d, axis=-1, ddof=0)
    var_d2 = np.var(delta2, axis=-1, ddof=0)
    var_dp_safe = np.where(var_dp < 1e-12, 1e-12, var_dp)
    var_ratio = var_d2 / var_dp_safe  # (B,)

    # B4. |ΔPhase| 统计量（2 维）
    #   BPSK: |ΔPhase| 集中在 0 和 π → 均值偏 π/2
    #   QPSK: |ΔPhase| 集中在 0, π/2, π → 均值约 π/4
    #   8PSK: |ΔPhase| 集中在 0, π/4, π/2, 3π/4, π → 均值约 π/5
    #   32PSK: |ΔPhase| 近似均匀 → 均值接近 π/2
    abs_dp = np.abs(dp_1d)
    abs_mean = np.mean(abs_dp, axis=-1)  # (B,)
    abs_std = np.std(abs_dp, axis=-1, ddof=0)  # (B,)

    # B5. ΔPhase 在 [-π/4, π/4] 窄区间内的能量占比
    #   BPSK: 有部分 ΔPhase 在 0 附近 → 占比适中
    #   QPSK: 有 ±π/2 跳变，0 附近的 ΔPhase 占比降低
    #   32PSK: 小角度跳变占主导 → 在 [-π/4, π/4] 的占比高
    narrow_mask = (dp_1d >= -np.pi / 4.0) & (dp_1d <= np.pi / 4.0)
    narrow_energy_ratio = np.mean(narrow_mask.astype(np.float64), axis=-1)  # (B,)

    # B6. 翻转检测：|ΔPhase| > 3π/4 的占比
    #   BPSK: ±π 翻转频繁 → 该比例高
    #   8PSK: ±3π/4 是可能的 ΔPhase（规律翻转）→ 比例中等
    #   32PSK: ±π 翻转极少 → 比例极低
    flip_mask = abs_dp > (3.0 * np.pi / 4.0)
    flip_ratio = np.mean(flip_mask.astype(np.float64), axis=-1)  # (B,)

    # B7. ΔPhase > 0 的占比（对称性指标）
    #   BPSK: 正负对称（0 的 ±π 翻转各半）→ 比例约 0.5
    #   QPSK: 对称性最好 → 约 0.5
    #   8PSK/32PSK: 也应接近 0.5
    #   偏离 0.5 → 可能存在 DC 偏移或非对称相位噪声
    pos_ratio = np.mean((dp_1d > 0).astype(np.float64), axis=-1)  # (B,)

    # B8. ΔPhase 直方图中的显著峰数量（峰值检测）
    #   BPSK → 约 2 峰, QPSK → 约 4 峰, 8PSK → 约 8 峰
    #   32PSK → 直方图较平坦，峰数要么很多要么检测不到
    #   这是区分 PSK 阶数的强特征
    n_peaks = _count_peaks(hist_32 if is_batch or hist_32.ndim == 2 else hist_32[np.newaxis, :])

    # 组合 B 部分（12 维）
    fine_features_list = [
        zcr,           # (B,)  — ZCR
        autocorr_lag1, # (B,)  — 自相关
        var_ratio,     # (B,)  — 方差比
        abs_mean,      # (B,)  — |ΔPhase| 均值
        abs_std,       # (B,)  — |ΔPhase| 标准差
        narrow_energy_ratio,  # (B,) — 窄区间能量占比
        flip_ratio,    # (B,)  — 翻转检测
        pos_ratio,     # (B,)  — 对称性
        n_peaks,       # (B,) or scalar — 峰数量
    ]

    # 根据模式组装最终输出
    if is_batch:
        # 额外 3 个统计量补齐到 12 维：
        # 我们只定义了 9 个，但需求写了 12 维。补充 3 个高阶统计量：
        # 补充 1: ΔPhase 绝对中位差 (MAD) — 鲁棒离散度度量
        dp_median = np.median(dp_1d, axis=-1)
        mad = np.median(np.abs(dp_1d - dp_median[:, np.newaxis]), axis=-1)
        # 补充 2: ΔPhase 的 95 百分位数宽度的倒数 — 反映分布集中度
        p95 = np.percentile(np.abs(dp_1d), 95, axis=-1)
        # 补充 3: 中值与均值之差 — 反映分布对称性偏差
        mean_median_diff = np.abs(dp_mean - dp_median)

        extra_stats = np.stack([mad, 1.0 / (p95 + 1e-12), mean_median_diff], axis=-1)

        fine_stats = np.stack(fine_features_list, axis=-1)  # (B, 9)
        fine_stats = np.concatenate([fine_stats, extra_stats], axis=-1)  # (B, 12)

        # 拼接 A + B
        features = np.concatenate([hist_32, stats_a, fine_stats], axis=-1)  # (B, 32+4+12=48)
    else:
        # 单样本模式
        # 补充 3 个统计量
        dp_median = np.median(dp_1d[0])
        mad = np.median(np.abs(dp_1d[0] - dp_median))
        p95 = np.percentile(np.abs(dp_1d[0]), 95)
        mean_median_diff = dp_mean - dp_median

        # 先构建 9 个标量
        fine_scalars = [
            float(zcr[0]),
            float(autocorr_lag1[0]),
            float(var_ratio[0]),
            float(abs_mean[0]),
            float(abs_std[0]),
            float(narrow_energy_ratio[0]),
            float(flip_ratio[0]),
            float(pos_ratio[0]),
            float(n_peaks) if np.ndim(n_peaks) == 0 else float(n_peaks[0]),
        ]

        # 将 hist_32 转为 1D
        if hist_32.ndim == 2:
            h32_1d = hist_32[0]
        else:
            h32_1d = hist_32

        features = np.concatenate([
            h32_1d,
            stats_a,
            np.array(fine_scalars + [float(mad), float(1.0 / (p95 + 1e-12)), float(mean_median_diff)]),
        ])  # (48,)

    # 处理 NaN/Inf
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

    return features


def get_feature_dim() -> int:
    """
    返回 PSK 特征向量的维度

    返回
    -------
    dim : int
        特征维度，固定为 48
    """
    return 48
