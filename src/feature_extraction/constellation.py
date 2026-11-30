"""
星座图特征提取模块

从 IQ 信号中提取星座图相关特征：
  - 幅度直方图（20 维）
  - 相位分布（16 维）
  - 幅度统计量（4 维：均值、方差、偏度、峰度）
  - 相位统计量（2 维：循环均值、循环方差）
总维数：42 维

纯 NumPy 实现，函数签名与 hoc.py 保持一致。
"""

import numpy as np


def extract_constellation_features(
    X: np.ndarray,
    amplitude_bins: int = 20,
    phase_bins: int = 16,
) -> np.ndarray:
    """
    从 IQ 信号中提取星座图特征

    Parameters:
    X: (n_samples, 2, N) 或 (2, N)
    amplitude_bins: 幅度直方图 bin 数
    phase_bins: 相位直方图 bin 数

    Returns:
    features: (n_samples, total_dim) 或 (total_dim,)
    """
    is_batch = X.ndim == 3

    # 转换为复数信号
    if is_batch:
        z = X[:, 0, :] + 1j * X[:, 1, :]
    else:
        z = X[0] + 1j * X[1]

    # 计算幅度和ΔPhase（相位差分，消除初始相位偏移）
    amplitude = np.abs(z)
    # ΔPhase = angle(z[n] * conj(z[n-1]))，对相位旋转不变
    if is_batch:
        delta_phase = np.angle(z[:, 1:] * np.conj(z[:, :-1]))  # (B, N-1)
    else:
        delta_phase = np.angle(z[1:] * np.conj(z[:-1]))  # (N-1,)

    # 幅度归一化到 [0, 1]（每样本独立归一化，确保直方图 bin 边界一致）
    if is_batch:
        amp_max = np.max(amplitude, axis=-1, keepdims=True)
        amp_max = np.where(amp_max < 1e-12, 1.0, amp_max)
        amplitude = amplitude / amp_max
    else:
        amp_max = np.max(amplitude)
        if amp_max > 1e-12:
            amplitude = amplitude / amp_max

    # ============ 1. 幅度直方图（固定范围 [0, 1]）============
    if is_batch:
        amp_hist = _batch_histogram(amplitude, bins=amplitude_bins, range=(0.0, 1.0), density=True)
    else:
        amp_hist, _ = np.histogram(
            amplitude, bins=amplitude_bins, range=(0.0, 1.0), density=True
        )

    # ============ 2. ΔPhase 分布（相位差分直方图，对初始相位旋转不变）============
    if is_batch:
        phase_hist = _batch_histogram(
            delta_phase, bins=phase_bins, range=(-np.pi, np.pi), density=True
        )
    else:
        phase_hist, _ = np.histogram(
            delta_phase, bins=phase_bins, range=(-np.pi, np.pi), density=True
        )

    # ============ 3. 幅度统计量（4 维） ============
    if is_batch:
        amp_mean = np.mean(amplitude, axis=-1)
        amp_var = np.var(amplitude, axis=-1)
        amp_skew = _skewness(amplitude, axis=-1)
        amp_kurt = _kurtosis(amplitude, axis=-1)
        amp_stats = np.stack([amp_mean, amp_var, amp_skew, amp_kurt], axis=-1)
    else:
        amp_mean = np.mean(amplitude)
        amp_var = np.var(amplitude)
        amp_skew = _skewness(amplitude)
        amp_kurt = _kurtosis(amplitude)
        amp_stats = np.array([amp_mean, amp_var, amp_skew, amp_kurt])

    # ============ 4. ΔPhase 统计量（2 维，用相位差分代替绝对相位）============
    if is_batch:
        circ_mean = _circular_mean(delta_phase, axis=-1)
        circ_var = _circular_variance(delta_phase, axis=-1)
        phase_stats = np.stack([circ_mean, circ_var], axis=-1)
    else:
        circ_mean = _circular_mean(delta_phase)
        circ_var = _circular_variance(delta_phase)
        phase_stats = np.array([circ_mean, circ_var])

    # ============ 拼接全部特征 ============
    if is_batch:
        features = np.concatenate(
            [amp_hist, phase_hist, amp_stats, phase_stats], axis=-1
        )
    else:
        features = np.concatenate(
            [amp_hist, phase_hist, amp_stats, phase_stats]
        )

    # 处理 NaN/Inf
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

    return features


def _batch_histogram(
    data: np.ndarray,
    bins: int,
    range: tuple = None,
    density: bool = True,
) -> np.ndarray:
    """
    批量计算直方图（避免逐样本 for 循环）

    Parameters:
    data: (B, N)
    bins: bin 数量
    range: (min, max) 或 None（自动确定全局范围）
    density: 是否归一化为概率密度

    Returns:
    hist: (B, bins)
    """
    if range is None:
        min_val = np.min(data)
        max_val = np.max(data)
        range = (float(min_val), float(max_val))

    B, N = data.shape
    bin_edges = np.linspace(range[0], range[1], bins + 1)

    # 使用 digitize 批量分配 bin
    indices = np.digitize(data, bins=bin_edges) - 1

    # 标记范围内的索引（与 np.histogram(range=...) 一致，排除越界值）
    valid_mask = (indices >= 0) & (indices < bins)

    # 将越界索引设为 0（后面通过 valid_mask 排除计数）
    safe_indices = indices * valid_mask

    # 向量化直方图计数（只计有效值）
    hist = np.zeros((B, bins), dtype=np.float64)
    np.add.at(hist, (np.arange(B)[:, None], safe_indices), valid_mask.astype(np.float64))

    if density:
        # 与 np.histogram(density=True) 保持一致：
        #   除以范围内样本数 N_valid，再除以 bin_width
        bin_width = bin_edges[1] - bin_edges[0]
        N_valid = valid_mask.sum(axis=-1, keepdims=True)
        N_valid = np.where(N_valid < 1, 1.0, N_valid.astype(np.float64))
        hist = hist / (N_valid * bin_width)

    return hist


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


def _circular_mean(phase: np.ndarray, axis: int = -1) -> np.ndarray:
    """计算循环均值（circular mean）

    将相位视为单位圆上的角度，求方向向量平均后的角度。
    """
    sin_sum = np.sum(np.sin(phase), axis=axis)
    cos_sum = np.sum(np.cos(phase), axis=axis)
    return np.arctan2(sin_sum, cos_sum)


def _circular_variance(phase: np.ndarray, axis: int = -1) -> np.ndarray:
    """计算循环方差（circular variance）

    范围 [0, 1]：
      - 0 = 所有角度相同（完全集中）
      - 1 = 角度均匀分布（完全分散）
    """
    sin_sum = np.sum(np.sin(phase), axis=axis)
    cos_sum = np.sum(np.cos(phase), axis=axis)
    n = phase.shape[axis]
    R = np.sqrt(sin_sum ** 2 + cos_sum ** 2) / n
    return 1.0 - R


def get_feature_dim(amplitude_bins: int = 20, phase_bins: int = 16) -> int:
    """
    返回星座图特征向量的维度

    Parameters:
    amplitude_bins: 幅度直方图 bin 数
    phase_bins: 相位直方图 bin 数

    Returns:
    dim: 特征维度
    """
    return amplitude_bins + phase_bins + 4 + 2
