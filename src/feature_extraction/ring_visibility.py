"""
Ring Visibility Features (几何环结构特征)

从 IQ 信号中提取几何环结构特征，用于区分 16APSK（双层环调制）与 PSK（单层环调制）。

提取的特征（共 6 维）：
  1. rv_kmeans_r2_div_r1    — 幅度中位数分割后外环中心半径 / 内环中心半径
  2. rv_cluster_ratio        — 外环点数 / 内环点数
  3. rv_inter_ring_dist_norm — 归一化环间距 (r2-r1)/(r2+r1)
  4. rv_valley_depth         — 幅度直方图峰间谷深
  5. rv_peak2_div_peak1      — 幅度直方图第二峰高 / 第一峰高
  6. rv_n_peaks              — 幅度直方图显著峰数量

纯 NumPy 实现，支持 batch 向量化处理。
"""

import numpy as np

# ─── 特征名称（全局列表，用于外部引用）───
RING_VISIBILITY_FEATURE_NAMES = [
    'rv_kmeans_r2_div_r1',
    'rv_cluster_ratio',
    'rv_inter_ring_dist_norm',
    'rv_valley_depth',
    'rv_peak2_div_peak1',
    'rv_n_peaks',
]


def _to_complex(X):
    """将 I/Q 信号转换为复数信号 (2, N) -> (N,) 或 (B, 2, N) -> (B, N)"""
    if X.ndim == 2:
        return X[0] + 1j * X[1]
    elif X.ndim == 3:
        return X[:, 0, :] + 1j * X[:, 1, :]
    else:
        raise ValueError(f"Unsupported ndim={X.ndim}; expected 2 or 3")


def _find_peaks_simple(hist):
    """
    滑动窗口找峰：中间高于两侧即为峰值点。
    返回所有峰值的索引列表（按高度降序排列）。
    """
    n = len(hist)
    peaks = []
    for i in range(1, n - 1):
        if hist[i] > hist[i - 1] and hist[i] > hist[i + 1]:
            peaks.append(i)
    peaks.sort(key=lambda idx: hist[idx], reverse=True)
    return peaks


def _batch_histogram(data, bins, range_vals):
    """批量直方图： (B, N) -> (B, bins)"""
    B, N = data.shape
    bin_edges = np.linspace(range_vals[0], range_vals[1], bins + 1)
    indices = np.digitize(data, bins=bin_edges) - 1
    valid = (indices >= 0) & (indices < bins)
    safe = indices * valid
    hist = np.zeros((B, bins), dtype=np.float64)
    np.add.at(hist, (np.arange(B)[:, None], safe), valid.astype(np.float64))
    bin_width = bin_edges[1] - bin_edges[0]
    N_valid = valid.sum(axis=-1, keepdims=True)
    N_valid = np.where(N_valid < 1, 1.0, N_valid.astype(np.float64))
    hist = hist / (N_valid * bin_width)
    return hist


def _batch_valley_depth_all(histograms):
    """
    对一批 20-bin 直方图同时计算:
      4. rv_valley_depth
      5. rv_peak2_div_peak1
      6. rv_n_peaks

    Parameters
    ----------
    histograms : np.ndarray, shape (B, bins)

    Returns
    -------
    valley_depths : (B,)
    peak2_div_peak1 : (B,)
    n_peaks_arr : (B,)
    """
    B, bins = histograms.shape
    eps = 1e-12

    # 找每个直方图的局部峰值（滑动窗口）
    left = histograms[:, :-2]   # (B, bins-2)
    mid = histograms[:, 1:-1]   # (B, bins-2)
    right = histograms[:, 2:]   # (B, bins-2)
    is_peak = (mid > left) & (mid > right)  # (B, bins-2)
    # 补首尾（idx 0 和 idx bins-1 不能是峰，因为没有两边）
    is_peak_padded = np.zeros((B, bins), dtype=bool)
    is_peak_padded[:, 1:-1] = is_peak

    # 每行最大值
    max_vals = np.max(histograms, axis=1, keepdims=True)  # (B, 1)
    max_vals = np.where(max_vals < eps, 1.0, max_vals)

    # 筛选显著峰（> 20% of max）
    significant = is_peak_padded & (histograms > max_vals * 0.2)

    # 计数 n_peaks（截断到 3）
    n_peaks_arr = np.minimum(significant.sum(axis=1), 3).astype(np.float64)

    # 批量找前两个峰
    valley_depths = np.zeros(B, dtype=np.float64)
    peak2_div_p1 = np.zeros(B, dtype=np.float64)

    for i in range(B):
        peak_idxs = np.where(significant[i])[0]
        n_p = len(peak_idxs)
        if n_p >= 2:
            # 按高度排序取前二
            heights = histograms[i, peak_idxs]
            order = np.argsort(heights)[::-1]
            p1_idx, p2_idx = peak_idxs[order[0]], peak_idxs[order[1]]
            lo = min(p1_idx, p2_idx)
            hi = max(p1_idx, p2_idx)
            valley_min = np.min(histograms[i, lo:hi + 1])
            p1_val = histograms[i, p1_idx]
            p2_val = histograms[i, p2_idx]
            lower_val = min(p1_val, p2_val)
            higher_val = max(p1_val, p2_val)
            valley_depths[i] = (lower_val - valley_min) / (higher_val + eps)
            peak2_div_p1[i] = p2_val / (p1_val + eps)

    return valley_depths, peak2_div_p1, n_peaks_arr


def extract_ring_visibility_features(X):
    """
    从 IQ 信号中提取几何环结构特征（全向量化实现）。

    使用中位数分割法代替逐样本 KMeans，支持全 batch 向量化。

    参数
    ----------
    X : np.ndarray
        Shape (2, N) 或 (n_samples, 2, N)

    返回
    -------
    features : np.ndarray
        Shape (6,) 或 (n_samples, 6)
    """
    if X.ndim not in (2, 3):
        raise ValueError(f"Unsupported ndim={X.ndim}; expected 2 or 3")

    z = _to_complex(X)  # (N,) or (B, N)
    is_batch = X.ndim == 3

    # ── 幅度 & 归一化 ──
    amplitude = np.abs(z)  # (N,) or (B, N)

    if is_batch:
        amp_max = np.max(amplitude, axis=-1, keepdims=True)
        amp_max = np.where(amp_max < 1e-12, 1.0, amp_max)
        amp_norm = amplitude / amp_max  # (B, N)
    else:
        amp_max = np.max(amplitude)
        amp_norm = amplitude / amp_max if amp_max > 1e-12 else amplitude
        amp_norm = amp_norm.reshape(1, -1)
        was_single = True

    eps = 1e-12
    B, N = amp_norm.shape

    # ═══════════════════════════════════════════════════
    # Feat 1-3: 中位数分割法（向量化）
    #    对每行，按中位数阈值分成 inner/outer 两组，
    #    用组均值作为聚类中心
    # ═══════════════════════════════════════════════════
    # 每行排序
    sorted_amp = np.sort(amp_norm, axis=1)  # (B, N)
    # 中位数作为阈值
    median_val = np.median(amp_norm, axis=1, keepdims=True)  # (B, 1)

    # 低于等于中位数 → inner, 高于中位数 → outer
    is_inner = amp_norm <= median_val  # (B, N)
    is_outer = ~is_inner

    inner_counts = is_inner.sum(axis=1).astype(np.float64)  # (B,)
    outer_counts = is_outer.sum(axis=1).astype(np.float64)

    # 组均值（向量化）
    inner_sums = np.sum(amp_norm * is_inner, axis=1)  # (B,)
    outer_sums = np.sum(amp_norm * is_outer, axis=1)

    inner_means = inner_sums / np.maximum(inner_counts, eps)
    outer_means = outer_sums / np.maximum(outer_counts, eps)

    # 处理全零/无方差情况 → 单环
    amp_var = np.var(amp_norm, axis=1)  # (B,)
    low_var = amp_var < eps
    inner_means = np.where(low_var, np.mean(amp_norm, axis=1), inner_means)
    outer_means = np.where(low_var, inner_means, outer_means)
    outer_counts = np.where(low_var, 0.0, outer_counts)

    # Feat 1: r2_div_r1
    r2_div_r1 = np.where(
        (outer_counts > 0) & (inner_means > eps),
        outer_means / inner_means,
        1.0,
    )

    # Feat 2: cluster_ratio
    cluster_ratio = outer_counts / np.maximum(inner_counts, eps)

    # Feat 3: inter_ring_dist_norm
    inter_ring_dist = (outer_means - inner_means) / (outer_means + inner_means + eps)

    # ═══════════════════════════════════════════════════
    # Feat 4-6: 幅度直方图分析（向量化 batch 直方图）
    # ═══════════════════════════════════════════════════
    NBINS = 20
    histograms = _batch_histogram(amp_norm, bins=NBINS, range_vals=(0.0, 1.0))  # (B, 20)

    valley_depths, peak2_div_p1, n_peaks_arr = _batch_valley_depth_all(histograms)

    # ═══════════════════════════════════════════════════
    # 拼装
    # ═══════════════════════════════════════════════════
    features = np.column_stack([
        r2_div_r1,
        cluster_ratio,
        inter_ring_dist,
        valley_depths,
        peak2_div_p1,
        n_peaks_arr,
    ])  # (B, 6)

    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

    if not is_batch:
        features = features[0]  # (6,)

    return features
