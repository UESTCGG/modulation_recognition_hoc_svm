"""
Ring-wise Phase & Angular Occupancy 特征 (Method 2 + 3)

Method 2 - Angular Occupancy（角占据数）
  对每个 burst:
    1. 分出内环/外环
    2. 分别统计各环上显著的角度簇数量
    输出: inner_clusters, outer_clusters (2维)

Method 3 - Ring-wise Phase Histogram（环条件相位直方图）
  对每个 burst:
    1. 分出内环/外环
    2. 分别计算 P(θ|inner) 和 P(θ|outer) 各 16 bin
    输出: 32 维

Method 3+2 融合:
  34 维: inner_phase_hist(16) + outer_phase_hist(16) + inner_clusters + outer_clusters
"""

import numpy as np
from collections import Counter

# ─── 特征名称 ───
RINGWISE_PHASE_FEATURE_NAMES = (
    [f'inner_phase_hist_bin{i:02d}' for i in range(16)] +
    [f'outer_phase_hist_bin{i:02d}' for i in range(16)] +
    ['inner_angular_clusters', 'outer_angular_clusters']
)


def _split_rings(z):
    """
    用中位数分割法将传入的复数信号分为内环/外环。
    
    Parameters
    ----------
    z : np.ndarray, shape (B, N)
        复数 IQ 信号

    Returns
    -------
    delta_phase : np.ndarray, (B, N-1)
    is_inner : np.ndarray, (B, N-1) bool
    is_outer : np.ndarray, (B, N-1) bool
    """
    B, N = z.shape
    amplitude = np.abs(z)
    
    # 归一化
    amp_max = np.max(amplitude, axis=-1, keepdims=True)
    amp_max = np.where(amp_max < 1e-12, 1.0, amp_max)
    amp_norm = amplitude / amp_max
    
    # ΔPhase
    delta_phase = np.angle(z[:, 1:] * np.conj(z[:, :-1]))  # (B, N-1)
    amp_aligned = amp_norm[:, :-1]  # (B, N-1)
    
    # 中位数分割
    median_val = np.median(amp_norm, axis=1, keepdims=True)
    is_inner = amp_aligned <= median_val
    is_outer = ~is_inner
    
    return delta_phase, is_inner, is_outer, amp_aligned


def _count_angular_clusters(angles):
    """
    统计一个环上的显著角度簇数量。
    
    方法：将角度投影到 [-π, π)，计算 32-bin 直方图，
    用滑动窗口找峰，返回显著峰的数量。
    
    Parameters
    ----------
    angles : np.ndarray, shape (B, N) 含 NaN（无效位置）
    
    Returns
    -------
    n_clusters : np.ndarray, shape (B,)
    """
    B, N = angles.shape
    NBINS = 32
    bin_edges = np.linspace(-np.pi, np.pi, NBINS + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    
    n_clusters = np.zeros(B, dtype=np.float64)
    
    for b in range(B):
        valid = angles[b, ~np.isnan(angles[b])]
        if len(valid) < 5:
            n_clusters[b] = 0
            continue
        
        # 直方图
        hist, _ = np.histogram(valid, bins=NBINS, range=(-np.pi, np.pi), density=False)
        
        # 滑动窗口找峰
        peaks = []
        for i in range(1, NBINS - 1):
            if hist[i] > hist[i-1] and hist[i] > hist[i+1]:
                peaks.append(i)
        
        if not peaks:
            n_clusters[b] = 0
            continue
        
        # 筛选显著峰（> 最大值的 30%）
        max_count = np.max(hist)
        significant = [p for p in peaks if hist[p] > max_count * 0.3]
        
        # 合并相邻峰（直方图分辨率高时可能一个簇占 2-3 个 bin）
        if len(significant) > 1:
            significant.sort()
            merged = [significant[0]]
            for p in significant[1:]:
                if p - merged[-1] > 2:  # 间隔 > 2 bin 才算不同簇
                    merged.append(p)
            n_clusters[b] = float(len(merged))
        elif len(significant) == 1:
            n_clusters[b] = 1.0
        else:
            n_clusters[b] = 0.0
    
    return n_clusters


def extract_ringwise_phase_features(X, method='m3'):
    """
    提取环条件相位特征。

    Parameters
    ----------
    X : np.ndarray, shape (2, N) 或 (n_samples, 2, N)
    method : str
        'm3' — Method 3 only: 32 维 (inner+outer phase hist)
        'm2' — Method 2 only: 2 维 (inner+outer angular clusters)
        'all' — 融合: 34 维

    Returns
    -------
    features : np.ndarray
    """
    if X.ndim not in (2, 3):
        raise ValueError(f"Unsupported ndim={X.ndim}")
    
    is_batch = X.ndim == 3
    
    if is_batch:
        z = X[:, 0, :] + 1j * X[:, 1, :]
    else:
        z = X[0] + 1j * X[1]
        z = z.reshape(1, -1)
        was_single = True
    
    B, N = z.shape
    delta_phase, is_inner, is_outer, _ = _split_rings(z)
    
    # ── 环条件相位直方图 (Method 3) ──
    def _masked_hist(data, mask):
        hist = np.zeros((B, 16), dtype=np.float64)
        for b in range(B):
            valid = data[b, mask[b]]
            if len(valid) == 0:
                continue
            h, _ = np.histogram(valid, bins=16, range=(-np.pi, np.pi), density=True)
            hist[b] = h
        return hist
    
    inner_hist = _masked_hist(delta_phase, is_inner)
    outer_hist = _masked_hist(delta_phase, is_outer)
    
    # ── 角占据数 (Method 2) ──
    inner_phase_masked = np.full_like(delta_phase, np.nan)
    outer_phase_masked = np.full_like(delta_phase, np.nan)
    inner_phase_masked[is_inner] = delta_phase[is_inner]
    outer_phase_masked[is_outer] = delta_phase[is_outer]
    
    inner_clusters = _count_angular_clusters(inner_phase_masked)
    outer_clusters = _count_angular_clusters(outer_phase_masked)
    
    # ── 拼装 ──
    if method == 'm2':
        features = np.column_stack([inner_clusters, outer_clusters])
    elif method == 'm3':
        features = np.concatenate([inner_hist, outer_hist], axis=1)
    else:  # 'all'
        features = np.concatenate([
            inner_hist, outer_hist,
            inner_clusters.reshape(-1, 1),
            outer_clusters.reshape(-1, 1),
        ], axis=1)
    
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    
    if not is_batch:
        features = features[0]
    
    return features
