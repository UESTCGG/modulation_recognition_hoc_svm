"""
瞬时特征提取模块

从 IQ 信号中提取瞬时域特征：
  - 峰均比 PAPR（1 维）
  - 零中心归一化瞬时幅度标准差 σ_aa（1 维）
  - 瞬时幅度偏度/峰度（2 维）
  - 瞬时频率统计（4 维：均值、标准差、偏度、峰度）
  - ΔPhase 标准差 σ_dp（1 维，替代原始瞬时相位标准差）
  - ΔPhase 均值 phase_mean（1 维，替代原始瞬时相位均值）
  注：ΔPhase = φ(n) - φ(n-1)，对初始相位旋转不变

总维数：10 维

纯 NumPy 实现，函数签名与 constellation.py 保持一致。
"""

import numpy as np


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


def extract_instantaneous_features(X: np.ndarray) -> np.ndarray:
    """
    从 IQ 信号中提取瞬时特征

    Parameters:
    X: (n_samples, 2, N) 或 (2, N) IQ 信号

    Returns:
    features: (n_samples, ~10) 或 (~10,) 特征向量
    """
    is_batch = X.ndim == 3

    # 转换为复数信号
    if is_batch:
        z = X[:, 0, :] + 1j * X[:, 1, :]  # (B, N)
        N = z.shape[1]
    else:
        z = X[0] + 1j * X[1]  # (N,)
        N = z.shape[0]

    # 计算幅度
    amplitude = np.abs(z)  # (B, N) 或 (N,)

    # 计算功率
    power = amplitude ** 2  # (B, N) 或 (N,)

    # ============ 1. 峰均比 PAPR（1 维） ============
    if is_batch:
        peak_power = np.max(power, axis=-1)  # (B,)
        mean_power = np.mean(power, axis=-1)  # (B,)
    else:
        peak_power = np.max(power)
        mean_power = np.mean(power)

    mean_power = np.where(mean_power < 1e-12, 1e-12, mean_power)
    papr = peak_power / mean_power

    # ============ 2. 零中心归一化瞬时幅度标准差 σ_aa（1 维） ============
    # a_n = amplitude / mean(amplitude) - 1
    if is_batch:
        amp_mean = np.mean(amplitude, axis=-1, keepdims=True)
    else:
        amp_mean = np.mean(amplitude)

    amp_mean = np.where(amp_mean < 1e-12, 1e-12, amp_mean)
    a_n = amplitude / amp_mean - 1.0

    # σ_aa = std(a_n)
    if is_batch:
        sigma_aa = np.std(a_n, axis=-1, ddof=0)
    else:
        sigma_aa = np.std(a_n)

    # ============ 3. 瞬时幅度偏度/峰度（2 维） ============
    if is_batch:
        amp_skew = _skewness(amplitude, axis=-1)
        amp_kurt = _kurtosis(amplitude, axis=-1)
    else:
        amp_skew = _skewness(amplitude)
        amp_kurt = _kurtosis(amplitude)

    # ============ 4. 瞬时频率统计（4 维） ============
    # 瞬时频率：f[n] = angle(z[n] * conj(z[n-1]))
    # 相当于相位差分
    if is_batch:
        inst_freq = np.angle(z[:, 1:] * np.conj(z[:, :-1]))  # (B, N-1)
    else:
        inst_freq = np.angle(z[1:] * np.conj(z[:-1]))  # (N-1,)

    # 去均值
    if is_batch:
        freq_mean_val = np.mean(inst_freq, axis=-1, keepdims=True)
    else:
        freq_mean_val = np.mean(inst_freq)

    inst_freq_centered = inst_freq - freq_mean_val

    # 统计量
    if is_batch:
        ifreq_mean = np.mean(inst_freq_centered, axis=-1)
        ifreq_std = np.std(inst_freq_centered, axis=-1, ddof=0)
        ifreq_skew = _skewness(inst_freq_centered, axis=-1)
        ifreq_kurt = _kurtosis(inst_freq_centered, axis=-1)
    else:
        ifreq_mean = np.mean(inst_freq_centered)
        ifreq_std = np.std(inst_freq_centered)
        ifreq_skew = _skewness(inst_freq_centered)
        ifreq_kurt = _kurtosis(inst_freq_centered)

    # ============ 5. ΔPhase 统计量（2 维，替代原始绝对相位）============
    # ΔPhase = angle(z[n] * conj(z[n-1]))，对初始相位旋转不变
    # 用幅度阈值屏蔽低信噪比样本
    if is_batch:
        delta_phase = np.angle(z[:, 1:] * np.conj(z[:, :-1]))  # (B, N-1)
        amp_max = np.max(amplitude, axis=-1, keepdims=True)
    else:
        delta_phase = np.angle(z[1:] * np.conj(z[:-1]))  # (N-1,)
        amp_max = np.max(amplitude)

    amp_max = np.where(amp_max < 1e-12, 1.0, amp_max)
    threshold = 0.1

    if is_batch:
        # mask 对齐到 ΔPhase（用 amplitude[:, 1:] 匹配 delta_phase 索引 n）
        mask = amplitude[:, 1:] > threshold * amp_max
        phase_mean_list = []
        sigma_dp_list = []
        for i in range(mask.shape[0]):
            valid_dp = delta_phase[i, mask[i]]
            if len(valid_dp) > 1:
                phase_mean_list.append(np.mean(valid_dp))
                sigma_dp_list.append(np.std(valid_dp, ddof=0))
            else:
                phase_mean_list.append(0.0)
                sigma_dp_list.append(0.0)
        phase_mean = np.array(phase_mean_list)
        sigma_dp = np.array(sigma_dp_list)
    else:
        mask = amplitude[1:] > threshold * amp_max
        valid_dp = delta_phase[mask]
        if len(valid_dp) > 1:
            phase_mean = np.array(np.mean(valid_dp))
            sigma_dp = np.array(np.std(valid_dp, ddof=0))
        else:
            phase_mean = np.array(0.0)
            sigma_dp = np.array(0.0)

    # ============ 拼接全部特征 ============
    if is_batch:
        features = np.stack([
            papr,
            sigma_aa,
            amp_skew,
            amp_kurt,
            ifreq_mean,
            ifreq_std,
            ifreq_skew,
            ifreq_kurt,
            sigma_dp,
            phase_mean,
        ], axis=-1)
    else:
        features = np.array([
            papr,
            sigma_aa,
            amp_skew,
            amp_kurt,
            ifreq_mean,
            ifreq_std,
            ifreq_skew,
            ifreq_kurt,
            sigma_dp,
            phase_mean,
        ])

    # 处理 NaN/Inf
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

    return features


def extract_instantaneous_fine_features(X: np.ndarray) -> np.ndarray:
    """
    提取瞬时精细特征，用于区分 AM-DSB 与 WBFM

    特征（4维）：
    - 瞬时频率过零率（ZCR）：AM 的 ifreq 是噪声抖动 → 过零率高；WBFM 的 ifreq 是系统性摆动 → 过零率低
    - 相位差分方差比 var(D²φ) / var(Dφ)：AM 的二阶差分近似白噪声 → 比值≈1；WBFM 有规律 → 比值偏离1
    - 瞬时频率一阶自相关系数：AM 的 ifreq≈白噪声 → 自相关≈0；WBFM 有记忆 → 自相关>0
    - 瞬时频率方差（未去均值）：从原始 inst_freq 计算，而非去均值后的 ifreq_centered

    Parameters:
    X: (n_samples, 2, N) 或 (2, N) IQ 信号

    Returns:
    features: (n_samples, 4) 或 (4,) 特征向量
    """
    is_batch = X.ndim == 3

    # 转换为复数信号
    if is_batch:
        z = X[:, 0, :] + 1j * X[:, 1, :]  # (B, N)
    else:
        z = X[0] + 1j * X[1]  # (N,)

    # ============ 瞬时频率过零率 ============
    # 瞬时频率：f[n] = angle(z[n] * conj(z[n-1]))
    if is_batch:
        inst_freq = np.angle(z[:, 1:] * np.conj(z[:, :-1]))  # (B, N-1)
    else:
        inst_freq = np.angle(z[1:] * np.conj(z[:-1]))  # (N-1,)

    # 去均值（centered IF）
    if is_batch:
        freq_mean = np.mean(inst_freq, axis=-1, keepdims=True)
        ifreq_centered = inst_freq - freq_mean  # (B, N-1)
    else:
        freq_mean = np.mean(inst_freq)
        ifreq_centered = inst_freq - freq_mean  # (N-1,)

    # 过零率
    if is_batch:
        zero_crossings = np.sum(
            (ifreq_centered[:, :-1] * ifreq_centered[:, 1:]) < 0,
            axis=-1
        )  # (B,)
        zcr = zero_crossings.astype(np.float64) / max(ifreq_centered.shape[1] - 1, 1)
    else:
        zero_crossings = np.sum(
            (ifreq_centered[:-1] * ifreq_centered[1:]) < 0
        )
        zcr = np.float64(zero_crossings) / max(ifreq_centered.shape[0] - 1, 1)
        zcr = np.array(zcr)

    # ============ 瞬时频率方差（未去均值） ============
    # 使用原始 inst_freq 而非去均值后的 ifreq_centered
    if is_batch:
        ifreq_var = np.var(inst_freq, axis=-1, ddof=0)
    else:
        ifreq_var = np.var(inst_freq, ddof=0)
        ifreq_var = np.array(ifreq_var)

    # ============ 相位差分方差比 ============
    # Δφ = inst_freq (一阶差分)
    # Δ²φ = diff(inst_freq) (二阶差分)
    if is_batch:
        dphi = inst_freq  # (B, N-1) 一阶差分
        d2phi = dphi[:, 1:] - dphi[:, :-1]  # (B, N-2) 二阶差分
        var_dphi = np.var(dphi[:, 1:], axis=-1, ddof=0)  # 相同长度比较
        var_d2phi = np.var(d2phi, axis=-1, ddof=0)
    else:
        dphi = inst_freq  # (N-1,)
        d2phi = dphi[1:] - dphi[:-1]  # (N-2,)
        var_dphi = np.var(dphi[1:], ddof=0)
        var_d2phi = np.var(d2phi, ddof=0)

    eps = 1e-12
    var_dphi = np.where(var_dphi < eps, eps, var_dphi)
    phase_var_ratio = var_d2phi / var_dphi

    # ============ 瞬时频率一阶自相关系数 ============
    # lag-1 自相关
    if is_batch:
        ifreq1 = ifreq_centered[:, :-1]  # (B, N-2)
        ifreq2 = ifreq_centered[:, 1:]   # (B, N-2)
        # 手动计算相关系数
        ifreq1_centered = ifreq1 - np.mean(ifreq1, axis=-1, keepdims=True)
        ifreq2_centered = ifreq2 - np.mean(ifreq2, axis=-1, keepdims=True)
        cov = np.mean(ifreq1_centered * ifreq2_centered, axis=-1)
        std1 = np.std(ifreq1, axis=-1, ddof=0)
        std2 = np.std(ifreq2, axis=-1, ddof=0)
        denom = std1 * std2
        denom = np.where(denom < eps, eps, denom)
        acorr_lag1 = cov / denom
    else:
        ifreq1 = ifreq_centered[:-1]
        ifreq2 = ifreq_centered[1:]
        cov = np.mean((ifreq1 - np.mean(ifreq1)) * (ifreq2 - np.mean(ifreq2)))
        std1 = np.std(ifreq1, ddof=0)
        std2 = np.std(ifreq2, ddof=0)
        denom = max(std1 * std2, eps)
        acorr_lag1 = np.array(cov / denom)

    # ============ 拼接 ============
    if is_batch:
        features = np.stack([zcr, phase_var_ratio, acorr_lag1, ifreq_var], axis=-1)
    else:
        features = np.array([zcr, phase_var_ratio, acorr_lag1, ifreq_var])

    # 处理 NaN/Inf
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

    return features



def get_feature_dim() -> int:
    """
    返回瞬时特征向量的维度

    Returns:
    dim: 特征维度
    """
    # PAPR(1) + σ_aa(1) + 幅度偏度/峰度(2) + 瞬时频率统计(4) + σ_dp(1) + phase_mean(1) = 10
    return 10
