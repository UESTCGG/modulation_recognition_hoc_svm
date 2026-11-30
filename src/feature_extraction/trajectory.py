"""
轨迹连续性特征提取模块（v3）

从 IQ 信号中提取时域轨迹连续性特征，辅助 SVM 区分 SSB-WC 与 QAM。

核心思路：
  AM-SSB-WC 与 QAM 在高阶矩/谱特征空间里难以区分，但两者在
  IQ 轨迹的时域结构上存在可测量差异。

特征（4维）：
  [0] carrier_strength  — 载波强度（归一化 DC 偏置）
                        |mean(I+jQ)| / std(|I+jQ|)
                        有载波的 AM/SSB → 较大值
                        无载波的 QAM/FM → 较小值
  [1] spec_asym_full    — 全频谱正负频率能量比 |log2(pos/neg)|
                        SSB（单边频谱）→ 大
                        QAM（对称频谱）→ ≈0
  [2] iq_eccentricity   — IQ 协方差特征值比 λ₂ / λ₁
                        DSB（一维线）≈0, QAM（二维均匀）≈1
                        SSB-WC（载波圆）≈0.8, SSB-SC（椭圆）≈0.5
  [3] carrier_kurtosis  — 包络峰度（反映载波恒定程度）
                        有强载波的 → 包络近似恒定 → 峰度低
                        无载波的 → 包络波动 → 峰度高

纯 NumPy 实现。
"""

import numpy as np


def _compute_spec_asym(z, n_fft=512):
    """全频谱正负频率能量比"""
    is_batch = z.ndim == 2
    N = z.shape[-1]
    window = np.hanning(N).astype(np.float64)
    windowed = z * (window[np.newaxis, :] if is_batch else window)
    spec = np.fft.fft(windowed, n=n_fft)
    psd = np.abs(spec) ** 2 / n_fft
    psd_s = np.fft.fftshift(psd) if is_batch else np.fft.fftshift(psd)
    mid = n_fft // 2
    if is_batch:
        neg = np.sum(psd_s[:, :mid], axis=-1)
        pos = np.sum(psd_s[:, mid+1:], axis=-1)
    else:
        neg = np.sum(psd_s[:mid])
        pos = np.sum(psd_s[mid+1:])
    neg = np.where(neg < 1e-12, 1e-12, neg)
    return np.abs(np.log2(pos / neg))


def _kurtosis(x, axis=-1):
    """峰度（excess kurtosis）"""
    mean = np.mean(x, axis=axis, keepdims=True)
    std = np.std(x, axis=axis, ddof=0)
    std = np.where(std < 1e-12, 1.0, std)
    return np.mean((x - mean) ** 4, axis=axis) / (std ** 4) - 3.0


def _eccentricity(z):
    """IQ 协方差特征值比"""
    is_batch = z.ndim == 2
    if is_batch:
        iq = np.stack([z.real, z.imag], axis=-1)
        mu = np.mean(iq, axis=1, keepdims=True)
        centered = iq - mu
        vi = np.mean(centered[:, :, 0]**2, axis=-1)
        vq = np.mean(centered[:, :, 1]**2, axis=-1)
        ciq = np.mean(centered[:, :, 0] * centered[:, :, 1], axis=-1)
    else:
        iq = np.stack([z.real, z.imag], axis=-1)
        mu = np.mean(iq, axis=0, keepdims=True)
        centered = iq - mu
        vi = np.mean(centered[:, 0]**2)
        vq = np.mean(centered[:, 1]**2)
        ciq = np.mean(centered[:, 0] * centered[:, 1])
    trace = vi + vq
    det = vi * vq - ciq**2
    sqrt_term = np.sqrt(np.maximum(trace**2 - 4*det, 0.0))
    lam1 = (trace + sqrt_term) / 2.0
    lam2 = (trace - sqrt_term) / 2.0
    lam1 = np.where(lam1 < 1e-12, 1.0, lam1)
    return lam2 / lam1


def extract_trajectory_features(X: np.ndarray) -> np.ndarray:
    """
    提取轨迹连续性特征（4维）

    Parameters
    ----------
    X : np.ndarray, shape (n_samples, 2, N) or (2, N)

    Returns
    -------
    features : np.ndarray, shape (n_samples, 4)
    """
    is_batch = X.ndim == 3
    z = X[:, 0, :] + 1j * X[:, 1, :] if is_batch else X[0] + 1j * X[1]

    # [0] 载波强度
    env = np.abs(z)
    if is_batch:
        dc = np.abs(np.mean(z, axis=-1))
        env_std = np.std(env, axis=-1)
    else:
        dc = np.abs(np.mean(z))
        env_std = np.std(env, ddof=0)
    env_std = np.where(env_std < 1e-12, 1.0, env_std)
    carrier_strength = dc / env_std

    # [1] 全频谱不对称度
    spec_asym = _compute_spec_asym(z)

    # [2] IQ 协方差特征值比
    ecc = _eccentricity(z)

    # [3] 包络峰度
    env_kurt = _kurtosis(env, axis=-1)

    if is_batch:
        features = np.stack([carrier_strength, spec_asym, ecc, env_kurt], axis=-1)
    else:
        features = np.array([carrier_strength, spec_asym, ecc, env_kurt])

    features = np.nan_to_num(features, nan=0.0, posinf=1.0, neginf=0.0)
    return features
