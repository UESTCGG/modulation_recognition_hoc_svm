"""
循环谱特征提取模块

从 IQ 信号中提取循环平稳（cyclostationary）特征。

核心原理：
  许多调制信号的统计特性随时间周期性变化（循环平稳），
  其平方包络 |x[n]|² 的频谱在非零循环频率处含有显著的谱峰。

  对于不同的调制类型：
  - AM/ASK：包络随基带信号周期性变化，循环特征显著
  - FM/PSK：恒包络调制，循环特征较弱
  - QAM：包络随符号变化，有一定循环特性

实现方法：
  1. 计算信号平方包络 y[n] = |x[n]|²
  2. 对 y[n] 做 FFT 得到循环谱近似
  3. 提取循环谱特征（去除 DC 分量后的统计量）

特征（1维）：
  [0] cycle_peak_ratio — 最强循环分量幅值 / 总能量（DC 除外）
                         高值表示强循环平稳性（AM/ASK），低值表示近似平稳（FM）

纯 NumPy 实现，函数签名与其他模块一致。
"""

import numpy as np


def extract_cyclostationary_features(X: np.ndarray) -> np.ndarray:
    """
    从 IQ 信号中提取循环平稳特征

    使用平方包络法：计算 |x[n]|² 的频谱，提取非 DC 分量特征。

    Parameters
    ----------
    X : np.ndarray, shape (n_samples, 2, N) or (2, N)
        IQ 信号

    Returns
    -------
    features : np.ndarray, shape (n_samples, 1)
        1维循环谱特征：最强循环分量幅值 / 总能量（DC 除外）
    """
    is_batch = X.ndim == 3

    # 转换为复数信号
    if is_batch:
        z = X[:, 0, :] + 1j * X[:, 1, :]  # (B, N)
    else:
        z = X[0] + 1j * X[1]  # (N,)

    # ============ 计算平方包络 ============
    # y[n] = |x[n]|²
    # 对于循环平稳信号，y[n] 在循环频率 α ≠ 0 处有谱峰
    squared_env = np.abs(z) ** 2  # (B, N) or (N,)

    # ============ 计算循环谱近似 ============
    # 对 y[n] 做 FFT 得到循环谱密度（Cyclic Spectrum）的近似
    # 加窗减少谱泄漏
    N = squared_env.shape[-1]
    window = np.hanning(N).astype(np.float64)

    if is_batch:
        y_windowed = squared_env * window[np.newaxis, :]  # (B, N)
    else:
        y_windowed = squared_env * window  # (N,)

    # FFT
    cyclic_spectrum = np.abs(np.fft.fft(y_windowed, n=256))  # (B, 256) or (256,)

    # 能量归一化
    if is_batch:
        total_energy = np.sum(cyclic_spectrum, axis=-1, keepdims=True)
    else:
        total_energy = np.sum(cyclic_spectrum)

    total_energy = np.where(total_energy < 1e-12, 1.0, total_energy)
    cyclic_spectrum_norm = cyclic_spectrum / total_energy  # 归一化

    # ============ 提取特征：去除 DC 分量 ============
    # DC 分量（α=0）对应常规功率，非循环平稳信息
    # 非 DC 分量反映循环平稳强度
    mid = cyclic_spectrum_norm.shape[-1] // 2

    if is_batch:
        # 去除 DC bin
        cyclic_non_dc = np.concatenate([
            cyclic_spectrum_norm[:, 1:mid],
            cyclic_spectrum_norm[:, mid+1:],
        ], axis=-1)  # (B, 254)
        # 最强循环分量
        max_cyclic = np.max(cyclic_non_dc, axis=-1, keepdims=True)
    else:
        cyclic_non_dc = np.concatenate([
            cyclic_spectrum_norm[1:mid],
            cyclic_spectrum_norm[mid+1:],
        ])
        max_cyclic = np.max(cyclic_non_dc, keepdims=True)

    # cycle_peak_ratio: 最强循环分量相对幅值
    # AM/ASK >> FM/PSK（恒包络调制），具有良好的区分度
    features = max_cyclic.astype(np.float64)

    # 处理 NaN/Inf（某些信号能量极低时可能出现）
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

    return features
