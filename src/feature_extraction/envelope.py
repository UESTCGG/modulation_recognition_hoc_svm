"""
包络特征提取模块

基于包络（瞬时幅度）的调制分类特征。
核心原理：FM 信号是恒包络，AM 信号是变包络。
可配合可调阈值实现 FM vs AM 快速分离。
"""

import numpy as np
from typing import Tuple, Union


def extract_envelope(X: np.ndarray, normalize: bool = True) -> np.ndarray:
    """
    提取 IQ 信号的包络（瞬时幅度）

    参数
    ----------
    X : np.ndarray, shape (n_samples, 2, N)
        IQ 数据
    normalize : bool, default=True
        是否归一化包络（除以均值消除幅度缩放影响）

    返回
    -------
    envelope : np.ndarray, shape (n_samples, N)
        包络序列
    """
    env = np.sqrt(X[:, 0, :] ** 2 + X[:, 1, :] ** 2 + 1e-16)  # (B, N)

    if normalize:
        env_mean = np.mean(env, axis=-1, keepdims=True)
        env_mean = np.where(env_mean < 1e-12, 1.0, env_mean)
        env = env / env_mean

    return env


def _skewness(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """计算偏度（三阶标准化矩）"""
    mean = np.mean(x, axis=axis, keepdims=True)
    std = np.std(x, axis=axis, ddof=0)
    std = np.where(std < 1e-12, 1.0, std)
    return np.mean((x - mean) ** 3, axis=axis) / (std ** 3)


def _kurtosis(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """计算峰度（四阶标准化矩 - 3，即 excess kurtosis）"""
    mean = np.mean(x, axis=axis, keepdims=True)
    std = np.std(x, axis=axis, ddof=0)
    std = np.where(std < 1e-12, 1.0, std)
    return np.mean((x - mean) ** 4, axis=axis) / (std ** 4) - 3.0


def extract_envelope_features(X: np.ndarray) -> np.ndarray:
    """
    提取包络统计特征（7维）

    特征说明：
      [0] env_mean_norm — 归一化包络均值（恒包络≈1）
      [1] env_std      — 归一化包络标准差（FM接近0, AM较大）
      [2] env_var_norm — 归一化包络方差（var/mean²）
      [3] env_papr     — 峰均比（max/rms, FM≈1, AM>1）
      [4] env_crest    — 峰值因子（max/rm, 与PAPR高度相关但尺度不同）
      [5] env_skew     — 包络偏度（三阶矩, FM≈0, AM正偏）
      [6] env_kurt     — 包络峰度（四阶矩-3, 反映包络拖尾程度）

    参数
    ----------
    X : np.ndarray, shape (n_samples, 2, N)
        IQ 数据

    返回
    -------
    features : np.ndarray, shape (n_samples, 7)
        7维包络特征
    """
    env_norm = extract_envelope(X, normalize=True)  # (B, N), 均值≈1

    # 包络统计量（batch维度操作）
    env_mean = np.mean(env_norm, axis=-1)                                          # (B,)
    env_std = np.std(env_norm, axis=-1)                                            # (B,)
    env_var = np.var(env_norm, axis=-1)                                            # (B,)
    env_var_norm = env_var / (env_mean ** 2 + 1e-16)                               # (B,) 归一化方差
    env_rms = np.sqrt(np.mean(env_norm ** 2, axis=-1))                              # (B,)
    env_max = np.max(env_norm, axis=-1)                                             # (B,)
    env_papr = env_max / (env_rms + 1e-16)                                          # (B,)
    env_crest = env_max / (env_mean + 1e-16)                                        # (B,)
    env_skew = _skewness(env_norm, axis=-1)                                         # (B,) 包络偏度
    env_kurt = _kurtosis(env_norm, axis=-1)                                         # (B,) 包络峰度

    features = np.stack([env_mean, env_std, env_var_norm, env_papr, env_crest,
                         env_skew, env_kurt], axis=-1)
    # 替换 NaN/inf 为 0（某些场景下包络全0时出现）
    features = np.nan_to_num(features, nan=0.0, posinf=1.0, neginf=0.0)

    return features


def extract_envelope_zcr(X: np.ndarray) -> np.ndarray:
    """
    提取包络过零率特征

    归一化包络去均值后，统计符号变化的次数占总点数的比例。
    - FM（恒包络）：包络接近常数 → 过零率低
    - AM（变包络）：包络随调制变化 → 过零率高

    参数
    ----------
    X : np.ndarray, shape (n_samples, 2, N)
        IQ 数据

    返回
    -------
    zcr : np.ndarray, shape (n_samples,)
        包络过零率
    """
    env_norm = extract_envelope(X, normalize=True)  # (B, N), 均值≈1

    # 去均值
    env_centered = env_norm - np.mean(env_norm, axis=-1, keepdims=True)

    # 过零率: 符号变化的次数 / (N-1)
    zero_crossings = np.sum(
        (env_centered[:, :-1] * env_centered[:, 1:]) < 0,
        axis=-1,
    )
    n_points = env_norm.shape[1]
    zcr = zero_crossings.astype(np.float64) / (n_points - 1)

    return zcr


def classify_by_envelope(
    X: np.ndarray,
    threshold: float = 0.08,
    return_metric: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """
    基于包络恒定性区分 FM（恒包络） vs AM（变包络）

    判断逻辑：
      - 归一化包络标准差 < threshold → FM（恒包络）
      - 归一化包络标准差 >= threshold → AM（变包络）

    参数
    ----------
    X : np.ndarray, shape (n_samples, 2, N)
        IQ 数据
    threshold : float, default=0.08
        包络标准差阈值。低于此阈值判定为 FM，高于为 AM。
        默认值 0.08 适用于 SNR≥15dB 场景，低 SNR 需调大。
    return_metric : bool, default=False
        是否同时返回包络标准差（用于调试/绘图）

    返回
    -------
    predictions : np.ndarray, shape (n_samples,)
        0=FM（恒包络）, 1=AM（变包络）
    env_std : np.ndarray, shape (n_samples,), optional
        当 return_metric=True 时返回的归一化包络标准差
    """
    env_norm = extract_envelope(X, normalize=True)  # (B, N)
    env_std = np.std(env_norm, axis=-1)              # (B,)

    predictions = (env_std >= threshold).astype(np.int32)

    if return_metric:
        return predictions, env_std
    return predictions
