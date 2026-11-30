"""
高阶累积量（Higher Order Cumulants, HOC）特征提取模块

纯 NumPy 实现，支持二至八阶累积量计算。
输入：IQ 复基带信号，形状 (batch_size, 2, sequence_length)
输出：特征向量（累积量特征），用于调制识别

参考文献：
  - "Automatic Modulation Classification Using Deep Learning", 2017
  - "Hierarchical Digital Modulation Classification Using Cumulants", 2000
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
        # 单样本: (2, N) -> (N,)
        return iq_sequence[0] + 1j * iq_sequence[1]
    elif iq_sequence.ndim == 3:
        # 多样本: (B, 2, N) -> (B, N)
        return iq_sequence[:, 0, :] + 1j * iq_sequence[:, 1, :]
    else:
        raise ValueError(f"输入维度不支持：{iq_sequence.ndim}，期望 2 或 3 维")


def _cumulant_from_moments(moments: dict) -> dict:
    """
    根据矩-累积量关系计算各阶累积量

    参数
    ----------
    moments : dict
        包含各阶矩的字典

    返回
    -------
    cumulants : dict
        包含计算出的各阶累积量的字典
    """
    # 简记符号
    M = moments  # keys: '20', '21', '40', '41', '42', '60', '61', '63', '80'
    C = {}

    # 二阶累积量
    C['20'] = M['20']
    C['21'] = M['21']

    # 四阶累积量
    # C40 = M40 - 3*M20^2
    C['40'] = M['40'] - 3.0 * M['20'] ** 2
    # C41 = M41 - 3*M21*M20
    C['41'] = M['41'] - 3.0 * M['21'] * M['20']
    # C42 = M42 - |M20|^2 - 2*M21^2
    C['42'] = M['42'] - np.abs(M['20']) ** 2 - 2.0 * M['21'] ** 2

    # 六阶累积量
    # C60 = M60 - 15*M40*M20 + 30*M20^3
    C['60'] = M['60'] - 15.0 * M['40'] * M['20'] + 30.0 * M['20'] ** 3
    # C61 = M61 - 5*M41*M20 - 10*M40*M21 - 10*M20*M21*M20_conj
    #   + 30*M20^2*M21  (简化形式)
    M20_conj = np.conj(M['20'])
    M21_conj = np.conj(M['21'])
    C['61'] = (M['61']
               - 5.0 * M['41'] * M['20']
               - 10.0 * M['40'] * M['21']
               + 30.0 * M['20'] ** 2 * M['21'])
    # C63 = M63 - 6*M41*M20 - 9*M42*M21 - 18*M40*M20_conj
    #   + 12*M21^3 + 36*M20*M20_conj*M21 + 18*M20*M21*M20
    #   - 24*M20^3  (简化形式)
    C['63'] = (M['63']
               - 6.0 * M['41'] * M['20']
               - 9.0 * M['42'] * M['21']
               + 12.0 * M['21'] ** 3
               + 18.0 * M['20'] * M21_conj * M['21']
               - 24.0 * M['20'] ** 3)

    # 八阶累积量
    # C80 = M80 - 28*M60*M20 - 35*M40^2 + 420*M40*M20^2 - 630*M20^4
    C['80'] = (M['80']
               - 28.0 * M['60'] * M['20']
               - 35.0 * M['40'] ** 2
               + 420.0 * M['40'] * M['20'] ** 2
               - 630.0 * M['20'] ** 4)

    return C


def compute_cumulants(iq_sequence: np.ndarray) -> dict:
    """
    计算复基带信号的多阶累积量特征

    计算 C20, C21, C40, C41, C42, C60, C61, C63, C80

    参数
    ----------
    iq_sequence : np.ndarray, shape (2, N) 或 (batch_size, 2, N)
        I/Q 采样序列

    返回
    -------
    cumulants : dict
        键为 '20', '21', '40', '41', '42', '60', '61', '63', '80'
        值为对应阶数的累积量 ndarray
    """
    # 转换为复基带信号
    x = _to_complex(iq_sequence)  # shape: (N,) 或 (B, N)

    # 零均值化（累积量对均值不敏感，但数值更稳定）
    x = x - np.mean(x, axis=-1, keepdims=True)

    x_conj = np.conj(x)

    # ========== 计算各阶矩 ==========

    # 二阶矩
    M20 = np.mean(x ** 2, axis=-1)               # E[x^2]
    M21 = np.mean(x * x_conj, axis=-1)           # E[x * x*]

    # 四阶矩
    M40 = np.mean(x ** 4, axis=-1)               # E[x^4]
    M41 = np.mean(x ** 3 * x_conj, axis=-1)      # E[x^3 * x*]
    M42 = np.mean(x ** 2 * x_conj ** 2, axis=-1) # E[x^2 * (x*)^2]

    # 六阶矩
    M60 = np.mean(x ** 6, axis=-1)               # E[x^6]
    M61 = np.mean(x ** 5 * x_conj, axis=-1)      # E[x^5 * x*]
    M63 = np.mean(x ** 3 * x_conj ** 3, axis=-1) # E[x^3 * (x*)^3]

    # 八阶矩
    M80 = np.mean(x ** 8, axis=-1)               # E[x^8]

    moments = {
        '20': M20, '21': M21,
        '40': M40, '41': M41, '42': M42,
        '60': M60, '61': M61, '63': M63,
        '80': M80,
    }

    # 矩转累积量
    cumulants = _cumulant_from_moments(moments)

    return cumulants


def extract_hoc_features(
    iq_sequence: np.ndarray,
    normalize: bool = True,
    include_ratios: bool = True,
) -> np.ndarray:
    """
    提取高阶累积量（HOC）特征向量

    提取的特征包括：
      - 各阶累积量实部和虚部（共 18 维）
      - 可选：累积量比值特征（如 |C40|/|C42| 等，约 6-8 维）
    最终特征向量约 24 维

    参数
    ----------
    iq_sequence : np.ndarray
        输入 I/Q 序列，形状 (2, N) 或 (batch_size, 2, N)
    normalize : bool, default=True
        是否用 C21 对累积量进行归一化（消除幅度影响）
    include_ratios : bool, default=True
        是否包含累积量比值特征

    返回
    -------
    features : np.ndarray
        特征向量，形状 (dim,) 或 (batch_size, dim)
    """
    cumulants = compute_cumulants(iq_sequence)

    # 确定是单样本还是批量
    is_batch = iq_sequence.ndim == 3

    # 获取 C21 用于归一化
    C21 = cumulants['21']

    feature_list = []

    # 累积量键和阶数（用于归一化指数）
    cumulant_keys = [
        ('20', 2), ('21', 2),
        ('40', 4), ('41', 4), ('42', 4),
        ('60', 6), ('61', 6), ('63', 6),
        ('80', 8),
    ]

    for key, order in cumulant_keys:
        c_val = cumulants[key]

        if normalize:
            # 用 C21^(order/2) 归一化
            denom = C21 ** (order / 2.0)
            # 避免除零
            denom = np.where(np.abs(denom) < 1e-12, 1e-12, denom)
            c_val = c_val / denom

        # 分别取实部和虚部
        if is_batch:
            feature_list.append(np.real(c_val))
            feature_list.append(np.imag(c_val))
        else:
            feature_list.append(np.real(c_val))
            feature_list.append(np.imag(c_val))

    if include_ratios:
        # 累积量比值特征（调制识别中非常有效的特征）
        C40 = cumulants['40']
        C42 = cumulants['42']
        C60 = cumulants['60']
        C63 = cumulants['63']

        if normalize:
            denom_4 = C21 ** 2.0
            denom_6 = C21 ** 3.0
            denom_4 = np.where(np.abs(denom_4) < 1e-12, 1e-12, denom_4)
            denom_6 = np.where(np.abs(denom_6) < 1e-12, 1e-12, denom_6)
            C40_n = C40 / denom_4
            C42_n = C42 / denom_4
            C60_n = C60 / denom_6
            C63_n = C63 / denom_6
        else:
            C40_n = C40
            C42_n = C42
            C60_n = C60
            C63_n = C63

        # 常用比值特征
        eps = 1e-12
        ratio_features = []

        # |C40| / |C42|
        ratio_features.append(
            np.abs(C40_n) / (np.abs(C42_n) + eps)
        )
        # |C60| / |C63|
        ratio_features.append(
            np.abs(C60_n) / (np.abs(C63_n) + eps)
        )
        # |C40| / |C21|^2
        ratio_features.append(
            np.abs(C40_n)
        )
        # |C42| / |C21|^2
        ratio_features.append(
            np.abs(C42_n)
        )
        # |C60| / |C21|^3
        ratio_features.append(
            np.abs(C60_n)
        )
        # |C63| / |C21|^3
        ratio_features.append(
            np.abs(C63_n)
        )

        # 将这些比值特征堆叠
        if is_batch:
            feature_list.extend(ratio_features)
        else:
            for rf in ratio_features:
                feature_list.append(rf)

    # 沿最后一维拼接
    if is_batch:
        features = np.stack(feature_list, axis=-1)
    else:
        features = np.array(feature_list)

    # 处理 NaN/Inf
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

    return features


def get_feature_dim(
    include_ratios: bool = True,
) -> int:
    """
    返回 HOC 特征向量的维度

    参数
    ----------
    include_ratios : bool, default=True
        是否包含比值特征

    返回
    -------
    dim : int
        特征维度
    """
    # 9 个累积量 × 2 (实部+虚部) = 18
    base_dim = 18
    if include_ratios:
        # 6 个比值特征
        return base_dim + 6
    return base_dim
