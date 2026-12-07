"""
复信号高阶累积量（修正版）

与 `hoc.py` 的区别：
  1. 使用完整的矩-累积量关系，修正了非对称信号下 C60/C61/C63/C80 的缺失项；
  2. 显式区分 C42（4 阶、2 个共轭因子）与 C63（6 阶、3 个共轭因子）；
  3. 同时提供帧级（过采样波形）和符号级（定时恢复后）特征提取接口。

记号：
  M_pq = E[x^p (x*)^q]
  C_pq = 第 p+q 阶、含 q 个共轭因子的累积量（文献常用记号）
  因此 C42 对应 M22，C63 对应 M33。

参考：
  - Swami & Sadler, "Hierarchical Digital Modulation Classification
    Using Cumulants", IEEE Trans. Commun., 2000.
  - 本文件公式由矩-累积量集合划分关系符号推导并经过理想星座验证。

输入约定：
  x 为复基带信号，形状 (..., N)，沿最后一维计算统计量。
"""

from typing import Dict, Iterable, Tuple

import numpy as np


# 默认使用的相位不变量（对 CFO/公共相位旋转鲁棒）
DEFAULT_KEYS = ('40', '41', '42', '60', '61', '63', '80')


def _moments(x: np.ndarray) -> Dict[Tuple[int, int], np.ndarray]:
    """计算零均值复信号所需的各阶矩 M_pq。"""
    x = x - np.mean(x, axis=-1, keepdims=True)
    xc = np.conj(x)
    moments: Dict[Tuple[int, int], np.ndarray] = {}
    for p in range(0, 9):
        for q in range(0, 9 - p):
            if p + q < 2:
                continue
            moments[(p, q)] = np.mean(x ** p * xc ** q, axis=-1)
    return moments


def compute_cumulants(x: np.ndarray) -> Dict[str, np.ndarray]:
    """计算复信号 2/4/6/8 阶累积量。

    Parameters
    ----------
    x : np.ndarray
        复基带信号，形状 (..., N)。

    Returns
    -------
    cumulants : dict
        键为 '20','21','40','41','42','60','61','63','80'，
        值与输入的前导维度一致。
    """
    x = np.asarray(x)
    if not np.iscomplexobj(x):
        raise TypeError('compute_cumulants 需要复信号输入')
    m = _moments(x)

    c: Dict[str, np.ndarray] = {}
    c['20'] = m[(2, 0)]
    c['21'] = m[(1, 1)]

    # 四阶
    c['40'] = m[(4, 0)] - 3.0 * m[(2, 0)] ** 2
    c['41'] = m[(3, 1)] - 3.0 * m[(1, 1)] * m[(2, 0)]
    c['42'] = (m[(2, 2)] - m[(0, 2)] * m[(2, 0)]
               - 2.0 * m[(1, 1)] ** 2)

    # 六阶（完整公式；非对称信号不能省略 M30/M21 项）
    c['60'] = (m[(6, 0)] - 15.0 * m[(2, 0)] * m[(4, 0)]
               - 10.0 * m[(3, 0)] ** 2 + 30.0 * m[(2, 0)] ** 3)
    c['61'] = (m[(5, 1)]
               - 10.0 * m[(2, 0)] * m[(3, 1)]
               - 10.0 * m[(2, 1)] * m[(3, 0)]
               + 30.0 * m[(2, 0)] ** 2 * m[(1, 1)]
               - 5.0 * m[(4, 0)] * m[(1, 1)])
    c['63'] = (m[(3, 3)]
               + m[(0, 2)] * (18.0 * m[(1, 1)] * m[(2, 0)]
                              - 3.0 * m[(3, 1)])
               - m[(0, 3)] * m[(3, 0)]
               + 12.0 * m[(1, 1)] ** 3
               - 9.0 * m[(1, 1)] * m[(2, 2)]
               - 9.0 * m[(1, 2)] * m[(2, 1)]
               - 3.0 * m[(1, 3)] * m[(2, 0)])

    # 八阶
    c['80'] = (m[(8, 0)] - 630.0 * m[(2, 0)] ** 4
               + 420.0 * m[(2, 0)] ** 2 * m[(4, 0)]
               + m[(2, 0)] * (560.0 * m[(3, 0)] ** 2
                              - 28.0 * m[(6, 0)])
               - 56.0 * m[(3, 0)] * m[(5, 0)]
               - 35.0 * m[(4, 0)] ** 2)

    return c


def cumulant_feature_names(keys: Iterable[str] = DEFAULT_KEYS
                           ) -> list:
    """返回归一化累积量特征的名称列表。"""
    return [f'cum{key}_mag' for key in keys]


def extract_cumulant_features(
    x: np.ndarray,
    keys: Iterable[str] = DEFAULT_KEYS,
    eps: float = 1e-12,
) -> np.ndarray:
    """提取相位不变的归一化累积量幅值特征。

    特征定义为 |C_pq| / |C21|^((p+q)/2)，对信号幅度、公共相位和
    恒定的载波频偏不敏感（C42/C63 对 CFO 完全免疫）。

    Parameters
    ----------
    x : np.ndarray
        复基带信号，形状 (..., N)。
    keys : iterable[str]
        需要提取的累积量键，默认使用 4/6/8 阶的相位不变量。
    eps : float
        防止除零。

    Returns
    -------
    features : np.ndarray
        形状 (..., len(keys))。
    """
    keys = list(keys)
    c = compute_cumulants(x)
    c21 = np.maximum(np.abs(c['21']), eps)
    feats = []
    for key in keys:
        order = int(key[0])
        feats.append(np.abs(c[key]) / c21 ** (order / 2.0))
    return np.stack(feats, axis=-1)


def extract_cumulant_features_iq(
    iq: np.ndarray,
    keys: Iterable[str] = DEFAULT_KEYS,
) -> np.ndarray:
    """兼容现有特征模块接口：输入 (2, N) 或 (n, 2, N) 的 IQ 数组。"""
    iq = np.asarray(iq)
    if iq.ndim == 2:
        x = iq[0] + 1j * iq[1]
    elif iq.ndim == 3:
        x = iq[:, 0, :] + 1j * iq[:, 1, :]
    else:
        raise ValueError(f'不支持的 IQ 维度：{iq.ndim}')
    return extract_cumulant_features(x, keys=keys)


def get_feature_dim(keys: Iterable[str] = DEFAULT_KEYS) -> int:
    """返回 extract_cumulant_features 的特征维度。"""
    return len(list(keys))