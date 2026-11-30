"""
PSK48 修剪版: 去掉 4 个负贡献特征 (idx 7,21,28,37), 输出 46 维
"""
import numpy as np
from .psk_c80_features import extract_psk_c80_features

# 被移除的负贡献特征索引
_REMOVE_FEATS = [7, 21, 28, 37]
_KEEP = [i for i in range(50) if i not in _REMOVE_FEATS]

PSK_TRIMMED_FEATURE_NAMES = [f'psk_trimmed_{i}' for i in _KEEP]


def extract_psk_trimmed_features(X):
    """
    提取 46 维修剪版 PSK+C80 特征（去掉 4 个负贡献特征）

    Parameters
    ----------
    X : np.ndarray, shape (2, N) or (n_samples, 2, N)

    Returns
    -------
    features : np.ndarray, shape (46,) or (n_samples, 46)
    """
    F50 = extract_psk_c80_features(X)

    is_batch = X.ndim == 3
    if is_batch:
        return F50[:, _KEEP]
    else:
        return F50[_KEEP]


def get_feature_dim() -> int:
    return 46
