"""
PSK48 + C80 融合特征模块（实验用）

PSK节点专用：PSK48(48维) + HOC C80实部和虚部(2维) = 50维。
C80（八阶累积量）对PSK阶数区分力极强，且与ΔPhase特征互补。
"""

import numpy as np
from .psk_features import extract_psk_features, get_feature_dim as psk_dim
from .hoc import extract_hoc_features


def extract_psk_c80_features(X: np.ndarray) -> np.ndarray:
    """
    提取 PSK48 + C80 融合特征（50维）

    Parameters
    ----------
    X : np.ndarray, shape (2, N) or (n_samples, 2, N)

    Returns
    -------
    features : np.ndarray, shape (50,) or (n_samples, 50)
    """
    is_batch = X.ndim == 3

    F_psk = extract_psk_features(X)  # (..., 48)
    F_hoc = extract_hoc_features(X, normalize=True, include_ratios=True)  # (..., 24)

    if is_batch:
        # HOC index 16 = C80_real, index 17 = C80_imag
        F_c80 = F_hoc[:, [16, 17]]  # (B, 2)
        features = np.concatenate([F_psk, F_c80], axis=-1)
    else:
        F_c80 = F_hoc[[16, 17]]
        features = np.concatenate([F_psk, F_c80])

    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    return features


def get_feature_dim() -> int:
    """返回特征维度：48 (PSK) + 2 (C80) = 50"""
    return psk_dim() + 2
