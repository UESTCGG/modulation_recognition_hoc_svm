"""
双域特征提取器（Analog 子树专用）

从现有特征模块中选择幅度域和相位域特征子集，共 ~20 维。

幅度域（~10维）：包络统计、瞬时幅度统计、载波强度
相位域（~10维）：瞬时频率统计、谱熵/对称性/带宽、谱不对称度/相位方差比

纯 NumPy 实现，支持 batch。不对现有特征模块作任何修改。
"""

import numpy as np

from .envelope import extract_envelope_features
from .instantaneous import extract_instantaneous_features
from .spectral import extract_spectral_features
from .trajectory import extract_trajectory_features


def extract_amplitude_domain_features(X: np.ndarray) -> np.ndarray:
    """
    提取幅度域特征（10维）

    从现有模块中选择幅度/包络相关特征：
      - 包络特征（6维）：env_std, env_var_norm, env_papr, env_crest, env_skew, env_kurt
      - 瞬时幅度特征（3维）：sigma_aa, amp_skew, amp_kurt
      - 载波强度（1维）：carrier_strength

    Parameters
    ----------
    X : np.ndarray, shape (n_samples, 2, N)
        IQ 信号数据

    Returns
    -------
    features : np.ndarray, shape (n_samples, 10)
        幅度域特征矩阵
    """
    # 确认输入是 batch 格式
    if X.ndim != 3:
        raise ValueError(f"输入必须是 3D batch 格式 (B, 2, N)，当前 shape={X.shape}")

    # 包络特征 (7维) → 取 cols [1,2,3,4,5,6]，跳过 env_mean
    env_feats = extract_envelope_features(X)                       # (B, 7)
    env_selected = env_feats[:, 1:7]                                # (B, 6)

    # 瞬时特征 (10维) → 取 cols [1,2,3]，跳过 papr、ifreq*、sigma_dp、phase_mean
    inst_feats = extract_instantaneous_features(X)                 # (B, 10)
    inst_selected = inst_feats[:, 1:4]                              # (B, 3)

    # 轨迹特征 (4维) → 取 col [0]，carrier_strength
    traj_feats = extract_trajectory_features(X)                    # (B, 4)
    traj_selected = traj_feats[:, 0:1]                              # (B, 1)

    # 拼接：6 + 3 + 1 = 10
    features = np.concatenate([env_selected, inst_selected, traj_selected], axis=-1)
    features = np.nan_to_num(features, nan=0.0, posinf=1.0, neginf=0.0)

    return features


def extract_phase_domain_features(X: np.ndarray) -> np.ndarray:
    """
    提取相位/频率域特征（10维）

    从现有模块中选择相位/频率相关特征：
      - 瞬时频率特征（5维）：ifreq_std, ifreq_skew, ifreq_kurt, sigma_dp, phase_mean
      - 谱特征（3维）：spectral_entropy, symmetry, bandwidth_3db_ratio
      - 轨迹特征（2维）：spec_asym, carrier_kurtosis (env_kurt)

    Parameters
    ----------
    X : np.ndarray, shape (n_samples, 2, N)
        IQ 信号数据

    Returns
    -------
    features : np.ndarray, shape (n_samples, 10)
        相位/频率域特征矩阵
    """
    # 确认输入是 batch 格式
    if X.ndim != 3:
        raise ValueError(f"输入必须是 3D batch 格式 (B, 2, N)，当前 shape={X.shape}")

    # 瞬时特征 (10维) → 取 cols [5,6,7,8,9]：ifreq_std, ifreq_skew, ifreq_kurt, sigma_dp, phase_mean
    inst_feats = extract_instantaneous_features(X)                 # (B, 10)
    inst_selected = inst_feats[:, 5:10]                             # (B, 5)

    # 谱特征 (10维) → 取 cols [2,4,6]：spectral_entropy, symmetry, bandwidth_3db_ratio
    spec_feats = extract_spectral_features(X, n_fft=256)           # (B, 10)
    spec_selected = spec_feats[:, [2, 4, 6]]                       # (B, 3)

    # 轨迹特征 (4维) → 取 cols [1,3]：spec_asym, carrier_kurtosis (env_kurt)
    traj_feats = extract_trajectory_features(X)                    # (B, 4)
    traj_selected = traj_feats[:, [1, 3]]                           # (B, 2)

    # 拼接：5 + 3 + 2 = 10
    features = np.concatenate([inst_selected, spec_selected, traj_selected], axis=-1)
    features = np.nan_to_num(features, nan=0.0, posinf=1.0, neginf=0.0)

    return features


def extract_cross_domain_features(X: np.ndarray) -> np.ndarray:
    """
    提取跨域耦合特征（5 维）

    分析幅度域和相位域之间的耦合关系，捕获 AM/FM 交互信息：
      - 幅度-频率相关系数（amp_freq_corr）
      - 能量占比（energy_ratio）
      - 包络 PSD 质心（env_psd_centroid）
      - 瞬时频率 PSD 质心（if_psd_centroid）
      - 域主导指数（domain_dominance）

    Parameters
    ----------
    X : np.ndarray, shape (n_samples, 2, N)
        IQ 信号数据

    Returns
    -------
    features : np.ndarray, shape (n_samples, 5)
        跨域耦合特征矩阵
    """
    # 确认输入是 batch 格式
    if X.ndim != 3:
        raise ValueError(f"输入必须是 3D batch 格式 (B, 2, N)，当前 shape={X.shape}")

    B, N = X.shape[0], X.shape[2]

    # ---- 构造复基带信号 ----
    z = X[:, 0, :] + 1j * X[:, 1, :]                    # (B, N) complex

    # ---- 包络 A[n] = |z[n]| ----------------
    A = np.abs(z)                                         # (B, N)

    # ---- 瞬时频率 f[n] = angle(z[n+1] * conj(z[n])) ----
    z_corr = z[:, 1:] * np.conj(z[:, :-1])               # (B, N-1) complex
    f = np.angle(z_corr)                                  # (B, N-1)

    # ---- 对齐：A[1:] 与 f, 长度均为 N-1 ---------
    A1 = A[:, 1:]                                         # (B, N-1)

    eps = 1e-10

    # [0] 幅度-频率相关系数的绝对值
    # 对每个 batch 样本独立计算
    amp_freq_corr = np.zeros((B,), dtype=np.float64)
    for i in range(B):
        a = A1[i, :]
        fi = f[i, :]
        # 皮尔逊相关系数
        a_centered = a - np.mean(a)
        f_centered = fi - np.mean(fi)
        denom = np.sqrt(np.sum(a_centered**2) * np.sum(f_centered**2))
        if denom < eps:
            amp_freq_corr[i] = 0.0
        else:
            amp_freq_corr[i] = abs(np.sum(a_centered * f_centered) / denom)

    # [1] 能量占比 R = Var(A) / (Var(A) + Var(f) + eps)
    var_A = np.var(A, axis=1)                             # (B,)
    var_f = np.var(f, axis=1)                             # (B,)
    energy_ratio = var_A / (var_A + var_f + eps)          # (B,)

    # ---- 辅助：PSD 质心计算 ------------------
    def _psd_centroid(signal: np.ndarray, n_fft: int = 256) -> np.ndarray:
        """
        计算信号的 PSD 质心（频谱质心）

        Parameters
        ----------
        signal : np.ndarray, shape (B, L)
            输入时域信号
        n_fft : int
            FFT 点数

        Returns
        -------
        centroid : np.ndarray, shape (B,)
            归一化频谱质心，范围 [0, 1]
        """
        B_batch, L = signal.shape
        # Hann 窗
        window = np.hanning(L)
        # 去均值 + 加窗
        s = (signal - np.mean(signal, axis=1, keepdims=True)) * window  # (B, L)
        # FFT(256)
        S = np.fft.fft(s, n=n_fft, axis=1)               # (B, n_fft)
        # PSD：单边谱（取前 n_fft//2 点）
        half = n_fft // 2
        psd = np.abs(S[:, :half])**2                      # (B, half)
        # 归一化
        psd_sum = np.sum(psd, axis=1, keepdims=True) + eps
        psd_norm = psd / psd_sum                           # (B, half)
        # 频率轴 [0, 1]
        freqs = np.linspace(0.0, 1.0, half)               # (half,)
        # 加权平均
        centroid = np.sum(psd_norm * freqs, axis=1)       # (B,)
        return centroid

    # [2] 包络 PSD 质心
    env_psd_centroid = _psd_centroid(A, n_fft=256)        # (B,)

    # [3] 瞬时频率 PSD 质心
    if_psd_centroid = _psd_centroid(f, n_fft=256)         # (B,)

    # [4] 域主导指数 DDI
    # DDI = score_A / (score_A + score_F + eps), where:
    #   score_A = var_A (直接使用幅度域方差)
    #   score_F = var_f (直接使用频率域方差)
    DDI = var_A / (var_A + var_f + eps)                   # (B,)

    # ---- 拼装 ----------------
    features = np.column_stack([
        amp_freq_corr,
        energy_ratio,
        env_psd_centroid,
        if_psd_centroid,
        DDI,
    ])                                                     # (B, 5)

    features = np.nan_to_num(features, nan=0.0, posinf=1.0, neginf=0.0)

    return features
