"""
谱特征提取模块

从 IQ 信号中提取频域特征：
  - 功率谱密度(PSD)统计量（~6 维）：
    - 谱峰度（Spectral Kurtosis）
    - 谱偏度（Spectral Skewness）
    - 谱熵（Spectral Entropy）
    - 最大谱密度位置（归一化频率）
    - 谱对称性（正负频率能量比）
    - 谱集中度（前 k 个最强频率占总能量比重）
  - 频谱形状特征（~4 维）：
    - 3dB 带宽占比
    - 频谱滚降系数

总维数：~10 维

纯 NumPy 实现，函数签名与 constellation.py 保持一致。
"""

import numpy as np


def _compute_psd(z: np.ndarray, n_fft: int = 256) -> np.ndarray:
    """
    从复信号计算功率谱密度（PSD）

    Parameters:
    z: (N,) 或 (B, N) 复数信号
    n_fft: FFT 点数

    Returns:
    psd: (n_fft//2+1,) 或 (B, n_fft//2+1) 单边 PSD
    """
    is_batch = z.ndim == 2

    if is_batch:
        B, N = z.shape
    else:
        N = z.shape[0]

    # Hann 窗
    window = np.hanning(N)
    if is_batch:
        windowed = z * window[np.newaxis, :]
    else:
        windowed = z * window

    # FFT
    spectrum = np.fft.fft(windowed, n=n_fft)

    # 取单边频谱（正频率部分）
    n_positive = n_fft // 2 + 1
    if is_batch:
        positive_spectrum = spectrum[:, :n_positive]
    else:
        positive_spectrum = spectrum[:n_positive]

    # PSD = |FFT|^2 / (n_fft * fs)，省略 fs 归一化，仅保留相对值
    psd = np.abs(positive_spectrum) ** 2 / n_fft

    return psd


def _spectral_entropy(psd: np.ndarray, axis: int = -1) -> np.ndarray:
    """
    计算谱熵

    Parameters:
    psd: PSD 数组
    axis: 计算轴

    Returns:
    entropy: 谱熵值
    """
    # 归一化 PSD 为概率分布
    psd_sum = np.sum(psd, axis=axis, keepdims=True)
    psd_sum = np.where(psd_sum < 1e-12, 1.0, psd_sum)
    p = psd / psd_sum

    # 计算熵：-sum(p * log(p + eps))
    eps = 1e-12
    entropy = -np.sum(p * np.log(p + eps), axis=axis)

    return entropy


def _spectral_skewness(psd: np.ndarray, axis: int = -1) -> np.ndarray:
    """
    计算谱偏度（三阶标准化矩）

    Parameters:
    psd: PSD 数组
    axis: 计算轴

    Returns:
    skewness: 谱偏度
    """
    # 将 PSD 视为分布，计算其三阶矩
    psd_sum = np.sum(psd, axis=axis, keepdims=True)
    psd_sum = np.where(psd_sum < 1e-12, 1.0, psd_sum)
    p = psd / psd_sum

    # 频率轴索引（归一化到 [0, 1]）
    n = psd.shape[axis]
    freq_idx = np.linspace(0, 1, n)

    # 扩展维度以支持 batch
    shape = [1] * psd.ndim
    shape[axis] = n
    freq_idx = freq_idx.reshape(shape)

    # 均值
    mean = np.sum(freq_idx * p, axis=axis, keepdims=True)

    # 标准差
    diff = freq_idx - mean
    var = np.sum(diff ** 2 * p, axis=axis)
    std = np.sqrt(var)
    std = np.where(std < 1e-12, 1.0, std)

    # 三阶矩
    skewness = np.sum(diff ** 3 * p, axis=axis) / (std ** 3)

    return skewness


def _spectral_kurtosis(psd: np.ndarray, axis: int = -1) -> np.ndarray:
    """
    计算谱峰度（四阶标准化矩 - 3，excess kurtosis）

    Parameters:
    psd: PSD 数组
    axis: 计算轴

    Returns:
    kurtosis: 谱峰度
    """
    psd_sum = np.sum(psd, axis=axis, keepdims=True)
    psd_sum = np.where(psd_sum < 1e-12, 1.0, psd_sum)
    p = psd / psd_sum

    n = psd.shape[axis]
    freq_idx = np.linspace(0, 1, n)

    shape = [1] * psd.ndim
    shape[axis] = n
    freq_idx = freq_idx.reshape(shape)

    mean = np.sum(freq_idx * p, axis=axis, keepdims=True)
    diff = freq_idx - mean
    var = np.sum(diff ** 2 * p, axis=axis)
    std = np.sqrt(var)
    std = np.where(std < 1e-12, 1.0, std)

    kurtosis = np.sum(diff ** 4 * p, axis=axis) / (std ** 4) - 3.0

    return kurtosis


def extract_spectral_features(X: np.ndarray, n_fft: int = 256) -> np.ndarray:
    """
    从 IQ 信号中提取谱特征

    Parameters:
    X: (n_samples, 2, N) 或 (2, N) IQ 信号
    n_fft: FFT 点数

    Returns:
    features: (n_samples, ~10) 或 (~10,) 特征向量
    """
    is_batch = X.ndim == 3

    # 转换为复数信号
    if is_batch:
        z = X[:, 0, :] + 1j * X[:, 1, :]  # (B, N)
    else:
        z = X[0] + 1j * X[1]  # (N,)

    # 计算 PSD
    psd = _compute_psd(z, n_fft=n_fft)  # (n_freq,) 或 (B, n_freq)
    n_freq = psd.shape[-1]

    # ============ 1. PSD 统计量（~6 维） ============

    # 谱峰度
    sk = _spectral_kurtosis(psd)

    # 谱偏度
    ss = _spectral_skewness(psd)

    # 谱熵
    se = _spectral_entropy(psd)

    # 最大谱密度位置（归一化频率 [0, 1]）
    if is_batch:
        max_idx = np.argmax(psd, axis=-1)
        max_pos = max_idx.astype(np.float64) / (n_freq - 1)
    else:
        max_idx = np.argmax(psd)
        max_pos = float(max_idx) / (n_freq - 1)
        max_pos = np.array(max_pos)

    # 谱对称性：计算正负频率的能量比
    # 由于我们只有正频率 PSD，使用频谱的前半 / 后半比例作为近似
    mid_point = n_freq // 2
    if is_batch:
        energy_low = np.sum(psd[:, :mid_point], axis=-1)
        energy_high = np.sum(psd[:, mid_point:], axis=-1)
    else:
        energy_low = np.sum(psd[:mid_point])
        energy_high = np.sum(psd[mid_point:])

    eps = 1e-12
    symmetry = energy_low / (energy_high + eps)

    # 谱集中度：前 k=3 个最强频率占总能量比例
    k = min(3, n_freq)
    if is_batch:
        # 对每行取 top-k
        sorted_psd = np.sort(psd, axis=-1)[:, ::-1]
        energy_topk = np.sum(sorted_psd[:, :k], axis=-1)
        energy_total = np.sum(psd, axis=-1)
    else:
        sorted_psd = np.sort(psd)[::-1]
        energy_topk = np.sum(sorted_psd[:k])
        energy_total = np.sum(psd)

    energy_total = np.where(energy_total < 1e-12, 1.0, energy_total)
    concentration = energy_topk / energy_total

    # 组装 PSD 统计量
    if is_batch:
        psd_stats = np.stack([sk, ss, se, max_pos, symmetry, concentration], axis=-1)
    else:
        psd_stats = np.array([sk, ss, se, max_pos, symmetry, concentration])

    # ============ 2. 频谱形状特征（~4 维） ============

    # 3dB 带宽占比
    if is_batch:
        peak_power = np.max(psd, axis=-1, keepdims=True)
        half_power = peak_power / 2.0
        # 计算超过半功率点的 bin 数
        above_half = (psd >= half_power).astype(np.float64)
        bandwidth_3db = np.sum(above_half, axis=-1)
        bandwidth_3db_ratio = bandwidth_3db / n_freq
    else:
        peak_power = np.max(psd)
        half_power = peak_power / 2.0
        above_half = (psd >= half_power).astype(np.float64)
        bandwidth_3db = np.sum(above_half)
        bandwidth_3db_ratio = np.array(bandwidth_3db / n_freq)

    # 频谱滚降系数（Roll-off）：从峰值到 -20dB 的衰减斜率
    if is_batch:
        peak_power_2d = np.max(psd, axis=-1, keepdims=True)
        rolloff_threshold = peak_power_2d / 100.0  # -20dB
        # 找到首个低于 -20dB 阈值的频率索引
        mask_below = psd < rolloff_threshold
        # 对每个样本，找到满足条件的第一个索引
        rolloff_idx = np.argmax(mask_below, axis=-1)
        # 如果没有找到（全高于阈值），设为 n_freq-1
        any_below = np.any(mask_below, axis=-1)
        rolloff_idx = np.where(any_below, rolloff_idx, n_freq - 1)
        rolloff_coeff = rolloff_idx.astype(np.float64) / (n_freq - 1)
    else:
        rolloff_threshold = peak_power / 100.0
        below_mask = psd < rolloff_threshold
        if np.any(below_mask):
            rolloff_idx = np.argmax(below_mask)
        else:
            rolloff_idx = n_freq - 1
        rolloff_coeff = np.array(float(rolloff_idx) / (n_freq - 1))

    # 额外形状特征：
    # 频谱均值（反映能量集中程度）
    if is_batch:
        psd_mean = np.mean(psd, axis=-1)
    else:
        psd_mean = np.mean(psd)

    # 频谱峰值与均值比（峰值突出程度）
    if is_batch:
        psd_peak = np.max(psd, axis=-1)
        psd_mean_safe = np.where(psd_mean < 1e-12, 1.0, psd_mean)
        peak_to_mean_ratio = psd_peak / psd_mean_safe
    else:
        psd_peak = np.max(psd)
        psd_mean_safe = max(psd_mean, 1e-12)
        peak_to_mean_ratio = np.array(psd_peak / psd_mean_safe)

    # 组装频谱形状特征
    if is_batch:
        shape_features = np.stack(
            [bandwidth_3db_ratio, rolloff_coeff, psd_mean, peak_to_mean_ratio],
            axis=-1
        )
    else:
        shape_features = np.array(
            [bandwidth_3db_ratio, rolloff_coeff, psd_mean, peak_to_mean_ratio]
        )

    # ============ 3. 拼接全部特征 ============
    if is_batch:
        features = np.concatenate([psd_stats, shape_features], axis=-1)
    else:
        features = np.concatenate([psd_stats, shape_features])

    # 处理 NaN/Inf
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

    return features


def get_feature_dim() -> int:
    """
    返回谱特征向量的维度

    Returns:
    dim: 特征维度
    """
    # PSD 统计量：6 + 频谱形状特征：4 = 10
    return 10


def detect_carrier_strength(X: np.ndarray) -> np.ndarray:
    """
    检测 IQ 信号中载波强度
    
    原理：有载波的 AM 信号，其 IQ 星座图有 DC 偏移（偏置）。
    抑制载波的 AM 信号，星座图中心在原点。
    
    计算归一化 DC 偏置：|mean(I+jQ)| / std(|I+jQ|)
    有载波 → 比值大；无载波 → 比值小
    
    Parameters
    ----------
    X : np.ndarray, shape (n_samples, 2, N) or (2, N)
        IQ 信号
    
    Returns
    -------
    strength : np.ndarray, shape (n_samples,)
        载波强度值
    """
    is_batch = X.ndim == 3
    if not is_batch:
        X = X[np.newaxis, :, :]
    
    z = X[:, 0, :] + 1j * X[:, 1, :]
    dc = np.abs(np.mean(z, axis=-1))  # DC 偏置幅度
    env_std = np.std(np.abs(z), axis=-1)  # 包络标准差
    env_std = np.where(env_std < 1e-12, 1e-12, env_std)
    strength = dc / env_std
    
    return strength


def classify_by_carrier(X: np.ndarray, threshold: float = 0.3) -> np.ndarray:
    """
    基于载波强度区分 WC（有载波） vs SC（抑制载波）
    
    0 = SC（抑制载波）, 1 = WC（有载波）
    
    Parameters
    ----------
    X : np.ndarray, shape (n_samples, 2, N)
        IQ 信号
    threshold : float, default=0.3
        载波强度阈值。低于阈值判定为 SC，高于为 WC。
    
    Returns
    -------
    predictions : np.ndarray, shape (n_samples,)
        0 = SC, 1 = WC
    """
    strength = detect_carrier_strength(X)
    return (strength >= threshold).astype(np.int32)


def classify_by_spectral_symmetry(
    X: np.ndarray,
    threshold: float = 0.5,
    n_fft: int = 2048,
    return_metric: bool = False,
) -> np.ndarray:
    """
    基于谱对称性区分 SSB（不对称） vs 对称谱调制
    
    原理：
      - SSB 的谱只有一侧有能量，不对称
      - DSB/FM 两侧对称，能量几乎相等
    
    计算 log2(pos/neg) 对称比，
    |log2(ratio)| > threshold → SSB（不对称）
    |log2(ratio)| <= threshold → 对称谱（DSB）
    
    Parameters
    ----------
    X : np.ndarray, shape (n_samples, 2, N)
        IQ 信号
    threshold : float, default=0.5
        log2 对称比阈值
    n_fft : int, default=2048
        FFT 点数（越大频率分辨率越高）
    return_metric : bool, default=False
        是否同时返回 log2 对称比
    
    Returns
    -------
    predictions : np.ndarray, shape (n_samples,)
        0 = SSB（不对称）, 1 = 对称谱
    log_sym : np.ndarray, shape (n_samples,), optional
        log2(pos/neg) 对称比值
    """
    is_batch = X.ndim == 3
    if not is_batch:
        X = X[np.newaxis, :, :]

    # 转复数
    z = X[:, 0, :] + 1j * X[:, 1, :]  # (B, N)
    
    # 加窗
    window = np.hanning(z.shape[1]).astype(np.float64)
    windowed = z * window[np.newaxis, :]
    
    # 全频谱 FFT
    full_spectrum = np.fft.fft(windowed, n=n_fft)  # (B, n_fft)
    psd = np.abs(full_spectrum) ** 2 / n_fft
    
    # 移位使 DC 居中
    psd_shifted = np.fft.fftshift(psd, axes=-1)  # (B, n_fft)
    mid = n_fft // 2
    
    # 正负频率能量（排除 DC bin）
    neg = np.sum(psd_shifted[:, :mid], axis=-1)   # 负频率
    pos = np.sum(psd_shifted[:, mid+1:], axis=-1)  # 正频率
    
    neg = np.where(neg < 1e-12, 1e-12, neg)
    log_sym = np.log2(pos / neg)
    
    # |log_sym| >> 0 → 不对称 (SSB)
    # |log_sym| ≈ 0 → 对称 (DSB)
    pred = (np.abs(log_sym) > threshold).astype(np.int32)
    # 0=SSB, 1=对称
    
    if return_metric:
        return pred, log_sym
    return pred


def extract_spectral_fine_features(X: np.ndarray, n_fft: int = 256) -> np.ndarray:
    """
    从 IQ 信号提取频谱精细特征（专用于 AM-DSB vs WBFM 区分）

    特征（4维）：
    - n_peaks: 频谱中超过阈值（最强峰30%）的峰值数量
    - sideband_ratio: 第二强峰值能量 / 最强峰值能量
    - carrier_spacing: 最强峰与次强峰的频率距离（归一化）
    - spectral_ripple: 频谱波纹度（去趋势残差 / 总能量）

    Parameters:
    X: (n_samples, 2, N) 或 (2, N) IQ 信号
    n_fft: FFT 点数

    Returns:
    features: (n_samples, 4) 或 (4,) 特征向量
    """
    is_batch = X.ndim == 3

    # 转换为复数信号
    if is_batch:
        z = X[:, 0, :] + 1j * X[:, 1, :]
    else:
        z = X[0] + 1j * X[1]

    # 计算 PSD（复用内部函数）
    psd = _compute_psd(z, n_fft=n_fft)
    n_freq = psd.shape[-1]

    def _detect_peaks(psd_1d):
        """检测 PSD 中的峰值（邻域最大值）"""
        peaks = []
        for i in range(1, len(psd_1d) - 1):
            if psd_1d[i] > psd_1d[i-1] and psd_1d[i] > psd_1d[i+1]:
                peaks.append((i, psd_1d[i]))
        return peaks

    def _moving_average_same(arr, window=5):
        """滑动平均，输出与输入等长（边界用边缘值填充）"""
        pad = window // 2
        padded = np.pad(arr, pad, mode='edge')
        kernel = np.ones(window) / window
        full = np.convolve(padded, kernel, mode='valid')
        return full

    if is_batch:
        features_list = []
        for b in range(psd.shape[0]):
            psd_1d = psd[b]
            peaks = _detect_peaks(psd_1d)

            if len(peaks) == 0:
                n_peaks = 0.0
                sideband_ratio = 0.0
                carrier_spacing = 0.0
            else:
                peaks.sort(key=lambda x: x[1], reverse=True)
                peak_max = peaks[0][1]
                threshold = peak_max * 0.3
                valid_peaks = [p for p in peaks if p[1] >= threshold]
                n_peaks = float(len(valid_peaks))

                if len(valid_peaks) >= 2:
                    sideband_ratio = valid_peaks[1][1] / (peak_max + 1e-12)
                    carrier_spacing = abs(valid_peaks[1][0] - valid_peaks[0][0]) / n_freq
                else:
                    sideband_ratio = 0.0
                    carrier_spacing = 0.0

            trend = _moving_average_same(psd_1d, window=5)
            residual = psd_1d - trend
            total_energy = np.sum(psd_1d)
            if total_energy > 1e-12:
                ripple = np.sum(residual ** 2) / (total_energy ** 2)
            else:
                ripple = 0.0

            features_list.append([n_peaks, sideband_ratio, carrier_spacing, ripple])

        features = np.array(features_list, dtype=np.float64)
    else:
        peaks = _detect_peaks(psd)

        if len(peaks) == 0:
            n_peaks = 0.0
            sideband_ratio = 0.0
            carrier_spacing = 0.0
        else:
            peaks.sort(key=lambda x: x[1], reverse=True)
            peak_max = peaks[0][1]
            threshold = peak_max * 0.3
            valid_peaks = [p for p in peaks if p[1] >= threshold]
            n_peaks = float(len(valid_peaks))

            if len(valid_peaks) >= 2:
                sideband_ratio = valid_peaks[1][1] / (peak_max + 1e-12)
                carrier_spacing = abs(valid_peaks[1][0] - valid_peaks[0][0]) / n_freq
            else:
                sideband_ratio = 0.0
                carrier_spacing = 0.0

        trend = _moving_average_same(psd, window=5)
        residual = psd - trend
        total_energy = np.sum(psd)
        if total_energy > 1e-12:
            ripple = np.sum(residual ** 2) / (total_energy ** 2)
        else:
            ripple = 0.0

        features = np.array([n_peaks, sideband_ratio, carrier_spacing, ripple], dtype=np.float64)

    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    return features

