"""QAM 星座幅度判决（Rice 混合对数似然）。

本模块只使用接收符号的幅度 |y|，不依赖载波相位、载波频偏或星座点
相位旋转。对每个候选星座：

1. 构造星座点并按平均能量归一化（E|s|^2 = 1）；
2. 统计幅度环半径、每环点数与权重 w_k = N_k / M；
3. 用 Rice 混合分布描述理想符号加复高斯噪声后的幅度：

       p(|y|) = sum_k w_k * Rice(|y|; g * r_k, sigma)

   其中 g 为幅度增益，sigma 为每个实维度的噪声标准差；
4. 用前半段符号对每个候选分别做 (g, sigma) 最大似然拟合；
5. 在后半段块上计算各候选的对数似然。

同阶形状处理（例如 32QAM 的矩形/十字）：
  对同一阶数的多个形状采用等先验边缘化：

      L(order) = logsumexp_c L(order, shape_c) - log(n_shapes)

  这等价于“阶数先验相等、给定阶数时各形状等先验”的分层先验。
  因此当同阶两个形状似然相同时，阶数得分等于单个形状得分，
  不会因为形状数量多而获得额外奖励。实际判决时同时输出最佳形状
  及同阶形状后验，便于诊断幅度信息能否区分形状。
"""

from dataclasses import dataclass
from typing import Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import i0e, logsumexp, softmax


# 幅度 Rice 混合似然的稳定分支门限。
# t = z*r/sigma^2；t 较大时用 I0 的渐近展开，避免大数相减损失精度。
_RICE_SERIES_THRESHOLD = 50.0

# 拟合时使用的确定性初值网格（增益倍率、sigma 倍率相对 RMS 幅度）。
_GAIN_STARTS = (0.85, 1.0, 1.15)
_SIGMA_STARTS = (0.01, 0.03, 0.06, 0.1, 0.2, 0.35)

# 参数边界：归一化增益 u 与归一化噪声 v。
_GAIN_BOUNDS = (0.5, 2.0)
_SIGMA_BOUNDS = (1.0e-3, 0.5)


@dataclass(frozen=True, eq=False)
class ConstellationCandidate:
    """一个平均能量归一化的 QAM 候选星座。"""

    name: str
    order: int
    shape: str
    points: np.ndarray
    radii: np.ndarray
    ring_counts: np.ndarray
    weights: np.ndarray

    @property
    def n_points(self) -> int:
        return int(self.points.size)

    @property
    def n_rings(self) -> int:
        return int(self.radii.size)

    def to_dict(self) -> Dict:
        """转换为可 JSON 序列化的摘要（不包含完整星座点）。"""
        return {
            'name': self.name,
            'order': self.order,
            'shape': self.shape,
            'n_points': self.n_points,
            'n_rings': self.n_rings,
            'ring_radii': [float(v) for v in self.radii],
            'ring_counts': [int(v) for v in self.ring_counts],
            'ring_weights': [float(v) for v in self.weights],
        }


# ----------------------------------------------------------------------
# 星座构造
# ----------------------------------------------------------------------

def _odd_levels(n_levels: int) -> np.ndarray:
    """返回 n_levels 个奇数电平：-(n-1), ..., -1, 1, ..., n-1。"""
    if n_levels <= 0:
        raise ValueError(f'电平数必须为正：{n_levels}')
    return np.arange(-(n_levels - 1), n_levels, 2, dtype=float)


def _normalize_constellation(points: np.ndarray) -> np.ndarray:
    """把星座缩放到平均能量 1。"""
    points = np.asarray(points, dtype=complex).ravel()
    if points.size == 0:
        raise ValueError('星座不能为空')
    energy = float(np.mean(np.abs(points) ** 2))
    if not np.isfinite(energy) or energy <= 0.0:
        raise ValueError(f'星座平均能量无效：{energy}')
    return points / np.sqrt(energy)


def _ring_summary(points: np.ndarray, tol: float = 1e-9
                  ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按幅度半径分组，返回 (半径, 每环点数, 每环权重)。

    不能直接用 np.unique 的浮点精确相等，因为不同格点的幅度可能因
    舍入误差略有差异；这里先排序再按容差分组。
    """
    amplitudes = np.abs(np.asarray(points, dtype=complex).ravel())
    amplitudes = np.sort(amplitudes)
    if amplitudes.size == 0:
        raise ValueError('星座不能为空')
    split_at = np.where(np.diff(amplitudes) > tol)[0] + 1
    groups = np.split(amplitudes, split_at)
    radii = np.array([float(np.mean(g)) for g in groups], dtype=float)
    counts = np.array([len(g) for g in groups], dtype=np.int64)
    weights = counts.astype(float) / float(counts.sum())
    return radii, counts, weights


def _make_candidate(name: str, shape: str, points: np.ndarray
                    ) -> ConstellationCandidate:
    normalized = _normalize_constellation(points)
    radii, counts, weights = _ring_summary(normalized)
    return ConstellationCandidate(
        name=name,
        order=int(normalized.size),
        shape=shape,
        points=normalized,
        radii=radii,
        ring_counts=counts,
        weights=weights,
    )


def square_qam_points(order: int) -> np.ndarray:
    """构造方形 QAM 星座点（order 必须是完全平方数）。"""
    side = int(round(np.sqrt(order)))
    if side * side != order:
        raise ValueError(f'方形 QAM 阶数必须是完全平方数：{order}')
    levels = _odd_levels(side)
    i, q = np.meshgrid(levels, levels)
    points = (i + 1j * q).ravel()
    if points.size != order:
        raise RuntimeError(f'方形 QAM 构造点数错误：{points.size} != {order}')
    return points


def rectangular_qam_points(n_i: int, n_q: int) -> np.ndarray:
    """构造矩形 QAM 星座点（I 路 n_i 个电平，Q 路 n_q 个电平）。"""
    if n_i <= 0 or n_q <= 0:
        raise ValueError('矩形 QAM 两路电平数必须为正')
    levels_i = _odd_levels(n_i)
    levels_q = _odd_levels(n_q)
    i, q = np.meshgrid(levels_i, levels_q)
    points = (i + 1j * q).ravel()
    expected = n_i * n_q
    if points.size != expected:
        raise RuntimeError(f'矩形 QAM 构造点数错误：{points.size} != {expected}')
    return points


def cross_qam_points(n_levels: int, corner_block: int) -> np.ndarray:
    """构造十字 QAM 星座点。

    从 n_levels x n_levels 的方形网格中，去掉四个角上
    corner_block x corner_block 的点块：

    - 32QAM：6 x 6 - 4 * (1 x 1) = 32；
    - 128QAM：12 x 12 - 4 * (2 x 2) = 128。

    注意 n_levels 是“电平个数”，电平本身是奇数；6 和 12 都是
    合法输入，因此这里要求 n_levels 为 >=2 的偶数。
    """
    if n_levels < 2 or n_levels % 2 != 0:
        raise ValueError(
            f'十字 QAM 电平个数必须是 >=2 的偶数：{n_levels}')
    if corner_block < 1:
        raise ValueError(f'角块尺寸必须 >=1：{corner_block}')
    levels = _odd_levels(n_levels)
    i, q = np.meshgrid(levels, levels)
    points = (i + 1j * q).ravel()
    limit = levels[-1] - 2 * (corner_block - 1)
    keep = ~((np.abs(points.real) >= limit - 1e-12)
             & (np.abs(points.imag) >= limit - 1e-12))
    points = points[keep]
    expected = n_levels * n_levels - 4 * corner_block * corner_block
    if points.size != expected:
        raise RuntimeError(f'十字 QAM 构造点数错误：{points.size} != {expected}')
    return points


def build_default_candidates() -> List[ConstellationCandidate]:
    """构造默认的 6 个候选：方形 16/64，矩形/十字 32/128。"""
    return [
        _make_candidate(
            '16QAM-square', 'square', square_qam_points(16)),
        _make_candidate(
            '32QAM-rect', 'rect', rectangular_qam_points(4, 8)),
        _make_candidate(
            '32QAM-cross', 'cross', cross_qam_points(6, 1)),
        _make_candidate(
            '64QAM-square', 'square', square_qam_points(64)),
        _make_candidate(
            '128QAM-rect', 'rect', rectangular_qam_points(8, 16)),
        _make_candidate(
            '128QAM-cross', 'cross', cross_qam_points(12, 2)),
    ]


# ----------------------------------------------------------------------
# Rice 幅度似然
# ----------------------------------------------------------------------

def rice_logpdf(amplitudes: np.ndarray, radius: np.ndarray,
                sigma: float) -> np.ndarray:
    """Rice 分布对数密度（复高斯噪声，每个实维度标准差 sigma）。

    参数
    ----
    amplitudes : 幅度 |y|，可与 radius 广播。
    radius : 非中心参数（无噪声时的幅度）。
    sigma : 每个实维度的噪声标准差，必须为正。

    公式
    ----
    p(z) = z / sigma^2 * exp(-(z^2 + r^2) / (2 sigma^2))
           * I0(z r / sigma^2)

    数值上分两段：
      - t = z r / sigma^2 < 50 时用 i0e(t) 的精确表达式；
      - t >= 50 时用 I0 的大参数渐近展开，避免 exp 大数相减。
    """
    z = np.asarray(amplitudes, dtype=float)
    r = np.asarray(radius, dtype=float)
    sigma = float(sigma)
    if not np.isfinite(sigma) or sigma <= 0.0:
        raise ValueError(f'sigma 必须为正有限值：{sigma}')
    if np.any(z < 0.0) or np.any(r < 0.0):
        raise ValueError('幅度和非中心参数不能为负')

    z, r = np.broadcast_arrays(z, r)
    z_safe = np.maximum(z, np.finfo(float).tiny)
    sigma2 = sigma * sigma
    t = z * r / sigma2
    log_z = np.log(z_safe)
    log_norm = log_z - 2.0 * np.log(sigma)

    out = np.empty(t.shape, dtype=float)
    small = t < _RICE_SERIES_THRESHOLD
    large = ~small

    if np.any(small):
        zs = z[small]
        rs = r[small]
        ts = t[small]
        out[small] = (log_norm[small]
                      - (zs * zs + rs * rs) / (2.0 * sigma2)
                      + np.log(i0e(ts)) + ts)

    if np.any(large):
        zl = z[large]
        rl = r[large]
        tl = t[large]
        inv_t = 1.0 / tl
        # I0(t) ~ exp(t) / sqrt(2*pi*t) * (1 + 1/(8t) + 9/(128t^2) + ...)
        correction = (1.0 + inv_t / 8.0
                      + 9.0 * inv_t ** 2 / 128.0
                      + 225.0 * inv_t ** 3 / 3072.0)
        out[large] = (log_norm[large]
                      - (zl - rl) ** 2 / (2.0 * sigma2)
                      - 0.5 * np.log(2.0 * np.pi * tl)
                      + np.log(correction))

    return out


def rice_mixture_logpdf(amplitudes: np.ndarray,
                        candidate: ConstellationCandidate,
                        gain: float, sigma: float) -> np.ndarray:
    """候选星座的 Rice 混合对数密度。

    权重来自平均能量归一化星座的幅度环点数；gain 把归一化环半径
    映射到接收幅度尺度。
    """
    z = np.asarray(amplitudes, dtype=float).ravel()
    if z.size == 0:
        return np.empty(0, dtype=float)
    gain = float(gain)
    sigma = float(sigma)
    if not np.isfinite(gain) or gain <= 0.0:
        raise ValueError(f'gain 必须为正有限值：{gain}')
    radii = gain * candidate.radii
    log_weights = np.log(candidate.weights)
    log_components = rice_logpdf(z[:, None], radii[None, :], sigma)
    return logsumexp(log_components + log_weights[None, :], axis=1)


# ----------------------------------------------------------------------
# 参数拟合
# ----------------------------------------------------------------------

@dataclass
class AmplitudeFit:
    """单个候选星座在前半段符号上的拟合结果。"""

    candidate: str
    order: int
    shape: str
    amplitude_scale: float
    gain_norm: float
    sigma_norm: float
    gain: float
    sigma: float
    train_loglik: float
    train_loglik_per_symbol: float
    n_symbols: int
    optimizer_success: bool
    n_starts: int

    @property
    def sigma_over_gain(self) -> float:
        return float(self.sigma_norm / self.gain_norm)

    def to_dict(self) -> Dict:
        return {
            'candidate': self.candidate,
            'order': self.order,
            'shape': self.shape,
            'amplitude_scale': float(self.amplitude_scale),
            'gain_norm': float(self.gain_norm),
            'sigma_norm': float(self.sigma_norm),
            'gain': float(self.gain),
            'sigma': float(self.sigma),
            'sigma_over_gain': self.sigma_over_gain,
            'train_loglik': float(self.train_loglik),
            'train_loglik_per_symbol': float(self.train_loglik_per_symbol),
            'n_symbols': int(self.n_symbols),
            'optimizer_success': bool(self.optimizer_success),
            'n_starts': int(self.n_starts),
        }


def fit_amplitude_model(
    symbols: np.ndarray,
    candidate: ConstellationCandidate,
    amplitude_scale: Optional[float] = None,
    gain_starts: Sequence[float] = _GAIN_STARTS,
    sigma_starts: Sequence[float] = _SIGMA_STARTS,
    maxiter: int = 200,
) -> AmplitudeFit:
    """用符号幅度做 (gain, sigma) 最大似然拟合。

    拟合只在调用者传入的符号上进行；评估流程只传前半段符号。

    参数
    ----
    symbols : 复符号序列。
    candidate : 候选星座。
    amplitude_scale : 幅度归一化尺度。为 None 时取本段符号的 RMS。
        同一判决器内所有候选必须使用同一尺度，保证似然可比。
    """
    z = np.abs(np.asarray(symbols, dtype=complex).ravel())
    z = z[np.isfinite(z)]
    if z.size < 2:
        raise ValueError('拟合至少需要 2 个有限幅度符号')
    z = np.maximum(z, np.finfo(float).tiny)

    if amplitude_scale is None:
        amplitude_scale = float(np.sqrt(np.mean(z * z)))
    amplitude_scale = float(amplitude_scale)
    if not np.isfinite(amplitude_scale) or amplitude_scale <= 0.0:
        raise ValueError(f'幅度归一化尺度无效：{amplitude_scale}')

    z_norm = z / amplitude_scale

    def negative_loglik(log_params: np.ndarray) -> float:
        gain_norm, sigma_norm = np.exp(log_params)
        logp = rice_mixture_logpdf(
            z_norm, candidate, gain_norm, sigma_norm)
        return -float(np.sum(logp))

    bounds = [
        (np.log(_GAIN_BOUNDS[0]), np.log(_GAIN_BOUNDS[1])),
        (np.log(_SIGMA_BOUNDS[0]), np.log(_SIGMA_BOUNDS[1])),
    ]
    best = None
    n_starts = 0
    for gain0 in gain_starts:
        for sigma0 in sigma_starts:
            n_starts += 1
            x0 = np.log(np.array([float(gain0), float(sigma0)]))
            result = minimize(
                negative_loglik,
                x0=x0,
                method='L-BFGS-B',
                bounds=bounds,
                options={'maxiter': maxiter, 'ftol': 1e-10, 'gtol': 1e-7},
            )
            if np.isfinite(result.fun) and (best is None
                                            or result.fun < best.fun):
                best = result

    if best is None:
        raise RuntimeError(f'候选 {candidate.name} 的幅度拟合失败')

    gain_norm, sigma_norm = (float(v) for v in np.exp(best.x))
    train_loglik = float(-best.fun)
    return AmplitudeFit(
        candidate=candidate.name,
        order=candidate.order,
        shape=candidate.shape,
        amplitude_scale=amplitude_scale,
        gain_norm=gain_norm,
        sigma_norm=sigma_norm,
        gain=gain_norm * amplitude_scale,
        sigma=sigma_norm * amplitude_scale,
        train_loglik=train_loglik,
        train_loglik_per_symbol=train_loglik / float(z.size),
        n_symbols=int(z.size),
        optimizer_success=bool(best.success),
        n_starts=int(n_starts),
    )


# ----------------------------------------------------------------------
# 阶数/形状判决
# ----------------------------------------------------------------------

def aggregate_order_scores(
    shape_scores: Mapping[str, float],
    candidates: Sequence[ConstellationCandidate],
) -> Dict[int, float]:
    """把形状级对数似然边缘化为阶数级得分。

    同阶多形状采用等先验的对数求和：

        L(order) = logsumexp(shape_scores) - log(n_shapes)

    这对应“阶数先验相等，给定阶数时形状等先验”的分层先验。
    单形状阶数不做惩罚；双形状阶数减 log(2)，避免形状数量带来
    的系统性奖励。
    """
    grouped: Dict[int, List[float]] = {}
    for candidate in candidates:
        score = shape_scores.get(candidate.name)
        if score is None or not np.isfinite(score):
            continue
        grouped.setdefault(candidate.order, []).append(float(score))

    order_scores: Dict[int, float] = {}
    for order, values in grouped.items():
        if not values:
            continue
        order_scores[int(order)] = float(
            logsumexp(np.asarray(values, dtype=float))
            - np.log(float(len(values))))
    return order_scores


@dataclass
class OrderDecision:
    """一个符号块上的阶数判决结果。

    shape 是形状类别（square/rect/cross）；candidate 是具体候选名
    （例如 32QAM-cross），便于在同阶形状之间做诊断。
    """

    order: int
    shape: str
    candidate: str
    order_logliks: Dict[int, float]
    shape_logliks: Dict[str, float]
    shape_posterior: Dict[str, float]
    margin: float
    n_symbols: int

    @property
    def margin_per_symbol(self) -> float:
        if self.n_symbols <= 0:
            return float('nan')
        return float(self.margin / self.n_symbols)

    def to_dict(self) -> Dict:
        return {
            'order': int(self.order),
            'shape': self.shape,
            'candidate': self.candidate,
            'order_logliks': {str(k): float(v)
                              for k, v in self.order_logliks.items()},
            'shape_logliks': {k: float(v)
                              for k, v in self.shape_logliks.items()},
            'shape_posterior': {k: float(v)
                                for k, v in self.shape_posterior.items()},
            'margin': float(self.margin),
            'margin_per_symbol': self.margin_per_symbol,
            'n_symbols': int(self.n_symbols),
        }


def decide_order(
    symbols: np.ndarray,
    fits: Mapping[str, AmplitudeFit],
    candidates: Sequence[ConstellationCandidate],
) -> OrderDecision:
    """在给定符号块上计算候选/阶数得分并返回判决。

    所有候选必须来自同一幅度尺度；否则似然不可比，直接报错。
    """
    z = np.abs(np.asarray(symbols, dtype=complex).ravel())
    if z.size == 0:
        raise ValueError('判决至少需要 1 个符号')

    scales = [float(fit.amplitude_scale) for fit in fits.values()
              if fit is not None]
    if not scales:
        raise ValueError('没有任何可用的拟合结果')
    scale = scales[0]
    for value in scales[1:]:
        if abs(value - scale) > 1e-9 * max(1.0, abs(scale)):
            raise ValueError('不同候选的幅度尺度不一致，无法比较似然')
    z_norm = z / scale

    shape_scores: Dict[str, float] = {}
    for candidate in candidates:
        fit = fits.get(candidate.name)
        if fit is None:
            continue
        logp = rice_mixture_logpdf(
            z_norm, candidate, fit.gain_norm, fit.sigma_norm)
        shape_scores[candidate.name] = float(np.sum(logp))

    order_scores = aggregate_order_scores(shape_scores, candidates)
    if not order_scores:
        raise ValueError('没有任何候选得到有效似然')

    ranked = sorted(order_scores.items(), key=lambda item: item[1],
                    reverse=True)
    best_order = int(ranked[0][0])
    margin = float(ranked[0][1] - ranked[1][1]) if len(ranked) > 1 else (
        float('inf'))
    order_candidates = [c for c in candidates if c.order == best_order]
    order_names = [c.name for c in order_candidates
                   if c.name in shape_scores]
    order_values = np.asarray([shape_scores[n] for n in order_names],
                              dtype=float)
    posterior_values = softmax(order_values)
    shape_posterior = {name: float(value) for name, value in
                       zip(order_names, posterior_values)}
    best_candidate = order_names[int(np.argmax(posterior_values))]
    shape_by_name = {c.name: c.shape for c in order_candidates}

    return OrderDecision(
        order=best_order,
        shape=shape_by_name[best_candidate],
        candidate=best_candidate,
        order_logliks=order_scores,
        shape_logliks=shape_scores,
        shape_posterior=shape_posterior,
        margin=margin,
        n_symbols=int(z.size),
    )


def iter_symbol_blocks(symbols: np.ndarray, block_size: int
                       ) -> Iterator[Tuple[int, np.ndarray]]:
    """按非重叠块迭代符号；丢弃末尾不足一块的符号。"""
    if block_size <= 0:
        raise ValueError(f'块长必须为正：{block_size}')
    symbols = np.asarray(symbols, dtype=complex).ravel()
    n_blocks = symbols.size // block_size
    for index in range(n_blocks):
        start = index * block_size
        yield index, symbols[start:start + block_size]


class QAMAmplitudeDecider:
    """可复用的 QAM 幅度判决器。

    使用方式：

        decider = QAMAmplitudeDecider()
        decider.fit(first_half_symbols)      # 只用前半段拟合
        decision = decider.predict(block)    # 在后半段块上判决
    """

    def __init__(self, candidates: Optional[Iterable[ConstellationCandidate]]
                 = None):
        self.candidates = (list(candidates) if candidates is not None
                           else build_default_candidates())
        if not self.candidates:
            raise ValueError('至少需要一个候选星座')
        self.fits_: Dict[str, AmplitudeFit] = {}
        self.amplitude_scale_: Optional[float] = None

    def fit(self, symbols: np.ndarray,
            gain_starts: Sequence[float] = _GAIN_STARTS,
            sigma_starts: Sequence[float] = _SIGMA_STARTS,
            maxiter: int = 200) -> 'QAMAmplitudeDecider':
        """用传入符号（评估流程中为前半段）拟合所有候选。"""
        z = np.abs(np.asarray(symbols, dtype=complex).ravel())
        z = z[np.isfinite(z)]
        if z.size < 2:
            raise ValueError('拟合至少需要 2 个有限幅度符号')
        self.amplitude_scale_ = float(np.sqrt(np.mean(z * z)))
        if not np.isfinite(self.amplitude_scale_) or self.amplitude_scale_ <= 0:
            raise ValueError('前半段符号幅度无效')
        self.fits_ = {
            candidate.name: fit_amplitude_model(
                symbols,
                candidate,
                amplitude_scale=self.amplitude_scale_,
                gain_starts=gain_starts,
                sigma_starts=sigma_starts,
                maxiter=maxiter,
            )
            for candidate in self.candidates
        }
        return self

    def score(self, symbols: np.ndarray) -> OrderDecision:
        if not self.fits_:
            raise RuntimeError('判决器尚未拟合')
        return decide_order(symbols, self.fits_, self.candidates)

    def predict(self, symbols: np.ndarray) -> int:
        return self.score(symbols).order

    def fit_table(self) -> List[Dict]:
        return [self.fits_[c.name].to_dict() for c in self.candidates
                if c.name in self.fits_]

    def candidate_table(self) -> List[Dict]:
        return [c.to_dict() for c in self.candidates]