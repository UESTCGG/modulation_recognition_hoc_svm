# -*- coding: utf-8 -*-
"""digital80 可重复信号生成器。

生成 11 个数字调制（RRC 线性调制、正确半符号偏移的 OQPSK、连续相位
GMSK）以及 AM-DSB-WC / FM 误触发对照。所有随机性由
``(split, condition, class, snr, recording_index, purpose)`` 的 SHA-256
派生种子驱动，不依赖 Python hash 随机化。

波形约定
--------
- 生成时先在 8192 点录波上归一化到单位复 RMS，再加 AWGN；
- 损伤只包含随机载波相位、符号定时偏移、相对 Rs 的小 CFO；
- Q15 量化由 framing.quantize_q15 统一执行，本模块保留浮点波形；
- 符号中心时间与损伤参数写入 meta，仅供审计，不进入模型输入。
"""

from __future__ import annotations

import hashlib
import math
from typing import Dict, Optional

import numpy as np
from scipy.special import erfc

from src.classification.qam_amplitude import build_default_candidates
from src.preprocessing.qam_synthetic_85 import rrc_pulse

from . import config as C


# ============================================================
# 种子
# ============================================================

def derive_seed(split: str, condition_id: str, class_name: str,
                snr_db: float, recording_index: int, purpose: str) -> int:
    """由预登记字段派生稳定的 32 位种子（不依赖 PYTHONHASHSEED）。"""
    key = "|".join([
        C.DEV_SEED_NAMESPACE if split == "dev" else C.FINAL_SEED_NAMESPACE,
        str(split), str(condition_id), str(class_name),
        f"{float(snr_db):.3f}", str(int(recording_index)),
        str(purpose), str(C.GLOBAL_SEED),
    ])
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2 ** 32 - 1)


# ============================================================
# 星座
# ============================================================

def _odd_levels(n_levels: int) -> np.ndarray:
    """返回 n_levels 个奇数电平，按平均能量归一化。"""
    levels = np.arange(-(n_levels - 1), n_levels, 2, dtype=float)
    return levels / np.sqrt(np.mean(levels ** 2))


def _unipolar_levels(n_levels: int, offset: float) -> np.ndarray:
    """单极性 ASK 电平：offset, offset+1, ..., offset+n_levels-1。

    RadioML 训练行的 ASK 有强载波分量（train-only 估计
    |mean(z)|/std(|z|) 约 1.6~1.7），对应带小直流偏置的单极性电平；
    纯零均值双极性 ASK 会被冻结树的 digital 节点误路由到 PSK。
    偏置 0.25 时 4ASK/8ASK 的载波比与训练域一致。
    """
    levels = np.arange(n_levels, dtype=float) + float(offset)
    return levels / np.sqrt(np.mean(levels ** 2))


# train-only 载波比校准：4ASK 0.25，8ASK 0.75（见
# results/digital80/evidence/rate_evidence.json 与自检 anchor）。
_ASK_OFFSETS = {"4ASK": 0.25, "8ASK": 0.75}
_QAM_CANDIDATES = {c.name: c for c in build_default_candidates()}


def constellation_for(class_name: str) -> np.ndarray:
    """返回某类别用于生成的复星座（平均能量 1）。"""
    if class_name in _ASK_OFFSETS:
        order = 4 if class_name == "4ASK" else 8
        return _unipolar_levels(order, _ASK_OFFSETS[class_name]).astype(
            complex)
    if class_name == "BPSK":
        return np.array([-1.0, 1.0], dtype=complex)
    if class_name in ("QPSK", "OQPSK"):
        return (np.array([-1 - 1j, -1 + 1j, 1 - 1j, 1 + 1j])
                / math.sqrt(2.0))
    if class_name == "8PSK":
        k = np.arange(8, dtype=float)
        return np.exp(1j * 2.0 * np.pi * k / 8.0)
    if class_name in C.GENERATOR["qam_shape"]:
        return _QAM_CANDIDATES[C.GENERATOR["qam_shape"][class_name]].points
    raise ValueError(f"不支持的星座类别: {class_name}")


# ============================================================
# 基础工具
# ============================================================

def _unit_rms(x: np.ndarray) -> np.ndarray:
    rms = float(np.sqrt(np.mean(np.abs(x) ** 2)))
    if not np.isfinite(rms) or rms <= 0.0:
        raise RuntimeError("波形 RMS 无效")
    return x / rms


def _bandlimited_noise(n: int, rng: np.random.RandomState,
                       cutoff_cycles_per_sample: float) -> np.ndarray:
    """零均值、单位方差的低通实噪声。"""
    w = rng.randn(int(n))
    spec = np.fft.rfft(w)
    freqs = np.fft.rfftfreq(int(n))
    spec[freqs > float(cutoff_cycles_per_sample)] = 0.0
    out = np.fft.irfft(spec, int(n))
    out = out - np.mean(out)
    std = float(np.std(out))
    if not np.isfinite(std) or std <= 0.0:
        raise RuntimeError("低通噪声方差无效")
    return out / std


def _add_awgn(clean: np.ndarray, snr_db: float,
              rng: np.random.RandomState) -> Dict:
    """按复样本 SNR 加噪；clean 必须已归一化为单位复 RMS。"""
    noise_var = float(10.0 ** (-float(snr_db) / 10.0))
    sigma = math.sqrt(noise_var / 2.0)
    noise = sigma * (rng.randn(clean.size) + 1j * rng.randn(clean.size))
    noisy = clean + noise
    measured = 10.0 * math.log10(
        float(np.mean(np.abs(clean) ** 2))
        / float(np.mean(np.abs(noise) ** 2)))
    return {
        "x": noisy,
        "noise_var": noise_var,
        "snr_measured_db": float(measured),
        "noise_rms": float(np.sqrt(np.mean(np.abs(noise) ** 2))),
    }


def _apply_cfo_phase(x: np.ndarray, phase: float,
                     cfo_cycles_per_sample: float) -> np.ndarray:
    n = np.arange(x.size, dtype=float)
    return x * np.exp(1j * (float(phase)
                            + 2.0 * np.pi * float(cfo_cycles_per_sample) * n))


# ============================================================
# 线性调制（RRC）
# ============================================================

def synthesize_linear(
    class_name: str,
    rho: float,
    n_samples: int,
    rng: np.random.RandomState,
    *,
    beta: float,
    span: int,
    timing_offset_symbols: float,
) -> Dict:
    """在生成时钟 Fs 下直接合成 RRC 线性调制（分数符号周期）。

    使用与 qam_synthetic_85.generate_rrc_qam 相同的连续时间 RRC 求和
    方式；OQPSK 的 Q 路相对 I 路延迟 0.5 个符号周期。
    """
    if class_name in ("OQPSK", "GMSK"):
        raise ValueError("OQPSK/GMSK 使用专用合成路径")
    points = constellation_for(class_name)
    T = 1.0 / float(rho)
    # 前置随机符号：使输出第 0 点已经处于稳态，首窗不是突发起点。
    n_pre = int(span) + 4
    margin = int(math.ceil((n_pre + float(span)) * T)) + 4
    total = int(n_samples) + 2 * margin

    n_main = int(math.ceil((n_samples + float(span) * T) * rho)) + int(span) + 8
    n_sym = n_pre + n_main
    sym_idx = rng.randint(0, points.size, size=n_sym)
    symbols = points[sym_idx]
    k_idx = np.arange(-n_pre, n_main, dtype=float)
    centers = margin + timing_offset_symbols * T + k_idx * T

    wave = np.zeros(total, dtype=complex)
    for k in range(n_sym):
        c = centers[k]
        lo = max(0, int(math.floor(c - span * T)))
        hi = min(total - 1, int(math.ceil(c + span * T)))
        if hi < lo:
            continue
        idx_i = np.arange(lo, hi + 1, dtype=np.int64)
        idx_f = idx_i.astype(float)
        wave[idx_i] += symbols[k] * rrc_pulse((idx_f - c) / T, beta=beta)

    out = wave[margin:margin + int(n_samples)]
    return {
        "x": out,
        "symbols": symbols,
        "symbol_times": centers - margin,
        "n_symbols": n_sym,
        "n_pre_symbols": int(n_pre),
        "steady_state": True,
        "pulse": "rrc",
        "beta": float(beta),
        "span": int(span),
    }


def synthesize_oqpsk(
    rho: float,
    n_samples: int,
    rng: np.random.RandomState,
    *,
    beta: float,
    span: int,
    timing_offset_symbols: float,
    q_offset_symbols: float,
) -> Dict:
    """OQPSK：I/Q 两路独立 QPSK 符号，Q 路延迟 0.5 个符号周期。"""
    # OQPSK 的 I/Q 两路各是实 BPSK（±1），Q 路整体延迟半个符号；
    # 不能把复 QPSK 点同时塞进 I/Q 两路，否则会变成两路 QPSK 叠加。
    points = np.array([-1.0, 1.0], dtype=float)
    T = 1.0 / float(rho)
    n_pre = int(span) + 4
    margin = int(math.ceil((n_pre + float(span)) * T)) + 4
    total = int(n_samples) + 2 * margin

    n_main = int(math.ceil((n_samples + float(span) * T) * rho)) + int(span) + 8
    n_sym = n_pre + n_main
    i_symbols = points[rng.randint(0, points.size, size=n_sym)]
    q_symbols = points[rng.randint(0, points.size, size=n_sym)]
    k_idx = np.arange(-n_pre, n_main, dtype=float)
    i_centers = margin + timing_offset_symbols * T + k_idx * T
    q_centers = i_centers + float(q_offset_symbols) * T

    wave = np.zeros(total, dtype=complex)
    for k in range(n_sym):
        for sym, c, is_q in ((i_symbols[k], i_centers[k], False),
                             (q_symbols[k], q_centers[k], True)):
            lo = max(0, int(math.floor(c - span * T)))
            hi = min(total - 1, int(math.ceil(c + span * T)))
            if hi < lo:
                continue
            idx_i = np.arange(lo, hi + 1, dtype=np.int64)
            idx_f = idx_i.astype(float)
            pulse = sym * rrc_pulse((idx_f - c) / T, beta=beta)
            wave[idx_i] += (1j * pulse) if is_q else pulse

    out = wave[margin:margin + int(n_samples)]
    return {
        "x": out,
        "i_symbols": i_symbols,
        "q_symbols": q_symbols,
        "i_symbol_times": i_centers - margin,
        "q_symbol_times": q_centers - margin,
        "q_offset_symbols": float(q_offset_symbols),
        "n_symbols": n_sym,
        "n_pre_symbols": int(n_pre),
        "steady_state": True,
        "pulse": "rrc",
        "beta": float(beta),
        "span": int(span),
    }


# ============================================================
# GMSK（连续相位）
# ============================================================

def _gaussian_freq_pulse_samples(u: np.ndarray, sps: int,
                                 bt: float) -> np.ndarray:
    """GMSK 高斯频率脉冲，时间以符号为单位，返回 cycles/sample。

    定义：
      g(t) = 1/(2T) [ Q(c*(t/T-1/2)) - Q(c*(t/T+1/2)) ]
      c = 2*pi*BT/sqrt(ln 2)
    满足 int g dt = 1/2；配合 h=0.5 时每符号相位变化 ±pi/2。
    """
    u = np.asarray(u, dtype=float)
    c = 2.0 * math.pi * float(bt) / math.sqrt(math.log(2.0))
    q1 = 0.5 * erfc(c * (u - 0.5) / math.sqrt(2.0))
    q2 = 0.5 * erfc(c * (u + 0.5) / math.sqrt(2.0))
    # 时间单位为符号；换算到“每采样”需除以 sps。
    return (q1 - q2) / (2.0 * float(sps))


def synthesize_gmsk(
    rho: float,
    n_samples: int,
    rng: np.random.RandomState,
    *,
    bt: float,
    h: float,
    timing_offset_symbols: float,
    min_internal_sps: int,
) -> Dict:
    """GMSK：高斯滤波 NRZ 频率脉冲 + 连续相位积分。

    为避免在低采样率下积分误差，内部按整数 sps 生成，再按精确有理
    倍率抽取到目标生成时钟；抽取后符号率严格等于设计 Rs。
    """
    frac = C.rho_fraction(rho)
    p, q = int(frac.numerator), int(frac.denominator)
    if p <= 0 or q <= 0:
        raise ValueError(f"rho 有理数无效: {rho}")
    m = max(1, int(math.ceil(float(min_internal_sps) / float(q))))
    sps_int = q * m
    decim = p * m
    # 输出 n_samples 点，对应内部 n_samples*decim 点。
    n_int = int(n_samples) * decim

    # 前置 8 个随机比特，保证输出第 0 点已经处于连续相位稳态。
    n_pre = 8
    margin_sym = n_pre + 5
    n_main = int(math.ceil(n_int / sps_int)) + margin_sym + 4
    n_bits = n_pre + n_main
    total_int = n_int + 2 * margin_sym * sps_int + 8
    bits = rng.randint(0, 2, size=n_bits).astype(float) * 2.0 - 1.0
    k_idx = np.arange(-n_pre, n_main, dtype=float)
    centers = (margin_sym * sps_int
               + timing_offset_symbols * sps_int
               + k_idx * sps_int)

    support = 4 * sps_int
    freq = np.zeros(total_int, dtype=float)
    for k in range(n_bits):
        c = centers[k]
        lo = max(0, int(math.floor(c - support)))
        hi = min(total_int - 1, int(math.ceil(c + support)))
        if hi < lo:
            continue
        idx_i = np.arange(lo, hi + 1, dtype=np.int64)
        idx_f = idx_i.astype(float)
        u = (idx_f - c) / float(sps_int)
        freq[idx_i] += bits[k] * _gaussian_freq_pulse_samples(
            u, sps_int, bt)

    phase = 2.0 * np.pi * float(h) * np.cumsum(freq)
    x_int = np.exp(1j * phase)
    start = margin_sym * sps_int
    x_dec = x_int[start:start + n_int:decim]
    if x_dec.size != int(n_samples):
        raise RuntimeError(
            f"GMSK 抽取长度错误: {x_dec.size} != {n_samples}")
    return {
        "x": x_dec,
        "bits": bits,
        "bit_times": (centers - start) / float(decim),
        "n_bits": int(n_bits),
        "n_pre_bits": int(n_pre),
        "steady_state": True,
        "internal_sps": int(sps_int),
        "decimation": int(decim),
        "bt": float(bt),
        "h": float(h),
    }


# ============================================================
# 模拟对照
# ============================================================

def synthesize_am_dsb_wc(
    n_samples: int,
    rng: np.random.RandomState,
    *,
    cutoff: float,
    depth: float,
) -> Dict:
    msg = _bandlimited_noise(n_samples, rng, cutoff)
    msg = msg / float(np.max(np.abs(msg))) * float(depth)
    x = (1.0 + msg).astype(complex)
    return {
        "x": x,
        "message": msg,
        "modulation_depth": float(depth),
        "message_cutoff_cycles_per_sample": float(cutoff),
    }


def synthesize_fm(
    n_samples: int,
    rng: np.random.RandomState,
    *,
    cutoff: float,
    peak_deviation: float,
) -> Dict:
    msg = _bandlimited_noise(n_samples, rng, cutoff)
    msg = msg / float(np.max(np.abs(msg)))
    phase = 2.0 * np.pi * float(peak_deviation) * np.cumsum(msg)
    x = np.exp(1j * phase)
    return {
        "x": x,
        "message": msg,
        "peak_deviation_cycles_per_sample": float(peak_deviation),
        "message_cutoff_cycles_per_sample": float(cutoff),
    }


# ============================================================
# 录波级入口
# ============================================================

def generate_recording(
    *,
    split: str,
    condition_id: str,
    condition: Dict,
    class_name: str,
    snr_db: float,
    recording_index: int,
    generator: Optional[Dict] = None,
    allow_final: bool = False,
) -> Dict:
    """生成一条 8192 点复基带录波（单位复 RMS + AWGN）。

    ``snr_db`` 是原始预登记口径：**复样本 SNR**（每复样点信号功率/
    噪声功率），不是 Es/N0。若需换算，按离散时间关系
    ``Es/N0_dB = sample_SNR_dB - 10*log10(rho)``；本函数只把该等价
    值写入审计字段，不参与加噪。

    ``allow_final`` 是给将来独立验收入口的显式开关：默认 False 时
    ``split='final'`` 直接抛错；本阶段所有开发/基准调用只允许 dev。
    """
    gen = dict(C.GENERATOR if generator is None else generator)
    if split == "final":
        if not allow_final:
            raise RuntimeError(
                "本阶段禁止生成终验集 IQ；final 条件只登记不生成。"
                "独立验收入口必须显式传入 allow_final=True。")
    elif split != "dev":
        raise ValueError(
            f"开发入口只允许 split='dev'，实际为 {split!r}")
    rho = float(condition["rho"])
    n_samples = int(gen["n_samples"])
    sample_snr_db = float(snr_db)
    esn0_equivalent_db = sample_snr_db - 10.0 * math.log10(rho)

    seed_symbols = derive_seed(
        split, condition_id, class_name, snr_db, recording_index, "symbols")
    seed_impairments = derive_seed(
        split, condition_id, class_name, snr_db, recording_index,
        "impairments")
    sym_rng = np.random.RandomState(seed_symbols)
    imp_rng = np.random.RandomState(seed_impairments)

    phase = float(imp_rng.uniform(0.0, 2.0 * np.pi))
    tau_sym = float(imp_rng.uniform(0.0, 1.0))
    # RadioML 论文 Table I 的载波频偏为 N(0, clk)，clk=1e-4；
    # 用固定的 cycles/sample 分布，避免随 rho 放大成过强损伤。
    cfo_cps = float(imp_rng.normal(0.0, 1.0e-4))

    meta: Dict = {
        "class_name": class_name,
        "split": split,
        "condition_id": condition_id,
        "fs_hz": float(condition["fs_hz"]),
        "rs_hz": float(condition["rs_hz"]),
        "rho": rho,
        "snr_db": sample_snr_db,
        "sample_snr_db_target": sample_snr_db,
        "esn0_equivalent_db": esn0_equivalent_db,
        "snr_kind": (
            "sample SNR per complex sample (original pre-registration); "
            "Es/N0 equivalent = sample - 10log10(rho) for audit only"),
        "recording_index": int(recording_index),
        "seed_symbols": int(seed_symbols),
        "seed_impairments": int(seed_impairments),
        "carrier_phase_rad": phase,
        "timing_offset_symbols": tau_sym,
        "cfo_rel_to_rs": cfo_cps / rho,
        "cfo_cycles_per_sample": cfo_cps,
        "n_samples": n_samples,
        "q15_scale": float(C.Q15_SCALE),
    }

    if class_name in ("AM-DSB-WC", "FM"):
        if class_name == "AM-DSB-WC":
            cfg = gen["am_dsb_wc"]
            syn = synthesize_am_dsb_wc(
                n_samples, sym_rng,
                cutoff=float(cfg["message_cutoff_cycles_per_sample"]),
                depth=float(cfg["modulation_depth"]))
        else:
            cfg = gen["fm"]
            syn = synthesize_fm(
                n_samples, sym_rng,
                cutoff=float(cfg["message_cutoff_cycles_per_sample"]),
                peak_deviation=float(
                    cfg["peak_deviation_cycles_per_sample"]))
        # 对照信号无符号时钟；使用与数字信号同一量级的固定 CFO。
        cfo_cps = float(imp_rng.normal(0.0, 1.0e-4))
        meta["cfo_cycles_per_sample"] = cfo_cps
        clean = _apply_cfo_phase(syn["x"], phase, cfo_cps)
        clean = _unit_rms(clean)
    elif class_name == "GMSK":
        syn = synthesize_gmsk(
            rho, n_samples, sym_rng,
            bt=float(gen["gmsk_bt"]),
            h=float(gen["gmsk_h"]),
            timing_offset_symbols=tau_sym,
            min_internal_sps=int(gen["gmsk_internal_min_sps"]))
        clean = _apply_cfo_phase(syn["x"], phase, meta["cfo_cycles_per_sample"])
        clean = _unit_rms(clean)
    elif class_name == "OQPSK":
        syn = synthesize_oqpsk(
            rho, n_samples, sym_rng,
            beta=float(gen["rrc_beta"]),
            span=int(gen["rrc_span_symbols"]),
            timing_offset_symbols=tau_sym,
            q_offset_symbols=float(gen["oqpsk_q_offset_symbols"]))
        clean = _apply_cfo_phase(syn["x"], phase, meta["cfo_cycles_per_sample"])
        clean = _unit_rms(clean)
    else:
        syn = synthesize_linear(
            class_name, rho, n_samples, sym_rng,
            beta=float(gen["rrc_beta"]),
            span=int(gen["rrc_span_symbols"]),
            timing_offset_symbols=tau_sym)
        clean = _apply_cfo_phase(syn["x"], phase, meta["cfo_cycles_per_sample"])
        clean = _unit_rms(clean)

    awgn = _add_awgn(clean, sample_snr_db, imp_rng)
    meta.update({
        "snr_measured_db": awgn["snr_measured_db"],
        "noise_var": awgn["noise_var"],
        "noise_rms": awgn["noise_rms"],
        "clean_peak_abs": float(np.max(np.abs(clean))),
        "clean_complex_rms": float(np.sqrt(np.mean(np.abs(clean) ** 2))),
        "x_peak_abs": float(np.max(np.abs(awgn["x"]))),
        "x_complex_rms": float(np.sqrt(np.mean(np.abs(awgn["x"]) ** 2))),
    })
    # 只保留标量摘要，不返回大数组。
    _array_keys = {
        "x", "symbols", "i_symbols", "q_symbols", "bits", "message",
        "symbol_times", "i_symbol_times", "q_symbol_times", "bit_times",
    }
    syn_summary = {
        k: v for k, v in syn.items()
        if k not in _array_keys and np.isscalar(v)
    }
    if class_name in ("AM-DSB-WC", "FM"):
        meta["steady_state"] = True
        meta["n_pre_symbols"] = 0
        meta["waveform_start"] = "continuous (no symbol burst)"
    else:
        meta["steady_state"] = bool(syn_summary.get("steady_state", False))
        meta["n_pre_symbols"] = int(
            syn_summary.get("n_pre_symbols",
                            syn_summary.get("n_pre_bits", 0)))
        meta["waveform_start"] = (
            "steady state with preceding random symbols")
    return {
        "x": awgn["x"].astype(np.complex128, copy=False),
        "clean": clean.astype(np.complex128, copy=False),
        "meta": meta,
        "synth_summary": syn_summary,
    }


# ============================================================
# 自检辅助
# ============================================================

def gmsk_pulse_area_check(bt: float, sps: int = 256,
                          half_symbols: int = 16) -> float:
    """数值检查 GMSK 频率脉冲积分是否等于 1/2。"""
    u = np.linspace(-half_symbols, half_symbols, 20001)
    g = _gaussian_freq_pulse_samples(u, sps, bt)
    # g 的单位是 cycles/sample；对“采样”积分需乘 sps（每符号采样数）。
    return float(np.trapz(g * sps, u))


def constellation_energy_check(class_name: str) -> Dict:
    pts = constellation_for(class_name)
    return {
        "class_name": class_name,
        "n_points": int(pts.size),
        "mean_energy": float(np.mean(np.abs(pts) ** 2)),
        "min_distance": float(_min_distance(pts)),
    }


def _min_distance(points: np.ndarray) -> float:
    p = np.asarray(points, dtype=complex).ravel()
    d = np.abs(p[:, None] - p[None, :])
    d[np.diag_indices_from(d)] = np.inf
    return float(np.min(d))