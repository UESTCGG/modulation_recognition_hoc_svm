# -*- coding: utf-8 -*-
"""digital80 数字分支整改：多速率训练数据、输入通道与分层 IQ 网络。

本模块只服务本次整改候选（``digital80_*`` 命名空间）：

- 训练/验证数据全部由冻结的 ``src.digital80`` 生成器按独立
  ``condition_id`` 与录波 index 重新生成，不使用正式 dev 录波，
  也不触碰 ``src/digital80`` 与 ``results/digital80`` 的任何文件；
- 输入是 1024 点 Q15 往返后的原始 IQ 帧，只做逐帧复 RMS 归一化，
  不读取真实 Rs、标签、设备类别或录波上下文；
- 网络共享一个多尺度一维残差编码器，输出 root / digital 家族 /
  家族叶子 / 模拟二类 / 扁平 13 类辅助得分，供完整树路由使用。

本文件中的所有注释均为 UTF-8。
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.digital80 import config as C
from src.digital80.framing import quantize_q15
from src.digital80.generator import derive_seed, generate_recording

# ============================================================
# 类别与树索引
# ============================================================

MODEL_CLASSES: List[str] = list(C.MODEL_CLASSES)
DIGITAL_CLASSES: List[str] = list(C.DIGITAL_CLASSES)
CONTROL_CLASSES: List[str] = list(C.CONTROL_CLASSES)
ALL_CLASSES: List[str] = DIGITAL_CLASSES + CONTROL_CLASSES
CLASS_INDEX: Dict[str, int] = {name: i for i, name in enumerate(MODEL_CLASSES)}

# 数字家族在 13 类树中的孩子顺序（与 hierarchical.TREE_CONFIG_2018 一致）
FAMILY_ORDER: List[str] = [
    "digital_ask", "digital_psk", "digital_qam", "digital_gmsk_oqpsk",
]
FAMILY_TREE_INDEX: Dict[str, int] = {
    name: C.FAMILY_CHILD_INDEX[name] for name in FAMILY_ORDER
}
# 每个家族在本候选里的叶子顺序（直接映射到树内叶子孩子索引）
FAMILY_CLASSES: Dict[str, List[str]] = {
    "digital_ask": ["4ASK", "8ASK"],
    "digital_psk": ["BPSK", "QPSK", "8PSK"],
    "digital_qam": ["16QAM", "32QAM", "64QAM", "128QAM"],
    "digital_gmsk_oqpsk": ["GMSK", "OQPSK"],
}
FAMILY_LEAF_TREE_INDEX: Dict[str, List[int]] = {
    fam: [C.LEAF_CHILD_INDEX[name] for name in names]
    for fam, names in FAMILY_CLASSES.items()
}
ANALOG_CLASSES: List[str] = ["AM-DSB-WC", "FM"]
ANALOG_CLASS_INDEX: List[int] = [CLASS_INDEX[name] for name in ANALOG_CLASSES]

DIGITAL_INDEX_SET = set(C.DIGITAL_MODEL_INDICES.values())

# ============================================================
# 训练/验证条件（预登记）
# ============================================================
#
# 说明：生成器的离散时间波形只由归一化符号率 rho = Rs/Fs 决定；
# 绝对 Fs/Rs 仅写入元数据。为满足“覆盖不同 Rs/Fs”，每个速率条件
# 轮换不同的绝对采样率，但训练不依赖绝对采样率。
#
# 训练速率在 dev 速率（0.16/0.20/0.24/0.28/0.32）与终验速率
# （0.18/0.07）附近留出间隔：不生成任何与这些精确速率相同的训练
# 条件，只用两侧相邻速率做插值覆盖。终验 split 与种子命名空间
# 从未被本模块使用。

# 训练归一化符号率网格（cycles/sample）
TRAIN_RATES: Tuple[float, ...] = (
    0.058, 0.064, 0.076, 0.084, 0.093, 0.102, 0.112, 0.123,
    0.135, 0.147, 0.155, 0.166, 0.175, 0.186, 0.194, 0.208,
    0.222, 0.234, 0.246, 0.260, 0.273, 0.287, 0.301, 0.314,
    0.327, 0.345, 0.368, 0.395, 0.425,
)

# 验证速率取训练网格的中间值，专门检查速率插值而不是记录记忆；
# 同时与 dev 精确速率（0.16/0.20/0.24/0.28/0.32）及终验速率
# （0.18/0.07）保持至少约 0.008 的间隔。
VAL_RATES: Tuple[float, ...] = (
    0.081, 0.089, 0.108, 0.128, 0.140, 0.151, 0.171, 0.190,
    0.215, 0.228, 0.253, 0.267, 0.294, 0.336, 0.357, 0.382,
    0.410,
)

TRAIN_SNRS: Tuple[float, ...] = (10.0, 12.0, 14.0, 16.0, 18.0,
                                 20.0, 22.0, 24.0, 26.0, 28.0)
VAL_SNRS: Tuple[float, ...] = (12.0, 18.0, 24.0)

TRAIN_RECORDINGS_PER_CELL = 3
VAL_RECORDINGS_PER_CELL = 1
TRAIN_REC_INDEX_BASE = 1000
VAL_REC_INDEX_BASE = 5000
TRAIN_FRAME_STRIDE = 512       # 8192 点录波切 15 个重叠训练窗
VAL_FRAME_STRIDE = C.FRAME_LEN  # 验证窗与正式 grid 一致：8 个非重叠窗

# 绝对 Fs 轮换表；不包含 dev/终验使用的 4.0/4.8/5.6/6.4/7.68/8.0/9.6 MHz
FS_ROTATION_HZ: Tuple[float, ...] = (
    3_200_000.0, 4_160_000.0, 5_280_000.0,
    6_720_000.0, 8_320_000.0, 10_240_000.0,
)

# 成形/幅度增广的固定权重（按稳定哈希抽取，保证可复现）
_BETA_CHOICES = (0.35, 0.30, 0.40, 0.25, 0.45)
_BETA_WEIGHTS = (0.40, 0.20, 0.20, 0.10, 0.10)
_QOFF_CHOICES = (0.50, 0.45, 0.55)
_QOFF_WEIGHTS = (0.50, 0.25, 0.25)
_BT_CHOICES = (0.30, 0.25, 0.35)
_BT_WEIGHTS = (0.50, 0.25, 0.25)
_GAIN_CHOICES = (1.00, 0.80, 1.25)
_GAIN_WEIGHTS = (0.50, 0.25, 0.25)

DATASET_SCHEMA = "digital80.remediation.dataset.v1"
PLAN_SCHEMA = "digital80.remediation.plan.v1"

# 本候选所有训练/验证条件统一使用的随机命名空间前缀
TRAIN_CONDITION_PREFIX = "TR"
VAL_CONDITION_PREFIX = "VA"

SNR_KIND = "sample SNR per complex sample"


def generator_source_hashes() -> Dict[str, str]:
    """记录冻结生成器源文件 SHA256，便于检测训练/评分口径漂移。"""
    import glob
    base = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "digital80")
    out: Dict[str, str] = {}
    for path in sorted(glob.glob(os.path.join(base, "*.py"))):
        with open(path, "rb") as f:
            out[os.path.basename(path)] = hashlib.sha256(
                f.read()).hexdigest()
    return out


# ============================================================
# 稳定哈希与条件规划
# ============================================================

def stable_u32(*parts) -> int:
    """与 PYTHONHASHSEED 无关的稳定 32 位整数哈希。"""
    key = "|".join(str(p) for p in parts)
    return int.from_bytes(
        hashlib.sha256(key.encode("utf-8")).digest()[:4], "little")


def _weighted_pick(choices: Sequence[float], weights: Sequence[float],
                   u32: int) -> float:
    total = float(sum(weights))
    x = (int(u32) % 1_000_003) / 1_000_003.0 * total
    acc = 0.0
    for c, w in zip(choices, weights):
        acc += float(w)
        if x <= acc:
            return float(c)
    return float(choices[-1])


def choose_variant(condition_id: str, class_name: str, snr_db: float,
                   recording_index: int) -> Dict:
    """按稳定哈希为一条录波选择成形/幅度增广参数。"""
    base = ("digital80-remediation-variant-v1", condition_id,
            class_name, f"{float(snr_db):.3f}", int(recording_index))
    beta = _weighted_pick(_BETA_CHOICES, _BETA_WEIGHTS,
                          stable_u32(*base, "beta"))
    qoff = _weighted_pick(_QOFF_CHOICES, _QOFF_WEIGHTS,
                          stable_u32(*base, "qoff"))
    bt = _weighted_pick(_BT_CHOICES, _BT_WEIGHTS,
                        stable_u32(*base, "gmsk_bt"))
    gain = _weighted_pick(_GAIN_CHOICES, _GAIN_WEIGHTS,
                          stable_u32(*base, "gain"))
    return {
        "rrc_beta": float(beta),
        "oqpsk_q_offset_symbols": float(qoff),
        "gmsk_bt": float(bt),
        "amplitude_gain": float(gain),
    }


def build_plan(split: str) -> Dict:
    """构建训练或验证的完整条件/录波计划（不生成 IQ）。"""
    if split not in ("train", "val"):
        raise ValueError(f"split 必须是 train/val，实际 {split}")
    rates = TRAIN_RATES if split == "train" else VAL_RATES
    snrs = TRAIN_SNRS if split == "train" else VAL_SNRS
    n_rec = (TRAIN_RECORDINGS_PER_CELL if split == "train"
             else VAL_RECORDINGS_PER_CELL)
    idx_base = (TRAIN_REC_INDEX_BASE if split == "train"
                else VAL_REC_INDEX_BASE)
    prefix = (TRAIN_CONDITION_PREFIX if split == "train"
              else VAL_CONDITION_PREFIX)
    stride = (TRAIN_FRAME_STRIDE if split == "train"
              else VAL_FRAME_STRIDE)

    cells: List[Dict] = []
    for rate_idx, rho in enumerate(rates):
        fs_hz = FS_ROTATION_HZ[rate_idx % len(FS_ROTATION_HZ)]
        condition_id = f"{prefix}_r{float(rho):.6f}"
        condition = {
            "split": "dev",   # 仅作为生成器种子命名空间，不是正式 dev 划分
            "fs_hz": float(fs_hz),
            "rs_hz": float(rho) * float(fs_hz),
            "rho": float(rho),
            "label": (f"remediation {split} rate {rho:.4f} "
                      f"(seed namespace only)"),
        }
        for snr_db in snrs:
            for class_name in ALL_CLASSES:
                for k in range(int(n_rec)):
                    rec_idx = int(idx_base + k)
                    variant = choose_variant(
                        condition_id, class_name, snr_db, rec_idx)
                    cells.append({
                        "split": split,
                        "condition_id": condition_id,
                        "condition": condition,
                        "rho": float(rho),
                        "fs_hz": float(fs_hz),
                        "rs_hz": float(condition["rs_hz"]),
                        "snr_db": float(snr_db),
                        "class_name": class_name,
                        "recording_index": rec_idx,
                        "variant": variant,
                    })
    return {
        "schema": PLAN_SCHEMA,
        "split": split,
        "rates": [float(v) for v in rates],
        "snrs_db": [float(v) for v in snrs],
        "recordings_per_cell": int(n_rec),
        "recording_index_base": int(idx_base),
        "frame_stride": int(stride),
        "condition_prefix": prefix,
        "snr_kind": SNR_KIND,
        "cells": cells,
        "condition_ids": sorted({c["condition_id"] for c in cells}),
        "n_cells": int(len(cells)),
        "n_frames_per_cell": int(
            (C.N_SAMPLES_PER_RECORDING - C.FRAME_LEN) // stride + 1),
    }


# ============================================================
# 数据集生成
# ============================================================

def _hash_complex(x: np.ndarray) -> str:
    return hashlib.sha256(
        np.asarray(x, dtype=np.complex128).tobytes()).hexdigest()


def _frames_from_wave(x: np.ndarray, stride: int) -> np.ndarray:
    """把 8192 点录波切成 (n, 2, 1024) float16 帧。"""
    x = np.asarray(x, dtype=np.complex128).ravel()
    starts = list(range(0, x.size - C.FRAME_LEN + 1, int(stride)))
    out = np.empty((len(starts), 2, C.FRAME_LEN), dtype=np.float16)
    for k, s in enumerate(starts):
        seg = x[s:s + C.FRAME_LEN]
        out[k, 0] = seg.real.astype(np.float16)
        out[k, 1] = seg.imag.astype(np.float16)
    return out


def label_arrays_for_class(class_name: str) -> Dict[str, int]:
    """返回某类别在根/家族/家族叶子/模拟/扁平 13 类中的标签。"""
    y13 = int(CLASS_INDEX[class_name])
    if class_name in CONTROL_CLASSES:
        return {
            "y13": y13,
            "root": 0,
            "family": -1,
            "leaf": -1,
            "analog": ANALOG_CLASSES.index(class_name),
        }
    family = C.FAMILY_OF_CLASS[class_name]
    family_local = FAMILY_ORDER.index(family)
    leaf_local = FAMILY_CLASSES[family].index(class_name)
    return {
        "y13": y13,
        "root": 1,
        "family": family_local,
        "leaf": leaf_local,
        "analog": -1,
    }


def generate_dataset(split: str, out_npz: str, out_manifest: str,
                     verbose: bool = True) -> Dict:
    """按登记计划生成训练/验证帧并落盘。

    只调用冻结生成器；每个录波记录原始波形 SHA256，供数据不重合
    审计。最终数组按 float16 保存，模型侧再用 float32 还原。
    """
    plan = build_plan(split)
    cells = plan["cells"]
    stride = int(plan["frame_stride"])
    n_frames_per_cell = int(plan["n_frames_per_cell"])
    n_total = len(cells) * n_frames_per_cell

    frames = np.empty((n_total, 2, C.FRAME_LEN), dtype=np.float16)
    y13 = np.empty(n_total, dtype=np.int16)
    root = np.empty(n_total, dtype=np.int8)
    family = np.empty(n_total, dtype=np.int8)
    leaf = np.empty(n_total, dtype=np.int8)
    analog = np.empty(n_total, dtype=np.int8)
    rates = np.empty(n_total, dtype=np.float32)
    snrs = np.empty(n_total, dtype=np.float32)
    rec_indices = np.empty(n_total, dtype=np.int32)
    frame_indices = np.empty(n_total, dtype=np.int16)

    manifest_rows: List[Dict] = []
    failures: List[str] = []
    pos = 0
    t0 = time.time()
    for cell_i, cell in enumerate(cells):
        cls = cell["class_name"]
        variant = cell["variant"]
        gen = dict(C.GENERATOR)
        gen["rrc_beta"] = float(variant["rrc_beta"])
        gen["oqpsk_q_offset_symbols"] = float(
            variant["oqpsk_q_offset_symbols"])
        gen["gmsk_bt"] = float(variant["gmsk_bt"])

        rec = generate_recording(
            split="dev",
            condition_id=cell["condition_id"],
            condition=cell["condition"],
            class_name=cls,
            snr_db=float(cell["snr_db"]),
            recording_index=int(cell["recording_index"]),
            generator=gen,
        )
        x_raw = rec["x"]
        gain = float(variant["amplitude_gain"])
        x = x_raw * gain
        quant = quantize_q15(x, C.Q15_SCALE)
        clip_total = int(quant["stats"]["clip_total"])
        if clip_total > 0:
            # 幅度增广导致 Q15 削波时回退到单位增益；不允许静默削波。
            gain = 1.0
            x = x_raw
            quant = quantize_q15(x, C.Q15_SCALE)
            clip_total = int(quant["stats"]["clip_total"])
            if clip_total > 0:
                failures.append(
                    f"{cell['condition_id']}/{cls}/"
                    f"{cell['recording_index']}: q15 clips={clip_total}")
        qframes = _frames_from_wave(quant["y"], stride)
        n = qframes.shape[0]
        frames[pos:pos + n] = qframes
        labels = label_arrays_for_class(cls)
        y13[pos:pos + n] = labels["y13"]
        root[pos:pos + n] = labels["root"]
        family[pos:pos + n] = labels["family"]
        leaf[pos:pos + n] = labels["leaf"]
        analog[pos:pos + n] = labels["analog"]
        rates[pos:pos + n] = float(cell["rho"])
        snrs[pos:pos + n] = float(cell["snr_db"])
        rec_indices[pos:pos + n] = int(cell["recording_index"])
        frame_indices[pos:pos + n] = np.arange(n, dtype=np.int16)
        manifest_rows.append({
            "class_name": cls,
            "condition_id": cell["condition_id"],
            "rho": float(cell["rho"]),
            "fs_hz": float(cell["fs_hz"]),
            "rs_hz": float(cell["rs_hz"]),
            "snr_db": float(cell["snr_db"]),
            "recording_index": int(cell["recording_index"]),
            "rrc_beta": float(variant["rrc_beta"]),
            "oqpsk_q_offset_symbols": float(
                variant["oqpsk_q_offset_symbols"]),
            "gmsk_bt": float(variant["gmsk_bt"]),
            "amplitude_gain": float(gain),
            "seed_symbols": int(derive_seed(
                "dev", cell["condition_id"], cls, cell["snr_db"],
                cell["recording_index"], "symbols")),
            "waveform_sha256": _hash_complex(x_raw),
            "n_frames": int(n),
            "q15_clip_total": int(clip_total),
            "q15_quant_snr_db": float(quant["stats"]["quant_snr_db"]),
            "snr_measured_db": float(rec["meta"]["snr_measured_db"]),
            "esn0_equivalent_db": float(
                rec["meta"].get("esn0_equivalent_db", float("nan"))),
            "snr_kind": str(rec["meta"].get("snr_kind", SNR_KIND)),
        })
        pos += n
        if verbose and (cell_i + 1) % 200 == 0:
            elapsed = time.time() - t0
            print(f"[digital80-{split}] {cell_i + 1}/{len(cells)} cells, "
                  f"{pos}/{n_total} frames, {elapsed:.1f}s", flush=True)

    if pos != n_total:
        raise RuntimeError(f"帧数不匹配: {pos} != {n_total}")

    os.makedirs(os.path.dirname(os.path.abspath(out_npz)), exist_ok=True)
    np.savez(
        out_npz,
        frames=frames,
        y13=y13,
        root=root,
        family=family,
        leaf=leaf,
        analog=analog,
        rate=rates,
        snr=snrs,
        recording_index=rec_indices,
        frame_index=frame_indices,
    )
    array_sha = hashlib.sha256(
        np.ascontiguousarray(frames).tobytes()).hexdigest()
    manifest = {
        "schema": DATASET_SCHEMA,
        "split": split,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "plan": {k: v for k, v in plan.items() if k != "cells"},
        "snr_kind": SNR_KIND,
        "snr_note": (
            "snr_db 为复样本 SNR（每复样点信号功率/噪声功率），"
            "与冻结配置的原始预登记口径一致；esn0_equivalent_db = "
            "snr_db - 10log10(rho) 只作审计。"),
        "generator_sources": generator_source_hashes(),
        "class_order": MODEL_CLASSES,
        "family_order": FAMILY_ORDER,
        "family_classes": FAMILY_CLASSES,
        "analog_classes": ANALOG_CLASSES,
        "generator_constant": {
            "rrc_span_symbols": C.GENERATOR["rrc_span_symbols"],
            "gmsk_h": C.GENERATOR["gmsk_h"],
            "gmsk_internal_min_sps":
                C.GENERATOR["gmsk_internal_min_sps"],
            "q15_scale": C.Q15_SCALE,
            "n_samples": C.N_SAMPLES_PER_RECORDING,
            "frame_len": C.FRAME_LEN,
        },
        "variant_policy": {
            "beta": {"choices": list(_BETA_CHOICES),
                     "weights": list(_BETA_WEIGHTS)},
            "oqpsk_q_offset": {"choices": list(_QOFF_CHOICES),
                               "weights": list(_QOFF_WEIGHTS)},
            "gmsk_bt": {"choices": list(_BT_CHOICES),
                        "weights": list(_BT_WEIGHTS)},
            "amplitude_gain": {"choices": list(_GAIN_CHOICES),
                               "weights": list(_GAIN_WEIGHTS)},
        },
        "total_frames": int(n_total),
        "total_recordings": int(len(cells)),
        "array_sha256": array_sha,
        "npz_sha256": hashlib.sha256(
            open(out_npz, "rb").read()).hexdigest(),
        "recordings": manifest_rows,
        "failures": failures,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_manifest)),
                exist_ok=True)
    tmp = out_manifest + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    os.replace(tmp, out_manifest)
    if verbose:
        print(f"[digital80-{split}] wrote {out_npz} "
              f"({n_total} frames, {time.time() - t0:.1f}s)", flush=True)
    return manifest


def load_dataset(npz_path: str) -> Dict[str, np.ndarray]:
    with np.load(npz_path) as data:
        return {k: data[k] for k in data.files}


# ============================================================
# 输入通道
# ============================================================

CHANNEL_NAMES = ("I", "Q", "envelope", "instfreq_over_pi")


def frames_to_raw_channels(frames: np.ndarray) -> np.ndarray:
    """把 (B,2,1024) 原始 Q15 帧转成 4 通道（未做数据集标准化）。

    只使用帧内 IQ：逐帧复 RMS 归一化 → I/Q、归一化包络、相邻
    相位差（除以 pi）。不读取 Rs、标签或录波上下文。
    """
    x = np.asarray(frames, dtype=np.float32)
    if x.ndim != 3 or x.shape[1] != 2:
        raise ValueError(f"frames 形状必须是 (B,2,N)，实际 {x.shape}")
    i = x[:, 0, :]
    q = x[:, 1, :]
    power = np.mean(i * i + q * q, axis=1)
    scale = 1.0 / np.sqrt(np.maximum(power, 1e-12))
    i = i * scale[:, None]
    q = q * scale[:, None]
    env = np.sqrt(i * i + q * q)
    z = i.astype(np.complex64) + 1j * q.astype(np.complex64)
    dphi = np.empty_like(i)
    dphi[:, 0] = 0.0
    dphi[:, 1:] = np.angle(z[:, 1:] * np.conj(z[:, :-1])) / np.pi
    return np.stack([i, q, env, dphi], axis=1)


def compute_channel_stats(frames: np.ndarray, max_frames: int = 20000,
                          seed: int = 20261206) -> Dict:
    """只用训练帧样本估计 4 通道均值/标准差。"""
    n = min(int(max_frames), len(frames))
    rng = np.random.RandomState(int(seed))
    idx = np.sort(rng.choice(len(frames), size=n, replace=False))
    ch = frames_to_raw_channels(frames[idx])
    mean = ch.mean(axis=(0, 2)).astype(np.float64)
    std = ch.std(axis=(0, 2)).astype(np.float64)
    std = np.maximum(std, 1e-6)
    return {
        "mean": mean.tolist(),
        "std": std.tolist(),
        "channel_names": list(CHANNEL_NAMES),
        "n_frames": int(n),
        "seed": int(seed),
    }


def apply_channel_stats(ch: np.ndarray, stats: Dict) -> np.ndarray:
    mean = np.asarray(stats["mean"], dtype=np.float32).reshape(1, -1, 1)
    std = np.asarray(stats["std"], dtype=np.float32).reshape(1, -1, 1)
    return (ch - mean) / std


def augment_batch(frames: np.ndarray, rng: np.random.RandomState,
                  max_cfo_cycles_per_sample: float = 0.0002) -> np.ndarray:
    """训练增广：逐帧随机载波相位 + 小 CFO（保持幅度/包络不变）。

    冻结生成器的 CFO 为 N(0, 1e-4) cycles/sample；这里只额外加
    很小的均匀 CFO，避免把远大于评分分布的频偏当成训练域。
    """
    x = np.asarray(frames, dtype=np.float32)
    n = x.shape[0]
    theta = rng.uniform(0.0, 2.0 * np.pi, size=n).astype(np.float32)
    cfo = rng.uniform(-float(max_cfo_cycles_per_sample),
                      float(max_cfo_cycles_per_sample),
                      size=n).astype(np.float32)
    t = np.arange(x.shape[2], dtype=np.float32)
    phase = theta[:, None] + 2.0 * np.pi * cfo[:, None] * t[None, :]
    rot = np.exp(1j * phase).astype(np.complex64)
    z = (x[:, 0, :] + 1j * x[:, 1, :]) * rot
    out = np.empty_like(x)
    out[:, 0, :] = z.real
    out[:, 1, :] = z.imag
    return out


def batch_to_model_input(frames: np.ndarray, stats: Dict,
                         rng: Optional[np.random.RandomState] = None,
                         train: bool = False) -> np.ndarray:
    x = np.asarray(frames, dtype=np.float32)
    if train and rng is not None:
        x = augment_batch(x, rng)
    ch = frames_to_raw_channels(x)
    return apply_channel_stats(ch, stats).astype(np.float32)


# ============================================================
# 分层解码
# ============================================================

def decode_hierarchical(logits: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """从各头 logits 解码完整树路由（不含 QAM 幅度分支）。

    ``logits`` 键：root/family/ask/psk/qam/gmsk_oqpsk/analog/flat。
    QAM 叶子这里先取 IQ 头结果，正式运行时再由混合门控覆盖。
    """
    root_pred = np.argmax(logits["root"], axis=1).astype(np.int32)  # 0=模拟,1=数字
    family_pred = np.argmax(logits["family"], axis=1).astype(np.int32)
    leaf_pred = np.full(len(root_pred), -1, dtype=np.int32)
    final_pred = np.full(len(root_pred), -1, dtype=np.int32)

    # 模拟：模拟二类头直接给 AM/FM
    analog_mask = root_pred == 0
    if np.any(analog_mask):
        a = np.argmax(logits["analog"][analog_mask], axis=1).astype(np.int32)
        final_pred[analog_mask] = np.asarray(ANALOG_CLASS_INDEX)[a]
        # 模拟分支的 node child 预测固定为 0（analog）
    # 数字：家族头 → 家族叶子头
    digital_mask = root_pred == 1
    if np.any(digital_mask):
        for fam_local, fam_name in enumerate(FAMILY_ORDER):
            m = digital_mask & (family_pred == fam_local)
            if not np.any(m):
                continue
            if fam_name == "digital_ask":
                local = np.argmax(logits["ask"][m], axis=1)
            elif fam_name == "digital_psk":
                local = np.argmax(logits["psk"][m], axis=1)
            elif fam_name == "digital_qam":
                local = np.argmax(logits["qam"][m], axis=1)
            elif fam_name == "digital_gmsk_oqpsk":
                local = np.argmax(logits["gmsk_oqpsk"][m], axis=1)
            else:  # pragma: no cover
                raise ValueError(f"未知家族 {fam_name}")
            local = np.asarray(local, dtype=np.int32)
            leaf_pred[m] = local
            tree_leaf = np.asarray(FAMILY_LEAF_TREE_INDEX[fam_name])[local]
            cls_names = [FAMILY_CLASSES[fam_name][int(v)] for v in local]
            final_pred[m] = np.asarray(
                [CLASS_INDEX[name] for name in cls_names], dtype=np.int32)
    return {
        "root_pred": root_pred,
        "family_pred_local": family_pred,
        "family_pred_tree": np.where(
            root_pred == 1,
            np.asarray([FAMILY_TREE_INDEX[n] for n in FAMILY_ORDER])[
                np.clip(family_pred, 0, len(FAMILY_ORDER) - 1)],
            -1).astype(np.int32),
        "leaf_pred_local": leaf_pred,
        "final_pred": final_pred,
    }


# ============================================================
# 网络
# ============================================================

def _build_torch_modules():
    """延迟导入 torch，便于仅做数据生成时不开销 torch。"""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class MultiScaleStem(nn.Module):
        """并行 3/7/15/31 一维卷积，兼顾高/低归一化符号率。"""

        def __init__(self, in_ch: int, out_ch: int = 96,
                     kernels: Sequence[int] = (3, 7, 15, 31)):
            super().__init__()
            n = len(kernels)
            base = out_ch // n
            chans = [base] * n
            chans[-1] += out_ch - sum(chans)
            self.branches = nn.ModuleList([
                nn.Conv1d(in_ch, c, k, padding=k // 2, bias=False)
                for c, k in zip(chans, kernels)
            ])
            self.bn = nn.BatchNorm1d(out_ch)
            self.act = nn.ReLU(inplace=True)

        def forward(self, x):
            h = torch.cat([b(x) for b in self.branches], dim=1)
            return self.act(self.bn(h))

    class ResidualBlock1D(nn.Module):
        """标准一维残差块，膨胀卷积扩大感受野。"""

        def __init__(self, c_in: int, c_out: int, dilation: int = 1,
                     stride: int = 1, dropout: float = 0.0):
            super().__init__()
            self.conv1 = nn.Conv1d(
                c_in, c_out, kernel_size=3, stride=stride,
                padding=dilation, dilation=dilation, bias=False)
            self.bn1 = nn.BatchNorm1d(c_out)
            self.conv2 = nn.Conv1d(
                c_out, c_out, kernel_size=3,
                padding=dilation, dilation=dilation, bias=False)
            self.bn2 = nn.BatchNorm1d(c_out)
            self.drop = nn.Dropout(dropout)
            if stride != 1 or c_in != c_out:
                self.shortcut = nn.Sequential(
                    nn.Conv1d(c_in, c_out, kernel_size=1, stride=stride,
                              bias=False),
                    nn.BatchNorm1d(c_out),
                )
            else:
                self.shortcut = nn.Identity()

        def forward(self, x):
            out = F.relu(self.bn1(self.conv1(x)), inplace=True)
            out = self.bn2(self.conv2(out))
            out = self.drop(out)
            out = out + self.shortcut(x)
            return F.relu(out, inplace=True)

    class Digital80MultiHeadNet(nn.Module):
        """共享编码器 + 分层多头的 1024 点 IQ 分类网络。"""

        def __init__(self, in_ch: int = 4,
                     stem_channels: int = 96,
                     widths: Sequence[int] = (64, 128, 256, 256),
                     blocks_per_stage: Sequence[int] = (2, 2, 2, 2),
                     dilations: Sequence[int] = (1, 2, 4, 8),
                     dropout: float = 0.1,
                     head_dim: int = 256):
            super().__init__()
            self.in_ch = int(in_ch)
            self.stem = MultiScaleStem(in_ch, stem_channels)
            stages = []
            c_prev = stem_channels
            for si, (c_out, n_blocks, dil) in enumerate(
                    zip(widths, blocks_per_stage, dilations)):
                stride = 1 if si == 0 else 2
                blocks = []
                for bi in range(n_blocks):
                    blocks.append(ResidualBlock1D(
                        c_prev if bi == 0 else c_out,
                        c_out,
                        dilation=dil,
                        stride=stride if bi == 0 else 1,
                        dropout=dropout,
                    ))
                stages.append(nn.Sequential(*blocks))
                c_prev = c_out
            self.stages = nn.ModuleList(stages)
            trunk_dim = int(c_prev) * 2

            def make_head(n_cls: int):
                return nn.Sequential(
                    nn.Linear(trunk_dim, head_dim),
                    nn.BatchNorm1d(head_dim),
                    nn.ReLU(inplace=True),
                    nn.Dropout(min(0.4, dropout * 2.0)),
                    nn.Linear(head_dim, int(n_cls)),
                )

            self.head_root = make_head(2)          # 0=模拟, 1=数字
            self.head_family = make_head(len(FAMILY_ORDER))
            self.head_ask = make_head(len(FAMILY_CLASSES["digital_ask"]))
            self.head_psk = make_head(len(FAMILY_CLASSES["digital_psk"]))
            self.head_qam = make_head(len(FAMILY_CLASSES["digital_qam"]))
            self.head_gmsk_oqpsk = make_head(
                len(FAMILY_CLASSES["digital_gmsk_oqpsk"]))
            self.head_analog = make_head(len(ANALOG_CLASSES))
            self.head_flat = make_head(len(MODEL_CLASSES))  # 辅助 13 类

        def forward(self, x):
            h = self.stem(x)
            for stage in self.stages:
                h = stage(h)
            h_avg = F.adaptive_avg_pool1d(h, 1).flatten(1)
            h_max = F.adaptive_max_pool1d(h, 1).flatten(1)
            h = torch.cat([h_avg, h_max], dim=1)
            return {
                "root": self.head_root(h),
                "family": self.head_family(h),
                "ask": self.head_ask(h),
                "psk": self.head_psk(h),
                "qam": self.head_qam(h),
                "gmsk_oqpsk": self.head_gmsk_oqpsk(h),
                "analog": self.head_analog(h),
                "flat": self.head_flat(h),
            }

    return torch, nn, F, Digital80MultiHeadNet


def build_network(model_kwargs: Optional[Dict] = None):
    """构造网络；torch 只在调用时导入。"""
    _, _, _, cls = _build_torch_modules()
    kwargs = dict(model_kwargs or {})
    return cls(**kwargs)


DEFAULT_MODEL_KWARGS: Dict = {
    "in_ch": 4,
    "stem_channels": 96,
    "widths": [64, 128, 256, 256],
    "blocks_per_stage": [2, 2, 2, 2],
    "dilations": [1, 2, 4, 8],
    "dropout": 0.10,
    "head_dim": 256,
}


# ============================================================
# 便捷：类别名 → 树内 13 类索引
# ============================================================

def tree_leaf_index(family: str, local_index: int) -> int:
    return int(FAMILY_LEAF_TREE_INDEX[family][int(local_index)])


def tree_family_index(family: str) -> int:
    return int(FAMILY_TREE_INDEX[family])