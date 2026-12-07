# -*- coding: utf-8 -*-
"""digital80 跨速率基准的预登记配置常量。

本模块只存放“评分前冻结”的静态定义：类别集、速率条件、生成参数、
信噪比集合、分帧与评分口径。任何会影响样本或分母的参数都必须在
``scripts/digital80_build_config.py`` 中登记，评分脚本只读取配置，
不得在评分阶段临时改参。

设计原则
--------
- 11 个数字叶子全部纳入主指标，逐窗计分；AM/FM 只作误触发对照，
  单独计数，不进入数字主分母。
- 速率条件避开冻结训练划分实测的归一化符号率约 0.103 cycles/sample：
  发展集全部明显高于实证区间上界，终验集另留一组明显低于实证区间
  下界的条件。
- 所有类别在同一速率条件内共享完全相同的采样率、符号率、SNR 集合和
  损伤分布；类别只改变调制方式，不改变任何时钟或数据布局。
"""

from __future__ import annotations

from collections import OrderedDict
from fractions import Fraction
from typing import Dict, List

# ============================================================
# 类别集
# ============================================================

# 当前 13 类模型 modulation_types 的顺序（与训练/冻结模型一致）
MODEL_CLASSES: List[str] = [
    "4ASK", "8ASK", "BPSK", "QPSK", "8PSK",
    "16QAM", "32QAM", "64QAM", "128QAM",
    "AM-DSB-WC", "FM", "GMSK", "OQPSK",
]

# 13 类树 digital 分支的全部 11 个叶子
DIGITAL_CLASSES: List[str] = [
    "4ASK", "8ASK", "BPSK", "QPSK", "8PSK",
    "16QAM", "32QAM", "64QAM", "128QAM",
    "GMSK", "OQPSK",
]

# 误触发对照，只单独计数
CONTROL_CLASSES: List[str] = ["AM-DSB-WC", "FM"]

DIGITAL_MODEL_INDICES = {name: MODEL_CLASSES.index(name)
                         for name in DIGITAL_CLASSES}
CONTROL_MODEL_INDICES = {name: MODEL_CLASSES.index(name)
                         for name in CONTROL_CLASSES}
DIGITAL_INDEX_SET = set(DIGITAL_MODEL_INDICES.values())

# 数字节点子节点顺序（与 hierarchical.TREE_CONFIG_2018 一致）
DIGITAL_CHILDREN = [
    "digital_ask", "digital_psk", "digital_apsk",
    "digital_qam", "digital_gmsk_oqpsk",
]

FAMILY_OF_CLASS: Dict[str, str] = {
    "4ASK": "digital_ask", "8ASK": "digital_ask",
    "BPSK": "digital_psk", "QPSK": "digital_psk", "8PSK": "digital_psk",
    "16QAM": "digital_qam", "32QAM": "digital_qam",
    "64QAM": "digital_qam", "128QAM": "digital_qam",
    "GMSK": "digital_gmsk_oqpsk", "OQPSK": "digital_gmsk_oqpsk",
}

FAMILY_CHILD_INDEX = {name: i for i, name in enumerate(DIGITAL_CHILDREN)}

# 各家族内部叶子子节点顺序（与模型 children 列表一致）
FAMILY_LEAF_CHILDREN: Dict[str, List[str]] = {
    "digital_ask": ["ook", "ask4", "ask8"],
    "digital_psk": ["bpsk", "qpsk", "psk8", "psk32", "apsk16"],
    "digital_qam": ["qam16", "qam32", "qam64", "qam128", "qam256"],
    "digital_gmsk_oqpsk": ["gmsk", "oqpsk"],
}

# 真值类别 -> 家族内叶子子节点索引
LEAF_CHILD_INDEX: Dict[str, int] = {
    "4ASK": 1, "8ASK": 2,
    "BPSK": 0, "QPSK": 1, "8PSK": 2,
    "16QAM": 0, "32QAM": 1, "64QAM": 2, "128QAM": 3,
    "GMSK": 0, "OQPSK": 1,
}

# ============================================================
# 速率条件的实证依据（评分前冻结）
# ============================================================

# 冻结训练划分（results/qam85_iq/manifest/split_all13.npz）中，
# 9 个线性数字类共 110 条 train-only 行、SNR>=26 dB，用项目
# estimate_symbol_rate_autocorr 得到的逐类中位数：
#   0.10080 ~ 0.10935 cycles/sample；全部行中位数 0.10340，
#   p10=0.08954，p90=0.11340。
# 该值仅作为“模型训练域归一化速率”的参考，不用于评分。
RATE_REF_CYCLES_PER_SAMPLE = 0.10340
RATE_EVIDENCE_MEDIAN = 0.10340
RATE_EVIDENCE_P10 = 0.08954
RATE_EVIDENCE_P90 = 0.11340
RATE_EVIDENCE_CLASS_MIN = 0.10080
RATE_EVIDENCE_CLASS_MAX = 0.10935

# 速率条件：绝对采样率/符号率取明显不同的物理数值；归一化速率 rho
# 与发展集全部 >= 0.16（高于实证 p90 约 41%），终验低侧条件 0.07
# （低于实证 p10 约 22%）。
RATE_CONDITIONS: "OrderedDict[str, Dict]" = OrderedDict([
    ("D1_r016", {
        "split": "dev", "fs_hz": 6_400_000.0, "rs_hz": 1_024_000.0,
        "rho": 0.16,
        "label": "dev high-side 0.16 cycles/sample",
    }),
    ("D2_r020", {
        "split": "dev", "fs_hz": 8_000_000.0, "rs_hz": 1_600_000.0,
        "rho": 0.20,
        "label": "dev high-side 0.20 cycles/sample",
    }),
    ("D3_r024", {
        "split": "dev", "fs_hz": 9_600_000.0, "rs_hz": 2_304_000.0,
        "rho": 0.24,
        "label": "dev high-side 0.24 cycles/sample",
    }),
    ("D4_r028", {
        "split": "dev", "fs_hz": 5_600_000.0, "rs_hz": 1_568_000.0,
        "rho": 0.28,
        "label": "dev high-side 0.28 cycles/sample",
    }),
    ("D5_r032", {
        "split": "dev", "fs_hz": 7_680_000.0, "rs_hz": 2_457_600.0,
        "rho": 0.32,
        "label": "dev high-side 0.32 cycles/sample",
    }),
    ("F1_r018", {
        "split": "final", "fs_hz": 4_800_000.0, "rs_hz": 864_000.0,
        "rho": 0.18,
        "label": "final unseen 0.18 cycles/sample",
    }),
    ("F2_r007", {
        "split": "final", "fs_hz": 4_000_000.0, "rs_hz": 280_000.0,
        "rho": 0.07,
        "label": "final low-side 0.07 cycles/sample",
    }),
])

DEV_CONDITIONS = [k for k, v in RATE_CONDITIONS.items()
                  if v["split"] == "dev"]
FINAL_CONDITIONS = [k for k, v in RATE_CONDITIONS.items()
                    if v["split"] == "final"]

# ============================================================
# 生成参数（评分前冻结）
# ============================================================

FRAME_LEN = 1024
N_SAMPLES_PER_RECORDING = 8192          # 8 个原网格非重叠窗
N_WINDOWS_PER_RECORDING = N_SAMPLES_PER_RECORDING // FRAME_LEN

# Q15 兼容增益：先按单位复 RMS 生成，再统一乘该增益后量化。
# 0.20 为 8ASK/RRC 最坏峰值留足余量；量化后复 RMS 约 0.20，
# 相对量化噪声约 86 dB。
Q15_SCALE = 0.20
Q15_FULL_SCALE = 32768.0

GENERATOR: Dict = {
    "n_samples": N_SAMPLES_PER_RECORDING,
    "frame_len": FRAME_LEN,
    "rrc_beta": 0.35,
    "rrc_span_symbols": 16,
    "oqpsk_q_offset_symbols": 0.5,
    "gmsk_bt": 0.3,
    "gmsk_h": 0.5,
    "gmsk_internal_min_sps": 32,
    "ask_levels": {
        "4ASK": "unipolar offset 0.25, unit energy",
        "8ASK": "unipolar offset 0.75, unit energy",
        "note": (
            "Offsets calibrated to the train-only carrier ratio "
            "|mean(z)|/std(|z|) ~1.6-1.8; RadioML ASK is unipolar with a "
            "residual carrier. Class definitions are physical, not a "
            "data-layout label."),
    },
    "qam_shape": {
        "16QAM": "16QAM-square",
        "32QAM": "32QAM-cross",
        "64QAM": "64QAM-square",
        "128QAM": "128QAM-cross",
    },
    "am_dsb_wc": {
        "message_cutoff_cycles_per_sample": 0.04,
        "modulation_depth": 0.80,
        "carrier_phase": "U(0,2pi)",
    },
    "fm": {
        "message_cutoff_cycles_per_sample": 0.03,
        "peak_deviation_cycles_per_sample": 0.08,
        "carrier_phase": "U(0,2pi)",
    },
}

# 原始预登记口径：复样本 SNR（每复样点的信号功率/噪声功率）。
# 仅作审计的换算关系：Es/N0_dB = sample_SNR_dB - 10*log10(rho)。
SNR_LEVELS_DB: List[float] = [12.0, 18.0, 24.0]
SNR_KIND = "sample SNR per complex sample"

# 损伤分布（每个录波独立抽样）
IMPAIRMENTS: Dict = {
    "carrier_phase_rad": "U(0, 2*pi)",
    "timing_offset_symbols": "U(0, 1)",
    "cfo_cycles_per_sample":
        "N(0, 1e-4) cycles/sample, independent of rho; applied as "
        "exp(j*2*pi*cfo*n)",
    "cfo_rel_to_rs": "derived = cfo_cycles_per_sample / rho",
    "timing_drift_ppm": 0.0,
    "awgn": "complex Gaussian; sample SNR per complex sample",
    "snr_definition":
        "nominal SNR is the complex-sample SNR (original pre-registration); "
        "measured as 10*log10(mean(|clean|^2)/mean(|noise|^2)) over the "
        "8192-sample recording, clean normalized to unit complex RMS. "
        "The Es/N0-equivalent is recorded as sample_SNR - 10*log10(rho) "
        "for audit only and never used to set the noise variance.",
}

# 每个 (condition, class, snr) 的独立录波数
DIGITAL_RECORDINGS_PER_CELL = 4
CONTROL_RECORDINGS_PER_CELL = 2

# ============================================================
# 分帧 / 评分模式（评分前冻结）
# ============================================================

MODES: "OrderedDict[str, Dict]" = OrderedDict([
    ("grid", {
        "kind": "grid",
        "label": "原网格：生成时钟 Fs 下非重叠 1024 点分帧",
        "is_main": True,
        "uses_oracle_rs": False,
        "resample_multiplier": 1.0,
    }),
    ("oracle", {
        "kind": "oracle",
        "label": "oracle：按生成时钟算倍率 rho/rho_ref 连续重采样",
        "is_main": False,
        "uses_oracle_rs": True,
        "resample_multiplier": "rho / RATE_REF_CYCLES_PER_SAMPLE",
    }),
    ("fixed2p4", {
        "kind": "fixed",
        "label": "固定 2.4 倍连续重采样（诊断）",
        "is_main": False,
        "uses_oracle_rs": False,
        "resample_multiplier": 2.4,
    }),
    ("blind", {
        "kind": "blind",
        "label": "qam_timing_85 盲估原型：帧前半估 rho 后重采样（诊断）",
        "is_main": False,
        "uses_oracle_rs": False,
        "resample_multiplier": "rho_hat / RATE_REF_CYCLES_PER_SAMPLE",
    }),
])

MAIN_MODE = "grid"

# ============================================================
# 主指标与分母口径（评分前冻结）
# ============================================================

SCORING: Dict = {
    "main_metric": (
        "development set, mode=grid, full tree entry from root; "
        "all windows whose truth is one of the 11 digital leaves; "
        "window-by-window top-1 exact class match; upstream misroute "
        "to analog and any rejection/error count as incorrect."
    ),
    "main_denominator": (
        "every selected grid window of every dev recording whose truth "
        "is one of the 11 digital classes; no window is dropped."
    ),
    "condition_accuracy": (
        "correct / windows that reached the digital node (root routed "
        "digital); diagnostic only, not the pass/fail metric."
    ),
    "macro_recall": "unweighted mean of the 11 per-class recalls",
    "rejection_policy": (
        "no rejection path exists in the tree; any exception, -1 leaf, "
        "or untrained APSK route is recorded as incorrect and kept in "
        "the denominator."
    ),
    "controls": (
        "AM-DSB-WC/FM are scored separately; false-trigger means a "
        "control window is predicted as any of the 11 digital leaves. "
        "Controls never enter the digital denominator."
    ),
    "oracle_policy": (
        "oracle mode uses the generated Rs/Fs and the train-only "
        "normalized-rate reference; it is diagnostic and never used "
        "for the pass/fail judgement."
    ),
    "final_isolation": (
        "final conditions F1_r018/F2_r007 are registered only; this "
        "phase generates and scores no final IQ. Dev code asserts "
        "split=='dev'."
    ),
}

# ============================================================
# 随机种子
# ============================================================

GLOBAL_SEED = 20261206
DEV_SEED_NAMESPACE = "digital80-dev-v1"
FINAL_SEED_NAMESPACE = "digital80-final-v1"

# 复现检查抽样比例
REPRO_CHECK_FRACTION = 0.10


def rho_fraction(rho: float, max_denominator: int = 1000) -> Fraction:
    """把归一化速率转换为有理数，供 GMSK 整数倍内插/抽取使用。"""
    return Fraction(float(rho)).limit_denominator(max_denominator)


def oracle_multiplier(rho: float) -> float:
    """按生成时钟计算 oracle 重采样倍率：rho / 训练域参考速率。"""
    return float(rho) / RATE_REF_CYCLES_PER_SAMPLE