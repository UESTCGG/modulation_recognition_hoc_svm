# -*- coding: utf-8 -*-
"""
RML2018.01A QAM 四分类 IQ 深度基线（路线 B）
================================================

目标
----
在 RadioML 2018.01A 的 10–30 dB 片段上，把已知属于 QAM 的帧判为
16QAM / 32QAM / 64QAM / 128QAM 四类，主指标是这四类的逐帧准确率，
目标 85%。本模块只负责路线 B（直接从原始 IQ 学习），不改变旧 13 类树、
不改写 HDF5 / 实采原文件。

数据与 split 身份
-----------------
旧 13 类实验（results/13class_snr10-30）的配置为：
  - modulation_types = 下面 RML2018_13_TYPES 的顺序
  - SNR = 10,12,...,30
  - max_samples_per_snr_class = 200
  - RadioMLDataset(test_size=0.2, val_size=0.1, random_state=42)
  - 划分时只按 13 类标签分层（不按 SNR 分层）
本模块先用同一个 RadioMLDataset 复现完整 13 类 split，并独立重建每一帧的
原始 HDF5 行号，逐帧与 HDF5 原文件比对，再从中筛出四个真实 QAM 类。
因此 QAM 训练/验证/测试帧的身份与旧实验一致：
  train 6160 (每类 1540) / val 880 (每类 220) / test 1760 (每类 440)。

参考
----
- T. J. O'Shea, T. Roy, T. C. Clancy,
  "Over-the-Air Deep Learning Based Radio Signal Classification",
  arXiv:1712.04578 (IEEE JSTSP 2018 版本作者列表略有差异)。
  本文采用其残差路线与“2×1024 原始 IQ、逐样本单位方差”这一基本设定；
  本文件是轻量 1D 多尺度 ResNet 实现，不是论文网络的逐层复刻。
- T. J. O'Shea, J. Corgan, T. C. Clancy,
  "Convolutional Radio Modulation Recognition Networks", arXiv:1602.04105。
- RadioML 2018.01A 数据集（DeepSig）本身的生成与标注说明。

可复现约定
----------
- 所有随机种子显式记录；GPU 上开启 cudnn.deterministic，固定 torch/numpy/random。
- 所有标准化统计量只用训练集计算；验证集只用于早停与模型挑选；测试集只在
  方案定型后评估一次（脚本层用 marker 文件防止重复评估）。
- 每一帧的 HDF5 行号、逐帧真值/预测/概率、按类与按 SNR 的分母全部落盘。
"""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
import os
import random
import time
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# 复用项目既有的数据集封装，保证与旧实验完全相同的加载/划分逻辑
from src.data_loading.dataset import RadioMLDataset


# ============================================================
# 常量：与旧 13 类实验严格一致
# ============================================================

DEFAULT_DATA_PATH = r"E:\datasets\GOLD_XYZ_OSC.0001_1024.hdf5"
DEFAULT_REAL_DATA_ROOT = r"E:\datasets\Data"

# HDF5 的 24 个 one-hot 列名（与 src/data_loading/dataset.py 一致）
RML2018_COLUMNS = [
    'OOK', '4ASK', '8ASK', 'BPSK', 'QPSK', '8PSK', '16APSK', '32PSK',
    '32APSK', '64APSK', '128APSK', '16QAM', '32QAM', '64QAM', '128QAM',
    '256QAM', 'AM-SSB-WC', 'AM-SSB-SC', 'AM-DSB-WC', 'AM-DSB-SC', 'FM',
    'GMSK', 'OQPSK', '16APSK',  # 第 23 列是 16APSK 的重复标注
]

# 旧 13 类实验实际使用的类别顺序（来自旧模型 metadata）
RML2018_13_TYPES = [
    '4ASK', '8ASK', 'BPSK', 'QPSK', '8PSK',
    '16QAM', '32QAM', '64QAM', '128QAM',
    'AM-DSB-WC', 'FM', 'GMSK', 'OQPSK',
]

# 路线 B 的四分类标签顺序（与旧树 digital_qam 子节点顺序一致）
QAM_TYPES = ['16QAM', '32QAM', '64QAM', '128QAM']
QAM_COL_INDEX = {'16QAM': 11, '32QAM': 12, '64QAM': 13, '128QAM': 14}
QAM_13_INDEX = {name: RML2018_13_TYPES.index(name) for name in QAM_TYPES}
QAM_LABEL = {name: i for i, name in enumerate(QAM_TYPES)}

SNR_LIST = list(range(10, 32, 2))          # 10,12,...,30
MAX_SAMPLES_PER_SNR_CLASS = 200
SPLIT_SEED = 42
TEST_SIZE = 0.2
VAL_SIZE = 0.1

# HDF5 行布局：class-major，然后 SNR，每格 4096 帧
FRAMES_PER_CLASS = 106496                  # 26 * 4096
FRAMES_PER_SNR = 4096

# 旧 split 的期望规模（硬断言，任何偏差都说明环境/代码已变）
EXPECTED_ALL13 = {'train': 20020, 'val': 2860, 'test': 5720}
EXPECTED_QAM = {'train': 6160, 'val': 880, 'test': 1760}

# 扩样阶段：每 (QAM 类, SNR) 单元在旧 train 140 帧之外额外加入的帧数
# 总训练帧 = 4 类 * 11 SNR * (140 + extra_per_cell)
EXTRA_STAGE_EXTRA_PER_CELL = {
    'old': 0,
    'train_22000': 360,
    'train_44000': 860,
    'train_88000': 1860,
    'train_175824': 3856,
}
SEALED_HOLDOUT_PER_CELL = 40               # 4*11*40 = 1760 帧，预注册后封存
EXTRA_SELECT_SEED = 12345
HOLDOUT_SELECT_SEED = 2026


# ============================================================
# 通用工具
# ============================================================

def set_global_seed(seed: int, deterministic: bool = True) -> None:
    """
    固定所有随机源。

    deterministic=True 时开启 cudnn 确定性算法（可复现优先，速度较慢）；
    deterministic=False 时允许 cudnn benchmark 选最快算法（吞吐优先）。
    两种模式都固定 Python/NumPy/PyTorch 随机种子；GPU 上不保证逐位一致。
    """
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = bool(deterministic)


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def sha256_array(arr: np.ndarray) -> str:
    """按 C 顺序对数组原始字节求 SHA256（用于帧级指纹）。"""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(arr).tobytes(order='C'))
    return h.hexdigest()


def sha256_row_ids(row_ids: np.ndarray) -> str:
    return sha256_array(np.asarray(row_ids, dtype='<i8'))


def sha256_file(path: str, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """二项比例的 Wilson 95% 置信区间。"""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f'无法序列化：{type(obj)}')


def write_json(path: str, obj) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_json_default)


def read_json(path: str):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def write_csv(path: str, header: Sequence[str], rows: Sequence[Sequence]) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# ============================================================
# 第一部分：复现旧 13 类 split，并重建 HDF5 行号
# ============================================================

def reconstruct_13class_row_ids(
    data_path: str,
    modulation_types: Sequence[str] = RML2018_13_TYPES,
    snr_list: Sequence[int] = SNR_LIST,
    max_samples_per_snr_class: int = MAX_SAMPLES_PER_SNR_CLASS,
    seed: int = SPLIT_SEED,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    逐行复刻 RadioMLDataset._load_hdf5_2018 的选样逻辑，返回原始 HDF5 行号。

    返回的 row_ids 按升序排列（与 RadioMLDataset 最终加载顺序一致），
    y 是传入 modulation_types 的目标标签，snr 是 dB 值。

    注意：这里刻意保留原实现的细节（包括每个 (SNR, 类) 单元用
    RandomState(seed) 重新初始化、标签按 class_mask 前若干行截取），
    以便与旧实验逐帧对齐。
    """
    with h5py.File(data_path, 'r') as f:
        # 1) 只加载 Z，先做 SNR 过滤
        Z = f['Z'][:].flatten().astype(np.float32)
        snr_mask = np.zeros(len(Z), dtype=bool)
        for s in snr_list:
            snr_mask |= (np.abs(Z - s) < 0.5)
        snr_valid_indices = np.where(snr_mask)[0]
        if len(snr_valid_indices) == 0:
            raise RuntimeError('SNR 过滤后没有样本')

        # 2) 只加载 SNR 有效行的 Y，映射到目标类别
        Y_subset = f['Y'][snr_valid_indices]
        y_24 = np.argmax(Y_subset, axis=1).astype(np.int32)
        del Y_subset

        target_to_idx = {mod: idx for idx, mod in enumerate(modulation_types)}
        col_to_target = {}
        for col_idx, mod_name in enumerate(RML2018_COLUMNS):
            if mod_name in target_to_idx:
                col_to_target[col_idx] = target_to_idx[mod_name]

        valid_mask = np.zeros(len(y_24), dtype=bool)
        new_labels = np.zeros_like(y_24)
        for col_idx, target_idx in col_to_target.items():
            m = (y_24 == col_idx)
            valid_mask |= m
            new_labels[m] = target_idx

        modulated_indices = snr_valid_indices[valid_mask]
        y_filtered = new_labels[valid_mask]
        snrs_filtered = Z[modulated_indices]
        del y_24, valid_mask, new_labels, snr_valid_indices, Z

        # 3) 每 (SNR, 类) 采样
        final_indices = []
        final_labels = []
        final_snrs = []
        for s in np.unique(snrs_filtered):
            snr_class_mask = (np.abs(snrs_filtered - s) < 0.5)
            snr_indices = modulated_indices[snr_class_mask]
            snr_labels = y_filtered[snr_class_mask]
            snr_snrs = snrs_filtered[snr_class_mask]

            for c in np.unique(snr_labels):
                class_mask = (snr_labels == c)
                class_indices = snr_indices[class_mask]
                if len(class_indices) > max_samples_per_snr_class:
                    rng = np.random.RandomState(seed)
                    chosen = rng.choice(len(class_indices),
                                        size=max_samples_per_snr_class,
                                        replace=False)
                    final_indices.append(class_indices[chosen])
                else:
                    final_indices.append(class_indices)
                n_keep = min(len(class_indices), max_samples_per_snr_class)
                final_labels.extend(snr_labels[class_mask][:n_keep])
                final_snrs.extend(snr_snrs[class_mask][:n_keep])

        modulated_indices = np.concatenate(final_indices)
        y_filtered = np.asarray(final_labels, dtype=np.int32)
        snrs_filtered = np.asarray(final_snrs, dtype=np.float32)

        # 4) 按行号升序排序（与数据集实现一致）
        order = np.argsort(modulated_indices)
        modulated_indices = modulated_indices[order]
        y_filtered = y_filtered[order]
        snrs_filtered = snrs_filtered[order]

    return modulated_indices.astype(np.int64), y_filtered, snrs_filtered


def _verify_loaded_frames_against_hdf5(
    data_path: str,
    row_ids: np.ndarray,
    X_loaded: np.ndarray,
    positional_indices: np.ndarray,
    chunk_rows: int = 2048,
) -> str:
    """
    对给定位置索引，逐块读取 HDF5 原始行，与已加载的 X 逐元素比对，
    同时返回这些行按“行号升序”的原始字节 SHA256。
    """
    pos = np.sort(np.asarray(positional_indices, dtype=np.int64))
    h = hashlib.sha256()
    with h5py.File(data_path, 'r') as f:
        for start in range(0, len(pos), chunk_rows):
            p = pos[start:start + chunk_rows]
            ids = row_ids[p]
            raw = f['X'][ids]                       # (k,1024,2) float32
            loaded = X_loaded[p]                    # (k,2,1024) float32
            if not np.array_equal(raw.transpose(0, 2, 1), loaded):
                raise AssertionError(
                    f'HDF5 行号与已加载帧不一致：位置 {int(p[0])}..{int(p[-1])}'
                )
            h.update(np.ascontiguousarray(raw).tobytes(order='C'))
    return h.hexdigest()


def build_split_manifest(
    data_path: str = DEFAULT_DATA_PATH,
    out_dir: str = os.path.join('results', 'qam85_iq', 'manifest'),
    snr_list: Sequence[int] = SNR_LIST,
    max_samples_per_snr_class: int = MAX_SAMPLES_PER_SNR_CLASS,
    seed: int = SPLIT_SEED,
    verify_frames: bool = True,
) -> Dict:
    """
    复现旧 13 类 split、验证帧身份、导出 13 类与 QAM 子集 manifest。

    产物
    ----
    split_all13.npz / split_all13.csv
    qam_split.npz / qam_split.csv
    manifest.json
    fingerprints.json
    """
    ensure_dir(out_dir)
    t0 = time.time()

    print('=' * 72)
    print('  [manifest] 复现旧 13 类 split 并重建 HDF5 行号')
    print('=' * 72)

    # ---- 1) 用项目原数据集类加载（与旧实验同一条路径）----
    dataset = RadioMLDataset(
        data_path=data_path,
        modulation_types=list(RML2018_13_TYPES),
        snr_filter=list(snr_list),
        max_samples_per_snr_class=max_samples_per_snr_class,
        test_size=TEST_SIZE,
        val_size=VAL_SIZE,
        random_state=seed,
    )
    X_loaded, y_loaded, snr_loaded = dataset.load()
    print(f'[manifest] RadioMLDataset 加载完成：X={X_loaded.shape}')

    # ---- 2) 独立重建行号，先对标签/SNR 做断言 ----
    row_ids, y_rebuilt, snr_rebuilt = reconstruct_13class_row_ids(
        data_path=data_path,
        modulation_types=RML2018_13_TYPES,
        snr_list=snr_list,
        max_samples_per_snr_class=max_samples_per_snr_class,
        seed=seed,
    )
    if len(row_ids) != len(y_loaded):
        raise AssertionError(f'重建行数 {len(row_ids)} != 数据集行数 {len(y_loaded)}')
    if not np.array_equal(y_loaded, y_rebuilt):
        raise AssertionError('重建标签与 RadioMLDataset 标签不一致')
    if not np.array_equal(snr_loaded, snr_rebuilt):
        raise AssertionError('重建 SNR 与 RadioMLDataset SNR 不一致')
    if np.any(np.diff(row_ids) <= 0):
        raise AssertionError('row_ids 不是严格升序')
    print(f'[manifest] 行号重建一致：{len(row_ids)} 帧，'
          f'行号范围 [{row_ids[0]}, {row_ids[-1]}]')

    # ---- 3) 复现旧 split ----
    train_idx, val_idx, test_idx = dataset.get_split_indices()
    split_pos = {'train': train_idx, 'val': val_idx, 'test': test_idx}
    split_counts = {k: int(len(v)) for k, v in split_pos.items()}
    if split_counts != EXPECTED_ALL13:
        raise AssertionError(
            f'13 类 split 规模 {split_counts} != 旧实验 {EXPECTED_ALL13}；'
            '请检查 sklearn 版本与加载逻辑'
        )

    # ---- 4) 逐帧验证并计算各 split 指纹 ----
    fingerprints = {'all13': {}, 'qam': {}}
    for name, pos in split_pos.items():
        if verify_frames:
            fp = _verify_loaded_frames_against_hdf5(
                data_path, row_ids, X_loaded, pos
            )
        else:
            fp = ''
        ids = row_ids[np.sort(pos)]
        fingerprints['all13'][name] = {
            'n': int(len(pos)),
            'row_ids_sha256': sha256_row_ids(ids),
            'x_raw_sha256': fp,
        }
    print('[manifest] 全 13 类 split 已逐帧与 HDF5 比对')

    # ---- 5) 保存全 13 类 split ----
    all13_npz = os.path.join(out_dir, 'split_all13.npz')
    np.savez_compressed(
        all13_npz,
        **{f'{k}_row_ids': row_ids[np.sort(v)] for k, v in split_pos.items()},
        **{f'{k}_y13': y_loaded[np.sort(v)] for k, v in split_pos.items()},
        **{f'{k}_snr': snr_loaded[np.sort(v)] for k, v in split_pos.items()},
        modulation_types=np.asarray(RML2018_13_TYPES),
    )

    all13_rows = []
    for name in ('train', 'val', 'test'):
        p = np.sort(split_pos[name])
        for pos, rid, y13, s in zip(p, row_ids[p], y_loaded[p], snr_loaded[p]):
            all13_rows.append([
                name, int(rid), int(pos), int(y13),
                RML2018_13_TYPES[int(y13)], float(s),
                int(int(y13) in QAM_13_INDEX.values()),
            ])
    write_csv(
        os.path.join(out_dir, 'split_all13.csv'),
        ['split', 'hdf5_row_id', 'loaded_position', 'y13', 'name13', 'snr',
         'is_qam'],
        all13_rows,
    )

    # ---- 6) 选真实 QAM 子集 ----
    qam13_indices = np.asarray([QAM_13_INDEX[m] for m in QAM_TYPES], dtype=np.int32)
    qam_mask = np.isin(y_loaded, qam13_indices)
    # 13 类下标 -> 4 分类下标
    label13_to_qam = {int(QAM_13_INDEX[m]): i for i, m in enumerate(QAM_TYPES)}

    qam_split = {}
    qam_rows_csv = []
    for name in ('train', 'val', 'test'):
        p_all = np.sort(split_pos[name])
        p_qam = p_all[qam_mask[p_all]]
        y13 = y_loaded[p_qam]
        y4 = np.asarray([label13_to_qam[int(v)] for v in y13], dtype=np.int64)
        rid = row_ids[p_qam]
        snr = snr_loaded[p_qam]
        qam_split[name] = {
            'row_ids': rid, 'y4': y4, 'y13': y13, 'snr': snr,
            'positions': p_qam,
        }
        n_expected = EXPECTED_QAM[name]
        if len(rid) != n_expected:
            raise AssertionError(f'QAM {name} 帧数 {len(rid)} != {n_expected}')
        counts = np.bincount(y4, minlength=len(QAM_TYPES))
        if not np.all(counts == n_expected // len(QAM_TYPES)):
            raise AssertionError(f'QAM {name} 类别不平衡：{counts}')
        # QAM 子集专用指纹
        h = hashlib.sha256()
        with h5py.File(data_path, 'r') as f:
            for start in range(0, len(rid), 2048):
                ids = rid[start:start + 2048]
                raw = f['X'][ids]
                h.update(np.ascontiguousarray(raw).tobytes(order='C'))
        fingerprints['qam'][name] = {
            'n': int(len(rid)),
            'row_ids_sha256': sha256_row_ids(rid),
            'x_raw_sha256': h.hexdigest(),
            'per_class_counts': {QAM_TYPES[i]: int(c) for i, c in enumerate(counts)},
        }
        for j, (r, yy, ss) in enumerate(zip(rid, y4, snr)):
            qam_rows_csv.append([
                name, int(r), int(p_qam[j]), int(yy), QAM_TYPES[int(yy)],
                int(y13[j]), RML2018_13_TYPES[int(y13[j])], float(ss),
            ])
        print(f'[manifest] QAM {name}: {len(rid)} 帧，每类 '
              f'{dict(zip(QAM_TYPES, counts.tolist()))}')

    qam_npz = os.path.join(out_dir, 'qam_split.npz')
    np.savez_compressed(
        qam_npz,
        **{f'{k}_row_ids': v['row_ids'] for k, v in qam_split.items()},
        **{f'{k}_y4': v['y4'] for k, v in qam_split.items()},
        **{f'{k}_y13': v['y13'] for k, v in qam_split.items()},
        **{f'{k}_snr': v['snr'] for k, v in qam_split.items()},
        qam_types=np.asarray(QAM_TYPES),
    )
    write_csv(
        os.path.join(out_dir, 'qam_split.csv'),
        ['split', 'hdf5_row_id', 'loaded_position', 'qam_label', 'qam_name',
         'y13', 'name13', 'snr'],
        qam_rows_csv,
    )

    # ---- 7) 数据集文件基本信息 ----
    st = os.stat(data_path)
    with h5py.File(data_path, 'r') as f:
        x_dset = f['X']
        dset_info = {
            'shape': list(x_dset.shape),
            'dtype': str(x_dset.dtype),
            'chunks': list(x_dset.chunks) if x_dset.chunks else None,
            'compression': x_dset.compression,
        }
    dataset_info = {
        'path': os.path.abspath(data_path),
        'size_bytes': int(st.st_size),
        'mtime_ns': int(st.st_mtime_ns),
        'X': dset_info,
    }

    manifest = {
        'created_unix': time.time(),
        'dataset': dataset_info,
        'split_config': {
            'modulation_types': RML2018_13_TYPES,
            'snr_list': list(snr_list),
            'max_samples_per_snr_class': int(max_samples_per_snr_class),
            'test_size': TEST_SIZE,
            'val_size': VAL_SIZE,
            'random_state': seed,
            'split_stratify': '仅按 13 类标签分层',
        },
        'counts': {'all13': split_counts, 'qam': {
            k: int(len(v['row_ids'])) for k, v in qam_split.items()
        }},
        'qam_types': QAM_TYPES,
        'qam_col_index': QAM_COL_INDEX,
        'fingerprint_recipe': (
            "x_raw_sha256 = SHA256 over np.ascontiguousarray(f['X'][row_ids])."
            "tobytes(order='C')，row_ids 升序；"
            "row_ids_sha256 = SHA256 over little-endian int64 行号数组"
        ),
        'elapsed_sec': time.time() - t0,
    }
    write_json(os.path.join(out_dir, 'manifest.json'), manifest)
    write_json(os.path.join(out_dir, 'fingerprints.json'), fingerprints)

    # 释放大数组
    del X_loaded, dataset

    print(f'[manifest] 完成，用时 {time.time() - t0:.1f}s，输出 {out_dir}')
    return manifest


def load_qam_split(manifest_dir: str) -> Dict[str, Dict[str, np.ndarray]]:
    """从 manifest 读取 QAM 子集（只含行号/标签/SNR，不含波形）。"""
    path = os.path.join(manifest_dir, 'qam_split.npz')
    z = np.load(path, allow_pickle=False)
    out = {}
    for name in ('train', 'val', 'test'):
        out[name] = {
            'row_ids': z[f'{name}_row_ids'].astype(np.int64),
            'y4': z[f'{name}_y4'].astype(np.int64),
            'y13': z[f'{name}_y13'].astype(np.int64),
            'snr': z[f'{name}_snr'].astype(np.float32),
        }
    return out


# ============================================================
# 第二部分：额外训练帧的预注册选择（含封存复核集）
# ============================================================

def _cell_row_range(col: int, snr: int) -> np.ndarray:
    """返回某 (24 类列, SNR) 单元的 4096 个 HDF5 行号。"""
    if not (0 <= col < 24):
        raise ValueError(f'非法列号 {col}')
    if snr not in SNR_LIST:
        raise ValueError(f'SNR {snr} 不在预注册列表内')
    base = col * FRAMES_PER_CLASS + ((snr + 20) // 2) * FRAMES_PER_SNR
    return np.arange(base, base + FRAMES_PER_SNR, dtype=np.int64)


def _select_per_cell(
    candidates: np.ndarray,
    excluded: set,
    k: int,
    seed: int,
) -> np.ndarray:
    """从候选行中排除 excluded，再用固定种子取前 k 个（嵌套式选择）。"""
    keep = np.asarray([int(r) not in excluded for r in candidates], dtype=bool)
    cand = candidates[keep]
    if k > len(cand):
        raise ValueError(f'需要 {k} 帧，但单元只剩 {len(cand)} 帧')
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(cand))
    return np.sort(cand[perm[:k]])


def build_extra_manifest(
    data_path: str = DEFAULT_DATA_PATH,
    manifest_dir: str = os.path.join('results', 'qam85_iq', 'manifest'),
    verify_rows: bool = True,
) -> Dict:
    """
    预注册封存复核集，并生成逐步扩样的额外训练行号。

    规则
    ----
    - 旧 train/val/test 共 8800 帧全部排除在“额外”池之外；
      其中旧 train 仍是训练数据，由主 split 单独提供。
    - 封存复核集：每 (QAM 类, SNR) 40 帧，共 1760 帧，种子 2026；
      不参与训练，本任务也不评估，留给协调者独立复核。
    - 额外训练池：每单元 4096 - 200(旧选样) - 40(封存) = 3856 帧。
    - 各扩样阶段用同一置换的前 k 个，保证 22k ⊂ 44k ⊂ 88k ⊂ 175824。
    """
    ensure_dir(manifest_dir)
    t0 = time.time()
    split = load_qam_split(manifest_dir)
    old_qam_rows = np.concatenate([
        split['train']['row_ids'], split['val']['row_ids'], split['test']['row_ids']
    ])
    old_all = set(int(x) for x in old_qam_rows)

    holdout_pairs: List[Tuple[int, int, float]] = []
    stage_pairs = {stage: [] for stage in EXTRA_STAGE_EXTRA_PER_CELL
                   if stage != 'old'}
    cell_table = []

    for ci, cls in enumerate(QAM_TYPES):
        col = QAM_COL_INDEX[cls]
        for si, snr in enumerate(SNR_LIST):
            cell_id = ci * len(SNR_LIST) + si
            candidates = _cell_row_range(col, snr)

            # 1) 封存集：排除旧 200 帧后取 40，独立种子
            hold = _select_per_cell(
                candidates, old_all, SEALED_HOLDOUT_PER_CELL,
                HOLDOUT_SELECT_SEED + cell_id * 1009,
            )
            holdout_pairs.extend([(int(r), ci, int(snr)) for r in hold])

            # 2) 额外池：排除旧 200 帧 + 封存 40 帧，每单元一次固定置换
            excluded = old_all | set(int(x) for x in hold)
            keep = np.asarray([int(r) not in excluded for r in candidates],
                              dtype=bool)
            cand = candidates[keep]
            rng = np.random.RandomState(EXTRA_SELECT_SEED + cell_id * 1009)
            perm = rng.permutation(len(cand))
            for stage, k_extra in EXTRA_STAGE_EXTRA_PER_CELL.items():
                if stage == 'old':
                    continue
                if k_extra > len(cand):
                    raise ValueError(
                        f'{stage} 需要 {k_extra} 帧，单元 {cls}/{snr} 只剩 {len(cand)}'
                    )
                chosen = np.sort(cand[perm[:k_extra]])
                stage_pairs[stage].extend(
                    [(int(r), ci, int(snr)) for r in chosen]
                )

            cell_table.append({
                'class': cls, 'col': col, 'snr': snr,
                'cell_id': cell_id,
                'old_selected': 200,
                'sealed_holdout': int(len(hold)),
                'extra_pool': int(len(cand)),
                'extra_by_stage': {k: int(v) for k, v in
                                   EXTRA_STAGE_EXTRA_PER_CELL.items() if k != 'old'},
            })

    def _pack_pairs(pairs: List[Tuple[int, int, int]]):
        pairs = sorted(pairs, key=lambda t: t[0])
        return {
            'row_ids': np.asarray([t[0] for t in pairs], dtype=np.int64),
            'y4': np.asarray([t[1] for t in pairs], dtype=np.int64),
            'snr': np.asarray([t[2] for t in pairs], dtype=np.float32),
        }

    holdout = _pack_pairs(holdout_pairs)
    holdout_rows, holdout_y, holdout_snr = (
        holdout['row_ids'], holdout['y4'], holdout['snr']
    )

    stage_arrays = {}
    stage_meta = {}
    for stage, pairs in stage_pairs.items():
        arr = _pack_pairs(pairs)
        stage_arrays[stage] = arr
        stage_meta[stage] = {
            'extra_per_cell': EXTRA_STAGE_EXTRA_PER_CELL[stage],
            'n_extra': int(len(arr['row_ids'])),
            'n_train_total_with_old': int(len(arr['row_ids']) + EXPECTED_QAM['train']),
            'row_ids_sha256': sha256_row_ids(arr['row_ids']),
        }
        print(f'[extra] {stage}: 额外 {len(arr["row_ids"])} 帧，'
              f'加旧 train 后共 {len(arr["row_ids"]) + EXPECTED_QAM["train"]} 帧')

    # 3) 从 HDF5 直接验证所选行号确实属于对应类别和 SNR
    if verify_rows:
        # 各扩样阶段嵌套，行号会重复；h5py 要求严格递增，先做 unique
        all_ids = np.concatenate(
            [holdout_rows] + [stage_arrays[s]['row_ids'] for s in stage_arrays]
        )
        all_ids_sorted = np.unique(all_ids)
        with h5py.File(data_path, 'r') as f:
            y_cols = np.argmax(f['Y'][all_ids_sorted], axis=1)
            z_vals = f['Z'][all_ids_sorted].flatten()
        lookup = {int(r): (int(c), float(z)) for r, c, z in
                  zip(all_ids_sorted, y_cols, z_vals)}
        for r, ci, snr in zip(holdout_rows, holdout_y, holdout_snr):
            col, z = lookup[int(r)]
            if col != QAM_COL_INDEX[QAM_TYPES[int(ci)]] or abs(z - float(snr)) > 0.5:
                raise AssertionError(f'封存行 {int(r)} 的 Y/Z 与预期不符')
        for stage, arr in stage_arrays.items():
            for r, ci, snr in zip(arr['row_ids'], arr['y4'], arr['snr']):
                col, z = lookup[int(r)]
                if col != QAM_COL_INDEX[QAM_TYPES[int(ci)]] or abs(z - float(snr)) > 0.5:
                    raise AssertionError(f'{stage} 行 {int(r)} 的 Y/Z 与预期不符')
        print('[extra] 所选行号的 Y/Z 已从 HDF5 逐行验证')

    # 4) 保存
    npz = os.path.join(manifest_dir, 'extra_stages.npz')
    np.savez_compressed(
        npz,
        sealed_holdout_row_ids=holdout_rows,
        sealed_holdout_y4=holdout_y,
        sealed_holdout_snr=holdout_snr,
        **{f'{s}_row_ids': a['row_ids'] for s, a in stage_arrays.items()},
        **{f'{s}_y4': a['y4'] for s, a in stage_arrays.items()},
        **{f'{s}_snr': a['snr'] for s, a in stage_arrays.items()},
    )

    hold_csv = os.path.join(manifest_dir, 'sealed_holdout.csv')
    write_csv(
        hold_csv,
        ['hdf5_row_id', 'qam_label', 'qam_name', 'snr'],
        [[int(r), int(y), QAM_TYPES[int(y)], float(s)]
         for r, y, s in zip(holdout_rows, holdout_y, holdout_snr)],
    )

    # 封存集原始波形指纹
    h = hashlib.sha256()
    with h5py.File(data_path, 'r') as f:
        for start in range(0, len(holdout_rows), 2048):
            raw = f['X'][holdout_rows[start:start + 2048]]
            h.update(np.ascontiguousarray(raw).tobytes(order='C'))

    meta = {
        'created_unix': time.time(),
        'rules': {
            'old_all_qam_excluded_from_extra': int(len(old_qam_rows)),
            'sealed_holdout_per_cell': SEALED_HOLDOUT_PER_CELL,
            'holdout_seed': HOLDOUT_SELECT_SEED,
            'extra_seed': EXTRA_SELECT_SEED,
            'extra_pool_per_cell': 4096 - 200 - SEALED_HOLDOUT_PER_CELL,
            'note': '封存复核集不参与训练，本任务不评估；扩样阶段嵌套。',
        },
        'sealed_holdout': {
            'n': int(len(holdout_rows)),
            'per_class': {QAM_TYPES[i]: int(c) for i, c in enumerate(
                np.bincount(holdout_y, minlength=4))},
            'row_ids_sha256': sha256_row_ids(holdout_rows),
            'x_raw_sha256': h.hexdigest(),
        },
        'stages': stage_meta,
        'cells': cell_table,
        'elapsed_sec': time.time() - t0,
    }
    write_json(os.path.join(manifest_dir, 'extra_manifest.json'), meta)
    print(f'[extra] 完成，用时 {time.time() - t0:.1f}s')
    return meta


def load_stage_train_manifest(
    manifest_dir: str,
    stage: str,
) -> Dict[str, np.ndarray]:
    """返回某扩样阶段的完整训练行号（旧 train + 额外帧）及标签/SNR。"""
    split = load_qam_split(manifest_dir)
    rows = [split['train']['row_ids']]
    ys = [split['train']['y4']]
    snrs = [split['train']['snr']]
    if stage != 'old':
        z = np.load(os.path.join(manifest_dir, 'extra_stages.npz'),
                    allow_pickle=False)
        rows.append(z[f'{stage}_row_ids'].astype(np.int64))
        ys.append(z[f'{stage}_y4'].astype(np.int64))
        snrs.append(z[f'{stage}_snr'].astype(np.float32))
    rows = np.concatenate(rows)
    ys = np.concatenate(ys)
    snrs = np.concatenate(snrs)
    order = np.argsort(rows)
    return {'row_ids': rows[order], 'y4': ys[order], 'snr': snrs[order]}


# ============================================================
# 第三部分：从 HDF5 按行号加载波形
# ============================================================

def load_rows_as_iq(
    data_path: str,
    row_ids: np.ndarray,
    chunk_rows: int = 4096,
) -> np.ndarray:
    """
    按 HDF5 行号读取 IQ，返回 (n, 2, 1024) float32。

    行号必须升序（h5py 的 fancy indexing 约定），这里会显式排序并检查重复。
    """
    ids = np.asarray(row_ids, dtype=np.int64)
    if len(ids) == 0:
        return np.empty((0, 2, 1024), dtype=np.float32)
    if np.any(np.diff(ids) <= 0):
        raise ValueError('row_ids 必须严格升序且无重复')
    X = np.empty((len(ids), 1024, 2), dtype=np.float32)
    with h5py.File(data_path, 'r') as f:
        for start in range(0, len(ids), chunk_rows):
            X[start:start + chunk_rows] = f['X'][ids[start:start + chunk_rows]]
    # (n,1024,2) -> (n,2,1024)
    return np.ascontiguousarray(np.transpose(X, (0, 2, 1)))


def load_named_split(
    data_path: str,
    manifest_dir: str,
    split_name: str,
) -> Dict[str, np.ndarray]:
    """读取 QAM train/val/test 的波形、标签、SNR、行号。"""
    split = load_qam_split(manifest_dir)[split_name]
    X = load_rows_as_iq(data_path, split['row_ids'])
    return {
        'X': X,
        'y': split['y4'],
        'snr': split['snr'],
        'row_ids': split['row_ids'],
    }


def load_stage_train(
    data_path: str,
    manifest_dir: str,
    stage: str,
) -> Dict[str, np.ndarray]:
    """读取某扩样阶段的训练波形。"""
    man = load_stage_train_manifest(manifest_dir, stage)
    X = load_rows_as_iq(data_path, man['row_ids'])
    return {'X': X, 'y': man['y4'], 'snr': man['snr'],
            'row_ids': man['row_ids'], 'stage': stage}


# ============================================================
# 第四部分：模型与训练
# ============================================================

@dataclass
class TrainConfig:
    """单次训练的完整配置（全部写入 config.json）。"""
    tag: str = 'debug'
    use_amp_channel: bool = True       # 是否增加 sqrt(I^2+Q^2) 幅度通道
    phase_aug: bool = False            # 训练时随机全局相位（仅训练）
    epochs: int = 80
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    label_smoothing: float = 0.0
    dropout: float = 0.1
    patience: int = 15
    seed: int = 42
    stem_channels: int = 96
    widths: Tuple[int, ...] = (64, 128, 256, 256)
    blocks_per_stage: Tuple[int, ...] = (2, 2, 2, 2)
    dilations: Tuple[int, ...] = (1, 2, 4, 8)
    head_dim: int = 256
    num_workers: int = 0
    amp: bool = True                   # CUDA 混合精度
    grad_clip: float = 5.0
    max_batches: int = 0               # 仅用于 smoke；0 表示不限制
    deterministic: bool = True         # cudnn 确定性算法（慢但可复现优先）


class MultiScaleStem(nn.Module):
    """并行 3/7/15 一维卷积，显式构造多尺度感受野。"""

    def __init__(self, in_ch: int, out_ch: int = 96,
                 kernels: Sequence[int] = (3, 7, 15)):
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.cat([b(x) for b in self.branches], dim=1)
        return self.act(self.bn(h))


class ResidualBlock1D(nn.Module):
    """标准一维残差块，膨胀卷积扩大感受野。"""

    def __init__(self, c_in: int, c_out: int, dilation: int = 1,
                 stride: int = 1, dropout: float = 0.0):
        super().__init__()
        self.conv1 = nn.Conv1d(
            c_in, c_out, kernel_size=3, stride=stride,
            padding=dilation, dilation=dilation, bias=False,
        )
        self.bn1 = nn.BatchNorm1d(c_out)
        self.conv2 = nn.Conv1d(
            c_out, c_out, kernel_size=3,
            padding=dilation, dilation=dilation, bias=False,
        )
        self.bn2 = nn.BatchNorm1d(c_out)
        self.drop = nn.Dropout(dropout)
        if stride != 1 or c_in != c_out:
            self.shortcut = nn.Sequential(
                nn.Conv1d(c_in, c_out, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(c_out),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = self.drop(out)
        out = out + self.shortcut(x)
        return F.relu(out, inplace=True)


class QAMResNet1D(nn.Module):
    """轻量多尺度 1D ResNet：输入 (B,C,1024)，输出四类 logits。"""

    def __init__(self, in_ch: int = 3, n_classes: int = 4,
                 stem_channels: int = 96,
                 widths: Sequence[int] = (64, 128, 256, 256),
                 blocks_per_stage: Sequence[int] = (2, 2, 2, 2),
                 dilations: Sequence[int] = (1, 2, 4, 8),
                 dropout: float = 0.1,
                 head_dim: int = 256):
        super().__init__()
        self.stem = MultiScaleStem(in_ch, stem_channels, kernels=(3, 7, 15))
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
        self.head = nn.Sequential(
            nn.Linear(c_prev * 2, head_dim),
            nn.BatchNorm1d(head_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 2.0),
            nn.Linear(head_dim, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        for stage in self.stages:
            h = stage(h)
        h_avg = F.adaptive_avg_pool1d(h, 1).flatten(1)
        h_max = F.adaptive_max_pool1d(h, 1).flatten(1)
        h = torch.cat([h_avg, h_max], dim=1)
        return self.head(h)


def build_model(cfg: TrainConfig, device: torch.device) -> nn.Module:
    in_ch = 3 if cfg.use_amp_channel else 2
    model = QAMResNet1D(
        in_ch=in_ch,
        n_classes=len(QAM_TYPES),
        stem_channels=cfg.stem_channels,
        widths=cfg.widths,
        blocks_per_stage=cfg.blocks_per_stage,
        dilations=cfg.dilations,
        dropout=cfg.dropout,
        head_dim=cfg.head_dim,
    ).to(device)
    return model


def compute_norm_stats(X: np.ndarray, use_amp: bool) -> Dict:
    """
    只用训练集计算逐通道均值/标准差。

    通道顺序固定为 [I, Q] 或 [I, Q, A]；A 从原始 I/Q 计算后单独标准化。
    使用 float64 累加，避免大样本下的漂移。
    """
    n_ch = 3 if use_amp else 2
    s = np.zeros(n_ch, dtype=np.float64)
    ss = np.zeros(n_ch, dtype=np.float64)
    n = 0
    for start in range(0, len(X), 4096):
        chunk = X[start:start + 4096].astype(np.float64)
        i = chunk[:, 0, :]
        q = chunk[:, 1, :]
        cols = [i, q]
        if use_amp:
            cols.append(np.sqrt(i * i + q * q))
        for c, v in enumerate(cols):
            s[c] += float(np.sum(v))
            ss[c] += float(np.sum(v * v))
        n += i.size
    mean = s / n
    var = ss / n - mean * mean
    std = np.sqrt(np.maximum(var, 1e-12))
    std = np.maximum(std, 1e-6)
    return {
        'mean': mean.astype(np.float32),
        'std': std.astype(np.float32),
        'use_amp_channel': bool(use_amp),
        'n_frames': int(len(X)),
    }


def _batch_to_model_input(
    xb: torch.Tensor,
    stats: Dict,
    cfg: TrainConfig,
    augment: bool,
) -> torch.Tensor:
    """
    将原始 (B,2,L) IQ 转成模型输入。

    训练时若 phase_aug=True，施加逐帧随机全局相位旋转；幅度通道不受影响。
    标准化只用训练集统计量。
    """
    if augment and cfg.phase_aug:
        b = xb.shape[0]
        theta = torch.rand(b, 1, 1, device=xb.device) * (2.0 * math.pi)
        c = torch.cos(theta)
        s = torch.sin(theta)
        i0 = xb[:, 0:1, :]
        q0 = xb[:, 1:2, :]
        i1 = i0 * c - q0 * s
        q1 = i0 * s + q0 * c
        xb = torch.cat([i1, q1], dim=1)

    i = xb[:, 0:1, :]
    q = xb[:, 1:2, :]
    channels = [i, q]
    if cfg.use_amp_channel:
        channels.append(torch.sqrt(i * i + q * q + 1e-12))
    h = torch.cat(channels, dim=1)

    mean = torch.as_tensor(stats['mean'], dtype=h.dtype,
                           device=h.device).view(1, -1, 1)
    std = torch.as_tensor(stats['std'], dtype=h.dtype,
                          device=h.device).view(1, -1, 1)
    return (h - mean) / std


class FrameDataset(Dataset):
    """训练用数据集：只持有原始 IQ 与标签，增强在 GPU 批内完成。"""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = X
        self.y = y

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return torch.from_numpy(self.X[idx]), int(self.y[idx])


@torch.no_grad()
def predict_logits(
    model: nn.Module,
    X: np.ndarray,
    stats: Dict,
    cfg: TrainConfig,
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    """无梯度推理，返回 (n,4) float32 logits。"""
    model.eval()
    out = []
    for start in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[start:start + batch_size]).to(device)
        inp = _batch_to_model_input(xb, stats, cfg, augment=False)
        use_amp = cfg.amp and device.type == 'cuda'
        with torch.amp.autocast(device.type, enabled=use_amp):
            logits = model(inp)
        out.append(logits.float().cpu())
    return torch.cat(out, dim=0).numpy() if out else np.empty((0, 4), np.float32)


def _accuracy_from_logits(logits: np.ndarray, y: np.ndarray) -> Tuple[float, int]:
    pred = np.argmax(logits, axis=1)
    correct = int(np.sum(pred == y))
    return (correct / len(y) if len(y) else 0.0), correct


def train_one_experiment(
    train: Dict[str, np.ndarray],
    val: Dict[str, np.ndarray],
    cfg: TrainConfig,
    device: torch.device,
    out_dir: str,
    model_path: str,
    log=print,
) -> Dict:
    """
    在给定训练/验证集上训练一个模型；测试集不参与。

    返回 best checkpoint 的路径、验证 logits、指标和历史。
    """
    ensure_dir(out_dir)
    ensure_dir(os.path.dirname(model_path))
    set_global_seed(cfg.seed, deterministic=cfg.deterministic)

    X_train, y_train = train['X'], train['y'].astype(np.int64)
    X_val, y_val = val['X'], val['y'].astype(np.int64)
    stats = compute_norm_stats(X_train, cfg.use_amp_channel)
    write_json(os.path.join(out_dir, 'norm_stats.json'), stats)
    write_json(os.path.join(out_dir, 'config.json'), asdict(cfg))

    model = build_model(cfg, device)
    n_params = sum(p.numel() for p in model.parameters())
    log(f'[train:{cfg.tag}] 训练帧 {len(X_train)}，验证帧 {len(X_val)}，'
        f'输入通道 {3 if cfg.use_amp_channel else 2}，参数量 {n_params:,}')
    log(f'[train:{cfg.tag}] 配置：phase_aug={cfg.phase_aug}, '
        f'amp_ch={cfg.use_amp_channel}, lr={cfg.lr}, bs={cfg.batch_size}, '
        f'epochs={cfg.epochs}, patience={cfg.patience}, seed={cfg.seed}')

    ds = FrameDataset(X_train, y_train)
    g = torch.Generator()
    g.manual_seed(cfg.seed)
    loader = DataLoader(
        ds, batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_workers, drop_last=False, generator=g,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                            weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, cfg.epochs), eta_min=cfg.lr * 0.02,
    )
    use_amp = cfg.amp and device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    ce = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)

    best_acc = -1.0
    best_loss = float('inf')
    best_epoch = -1
    best_state = None
    bad = 0
    history = []
    t0 = time.time()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        run_loss = 0.0
        n_seen = 0
        for batch_idx, (xb, yb) in enumerate(loader):
            if cfg.max_batches and batch_idx >= cfg.max_batches:
                break
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            inp = _batch_to_model_input(xb, stats, cfg, augment=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=use_amp):
                logits = model(inp)
                loss = ce(logits, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            run_loss += float(loss.detach().item()) * len(yb)
            n_seen += len(yb)
        sched.step()

        val_logits = predict_logits(model, X_val, stats, cfg, device)
        val_acc, val_correct = _accuracy_from_logits(val_logits, y_val)
        val_loss = float(nn.CrossEntropyLoss()(
            torch.from_numpy(val_logits), torch.from_numpy(y_val)
        ).item())
        train_loss = run_loss / max(1, n_seen)
        history.append({
            'epoch': epoch, 'train_loss': train_loss,
            'val_loss': val_loss, 'val_acc': val_acc,
            'val_correct': val_correct, 'val_n': int(len(y_val)),
            'lr': float(sched.get_last_lr()[0]),
            'elapsed_sec': time.time() - t0,
        })

        improved = (val_acc > best_acc + 1e-12) or (
            abs(val_acc - best_acc) < 1e-12 and val_loss < best_loss - 1e-12
        )
        if improved:
            best_acc = val_acc
            best_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1

        if epoch == 1 or epoch % 5 == 0 or improved:
            log(f'  epoch {epoch:3d}  train_loss {train_loss:.4f}  '
                f'val_loss {val_loss:.4f}  val_acc {val_acc:.4f} '
                f'({val_correct}/{len(y_val)})  best {best_acc:.4f}@{best_epoch}')

        if bad >= cfg.patience:
            log(f'  early stop at epoch {epoch}（patience={cfg.patience}）')
            break

    # 恢复最佳权重
    if best_state is None:
        raise RuntimeError('训练没有产生有效 checkpoint')
    model.load_state_dict(best_state)
    val_logits = predict_logits(model, X_val, stats, cfg, device)
    val_acc, val_correct = _accuracy_from_logits(val_logits, y_val)

    ckpt = {
        'model_state': best_state,
        'model_kwargs': {
            'in_ch': 3 if cfg.use_amp_channel else 2,
            'n_classes': len(QAM_TYPES),
            'stem_channels': cfg.stem_channels,
            'widths': list(cfg.widths),
            'blocks_per_stage': list(cfg.blocks_per_stage),
            'dilations': list(cfg.dilations),
            'dropout': cfg.dropout,
            'head_dim': cfg.head_dim,
        },
        'norm_stats': stats,
        'train_config': asdict(cfg),
        'qam_types': QAM_TYPES,
        'stage': train.get('stage', 'unknown'),
        'train_row_ids_sha256': sha256_row_ids(train['row_ids']),
        'val_row_ids_sha256': sha256_row_ids(val['row_ids']),
        'train_frames': int(len(X_train)),
        'val_frames': int(len(X_val)),
        'best_epoch': int(best_epoch),
        'best_val_acc': float(best_acc),
        'best_val_loss': float(best_loss),
        'n_params': int(n_params),
        'torch_version': torch.__version__,
    }
    torch.save(ckpt, model_path)
    ckpt_sha = sha256_file(model_path)

    # 验证集指标与逐帧 logits
    val_metrics = compute_metrics(
        y_val, val_logits, val['snr'], val['row_ids'], split_name='val',
    )
    save_eval_artifacts(
        out_dir=out_dir, prefix='val', split_name='val',
        row_ids=val['row_ids'], y=val['y'], snr=val['snr'],
        logits=val_logits, metrics=val_metrics,
    )
    write_json(os.path.join(out_dir, 'history.json'), {
        'config': asdict(cfg),
        'train_frames': int(len(X_train)),
        'val_frames': int(len(X_val)),
        'checkpoint': os.path.abspath(model_path),
        'checkpoint_sha256': ckpt_sha,
        'best_epoch': int(best_epoch),
        'best_val_acc': float(best_acc),
        'best_val_loss': float(best_loss),
        'n_params': int(n_params),
        'epochs_run': len(history),
        'history': history,
    })

    log(f'[train:{cfg.tag}] 完成：best val acc {val_acc:.4f} '
        f'({val_correct}/{len(y_val)}) @ epoch {best_epoch}，'
        f'用时 {time.time() - t0:.1f}s，模型 {model_path}')

    return {
        'tag': cfg.tag,
        'config': asdict(cfg),
        'checkpoint': os.path.abspath(model_path),
        'checkpoint_sha256': ckpt_sha,
        'n_params': int(n_params),
        'train_frames': int(len(X_train)),
        'val_frames': int(len(X_val)),
        'best_epoch': int(best_epoch),
        'best_val_acc': float(val_acc),
        'best_val_loss': float(best_loss),
        'val_correct': int(val_correct),
        'val_metrics': val_metrics,
        'history_path': os.path.join(out_dir, 'history.json'),
        'norm_stats': stats,
        'elapsed_sec': time.time() - t0,
    }


# ============================================================
# 第五部分：指标与落盘
# ============================================================

def compute_metrics(
    y_true: np.ndarray,
    logits: np.ndarray,
    snr: np.ndarray,
    row_ids: np.ndarray,
    split_name: str = 'val',
) -> Dict:
    """
    计算总体/逐类/逐 SNR/逐 SNR×类指标，全部带分母。

    主指标：四类逐帧 top-1 准确率 = 正确帧数 / 总帧数。
    """
    from sklearn.metrics import (accuracy_score, classification_report,
                                 confusion_matrix, f1_score)

    y_true = np.asarray(y_true, dtype=np.int64)
    logits = np.asarray(logits, dtype=np.float64)
    probs = softmax_np(logits)
    pred = np.argmax(logits, axis=1)
    n = len(y_true)
    correct = int(np.sum(pred == y_true))
    acc = correct / n if n else 0.0
    ci_lo, ci_hi = wilson_ci(correct, n)

    labels = list(range(len(QAM_TYPES)))
    cm = confusion_matrix(y_true, pred, labels=labels)
    report = classification_report(
        y_true, pred, labels=labels,
        target_names=QAM_TYPES, output_dict=True, zero_division=0,
    )

    per_class = {}
    for i, name in enumerate(QAM_TYPES):
        mask = y_true == i
        support = int(np.sum(mask))
        c = int(np.sum((pred == i) & mask))
        per_class[name] = {
            'support': support,
            'correct': c,
            'accuracy': (c / support) if support else 0.0,
            'precision': float(report[name]['precision']),
            'recall': float(report[name]['recall']),
            'f1': float(report[name]['f1-score']),
        }

    snr_vals = np.asarray(snr, dtype=np.float32)
    per_snr = {}
    per_snr_class = {}
    for s in sorted(np.unique(snr_vals)):
        mask = np.abs(snr_vals - s) < 0.5
        c = int(np.sum(pred[mask] == y_true[mask]))
        nn = int(np.sum(mask))
        per_snr[str(int(round(float(s))))] = {
            'support': nn,
            'correct': c,
            'accuracy': (c / nn) if nn else 0.0,
        }
        per_snr_class[str(int(round(float(s))))] = {}
        for i, name in enumerate(QAM_TYPES):
            cmask = mask & (y_true == i)
            cc = int(np.sum(pred[cmask] == i))
            nn2 = int(np.sum(cmask))
            per_snr_class[str(int(round(float(s))))][name] = {
                'support': nn2, 'correct': cc,
                'accuracy': (cc / nn2) if nn2 else 0.0,
            }

    return {
        'split': split_name,
        'main_metric': 'qam_4class_top1_accuracy_on_known_qam',
        'n_frames': n,
        'n_correct': correct,
        'accuracy': acc,
        'accuracy_percent': 100.0 * acc,
        'wilson_95ci': [ci_lo, ci_hi],
        'macro_f1': float(f1_score(y_true, pred, labels=labels,
                                   average='macro', zero_division=0)),
        'weighted_f1': float(f1_score(y_true, pred, labels=labels,
                                      average='weighted', zero_division=0)),
        'confusion_matrix': cm.tolist(),
        'confusion_matrix_labels': QAM_TYPES,
        'per_class': per_class,
        'per_snr': per_snr,
        'per_snr_class': per_snr_class,
        'row_ids_sha256': sha256_row_ids(row_ids),
        'class_names': QAM_TYPES,
    }


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def save_eval_artifacts(
    out_dir: str,
    prefix: str,
    split_name: str,
    row_ids: np.ndarray,
    y: np.ndarray,
    snr: np.ndarray,
    logits: np.ndarray,
    metrics: Dict,
    extra_meta: Optional[Dict] = None,
) -> Dict:
    """保存逐帧 logits/probs/预测 CSV、指标 JSON 与混淆矩阵图。"""
    ensure_dir(out_dir)
    probs = softmax_np(logits)
    pred = np.argmax(logits, axis=1)
    y = np.asarray(y, dtype=np.int64)
    snr = np.asarray(snr, dtype=np.float32)
    row_ids = np.asarray(row_ids, dtype=np.int64)

    npz_path = os.path.join(out_dir, f'{prefix}_frame_logits.npz')
    np.savez_compressed(
        npz_path,
        row_ids=row_ids,
        y_true=y,
        snr=snr,
        logits=np.asarray(logits, dtype=np.float32),
        probs=np.asarray(probs, dtype=np.float32),
        pred=pred.astype(np.int8),
        class_names=np.asarray(QAM_TYPES),
        split=np.asarray([split_name]),
    )

    csv_path = os.path.join(out_dir, f'{prefix}_per_frame.csv')
    header = (['split', 'frame_index', 'hdf5_row_id', 'snr',
               'true_label', 'true_name', 'pred_label', 'pred_name',
               'correct'] +
              [f'prob_{n}' for n in QAM_TYPES] +
              [f'logit_{n}' for n in QAM_TYPES])
    rows = []
    for i in range(len(y)):
        rows.append([
            split_name, i, int(row_ids[i]), float(snr[i]),
            int(y[i]), QAM_TYPES[int(y[i])],
            int(pred[i]), QAM_TYPES[int(pred[i])],
            int(pred[i] == y[i]),
        ] + [float(probs[i, j]) for j in range(len(QAM_TYPES))] +
            [float(logits[i, j]) for j in range(len(QAM_TYPES))])
    write_csv(csv_path, header, rows)

    metrics_path = os.path.join(out_dir, f'{prefix}_metrics.json')
    payload = dict(metrics)
    payload['artifacts'] = {
        'frame_logits_npz': os.path.abspath(npz_path),
        'per_frame_csv': os.path.abspath(csv_path),
        'metrics_json': os.path.abspath(metrics_path),
    }
    if extra_meta:
        payload['meta'] = extra_meta
    write_json(metrics_path, payload)

    plot_confusion(
        np.asarray(metrics['confusion_matrix']),
        os.path.join(out_dir, f'{prefix}_confusion.png'),
        title=f'{split_name} QAM 4-class (acc={metrics["accuracy"]:.4f}, n={metrics["n_frames"]})',
    )
    plot_accuracy_vs_snr(
        metrics, os.path.join(out_dir, f'{prefix}_accuracy_vs_snr.png'),
        title=f'{split_name}: accuracy vs SNR',
    )
    return payload


def _setup_matplotlib():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def plot_confusion(cm: np.ndarray, path: str, title: str) -> None:
    plt = _setup_matplotlib()
    fig, ax = plt.subplots(figsize=(5.6, 5.0), dpi=140)
    im = ax.imshow(cm, cmap='Blues')
    ax.set_xticks(range(len(QAM_TYPES)))
    ax.set_yticks(range(len(QAM_TYPES)))
    ax.set_xticklabels(QAM_TYPES, rotation=30, ha='right')
    ax.set_yticklabels(QAM_TYPES)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(int(cm[i, j])), ha='center', va='center',
                    color='white' if cm[i, j] > cm.max() / 2 else 'black')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(path)
    plt.close(fig)


def plot_accuracy_vs_snr(metrics: Dict, path: str, title: str) -> None:
    plt = _setup_matplotlib()
    snrs = sorted(int(k) for k in metrics['per_snr'].keys())
    accs = [metrics['per_snr'][str(s)]['accuracy'] * 100.0 for s in snrs]
    ns = [metrics['per_snr'][str(s)]['support'] for s in snrs]
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=140)
    ax.plot(snrs, accs, marker='o', label='overall')
    for name in QAM_TYPES:
        vals = [metrics['per_snr_class'][str(s)][name]['accuracy'] * 100.0
                for s in snrs]
        ax.plot(snrs, vals, marker='.', alpha=0.7, label=name)
    ax.set_xlabel('SNR (dB)')
    ax.set_ylabel('Accuracy (%)')
    ax.set_ylim(0, 102)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    ax.set_title(title + '  (n=' + ','.join(str(n) for n in ns) + ')')
    plt.tight_layout()
    plt.savefig(path)
    plt.close(fig)


def evaluate_checkpoint(
    checkpoint_path: str,
    split: Dict[str, np.ndarray],
    split_name: str,
    device: torch.device,
    out_dir: str,
    prefix: str,
) -> Dict:
    """加载 checkpoint，对给定 split 推理并落盘（测试集只应调用一次）。"""
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    mk = ckpt['model_kwargs']
    model = QAMResNet1D(
        in_ch=mk['in_ch'], n_classes=mk['n_classes'],
        stem_channels=mk['stem_channels'], widths=mk['widths'],
        blocks_per_stage=mk['blocks_per_stage'], dilations=mk['dilations'],
        dropout=mk['dropout'], head_dim=mk['head_dim'],
    ).to(device)
    model.load_state_dict(ckpt['model_state'])
    cfg = TrainConfig(**ckpt['train_config'])
    stats = ckpt['norm_stats']
    logits = predict_logits(model, split['X'], stats, cfg, device)
    metrics = compute_metrics(
        split['y'], logits, split['snr'], split['row_ids'], split_name=split_name,
    )
    payload = save_eval_artifacts(
        out_dir=out_dir, prefix=prefix, split_name=split_name,
        row_ids=split['row_ids'], y=split['y'], snr=split['snr'],
        logits=logits, metrics=metrics,
        extra_meta={
            'checkpoint': os.path.abspath(checkpoint_path),
            'checkpoint_sha256': sha256_file(checkpoint_path),
            'train_row_ids_sha256': ckpt.get('train_row_ids_sha256'),
            'val_row_ids_sha256': ckpt.get('val_row_ids_sha256'),
            'train_frames': ckpt.get('train_frames'),
            'best_epoch': ckpt.get('best_epoch'),
            'best_val_acc': ckpt.get('best_val_acc'),
            'n_params': ckpt.get('n_params'),
        },
    )
    return payload


# ============================================================
# 第六部分：实采诊断（只读，独立文件报告，保留四候选）
# ============================================================

REAL_CAPTURE_DIRS = ['16QAM', '64QAM']   # 现有实采仅有这两条，均按单文件报告


def load_real_capture_iq(bin_path: str) -> np.ndarray:
    """读取大端 int16 交织 IQ，返回 complex128 一维数组（只读）。"""
    raw = np.fromfile(bin_path, dtype='>i2')
    if raw.size % 2:
        raw = raw[:-1]
    return raw[0::2].astype(np.float64) + 1j * raw[1::2].astype(np.float64)


def frame_real_capture(
    x: np.ndarray,
    resample: float = 2.4,
    frame_len: int = 1024,
) -> np.ndarray:
    """按既有实采评估协议重采样并分帧，返回 (n,2,frame_len) float32。"""
    from fractions import Fraction
    from scipy.signal import resample_poly

    frac = Fraction(resample).limit_denominator(100)
    y = resample_poly(x, frac.numerator, frac.denominator)
    n = len(y) // frame_len
    if n == 0:
        return np.empty((0, 2, frame_len), dtype=np.float32)
    y = y[:n * frame_len].reshape(n, frame_len)
    return np.ascontiguousarray(
        np.stack([y.real, y.imag], axis=1).astype(np.float32)
    )


def blind_cfo_correct_frames(frames: np.ndarray, order: int = 4) -> np.ndarray:
    """
    逐帧盲 CFO 校正，复用既有实采脚本的 x^M 相邻相位差方法。

    只依赖信号本身，不使用真实标签；估计失败时保持原帧。
    输入/输出均为 (n,2,L) 实数 IQ。
    """
    z_all = frames[:, 0, :].astype(np.complex128) + \
        1j * frames[:, 1, :].astype(np.complex128)
    n = z_all.shape[1]
    t = np.arange(n)
    out = z_all.copy()
    for i in range(len(z_all)):
        z = z_all[i] ** order
        mean_prod = np.mean(z[1:] * np.conj(z[:-1]))
        if np.abs(mean_prod) < 1e-12:
            continue
        fc = np.angle(mean_prod) / (2.0 * np.pi * order)
        out[i] = z_all[i] * np.exp(-2j * np.pi * fc * t)
    return np.ascontiguousarray(
        np.stack([out.real, out.imag], axis=1).astype(np.float32)
    )


def l2_normalize_frames(frames: np.ndarray) -> np.ndarray:
    norms = np.sqrt(np.sum(frames.astype(np.float64) ** 2, axis=(1, 2),
                           keepdims=True))
    norms = np.where(norms < 1e-12, 1.0, norms)
    return (frames.astype(np.float64) / norms).astype(np.float32)


# ------------------------------------------------------------
# 跨域协议（协调者 2026-12-06 指定）：
#   - 只取实采后半段、1024 点非重叠窗口、每文件 8 帧；
#   - 帧 RMS 标准化规则先用 QAM train+val 锁定目标 RMS，再用于实采；
#   - 保留四分类输出；实采标签只用于计分。
# ------------------------------------------------------------

def frame_rms(frames: np.ndarray) -> np.ndarray:
    """返回每帧 RMS，输入 (n,2,L)。"""
    x = np.asarray(frames, dtype=np.float64)
    return np.sqrt(np.mean(x * x, axis=(1, 2)))


def lock_frame_rms_rule(
    data_path: str,
    manifest_dir: str,
    out_path: str,
) -> Dict:
    """
    用 QAM train+val 帧锁定“帧 RMS 目标尺度”规则（不接触 test / 实采）。

    规则：每帧先除以自身 RMS，再乘以训练/验证帧 RMS 的均值 target_rms_mean。
    这样实采的逐帧增益被归一化，同时幅度尺度与训练数据一致。
    """
    split = load_qam_split(manifest_dir)
    rows = np.sort(np.concatenate([
        split['train']['row_ids'], split['val']['row_ids'],
    ]))
    X = load_rows_as_iq(data_path, rows)
    rms = frame_rms(X)
    q = np.percentile(rms, [0, 1, 5, 25, 50, 75, 95, 99, 100])
    # frame_rms 对 I/Q 两通道一起平均：
    #   two_channel_rms = sqrt(mean(I^2 + Q^2)) = complex_rms / sqrt(2)
    # RML2018 的复数 RMS 约 1，因此两通道平均约 0.7085。
    # 锁定与应用必须使用同一个定义（本文件统一用 two_channel_rms）。
    target_two = float(np.mean(rms))
    rule = {
        'rule': 'per_frame_rms_to_train_scale',
        'rms_definition': 'two_channel_mean_over_I_and_Q',
        'rms_definition_formula': (
            'rms = sqrt(mean(I^2 + Q^2))，对一帧的 I/Q 两个实通道一起平均；'
            '等价于 complex_rms / sqrt(2)。'
        ),
        'description': (
            'real_frame_scaled = real_frame * (target_rms_two_channel_mean / '
            'two_channel_rms(real_frame))；target 由 QAM train+val 帧锁定。'
        ),
        'source': 'old QAM train + val（固定 split，不使用 test）',
        'n_frames': int(len(rows)),
        'n_train': int(len(split['train']['row_ids'])),
        'n_val': int(len(split['val']['row_ids'])),
        'target_rms_mean': target_two,
        'target_rms_std': float(np.std(rms)),
        'target_rms_median': float(np.median(rms)),
        'target_rms_complex_mean': float(target_two * math.sqrt(2.0)),
        'target_rms_complex_std': float(np.std(rms) * math.sqrt(2.0)),
        'target_rms_percentiles': {
            'p0': float(q[0]), 'p1': float(q[1]), 'p5': float(q[2]),
            'p25': float(q[3]), 'p50': float(q[4]), 'p75': float(q[5]),
            'p95': float(q[6]), 'p99': float(q[7]), 'p100': float(q[8]),
        },
        'row_ids_sha256': sha256_row_ids(rows),
        'locked_unix': time.time(),
        'note': (
            '规则在读取实采文件之前锁定并落盘；实采不得反向修改该规则。'
            '勿把 two_channel_mean（0.7085）与 complex RMS（≈1.002）混用。'
        ),
    }
    write_json(out_path, rule)
    return rule


def resample_complex_poly(x: np.ndarray, resample: float = 2.4) -> np.ndarray:
    """按既有实采协议的 2.4 倍重采样（复数序列）。"""
    from fractions import Fraction
    from scipy.signal import resample_poly

    frac = Fraction(resample).limit_denominator(100)
    return resample_poly(x, frac.numerator, frac.denominator)


def second_half_nonoverlap_windows(
    y: np.ndarray,
    frame_len: int = 1024,
    n_windows: int = 8,
) -> Tuple[np.ndarray, List[int], int]:
    """
    取重采样序列的后半段，从半段起点开始取 non-overlapping 窗口。

    返回 (frames(n,2,L), starts, half_start)。窗口数不足以 n_windows 时全取。
    """
    half = len(y) // 2
    avail = (len(y) - half) // frame_len
    n = min(n_windows, avail)
    if n <= 0:
        raise ValueError(
            f'后半段长度不足一帧：len={len(y)}, half={half}, frame_len={frame_len}'
        )
    starts = [half + i * frame_len for i in range(n)]
    frames = np.stack([
        np.stack([y[s:s + frame_len].real, y[s:s + frame_len].imag], axis=0)
        for s in starts
    ], axis=0).astype(np.float32)
    return frames, starts, half


def load_model_from_checkpoint(checkpoint_path: str, device: torch.device):
    """加载 checkpoint 得到 (model, cfg, norm_stats, ckpt)。"""
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    mk = ckpt['model_kwargs']
    model = QAMResNet1D(
        in_ch=mk['in_ch'], n_classes=mk['n_classes'],
        stem_channels=mk['stem_channels'], widths=mk['widths'],
        blocks_per_stage=mk['blocks_per_stage'], dilations=mk['dilations'],
        dropout=mk['dropout'], head_dim=mk['head_dim'],
    ).to(device)
    model.load_state_dict(ckpt['model_state'])
    cfg = TrainConfig(**ckpt['train_config'])
    return model, cfg, ckpt['norm_stats'], ckpt


def evaluate_real_capture_rms_protocol(
    checkpoint_path: str,
    bin_path: str,
    class_hint: str,
    rms_rule: Dict,
    device: torch.device,
    resample: float = 2.4,
    frame_len: int = 1024,
    n_windows: int = 8,
) -> Dict:
    """
    按冻结协议评估单个实采文件：

    1) 2.4 倍重采样到训练符号率；
    2) 取后半段，1024 点非重叠窗口，每文件 n_windows 帧；
    3) 每帧按锁定的 train+val RMS 目标尺度做幅度匹配；
    4) 冻结的四分类模型推理，保留四个候选；
    5) 文件名类别仅用于计分。
    """
    model, cfg, stats, ckpt = load_model_from_checkpoint(checkpoint_path, device)
    x = load_real_capture_iq(bin_path)
    y = resample_complex_poly(x, resample=resample)
    frames, starts, half = second_half_nonoverlap_windows(
        y, frame_len=frame_len, n_windows=n_windows,
    )
    raw_rms = frame_rms(frames)
    target = float(rms_rule['target_rms_mean'])
    scale = target / np.maximum(raw_rms, 1e-12)
    matched = frames * scale[:, None, None].astype(np.float32)

    logits = predict_logits(model, matched, stats, cfg, device)
    probs = softmax_np(logits)
    pred = np.argmax(logits, axis=1)
    counts = np.bincount(pred, minlength=len(QAM_TYPES))
    distribution = {
        QAM_TYPES[i]: {
            'count': int(counts[i]),
            'fraction': float(counts[i] / len(pred)) if len(pred) else 0.0,
            'mean_prob': float(np.mean(probs[:, i])) if len(pred) else 0.0,
        }
        for i in range(len(QAM_TYPES))
    }

    # 不做 RMS 匹配的对照（仅诊断，帮助判断幅度尺度是否重要）
    logits_raw_scale = predict_logits(model, frames, stats, cfg, device)
    probs_raw = softmax_np(logits_raw_scale)
    pred_raw = np.argmax(logits_raw_scale, axis=1)
    counts_raw = np.bincount(pred_raw, minlength=len(QAM_TYPES))

    label_idx = QAM_TYPES.index(class_hint) if class_hint in QAM_TYPES else None
    correct = int(np.sum(pred == label_idx)) if label_idx is not None else None
    correct_raw = int(np.sum(pred_raw == label_idx)) if label_idx is not None else None
    matched_rms = frame_rms(matched)

    return {
        'protocol': 'second_half_1024_nonoverlap_8frames_rms_matched',
        'file': os.path.abspath(bin_path),
        'class_hint': class_hint,
        'label_used_for': '仅用于计分，不参与任何训练/调参/模型挑选',
        'note': ('外域实采只作诊断；四分类候选完整保留；'
                 'RMS 规则由 QAM train+val 预先锁定。'),
        'raw_complex_samples': int(len(x)),
        'resampled_samples': int(len(y)),
        'second_half_start': int(half),
        'windows_available_in_second_half': int((len(y) - half) // frame_len),
        'n_windows': int(len(frames)),
        'window_starts': [int(s) for s in starts],
        'frame_len': int(frame_len),
        'resample': float(resample),
        'rms_rule': {
            'target_rms_mean': target,
            'target_rms_std': float(rms_rule['target_rms_std']),
            'source': rms_rule['source'],
            'rule': rms_rule['rule'],
            'row_ids_sha256': rms_rule['row_ids_sha256'],
        },
        'rms_difference': {
            'real_frame_rms_before': {
                'mean': float(np.mean(raw_rms)),
                'std': float(np.std(raw_rms)),
                'min': float(np.min(raw_rms)),
                'max': float(np.max(raw_rms)),
            },
            'target_rms_mean': target,
            'scale_factor': {
                'mean': float(np.mean(scale)),
                'std': float(np.std(scale)),
                'min': float(np.min(scale)),
                'max': float(np.max(scale)),
            },
            'real_frame_rms_after': {
                'mean': float(np.mean(matched_rms)),
                'std': float(np.std(matched_rms)),
                'min': float(np.min(matched_rms)),
                'max': float(np.max(matched_rms)),
            },
        },
        'rms_matched': {
            'n_frames': int(len(frames)),
            'pred_labels': pred.tolist(),
            'pred_names': [QAM_TYPES[i] for i in pred.tolist()],
            'predicted_distribution': distribution,
            'mean_prob_vector': probs.mean(axis=0).astype(np.float32).tolist()
            if len(probs) else [0.0] * len(QAM_TYPES),
            'frame_logits': logits.astype(np.float32).tolist(),
            'frame_probs': probs.astype(np.float32).tolist(),
            'correct': correct,
            'scoring_n': int(len(frames)),
            'frame_accuracy': (correct / len(frames)) if correct is not None and len(frames) else None,
        },
        'raw_scale_contrast': {
            'note': '未做 RMS 匹配的对照，仅用于诊断幅度尺度影响',
            'pred_names': [QAM_TYPES[i] for i in pred_raw.tolist()],
            'predicted_counts': {QAM_TYPES[i]: int(counts_raw[i])
                                 for i in range(len(QAM_TYPES))},
            'mean_prob_vector': probs_raw.mean(axis=0).astype(np.float32).tolist()
            if len(probs_raw) else [0.0] * len(QAM_TYPES),
            'correct': correct_raw,
        },
        'model_checkpoint': os.path.abspath(checkpoint_path),
        'model_checkpoint_sha256': sha256_file(checkpoint_path),
        'model_best_val_acc': ckpt.get('best_val_acc'),
        'model_train_frames': ckpt.get('train_frames'),
    }


def predict_frozen_qam_iq(
    checkpoint_path: str,
    frames: np.ndarray,
    device: torch.device,
    rms_rule: Optional[Dict] = None,
    batch_size: int = 512,
) -> Dict:
    """
    统一入口：对任意原始 IQ 帧输出四类 logits/probs/pred。

    参数
    ----
    frames : (n,2,1024) float32，原始 I/Q（行 0=I，行 1=Q）
    rms_rule : 可选。若给出 lock_frame_rms_rule 的规则，则先做逐帧
        two_channel_rms 到 target_rms_mean 的幅度匹配；定义必须一致。
    """
    frames = np.asarray(frames, dtype=np.float32)
    if frames.ndim != 3 or frames.shape[1] != 2:
        raise ValueError(f'frames 形状应为 (n,2,L)，实际 {frames.shape}')
    if frames.shape[2] != 1024:
        raise ValueError(f'本冻结模型要求帧长 1024，实际 {frames.shape[2]}')
    model, cfg, stats, ckpt = load_model_from_checkpoint(checkpoint_path, device)

    rms_info = None
    model_input = frames
    if rms_rule is not None:
        if rms_rule.get('rms_definition') != 'two_channel_mean_over_I_and_Q':
            raise ValueError(
                'RMS 规则定义不一致：期望 two_channel_mean_over_I_and_Q'
            )
        target = float(rms_rule['target_rms_mean'])
        rms_before = frame_rms(frames)
        scale = target / np.maximum(rms_before, 1e-12)
        model_input = frames * scale[:, None, None].astype(np.float32)
        rms_info = {
            'rms_definition': rms_rule['rms_definition'],
            'target_rms_mean_two_channel': target,
            'input_rms_before': rms_before.astype(np.float32).tolist(),
            'scale_factor': scale.astype(np.float32).tolist(),
            'input_rms_after': frame_rms(model_input).astype(np.float32).tolist(),
        }

    logits = predict_logits(model, model_input, stats, cfg, device,
                            batch_size=batch_size)
    probs = softmax_np(logits)
    pred = np.argmax(logits, axis=1)
    return {
        'class_names': QAM_TYPES,
        'logits': logits,
        'probs': probs,
        'pred': pred,
        'pred_names': np.asarray([QAM_TYPES[i] for i in pred.tolist()]),
        'rms_matching': rms_info,
        'checkpoint': os.path.abspath(checkpoint_path),
        'checkpoint_sha256': sha256_file(checkpoint_path),
        'model_best_val_acc': ckpt.get('best_val_acc'),
        'model_train_frames': ckpt.get('train_frames'),
    }


def evaluate_real_capture_raw_iq_windows(
    checkpoint_path: str,
    bin_path: str,
    class_hint: str,
    rms_rule: Dict,
    device: torch.device,
    frame_len: int = 1024,
    n_windows: int = 8,
    start_sample: int = 8192,
) -> Dict:
    """
    协调者指定的原始 IQ 窗口协议（与 2.4x 重采样派生诊断分开保存）：

    - 不做重采样（resample=1.0），不做 CFO；
    - 原始复样点窗口 [start, start+1024), ... 共 n_windows 个；
      默认 [8192,9216) ... [15360,16384)，即原始记录后半段；
    - 使用 train+val 锁定的 two_channel_rms 目标尺度做逐帧幅度匹配；
    - 四分类输出；文件名类别仅用于计分。
    """
    if frame_len != 1024:
        raise ValueError(f'本冻结模型要求帧长 1024，实际 {frame_len}')
    if rms_rule.get('rms_definition') != 'two_channel_mean_over_I_and_Q':
        raise ValueError(
            'RMS 规则定义不一致：期望 two_channel_mean_over_I_and_Q，'
            f"实际 {rms_rule.get('rms_definition')}"
        )
    model, cfg, stats, ckpt = load_model_from_checkpoint(checkpoint_path, device)

    with open(bin_path, 'rb') as f:
        raw_file_bytes = f.read()
    raw_iq = np.frombuffer(raw_file_bytes, dtype='>i2')
    n_complex = len(raw_iq) // 2
    if start_sample + n_windows * frame_len > n_complex:
        raise ValueError(
            f'窗口越界：需要到复样点 {start_sample + n_windows * frame_len}，'
            f'文件只有 {n_complex}'
        )

    target = float(rms_rule['target_rms_mean'])
    frames = []
    windows_meta = []
    for k in range(n_windows):
        s = start_sample + k * frame_len
        e = s + frame_len
        byte_s = s * 4          # 每个复样点 2 个 int16 = 4 字节
        byte_e = e * 4
        raw_win = raw_file_bytes[byte_s:byte_e]
        iq = np.frombuffer(raw_win, dtype='>i2').reshape(frame_len, 2)
        frame = np.stack([iq[:, 0], iq[:, 1]], axis=0).astype(np.float32)
        frames.append(frame)
        two_rms = float(frame_rms(frame[None, ...])[0])
        windows_meta.append({
            'index': k,
            'complex_start': int(s),
            'complex_end': int(e),
            'byte_start': int(byte_s),
            'byte_end': int(byte_e),
            'raw_window_sha256': hashlib.sha256(raw_win).hexdigest(),
            'raw_two_channel_rms': two_rms,
            'raw_complex_rms': float(two_rms * math.sqrt(2.0)),
            'scale_to_target': float(target / max(two_rms, 1e-12)),
        })
    frames = np.stack(frames, axis=0).astype(np.float32)  # (n,2,L)
    rms_before = frame_rms(frames)
    scale = target / np.maximum(rms_before, 1e-12)
    matched = frames * scale[:, None, None].astype(np.float32)
    rms_after = frame_rms(matched)

    logits = predict_logits(model, matched, stats, cfg, device)
    probs = softmax_np(logits)
    pred = np.argmax(logits, axis=1)
    counts = np.bincount(pred, minlength=len(QAM_TYPES))
    label_idx = QAM_TYPES.index(class_hint) if class_hint in QAM_TYPES else None
    correct = int(np.sum(pred == label_idx)) if label_idx is not None else None
    for k in range(len(windows_meta)):
        windows_meta[k].update({
            'pred_label': int(pred[k]),
            'pred_name': QAM_TYPES[int(pred[k])],
            'probs': probs[k].astype(np.float32).tolist(),
            'logits': logits[k].astype(np.float32).tolist(),
            'correct': bool(int(pred[k]) == label_idx)
            if label_idx is not None else None,
        })

    return {
        'protocol': 'raw_complex_iq_windows_no_resample_no_cfo_rms_matched',
        'file': os.path.abspath(bin_path),
        'class_hint': class_hint,
        'label_used_for': '仅用于计分，不参与任何训练/调参/模型挑选',
        'note': (
            '这是协调者指定的原始 IQ 窗口结果；2.4x 重采样结果另存于 '
            'crossdomain/ 作为明确标记的派生诊断。'
        ),
        'raw_file_sha256': hashlib.sha256(raw_file_bytes).hexdigest(),
        'raw_file_size_bytes': int(len(raw_file_bytes)),
        'raw_complex_samples': int(n_complex),
        'resample': 1.0,
        'apply_cfo': False,
        'frame_len': int(frame_len),
        'n_windows': int(n_windows),
        'window_start_complex': int(start_sample),
        'window_ranges_complex': [
            [int(m['complex_start']), int(m['complex_end'])]
            for m in windows_meta
        ],
        'window_ranges_bytes': [
            [int(m['byte_start']), int(m['byte_end'])]
            for m in windows_meta
        ],
        'rms_rule': {
            'rms_definition': rms_rule['rms_definition'],
            'rms_definition_formula': rms_rule['rms_definition_formula'],
            'target_rms_mean_two_channel': target,
            'target_rms_complex_mean': float(rms_rule['target_rms_complex_mean']),
            'source': rms_rule['source'],
            'row_ids_sha256': rms_rule['row_ids_sha256'],
        },
        'rms_difference': {
            'raw_two_channel_rms_before': {
                'mean': float(np.mean(rms_before)),
                'std': float(np.std(rms_before)),
                'min': float(np.min(rms_before)),
                'max': float(np.max(rms_before)),
            },
            'raw_complex_rms_before_mean': float(np.mean(rms_before) * math.sqrt(2.0)),
            'scale_factor': {
                'mean': float(np.mean(scale)),
                'std': float(np.std(scale)),
                'min': float(np.min(scale)),
                'max': float(np.max(scale)),
            },
            'two_channel_rms_after': {
                'mean': float(np.mean(rms_after)),
                'std': float(np.std(rms_after)),
            },
        },
        'windows': windows_meta,
        'predicted_distribution': {
            QAM_TYPES[i]: {
                'count': int(counts[i]),
                'fraction': float(counts[i] / len(pred)),
                'mean_prob': float(np.mean(probs[:, i])),
            }
            for i in range(len(QAM_TYPES))
        },
        'pred_labels': pred.tolist(),
        'pred_names': [QAM_TYPES[i] for i in pred.tolist()],
        'frame_probs': probs.astype(np.float32).tolist(),
        'frame_logits': logits.astype(np.float32).tolist(),
        'correct': correct,
        'scoring_n': int(len(pred)),
        'frame_accuracy': (correct / len(pred)) if correct is not None else None,
        'model_checkpoint': os.path.abspath(checkpoint_path),
        'model_checkpoint_sha256': sha256_file(checkpoint_path),
        'model_best_val_acc': ckpt.get('best_val_acc'),
        'model_train_frames': ckpt.get('train_frames'),
    }


def evaluate_real_capture_file(
    checkpoint_path: str,
    bin_path: str,
    class_hint: str,
    device: torch.device,
    resample: float = 2.4,
    apply_cfo: bool = True,
    per_frame_l2: bool = False,
) -> Dict:
    """
    对单个实采文件做四分类诊断。

    注意：只读取文件，不写回；输出保留 16/32/64/128QAM 四个候选的概率，
    不按真实类别筛选，也不用于调参。
    """
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    mk = ckpt['model_kwargs']
    model = QAMResNet1D(
        in_ch=mk['in_ch'], n_classes=mk['n_classes'],
        stem_channels=mk['stem_channels'], widths=mk['widths'],
        blocks_per_stage=mk['blocks_per_stage'], dilations=mk['dilations'],
        dropout=mk['dropout'], head_dim=mk['head_dim'],
    ).to(device)
    model.load_state_dict(ckpt['model_state'])
    cfg = TrainConfig(**ckpt['train_config'])
    stats = ckpt['norm_stats']

    x = load_real_capture_iq(bin_path)
    frames = frame_real_capture(x, resample=resample, frame_len=1024)
    if apply_cfo and len(frames):
        frames = blind_cfo_correct_frames(frames)
    if per_frame_l2 and len(frames):
        frames = l2_normalize_frames(frames)

    logits = predict_logits(model, frames, stats, cfg, device)
    probs = softmax_np(logits)
    pred = np.argmax(logits, axis=1)
    counts = np.bincount(pred, minlength=len(QAM_TYPES))
    distribution = {
        QAM_TYPES[i]: {
            'count': int(counts[i]),
            'fraction': float(counts[i] / len(pred)) if len(pred) else 0.0,
            'mean_prob': float(np.mean(probs[:, i])) if len(pred) else 0.0,
        }
        for i in range(len(QAM_TYPES))
    }
    return {
        'file': os.path.abspath(bin_path),
        'class_hint': class_hint,
        'note': '外域实采只作诊断，不参与训练/模型挑选，保留四个候选',
        'n_frames': int(len(frames)),
        'frame_len': 1024,
        'resample': resample,
        'apply_cfo': bool(apply_cfo),
        'per_frame_l2': bool(per_frame_l2),
        'predicted_distribution': distribution,
        'frame_predictions': pred.tolist(),
        'frame_probs': probs.astype(np.float32).tolist(),
        'frame_logits': logits.astype(np.float32).tolist(),
        'mean_prob_vector': probs.mean(axis=0).astype(np.float32).tolist()
        if len(probs) else [0.0] * len(QAM_TYPES),
        'model_checkpoint': os.path.abspath(checkpoint_path),
        'model_checkpoint_sha256': sha256_file(checkpoint_path),
    }