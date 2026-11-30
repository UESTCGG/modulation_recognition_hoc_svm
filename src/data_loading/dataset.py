"""
RadioML 数据加载模块

支持 RadioML 2016.10A（.hdf5）和 RadioML 2018.01A（.arrow, Hugging Face Datasets / .hdf5）数据集的加载和预处理。

数据说明（RadioML 2016.10A）：
  - 11 种调制类型：8PSK, AM-DSB, AM-SSB, BPSK, CPFSK, GFSK, PAM4, QAM16, QAM64, QPSK, WBFM
  - 信噪比范围：-20 dB 到 +30 dB，步进 2 dB
  - 每个信噪比下每类调制有 1000 个样本
  - 每个样本：IQ 复数序列，长度 128

数据说明（RadioML 2018.01A .arrow / .hdf5）：
  - 24 种调制类型（见 RADIOML_2018_24_TYPES）
  - 信噪比范围：-20 dB 到 +30 dB，步进 2 dB
  - IQ 形状：(1024, 2)，自动转置为 (2, 1024)
  - HDF5 格式：X(n,1024,2), Y(n,24) one-hot, Z(n,1) SNR
"""

import glob
import os
import re
import numpy as np
from typing import Dict, List, Optional, Tuple
from sklearn.model_selection import train_test_split

# h5py 为可选依赖（仅在加载 .hdf5 文件时需要）
try:
    import h5py
    _HAS_H5PY = True
except ImportError:
    _HAS_H5PY = False

# datasets 为可选依赖（仅在加载 .arrow 文件时需要）
try:
    from datasets import load_dataset, Dataset
    _HAS_DATASETS = True
except ImportError:
    _HAS_DATASETS = False


# RadioML 2016.10A 的 11 类调制类型（按 GOLD_LABEL_VEC 顺序）
DEFAULT_MODULATION_TYPES = [
    '8PSK', 'AM-DSB', 'AM-SSB', 'BPSK', 'CPFSK',
    'GFSK', 'PAM4', 'QAM16', 'QAM64', 'QPSK', 'WBFM',
]

# RadioML 2018.01A 的 24 类调制类型
# RadioML 2018.01A 的 24 类调制类型（HDF5 列顺序）
# 社区确认正确的标签集，col 0-22 对应 23 个唯一调制类型
# col 23 原标注为 '16PSK'，实际为 16APSK（与 col 6 重复），加载时合并
RADIOML_2018_24_TYPES = [
    'OOK', '4ASK', '8ASK', 'BPSK', 'QPSK', '8PSK', '16APSK', '32PSK',
    '32APSK', '64APSK', '128APSK', '16QAM', '32QAM', '64QAM', '128QAM',
    '256QAM', 'AM-SSB-WC', 'AM-SSB-SC', 'AM-DSB-WC', 'AM-DSB-SC', 'FM',
    'GMSK', 'OQPSK',
    '16APSK',  # col 23：与 col 6 重复（原标注为 16PSK）
]

# RadioML 2016.10A 的信噪比列表
DEFAULT_SNR_LIST = list(range(-20, 32, 2))  # -20, -18, ..., 30


class RadioMLDataset:
    """
    RadioML 数据集封装

    负责加载 .hdf5 或 .arrow 文件，划分训练/验证/测试集，数据预处理。
    自动检测文件扩展名，选择对应的加载方式。
    支持自动区分 2016 HDF5（X shape (n,2,128)）和 2018 HDF5（X shape (n,1024,2)）格式。
    """

    def __init__(
        self,
        data_path: str,
        modulation_types: Optional[List[str]] = None,
        snr_range: Optional[Tuple[int, int]] = None,
        test_size: float = 0.2,
        val_size: float = 0.1,
        random_state: int = 42,
        snr_filter: Optional[List[int]] = None,
        max_length: int = 1024,
        max_samples_per_snr_class: Optional[int] = None,
    ):
        """
        初始化数据集

        参数
        ----------
        data_path : str
            .hdf5 或 .arrow 数据文件路径
        modulation_types : list[str] or None
            调制类型列表，为 None 时使用 11 类默认值（2018 HDF5 格式自动切换为 24 类）
        snr_range : tuple or None, default=None
            SNR 范围 (min, max)，为 None 时使用全部 -20~30 dB
        test_size : float, default=0.2
            测试集比例
        val_size : float, default=0.1
            验证集比例（从训练集中划分）
        random_state : int, default=42
            随机种子
        snr_filter : list[int] or None, default=None
            只加载指定 SNR 的样本（覆盖 snr_range 参数）
        max_length : int, default=1024
            Arrow 格式数据最大信号采样点数。
            如果 < 1024，从信号起始位置截断（设为 128 可获得 2016.10A 兼容长度）。
            .hdf5 加载时忽略此参数。
        max_samples_per_snr_class : int or None, default=None
            每个 SNR 每个调制类型最多加载的样本数（仅 2018 HDF5 格式有效）。
            为 None 时加载全部样本。可用于限制内存使用。
        """
        self.data_path = data_path
        if modulation_types is not None:
            self.modulation_types = modulation_types
        else:
            self.modulation_types = DEFAULT_MODULATION_TYPES  # may be overridden in _load_hdf5_2018
        self._modulation_types_set_by_user = modulation_types is not None
        self.test_size = test_size
        self.val_size = val_size
        self.random_state = random_state
        self.snr_filter = snr_filter
        self.max_length = max_length
        self.max_samples_per_snr_class = max_samples_per_snr_class

        if snr_range is not None:
            self.snr_min, self.snr_max = snr_range
        else:
            self.snr_min, self.snr_max = -20, 30

        # 加载数据后的缓存
        self._X = None
        self._y = None
        self._snrs = None
        self._modulation_map = None
        self._is_loaded = False

    def load(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        加载数据文件（自动检测格式）

        .hdf5 / .h5 -> 自动检测 2016 或 2018 格式（通过 X.shape 区分）
        .arrow -> Hugging Face Datasets Arrow 加载路径
        .parquet -> Hugging Face Datasets Parquet 加载路径

        返回
        -------
        X : np.ndarray
            IQ 数据，形状 (n_samples, 2, N)
        y : np.ndarray
            调制类型标签（整数编码），形状 (n_samples,)
        snrs : np.ndarray
            信噪比标签，形状 (n_samples,)；缺失时全为 0
        """
        ext = os.path.splitext(self.data_path)[1].lower()

        if ext == '.parquet':
            return self._load_parquet()
        elif ext == '.arrow' or any(c in self.data_path for c in '*?['):
            return self._load_arrow()
        elif ext == '.hdf5' or ext == '.h5':
            # Detect 2016 vs 2018 format by checking X shape
            if not _HAS_H5PY:
                raise ImportError("Loading .hdf5 files requires h5py.")
            with h5py.File(self.data_path, 'r') as f:
                x_shape = f['X'].shape
                # 2018 format: X.shape = (n, 1024, 2) — last dim is 2
                # 2016 format: X.shape = (n, 2, 128) — last dim is 128
                if len(x_shape) == 3 and x_shape[2] == 2:
                    return self._load_hdf5_2018()
                else:
                    return self._load_hdf5()
        else:
            return self._load_hdf5()

    def _load_hdf5(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        加载 .hdf5 数据文件（RadioML 2016.10A 格式）

        返回
        -------
        X : np.ndarray
            IQ 数据，形状 (n_samples, 2, 128)
        y : np.ndarray
            调制类型标签（整数编码），形状 (n_samples,)
        snrs : np.ndarray
            信噪比标签，形状 (n_samples,)
        """
        if not _HAS_H5PY:
            raise ImportError(
                "加载 .hdf5 文件需要 h5py 库。请运行: pip install h5py"
            )

        print(f"[数据集] 正在加载 HDF5 数据文件：{self.data_path}")

        try:
            with h5py.File(self.data_path, 'r') as f:
                X = f['X'][:]  # (n_samples, 2, 128)
                Y = f['Y'][:]  # (n_samples, 11)
                Z = f['Z'][:]  # (n_samples,)

                y = np.argmax(Y, axis=1).astype(np.int32)
                snrs = Z.flatten().astype(np.float32)

                print(f"[数据集] 原始数据形状：X={X.shape}, Y={Y.shape}, Z={Z.shape}")

        except KeyError as e:
            raise KeyError(
                f"数据集中缺少键 {e}。请确认 .hdf5 文件是 RadioML 2016.10A 格式"
                f"（包含 'X', 'Y', 'Z' 数据集）。"
            )
        except Exception as e:
            raise RuntimeError(f"加载数据失败：{e}")

        # 截断到 max_length（如果数据长度大于 max_length）
        if self.max_length < X.shape[2]:
            X = X[:, :, :self.max_length]

        # 过滤调制类型
        num_classes = len(self.modulation_types)
        type_to_idx = {mod: idx for idx, mod in enumerate(self.modulation_types)}

        valid_mask = np.zeros(len(y), dtype=bool)
        new_labels = np.zeros_like(y)

        for orig_idx, mod_type in enumerate(DEFAULT_MODULATION_TYPES):
            if mod_type in type_to_idx:
                mask = (y == orig_idx)
                valid_mask |= mask
                new_labels[mask] = type_to_idx[mod_type]

        X = X[valid_mask]
        y = new_labels[valid_mask]
        snrs = snrs[valid_mask]

        print(f"[数据集] 过滤调制类型后：X={X.shape}")

        # 过滤 SNR
        if self.snr_filter is not None:
            snr_mask = np.zeros(len(snrs), dtype=bool)
            for snr in self.snr_filter:
                snr_mask |= (np.abs(snrs - snr) < 0.5)
        else:
            snr_mask = (snrs >= self.snr_min - 0.5) & (snrs <= self.snr_max + 0.5)

        X = X[snr_mask]
        y = y[snr_mask]
        snrs = snrs[snr_mask]

        print(f"[数据集] 过滤 SNR 后：X={X.shape}")
        print(f"[数据集] 类别数：{len(np.unique(y))}")
        print(f"[数据集] 类别分布：{dict(zip(*np.unique(y, return_counts=True)))}")
        print(f"[数据集] SNR 范围：[{snrs.min():.0f}, {snrs.max():.0f}] dB")

        self._X = X.astype(np.float32)
        self._y = y
        self._snrs = snrs
        self._is_loaded = True

        return self._X, self._y, self._snrs

    def _load_hdf5_2018(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Load .hdf5 data file (RadioML 2018.01A format)

        Memory-efficient loading strategy:
        1. Load only Z (SNR labels, ~20MB) first
        2. Filter by SNR condition, then load only matching Y rows
        3. Filter by modulation type, then load only matching X rows

        X shape: (n, 1024, 2) -> transposed to (n, 2, 1024)
        Y shape: (n, 24), one-hot -> argmax to get integer labels
        Z shape: (n, 1), SNRs

        Returns
        -------
        X : np.ndarray, shape (n_samples, 2, N)
        y : np.ndarray, shape (n_samples,)
        snrs : np.ndarray, shape (n_samples,)
        """
        if not _HAS_H5PY:
            raise ImportError(
                "加载 .hdf5 文件需要 h5py 库。请运行: pip install h5py"
            )

        print(f"[数据集] 正在加载 RML2018 HDF5 数据文件：{self.data_path}")

        # Auto-switch to 24 modulation types if user didn't explicitly set them
        if not self._modulation_types_set_by_user and self.modulation_types is DEFAULT_MODULATION_TYPES:
            self.modulation_types = RADIOML_2018_24_TYPES
            print(f"[数据集] 自动切换为 24 类调制类型")

        with h5py.File(self.data_path, 'r') as f:
            total_samples = f['X'].shape[0]
            print(f"[数据集] 总样本数：{total_samples}")

            # Step 1: Load only Z (SNR labels) - ~20MB
            Z = f['Z'][:].flatten().astype(np.float32)
            print(f"[数据集] 已加载 Z (SNR)，形状：{Z.shape}")

            # Step 2: Filter by SNR
            if self.snr_filter is not None:
                snr_mask = np.zeros(len(Z), dtype=bool)
                for snr in self.snr_filter:
                    snr_mask |= (np.abs(Z - snr) < 0.5)
            else:
                snr_mask = (Z >= self.snr_min - 0.5) & (Z <= self.snr_max + 0.5)

            snr_valid_indices = np.where(snr_mask)[0]

            if len(snr_valid_indices) == 0:
                raise RuntimeError(
                    f"SNR 范围 [{self.snr_min}, {self.snr_max}] 内无有效样本"
                )

            print(f"[数据集] SNR 过滤后有效行数：{len(snr_valid_indices)}")

            # Step 3: Load Y only for SNR-valid rows
            Y_subset = f['Y'][snr_valid_indices]  # shape: (n_valid, 24)
            y_24 = np.argmax(Y_subset, axis=1).astype(np.int32)

            # Free Y_subset memory
            del Y_subset

            # Step 4: Build modulation type index mapping
            # HDF5 列索引 -> 目标索引（一对一映射，处理 index 1/12 重复为 16APSK）
            target_to_idx = {mod: idx for idx, mod in enumerate(self.modulation_types)}
            col_to_target = {}
            for col_idx, mod_name in enumerate(RADIOML_2018_24_TYPES):
                if mod_name in target_to_idx:
                    col_to_target[col_idx] = target_to_idx[mod_name]

            valid_mask = np.zeros(len(y_24), dtype=bool)
            new_labels = np.zeros_like(y_24)

            for col_idx, target_idx in col_to_target.items():
                mask = (y_24 == col_idx)
                valid_mask |= mask
                new_labels[mask] = target_idx

            modulated_indices = snr_valid_indices[valid_mask]
            y_filtered = new_labels[valid_mask]
            snrs_filtered = Z[modulated_indices]

            print(f"[数据集] 调制类型过滤后样本数：{len(modulated_indices)}")
            print(f"[数据集] 类别数：{len(np.unique(y_filtered))}")

            # Free memory
            del y_24, valid_mask, new_labels, snr_valid_indices, Z

            # Step 5: Optional sampling - limit samples per SNR per class
            if self.max_samples_per_snr_class is not None and self.max_samples_per_snr_class > 0:
                final_indices = []
                final_labels = []
                final_snrs = []

                unique_snrs = np.unique(snrs_filtered)
                for s in unique_snrs:
                    snr_class_mask = (np.abs(snrs_filtered - s) < 0.5)
                    snr_indices = modulated_indices[snr_class_mask]
                    snr_labels = y_filtered[snr_class_mask]
                    snr_snrs = snrs_filtered[snr_class_mask]

                    unique_classes = np.unique(snr_labels)
                    for c in unique_classes:
                        class_mask = (snr_labels == c)
                        class_indices = snr_indices[class_mask]

                        if len(class_indices) > self.max_samples_per_snr_class:
                            # Random sample
                            rng = np.random.RandomState(self.random_state)
                            chosen = rng.choice(len(class_indices),
                                                 size=self.max_samples_per_snr_class,
                                                 replace=False)
                            final_indices.append(class_indices[chosen])
                        else:
                            final_indices.append(class_indices)

                        final_labels.extend(snr_labels[class_mask][:self.max_samples_per_snr_class])
                        final_snrs.extend(snr_snrs[class_mask][:self.max_samples_per_snr_class])

                if final_indices:
                    modulated_indices = np.concatenate(final_indices)
                    y_filtered = np.array(final_labels, dtype=np.int32)
                    snrs_filtered = np.array(final_snrs, dtype=np.float32)

                del final_indices, final_labels, final_snrs
                print(f"[数据集] 采样后样本数：{len(modulated_indices)}")

            # Step 6: Sort indices (HDF5 fancy indexing requires ascending order)
            sort_order = np.argsort(modulated_indices)
            modulated_indices = modulated_indices[sort_order]
            y_filtered = y_filtered[sort_order]
            snrs_filtered = snrs_filtered[sort_order]

            # Load only the selected X rows
            print(f"[数据集] 正在加载 X 数据（{len(modulated_indices)} 行）...")
            X = f['X'][modulated_indices]  # shape: (n_final, 1024, 2)

            # Transpose from (N, 1024, 2) to (N, 2, 1024)
            X = np.transpose(X, (0, 2, 1))

            # Truncate if max_length < 1024
            if self.max_length < X.shape[2]:
                X = X[:, :, :self.max_length]

            X = X.astype(np.float32)
            y = y_filtered
            snrs = snrs_filtered

        print(f"[数据集] 最终数据形状：X={X.shape}")
        print(f"[数据集] 类别分布：{dict(zip(*np.unique(y, return_counts=True)))}")
        print(f"[数据集] SNR 范围：[{snrs.min():.0f}, {snrs.max():.0f}] dB")

        self._X = X
        self._y = y
        self._snrs = snrs
        self._is_loaded = True

        return self._X, self._y, self._snrs

    def _load_arrow(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        加载 .arrow 数据文件（Hugging Face RadioML 2018.01A 格式）

        数据在 HF dataset 中的结构：
        - iq: Array2D(shape=(1024, 2), dtype=float32) -> 转置为 (2, 1024)
        - modulation: ClassLabel (24 类)
        - snr: ClassLabel (26 类, -20dB ~ +30dB, 步进 2dB)
        - 其他字段（prompt, qa, ...）: 忽略

        返回
        -------
        X : np.ndarray
            IQ 数据，形状 (n_samples, 2, N) 其中 N = min(1024, max_length)
        y : np.ndarray
            调制类型标签（整数编码），形状 (n_samples,)
        snrs : np.ndarray
            信噪比数值（dB），形状 (n_samples,)
        """
        if not _HAS_DATASETS:
            raise ImportError(
                "加载 .arrow 文件需要 Hugging Face `datasets` 库。"
                "请运行：pip install datasets>=2.14.0"
            )

        print(f"[数据集] 正在加载 Arrow 数据文件：{self.data_path}")

        # 支持 glob 模式（多分片）或单文件
        if any(c in self.data_path for c in '*?['):
            data_files = sorted(glob.glob(self.data_path))
            if not data_files:
                raise FileNotFoundError(f"未找到匹配的 Arrow 文件：{self.data_path}")
            print(f"[数据集] glob 模式匹配到 {len(data_files)} 个分片文件")
        else:
            data_files = self.data_path
            # 检查是否为单分片数据集
            import re as _re
            shard_match = _re.search(r'data-(\d+)-of-(\d+)\.arrow$', os.path.basename(self.data_path))
            if shard_match:
                shard_idx = int(shard_match.group(1))
                total_shards = int(shard_match.group(2))
                if total_shards > 1:
                    print(f"[数据集] 检测到分片 {shard_idx}/{total_shards - 1}")
                    print(f"[数据集] 警告：仅加载单个分片（{os.path.basename(self.data_path)}）")
                    print(f"[数据集]   可能只包含部分调制类型。")
                    print(f"[数据集]   建议使用通配符加载所有分片，例如：")
                    print(f"[数据集]     path: \"./data/data-*-of-{total_shards:05d}.arrow\"")

        # 加载数据集（使用内存映射以加速）
        ds = load_dataset('arrow', data_files=data_files, split='train')
        print(f"[数据集] Arrow 数据集大小：{len(ds)} 条记录")

        # 获取 24 类调制类型的名称列表
        modulation_names = ds.features['modulation'].names  # type: ignore

        # 构建目标调制类型的索引映射
        type_to_24_idx = {}
        for target_type in self.modulation_types:
            if target_type in modulation_names:
                orig_idx = modulation_names.index(target_type)
                type_to_24_idx[target_type] = orig_idx

        if not type_to_24_idx:
            raise ValueError(
                f"配置的调制类型 {self.modulation_types} 在 Arrow 数据的 24 类中"
                f"均未找到。可用的类型：{modulation_names}"
            )
        print(f"[数据集] 匹配到的调制类型：{sorted(type_to_24_idx.keys())}")

        # 24 类索引到目标索引的映射
        new_idx = 0
        orig_to_new = {}
        for target_type in self.modulation_types:
            if target_type in type_to_24_idx:
                orig_to_new[type_to_24_idx[target_type]] = new_idx
                new_idx += 1

        # 获取 SNR 名称列表并构建 dB 值映射
        snr_names = ds.features['snr'].names  # type: ignore
        snr_pattern = re.compile(r'^(-?\d+)dB$')
        snr_idx_to_db = {}
        for idx, name in enumerate(snr_names):
            m = snr_pattern.match(name)
            if m:
                snr_idx_to_db[idx] = int(m.group(1))

        # 预计算 SNR 过滤的合法索引集合
        if self.snr_filter is not None:
            valid_snr_idxs = {idx for idx, db in snr_idx_to_db.items()
                              if db in self.snr_filter}
        else:
            valid_snr_idxs = {idx for idx, db in snr_idx_to_db.items()
                              if self.snr_min <= db <= self.snr_max}

        # 直接遍历数据集，按条件过滤
        X_list = []
        y_list = []
        snrs_list = []

        for sample in ds:
            mod_24_idx = sample['modulation']
            if mod_24_idx not in orig_to_new:
                continue

            if sample['snr'] not in valid_snr_idxs:
                continue

            # IQ 处理
            iq = np.array(sample['iq'], dtype=np.float32)  # (1024, 2)
            iq = iq.T  # -> (2, 1024)
            if self.max_length < iq.shape[1]:
                iq = iq[:, :self.max_length]

            X_list.append(iq)
            y_list.append(orig_to_new[mod_24_idx])
            snrs_list.append(snr_idx_to_db[sample['snr']])

        if len(X_list) == 0:
            raise RuntimeError(
                f"Arrow 数据加载后无有效样本。请检查 modulation_types: {self.modulation_types}"
            )

        X = np.stack(X_list, axis=0)
        y = np.array(y_list, dtype=np.int32)
        snrs = np.array(snrs_list, dtype=np.float32)

        print(f"[数据集] 过滤后数据形状：X={X.shape}")
        print(f"[数据集] 类别数：{len(np.unique(y))}")
        print(f"[数据集] 类别分布：{dict(zip(*np.unique(y, return_counts=True)))}")
        print(f"[数据集] SNR 范围：[{snrs.min():.0f}, {snrs.max():.0f}] dB")

        self._X = X
        self._y = y
        self._snrs = snrs
        self._is_loaded = True

        return self._X, self._y, self._snrs

    def _load_parquet(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        加载 .parquet 数据文件（Hugging Face RadioML 2016.10A 格式）

        数据在 HF dataset 中的结构：
        - signal: List(List(float32)) 形状 (2, 128)
        - label_id: int32 (0-10, 对应 11 类调制)

        返回
        -------
        X : np.ndarray
            IQ 数据，形状 (n_samples, 2, 128)
        y : np.ndarray
            调制类型标签（整数编码），形状 (n_samples,)
        snrs : np.ndarray
            无 SNR 信息时全为 0，形状 (n_samples,)
        """
        if not _HAS_DATASETS:
            raise ImportError(
                "加载 .parquet 文件需要 Hugging Face `datasets` 库。"
                "请运行：pip install datasets>=2.14.0"
            )

        print(f"[数据集] 正在加载 Parquet 数据文件：{self.data_path}")

        # 支持 glob 模式
        if any(c in self.data_path for c in '*?['):
            data_files = sorted(glob.glob(self.data_path))
            if not data_files:
                raise FileNotFoundError(f"未找到匹配的 Parquet 文件：{self.data_path}")
        else:
            data_files = self.data_path

        ds = load_dataset('parquet', data_files=data_files, split='train')
        print(f"[数据集] Parquet 数据集大小：{len(ds)} 条记录")

        # 解析 label_id -> 调制类型名称
        # RadioML 2016.10A 标签编码：
        #   0:8PSK, 1:AM-DSB, 2:AM-SSB, 3:BPSK, 4:CPFSK,
        #   5:GFSK, 6:PAM4, 7:QAM16, 8:QAM64, 9:QPSK, 10:WBFM
        label_id_map = list(DEFAULT_MODULATION_TYPES)

        # 构建目标调制的索引映射
        type_to_idx = {mod: idx for idx, mod in enumerate(self.modulation_types)}
        orig_to_new = {}
        for orig_idx, mod_type in enumerate(label_id_map):
            if mod_type in type_to_idx:
                orig_to_new[orig_idx] = type_to_idx[mod_type]

        # 遍历数据集
        X_list = []
        y_list = []

        for sample in ds:
            label = sample['label_id']
            if label not in orig_to_new:
                continue

            sig = np.array(sample['signal'], dtype=np.float32)  # (2, 128)
            X_list.append(sig)
            y_list.append(orig_to_new[label])

        if len(X_list) == 0:
            raise RuntimeError(
                f"Parquet 数据加载后无有效样本。请检查 modulation_types: {self.modulation_types}"
            )

        X = np.stack(X_list, axis=0)
        y = np.array(y_list, dtype=np.int32)
        snrs = np.zeros(len(X), dtype=np.float32)  # 无 SNR 信息

        print(f"[数据集] 过滤后数据形状：X={X.shape}")
        print(f"[数据集] 类别数：{len(np.unique(y))}")
        print(f"[数据集] 类别分布：{dict(zip(*np.unique(y, return_counts=True)))}")

        self._X = X
        self._y = y
        self._snrs = snrs
        self._is_loaded = True

        return self._X, self._y, self._snrs

    def get_split_indices(
        self,
        snr: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        获取训练/验证/测试集的索引划分

        参数
        ----------
        snr : int or None, default=None
            指定特定 SNR 的划分，为 None 时使用全部数据

        返回
        -------
        train_idx : np.ndarray
            训练集索引
        val_idx : np.ndarray
            验证集索引
        test_idx : np.ndarray
            测试集索引
        """
        if not self._is_loaded:
            raise RuntimeError("数据尚未加载，请先调用 load()")

        if snr is not None:
            mask = (np.abs(self._snrs - snr) < 0.5)
            indices = np.where(mask)[0]
            labels = self._y[mask]
        else:
            indices = np.arange(len(self._y))
            labels = self._y

        # 先分出测试集
        train_val_idx, test_idx = train_test_split(
            indices,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=labels,
        )

        # 再从训练集中分出验证集
        if snr is not None:
            val_labels = self._y[train_val_idx]
        else:
            val_labels = self._y[train_val_idx]

        train_idx, val_idx = train_test_split(
            train_val_idx,
            test_size=self.val_size / (1.0 - self.test_size),
            random_state=self.random_state,
            stratify=val_labels,
        )

        return train_idx, val_idx, test_idx

    def get_data_by_snr(
        self,
        snr: int,
        indices: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        获取指定 SNR 的数据

        参数
        ----------
        snr : int
            目标信噪比
        indices : np.ndarray or None, default=None
            索引子集，为 None 时返回所有匹配 SNR 的数据

        返回
        -------
        X : np.ndarray
            IQ 数据
        y : np.ndarray
            标签
        """
        if not self._is_loaded:
            raise RuntimeError("数据尚未加载，请先调用 load()")

        snr_mask = (np.abs(self._snrs - snr) < 0.5)
        if indices is not None:
            idx_mask = np.zeros(len(self._X), dtype=bool)
            idx_mask[indices] = True
            snr_mask = snr_mask & idx_mask

        return self._X[snr_mask], self._y[snr_mask]

    def get_train_val_test(
        self,
        snr: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        获取训练/验证/测试数据集

        参数
        ----------
        snr : int or None, default=None
            指定 SNR，为 None 时使用全部 SNR

        返回
        -------
        X_train, X_val, X_test, y_train, y_val, y_test : np.ndarray
            划分后的数据
        """
        train_idx, val_idx, test_idx = self.get_split_indices(snr)

        X_train = self._X[train_idx]
        y_train = self._y[train_idx]
        X_val = self._X[val_idx]
        y_val = self._y[val_idx]
        X_test = self._X[test_idx]
        y_test = self._y[test_idx]

        print(f"[数据集] 划分完成：")
        print(f"  训练集：{X_train.shape[0]} 样本")
        print(f"  验证集：{X_val.shape[0]} 样本")
        print(f"  测试集：{X_test.shape[0]} 样本")

        return X_train, X_val, X_test, y_train, y_val, y_test

    def preprocess(
        self,
        X: np.ndarray,
        normalize: bool = True,
    ) -> np.ndarray:
        """
        数据预处理

        参数
        ----------
        X : np.ndarray, shape (..., 2, N)
            IQ 数据
        normalize : bool, default=True
            是否对每个样本做幅度归一化

        返回
        -------
        X_processed : np.ndarray
            预处理后的数据
        """
        if normalize:
            if X.ndim == 3:
                norms = np.sqrt(np.sum(X ** 2, axis=(1, 2), keepdims=True))
            else:
                norms = np.sqrt(np.sum(X ** 2, axis=(0, 1), keepdims=True))
            norms = np.where(norms < 1e-12, 1.0, norms)
            X = X / norms

        return X


def load_radioml_2016a(
    data_path: str,
    modulation_types: Optional[List[str]] = None,
    snr_range: Optional[Tuple[int, int]] = None,
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = 42,
    normalize: bool = True,
    max_length: int = 1024,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    便捷函数：一键加载数据并划分为训练/验证/测试集

    支持 .arrow（2018.01A）和 .hdf5（2016.10A）两种格式，自动检测。

    参数
    ----------
    data_path : str
        .hdf5 或 .arrow 文件路径
    modulation_types : list[str] or None
        调制类型列表
    snr_range : tuple or None
        SNR 范围 (min, max)
    test_size : float
        测试集比例
    val_size : float
        验证集比例
    random_state : int
        随机种子
    normalize : bool
        是否归一化
    max_length : int
        IQ 序列最大长度（默认 1024）

    返回
    -------
    X_train, X_val, X_test, y_train, y_val, y_test : np.ndarray
    """
    dataset = RadioMLDataset(
        data_path=data_path,
        modulation_types=modulation_types,
        snr_range=snr_range,
        test_size=test_size,
        val_size=val_size,
        random_state=random_state,
        max_length=max_length,
    )

    dataset.load()

    # 预处理数据
    dataset._X = dataset.preprocess(dataset._X, normalize=normalize)

    return dataset.get_train_val_test()


# ============================================================
# 12类合并加载（RML2018 + FSK/MSK 补充数据）
# ============================================================

RML2018_24_TO_12_MAP = {
    # RML2018 24类名 → 目标12类名
    'AM-SSB-WC': 'AM',
    'AM-SSB-SC': 'AM',
    'AM-DSB-WC': 'AM',
    'AM-DSB-SC': 'AM',
    'FM':        'FM',
    'BPSK':      'BPSK',
    'OOK':       'ASK',
    '4ASK':      'ASK',
    '8ASK':      'ASK',
    'GMSK':      'GMSK',
    'QPSK':      'QPSK',
    '8PSK':      '8PSK',
    '16QAM':     '16QAM',
    '64QAM':     '64QAM',
}

SUPPLEMENT_MOD_NAMES = ['2FSK', '4FSK', 'MSK']


def load_merged_12class(
    primary_path: str,
    supplement_path: str,
    modulation_types: list,
    snr_range: tuple = (-20, 30),
    snr_filter: Optional[list] = None,
    max_samples_per_snr_class: Optional[int] = None,
    normalize: bool = True,
    random_state: int = 42,
):
    """
    合并加载 RML2018 + FSK/MSK 补充数据，映射为 12 类标签。

    Parameters
    ----------
    primary_path : str
        RML2018 HDF5 路径
    supplement_path : str
        补充 HDF5 路径（含 2FSK/4FSK/MSK）
    modulation_types : list
        12 类调制类型列表（配置中的顺序 = 标签索引）
    snr_range : tuple
        SNR 范围 (min, max)
    snr_filter : list or None
        特定 SNR 列表，覆盖 snr_range
    max_samples_per_snr_class : int or None
        每(类,SNR)最大样本数
    normalize : bool
        是否归一化幅度
    random_state : int
        随机种子

    Returns
    -------
    X : np.ndarray, shape (n, 2, N) 归一化后的 IQ
    y : np.ndarray, shape (n,) 整数标签
    snrs : np.ndarray, shape (n,) SNR 值
    """
    if not _HAS_H5PY:
        raise ImportError("需要 h5py。运行: pip install h5py")

    # 目标标签名 → 索引
    target_to_idx = {m: i for i, m in enumerate(modulation_types)}

    # ─── 1. 加载 RML2018 ───
    print("=" * 60)
    print("加载 RML2018 主数据集...")
    print("=" * 60)

    with h5py.File(primary_path, 'r') as f:
        total = f['X'].shape[0]
        print(f"  总样本: {total}")

        # 加载 Z (SNR) → 筛选索引
        Z = f['Z'][:].flatten().astype(np.float32)
        if snr_filter is not None:
            snr_ok = np.zeros(len(Z), dtype=bool)
            for s in snr_filter:
                snr_ok |= (np.abs(Z - s) < 0.5)
        else:
            lo, hi = snr_range
            snr_ok = (Z >= lo - 0.5) & (Z <= hi + 0.5)

        snr_indices = np.where(snr_ok)[0]
        print(f"  SNR 范围后: {len(snr_indices)} 样本")

        # 加载 Y 子集 → 映射到 12 类
        Y_sub = f['Y'][snr_indices]
        rml2018_labels = np.argmax(Y_sub, axis=1)

        # HDF5 列索引 → 24类名
        col_names = [
            'OOK','4ASK','8ASK','BPSK','QPSK','8PSK','16APSK','32PSK',
            '32APSK','64APSK','128APSK','16QAM','32QAM','64QAM','128QAM',
            '256QAM','AM-SSB-WC','AM-SSB-SC','AM-DSB-WC','AM-DSB-SC',
            'FM','GMSK','OQPSK','16APSK'
        ]

        # 构建列 → 目标索引映射
        col_to_target = {}
        for cidx, cname in enumerate(col_names):
            target_name = RML2018_24_TO_12_MAP.get(cname)
            if target_name and target_name in target_to_idx:
                col_to_target[cidx] = target_to_idx[target_name]

        # 过滤有效样本
        valid_mask = np.zeros(len(rml2018_labels), dtype=bool)
        new_labels = np.full(len(rml2018_labels), -1, dtype=np.int32)
        for cidx, tidx in col_to_target.items():
            m = (rml2018_labels == cidx)
            valid_mask |= m
            new_labels[m] = tidx

        primary_indices = snr_indices[valid_mask]
        primary_y = new_labels[valid_mask]
        primary_snrs = Z[primary_indices]

        print(f"  映射后: {len(primary_indices)} 样本 ({len(np.unique(primary_y))} 类)")

        del Y_sub, rml2018_labels, new_labels, Z, snr_indices, snr_ok

        # 每 (类, SNR) 采样
        if max_samples_per_snr_class is not None and max_samples_per_snr_class > 0:
            final_idx = []
            final_y = []
            final_s = []
            for s in np.unique(primary_snrs):
                for c in np.unique(primary_y):
                    mask = (np.abs(primary_snrs - s) < 0.5) & (primary_y == c)
                    idx_sub = primary_indices[mask]
                    if len(idx_sub) > max_samples_per_snr_class:
                        rng = np.random.RandomState(random_state)
                        chosen = rng.choice(len(idx_sub), max_samples_per_snr_class, replace=False)
                        idx_sub = idx_sub[chosen]
                    final_idx.append(idx_sub)
                    cnt = min(len(idx_sub), max_samples_per_snr_class)
                    final_y.extend([c] * cnt)
                    final_s.extend([s] * cnt)
            primary_indices = np.concatenate(final_idx)
            primary_y = np.array(final_y, dtype=np.int32)
            primary_snrs = np.array(final_s, dtype=np.float32)
            # Sort ascending (HDF5 fancy-index requirement)
            order = np.argsort(primary_indices)
            primary_indices = primary_indices[order]
            primary_y = primary_y[order]
            primary_snrs = primary_snrs[order]
            print(f"  采样后: {len(primary_indices)} 样本")
        else:
            order = np.argsort(primary_indices)
            primary_indices = primary_indices[order]
            primary_y = primary_y[order]
            primary_snrs = primary_snrs[order]

        # 加载 X
        print(f"  加载 X ({len(primary_indices)} 行)...")
        X1 = f['X'][primary_indices]  # (n, 1024, 2)
        X1 = np.transpose(X1, (0, 2, 1)).astype(np.float32)  # → (n, 2, 1024)

    print(f"  RML2018 最终: X={X1.shape}")

    # ─── 2. 加载补充数据 ───
    print()
    print("=" * 60)
    print("加载 FSK/MSK 补充数据集...")
    print("=" * 60)

    with h5py.File(supplement_path, 'r') as f:
        Z_s = f['Z'][:].flatten().astype(np.float32)
        if snr_filter is not None:
            snr_ok_s = np.zeros(len(Z_s), dtype=bool)
            for s in snr_filter:
                snr_ok_s |= (np.abs(Z_s - s) < 0.5)
        else:
            lo, hi = snr_range
            snr_ok_s = (Z_s >= lo - 0.5) & (Z_s <= hi + 0.5)

        supp_indices = np.where(snr_ok_s)[0]
        print(f"  SNR 范围后: {len(supp_indices)} 样本")

        # 从 Y 获取标签
        Y_s = f['Y'][supp_indices]
        supp_raw = np.argmax(Y_s, axis=1)

        # 映射到 12 类
        supp_y = np.full(len(supp_raw), -1, dtype=np.int32)
        for supp_col, target_name in [(0, '2FSK'), (1, '4FSK'), (2, 'MSK')]:
            if target_name in target_to_idx:
                supp_y[supp_raw == supp_col] = target_to_idx[target_name]

        supp_snrs = Z_s[supp_indices]
        supp_valid = supp_y >= 0
        supp_indices = supp_indices[supp_valid]
        supp_y = supp_y[supp_valid]
        supp_snrs = supp_snrs[supp_valid]
        print(f"  映射后: {len(supp_indices)} 样本 ({len(np.unique(supp_y))} 类)")

        del Y_s, supp_raw, Z_s, snr_ok_s

        # 每 (类, SNR) 采样
        if max_samples_per_snr_class is not None and max_samples_per_snr_class > 0:
            final_idx = []
            final_y = []
            final_s = []
            for s in np.unique(supp_snrs):
                for c in np.unique(supp_y):
                    mask = (np.abs(supp_snrs - s) < 0.5) & (supp_y == c)
                    idx_sub = supp_indices[mask]
                    if len(idx_sub) > max_samples_per_snr_class:
                        rng = np.random.RandomState(random_state + 1)
                        chosen = rng.choice(len(idx_sub), max_samples_per_snr_class, replace=False)
                        idx_sub = idx_sub[chosen]
                    final_idx.append(idx_sub)
                    cnt = min(len(idx_sub), max_samples_per_snr_class)
                    final_y.extend([c] * cnt)
                    final_s.extend([s] * cnt)
            supp_indices = np.concatenate(final_idx)
            supp_y = np.array(final_y, dtype=np.int32)
            supp_snrs = np.array(final_s, dtype=np.float32)
            order = np.argsort(supp_indices)
            supp_indices = supp_indices[order]
            supp_y = supp_y[order]
            supp_snrs = supp_snrs[order]
            print(f"  采样后: {len(supp_indices)} 样本")
        else:
            order = np.argsort(supp_indices)
            supp_indices = supp_indices[order]
            supp_y = supp_y[order]
            supp_snrs = supp_snrs[order]

        print(f"  加载 X ({len(supp_indices)} 行)...")
        X2 = f['X'][supp_indices]  # (n, 1024, 2)
        X2 = np.transpose(X2, (0, 2, 1)).astype(np.float32)

    print(f"  补充数据最终: X={X2.shape}")

    # ─── 3. 合并 ───
    print()
    print("=" * 60)
    print("合并数据集...")
    print("=" * 60)

    X = np.concatenate([X1, X2], axis=0)
    y = np.concatenate([primary_y, supp_y], axis=0)
    snrs = np.concatenate([primary_snrs, supp_snrs], axis=0)

    if normalize:
        norms = np.sqrt(np.sum(X ** 2, axis=(1, 2), keepdims=True))
        norms = np.where(norms < 1e-12, 1.0, norms)
        X = X / norms

    print(f"  合并后: X={X.shape}")
    dist = dict(zip(*np.unique(y, return_counts=True)))
    dist_str = {modulation_types[int(k)]: int(v) for k, v in dist.items()}
    print(f"  类别分布: {dist_str}")
    print(f"  SNR 范围: [{snrs.min():.0f}, {snrs.max():.0f}] dB")

    return X, y, snrs


def split_merged_data(
    X: np.ndarray,
    y: np.ndarray,
    snrs: np.ndarray,
    modulation_types: list,
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = 42,
):
    """
    对合并后的数据做分层切分（训练/验证/测试）。
    """
    from sklearn.model_selection import train_test_split

    total = len(y)
    # 先分测试集（按标签分层）
    train_val_idx, test_idx = train_test_split(
        np.arange(total),
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    # 再从训练验证集中分验证集
    val_frac = val_size / (1.0 - test_size)
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=val_frac,
        random_state=random_state,
        stratify=y[train_val_idx],
    )

    X_train = X[train_idx]
    y_train = y[train_idx]
    X_val = X[val_idx]
    y_val = y[val_idx]
    X_test = X[test_idx]
    y_test = y[test_idx]

    print(f"\n数据集划分:")
    print(f"  训练集: {X_train.shape[0]} 样本")
    print(f"  验证集: {X_val.shape[0]} 样本")
    print(f"  测试集: {X_test.shape[0]} 样本")

    return X_train, X_val, X_test, y_train, y_val, y_test
