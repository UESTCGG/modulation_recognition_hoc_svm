"""
PSK48 + HOC 联合特征重要性分析

对比 PSK48 和 HOC 在 PSK 分类任务上的贡献排序。
看看 HOC 到底有没有独立价值，还是纯冗余。
"""

import os, sys, warnings
import numpy as np

warnings.filterwarnings('ignore')
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from sklearn.svm import SVC
from sklearn.inspection import permutation_importance
from src.feature_extraction.psk_features import extract_psk_features
from src.feature_extraction.hoc import extract_hoc_features
from src.data_loading.dataset import RadioMLDataset
from src.classification.hierarchical import RML2018_UNIQUE_TYPES

DATA_PATH = r"E:\datasets\GOLD_XYZ_OSC.0001_1024.hdf5"

# 72 维特征名
FEATURE_NAMES = (
    [f"HOC_C{key}_{suffix}" for key in ['20','21','40','41','42','60','61','63','80'] for suffix in ['real','imag']]
    + ["HOC_ratio_C40_C42", "HOC_ratio_C60_C63", "HOC_norm_C40", "HOC_norm_C42", "HOC_norm_C60", "HOC_norm_C63"]
    + [f"PSK_Hist_bin{i}" for i in range(32)]
    + ["PSK_Mean", "PSK_Std", "PSK_Skew", "PSK_Kurt",
       "PSK_ZCR", "PSK_Autocorr", "PSK_VarRatio",
       "PSK_AbsMean", "PSK_AbsStd", "PSK_NarrowR",
       "PSK_FlipR", "PSK_PosR", "PSK_PeakCnt",
       "PSK_MAD", "PSK_P95R", "PSK_MedDiff"]
)

FEATURE_GROUPS = (
    ["HOC_cumulant"] * 18 + ["HOC_ratio"] * 6
    + ["PSK_hist"] * 32
    + ["PSK_base"] * 4 + ["PSK_fine"] * 12
)

# ---- 数据加载 ----
print("=" * 70)
print("PSK48+HOC 联合特征重要性分析")
print("=" * 70)

print("\n[1/3] 加载数据 + 提取 PSK 样本...")
snr_list = list(range(14, 26, 2))
dataset = RadioMLDataset(
    data_path=DATA_PATH, modulation_types=RML2018_UNIQUE_TYPES,
    snr_filter=snr_list, max_samples_per_snr_class=100,
    test_size=0.2, val_size=0.1, random_state=42,
)
X_all, y_all, _ = dataset.load()
X_train, X_val, X_test, y_train, y_val, y_test = dataset.get_train_val_test()

psk_labels = {3, 4, 5, 7}
def filter_psk(X, y):
    mask = np.isin(y, list(psk_labels))
    return X[mask], y[mask]

Xp_train, yp_train = filter_psk(X_train, y_train)
Xp_test,  yp_test  = filter_psk(X_test, y_test)
print(f"  PSK 训练集: {Xp_train.shape[0]}, 测试集: {Xp_test.shape[0]}")

# ---- 提取特征 ----
print("\n[2/3] 提取特征 (HOC 24 + PSK48 = 72维)...")
F_hoc_train = extract_hoc_features(Xp_train, normalize=True, include_ratios=True)
F_hoc_test  = extract_hoc_features(Xp_test, normalize=True, include_ratios=True)
F_psk_train = extract_psk_features(Xp_train)
F_psk_test  = extract_psk_features(Xp_test)

F_train = np.concatenate([F_hoc_train, F_psk_train], axis=1)
F_test  = np.concatenate([F_hoc_test, F_psk_test], axis=1)
print(f"  特征矩阵: {F_train.shape}, 含 {F_hoc_train.shape[1]}(HOC) + {F_psk_train.shape[1]}(PSK)")

# ---- 训练 SVM ----
print("\n[3/3] 训练 + Permutation Importance...")
svm = SVC(kernel='rbf', class_weight='balanced', random_state=42)
svm.fit(F_train, yp_train)
base_acc = svm.score(F_test, yp_test)
print(f"  基线准确率: {base_acc:.4f}")

result = permutation_importance(svm, F_test, yp_test, n_repeats=10, random_state=42, n_jobs=-1, scoring='accuracy')

importances = result.importances_mean
stds = result.importances_std
order = np.argsort(importances)[::-1]

# ---- 输出 ----
print("\n" + "=" * 70)
print("72维特征重要性排序（降序）")
print("=" * 70)
print(f"{'排名':>3s} | {'特征':>32s} | {'分组':>12s} | {'重要性':>8s} | {'累计':>5s}")
print("-" * 75)

cumulative = 0.0
total_imp = importances.sum()
for rank, idx in enumerate(order, 1):
    cumulative += importances[idx]
    cum_pct = cumulative / total_imp * 100
    marker = " *" if importances[idx] > 0.005 else (" ." if importances[idx] > 0.001 else "  ")
    print(f"{rank:>3d} | {FEATURE_NAMES[idx]:>32s} | {FEATURE_GROUPS[idx]:>12s} | "
          f"{importances[idx]:>8.4f} | {cum_pct:>4.0f}%{marker}")

print("-" * 75)
print(f"  总重要性: {total_imp:.4f}, 基线准确率: {base_acc:.4f}")

# ---- 分组汇总 ----
print("\n" + "=" * 70)
print("按分组汇总")
print("=" * 70)
groups = {}
for i, g in enumerate(FEATURE_GROUPS):
    groups.setdefault(g, []).append(importances[i])
for g, imps in sorted(groups.items(), key=lambda x: sum(x[1]), reverse=True):
    total = sum(imps)
    count = len(imps)
    pct = total / total_imp * 100
    print(f"  {g:>12s}: {total:.4f} ({count}维, 均值 {total/count:.4f}, 占总 {pct:.1f}%)")

# ---- 模块对比 ----
print("\n" + "=" * 70)
print("模块对比: HOC vs PSK48")
print("=" * 70)
hoc_imp = sum(importances[i] for i in range(24))  # first 24 = HOC
psk_imp = sum(importances[i] for i in range(24, 72))  # last 48 = PSK48
print(f"  HOC  (24维):  {hoc_imp:.4f} ({hoc_imp/total_imp*100:.1f}%)")
print(f"  PSK48(48维):  {psk_imp:.4f} ({psk_imp/total_imp*100:.1f}%)")
print(f"  合计 (72维):  {total_imp:.4f}")
print()
print(f"  HOC 有效特征 (importance > 0.005): {sum(1 for i in range(24) if importances[i] > 0.005)}")
print(f"  PSK有效特征 (importance > 0.005): {sum(1 for i in range(24, 72) if importances[i] > 0.005)}")

print("\n完成")
