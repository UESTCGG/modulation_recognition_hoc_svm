"""
PSK48 + TopN HOC 选择性融合实验

验证 GPT 假设：不删HOC全部，而是只保留最重要的2/4/6/8/12/24维HOC + PSK48。
预期出现：先升后降的"驼峰曲线"，Top4~6达到最优。
"""

import os, sys, warnings
import numpy as np

warnings.filterwarnings('ignore')
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from sklearn.svm import SVC
from src.feature_extraction.psk_features import extract_psk_features
from src.feature_extraction.hoc import extract_hoc_features
from src.data_loading.dataset import RadioMLDataset
from src.classification.hierarchical import RML2018_UNIQUE_TYPES

DATA_PATH = r"E:\datasets\GOLD_XYZ_OSC.0001_1024.hdf5"

# ---- 数据加载 ----
print("=" * 70)
print("PSK48 + TopN HOC 融合实验")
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
print("\n[2/3] 提取特征...")
F_psk_train = extract_psk_features(Xp_train)  # 48维
F_psk_test  = extract_psk_features(Xp_test)
F_hoc_train = extract_hoc_features(Xp_train, normalize=True, include_ratios=True)  # 24维
F_hoc_test  = extract_hoc_features(Xp_test, normalize=True, include_ratios=True)

# ---- 定义 TopN HOC 索引 ----
# 从 permutation importance 排序结果确定的 TopN HOC 索引（在24维向量中的位置）
# 排名: C80_imag(17) > C80_real(16) > norm_C63(23) > C63_real(14) > C63_imag(15)
#        > norm_C60(22) > ratio_C40_C42(18) > norm_C40(20) > C61_real(12) > ...
HOC_TOP_ORDER = [17, 16, 23, 14, 15, 22, 18, 20, 12]  # 前9个有效HOC

# ---- 运行实验 ----
print("\n[3/3] 运行 TopN 实验...")
print(f"\n{'实验':>30s} | {'维度':>3s} | {'PSK准确率':>10s} | {'变化':>8s}")
print("-" * 60)

results = []

# 基线1: PSK48 alone
svm = SVC(kernel='rbf', class_weight='balanced', random_state=42)
svm.fit(F_psk_train, yp_train)
psk48_acc = svm.score(F_psk_test, yp_test)
results.append(('PSK48单独', 48, psk48_acc))
print(f"{'PSK48单独':>30s} |  48 | {psk48_acc:.4f}  | {'(基线)':>8s}")

# TopN 实验
hoc_all = list(range(24))  # 全部24维HOC

configs = [
    ('+ Top2 HOC (C80)',   2),
    ('+ Top4 HOC',         4),
    ('+ Top6 HOC',         6),
    ('+ Top8 HOC',         8),
    ('+ Top10 HOC',       10),
    ('+ 全部24 HOC',      24),
]

for name, n in configs:
    hoc_idx = HOC_TOP_ORDER[:n]
    
    F_train = np.concatenate([F_psk_train, F_hoc_train[:, hoc_idx]], axis=1)
    F_test  = np.concatenate([F_psk_test,  F_hoc_test[:, hoc_idx]], axis=1)
    
    svm = SVC(kernel='rbf', class_weight='balanced', random_state=42)
    svm.fit(F_train, yp_train)
    acc = svm.score(F_test, yp_test)
    
    change = acc - psk48_acc
    sign = "+" if change >= 0 else ""
    results.append((f"PSK48{name}", 48 + n, acc))
    print(f"PSK48{name:>24s} | {48 + n:>3d} | {acc:.4f}  | {sign}{change:.4f}")

# 特例: PSK48 + HOC的全部高阶(6阶+8阶) 不要4阶
# C60(10,11), C61(12,13), C63(14,15), C80(16,17), norm_C60(22), norm_C63(23), ratio_C60_C63(19)
hoc_high = [10, 11, 12, 13, 14, 15, 16, 17, 19, 22, 23]
F_train = np.concatenate([F_psk_train, F_hoc_train[:, hoc_high]], axis=1)
F_test  = np.concatenate([F_psk_test,  F_hoc_test[:, hoc_high]], axis=1)
svm = SVC(kernel='rbf', class_weight='balanced', random_state=42)
svm.fit(F_train, yp_train)
high_acc = svm.score(F_test, yp_test)
change = high_acc - psk48_acc
print(f"{'PSK48+高阶HOC(6/8阶)':>30s} | {48 + len(hoc_high):>3d} | {high_acc:.4f}  | {change:+.4f}")

# ---- 汇总 ----
print("\n" + "=" * 70)
print("实验结果汇总")
print("=" * 70)
print(f"{'配置':>35s} | {'维度':>3s} | {'PSK准确率':>10s} | {'vs PSK48':>8s}")
print("-" * 65)
best_acc = 0
best_name = ""
for name, dim, acc in results:
    change = acc - psk48_acc
    marker = " *" if change > 0.005 else "  "
    print(f"{name:>35s} | {dim:>3d} | {acc:.4f}  | {change:+.4f}{marker}")
    if acc > best_acc:
        best_acc = acc
        best_name = name
print("-" * 65)
print(f"\n  PSK48单独: {psk48_acc:.4f}")
print(f"  Best: {best_name} = {best_acc:.4f} (+{best_acc - psk48_acc:.4f})")
print()

# 额外发现
print("=" * 70)
print("额外分析: 各阶HOC贡献")
print("=" * 70)
hoc_order_names = {16: 'C80_real', 17: 'C80_imag', 23: 'norm_C63', 14: 'C63_real', 
                   15: 'C63_imag', 22: 'norm_C60', 18: 'ratio_C40_C42', 20: 'norm_C40', 12: 'C61_real'}
for i, idx in enumerate(HOC_TOP_ORDER[:9], 1):
    print(f"  Top{i}: HOC[{idx:>2d}] = {hoc_order_names[idx]:>15s}")

print("\n完成")
