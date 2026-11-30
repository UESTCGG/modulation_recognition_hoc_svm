"""
PSK 子节点特征消融实验

依次测试不同特征组合对 PSK 子节点 (BPSK/QPSK/8PSK/32PSK) 准确率的影响。

运行: python scripts/ablation_psk_combos.py
依赖: 项目环境已配置好，h5py, scikit-learn 已安装
"""

import os
import sys
import json
import warnings
import numpy as np

warnings.filterwarnings('ignore')

# ---------- 路径准备 ----------
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from src.feature_extraction.hoc import extract_hoc_features
from src.feature_extraction.constellation import extract_constellation_features
from src.feature_extraction.spectral import extract_spectral_features
from src.feature_extraction.instantaneous import extract_instantaneous_features
from src.feature_extraction.envelope import extract_envelope_features
from src.feature_extraction.cyclostationary import extract_cyclostationary_features
from src.feature_extraction.trajectory import extract_trajectory_features
from src.feature_extraction.selectors import extract_amplitude_domain_features, extract_phase_domain_features, extract_cross_domain_features
from src.feature_extraction.psk_features import extract_psk_features
from src.classification.hierarchical import (
    HierarchicalClassifier, TREE_CONFIG_2018, RML2018_UNIQUE_TYPES
)
from src.data_loading.dataset import RadioMLDataset

DATA_PATH = r"E:\datasets\GOLD_XYZ_OSC.0001_1024.hdf5"

# ---------- 通用数据加载（只需加载一次） ----------
print("=" * 60)
print("PSK 子节点特征消融实验")
print("=" * 60)

print("\n[1/2] 加载数据...")
snr_list = list(range(14, 26, 2))  # 14, 16, 18, 20, 22, 24
max_samples = 100
modulation_types = RML2018_UNIQUE_TYPES

dataset = RadioMLDataset(
    data_path=DATA_PATH,
    modulation_types=modulation_types,
    snr_filter=snr_list,
    max_samples_per_snr_class=max_samples,
    test_size=0.2,
    val_size=0.1,
    random_state=42,
)
X_all, y_all, snrs_all = dataset.load()
X_train, X_val, X_test, y_train, y_val, y_test = dataset.get_train_val_test()
print(f"  训练集: {X_train.shape[0]}, 验证集: {X_val.shape[0]}, 测试集: {X_test.shape[0]}\n")

# ---------- 特征模块注册 ----------
feature_modules = {}
feature_modules['hoc'] = lambda X: extract_hoc_features(X, normalize=True, include_ratios=True)
feature_modules['constellation'] = extract_constellation_features
feature_modules['spectral'] = lambda X: extract_spectral_features(X, n_fft=256)
feature_modules['instantaneous'] = extract_instantaneous_features
feature_modules['envelope'] = extract_envelope_features
feature_modules['cyclo'] = extract_cyclostationary_features
feature_modules['trajectory'] = extract_trajectory_features
feature_modules['amplitude_domain'] = extract_amplitude_domain_features
feature_modules['phase_domain'] = extract_phase_domain_features
feature_modules['cross_domain'] = extract_cross_domain_features
feature_modules['psk_features'] = extract_psk_features

# 特征维度映射（用于显示）
FEAT_DIMS = {
    'hoc': 24, 'constellation': 42, 'spectral': 10,
    'instantaneous': 10, 'envelope': 7, 'cyclo': 1,
    'trajectory': 4, 'amplitude_domain': 10,
    'phase_domain': 10, 'cross_domain': 5,
    'psk_features': 48,
}

# ---------- 实验组合 ----------
experiments = [
    # (名称, PSK节点特征列表)
    ("HOC(24)",                    ['hoc']),
    ("PSK48(ΔPhase专用48维)",      ['psk_features']),
    ("HOC+PSK48(72维)",           ['hoc', 'psk_features']),
    ("HOC+Spectral(34维)",        ['hoc', 'spectral']),
    ("HOC+Instant(34维)",         ['hoc', 'instantaneous']),
    ("HOC+PSK48+Spectral(82维)",  ['hoc', 'psk_features', 'spectral']),
]

# ---------- 运行实验 ----------
print("[2/2] 逐组合训练+评估...\n")

results = []

for exp_name, psk_feats in experiments:
    feat_dim = sum(FEAT_DIMS.get(f, 0) for f in psk_feats)

    # 深拷贝树配置，只改 digital_psk 节点
    tree_cfg = {k: dict(v) for k, v in TREE_CONFIG_2018.items()}
    tree_cfg['digital_psk'] = {
        'name': 'PSK 子分类 (BPSK/QPSK/8PSK/32PSK)',
        'type': 'svm',
        'children': ['bpsk', 'qpsk', 'psk8', 'psk32'],
        'features': psk_feats,
    }

    classifier = HierarchicalClassifier(
        tree_config=tree_cfg,
        feature_modules=feature_modules,
        modulation_types=modulation_types,
        svm_kwargs={'kernel': 'rbf', 'class_weight': 'balanced', 'random_state': 42},
    )

    classifier.train(
        X_train, y_train,
        X_val=X_val, y_val=y_val,
        do_grid_search=False,
        verbose=False,
    )

    result = classifier.evaluate(X_test, y_test)

    # 提取 PSK 相关 F1
    psk_classes = {'BPSK', 'QPSK', '8PSK', '32PSK'}
    psk_f1 = {}
    for mod_name, idx in zip(modulation_types, range(len(modulation_types))):
        if mod_name in psk_classes:
            psk_f1[mod_name] = result['classification_report'].split(mod_name)[1].split()[2]

    # 提取各层准确率
    layer_acc = result['layer_accuracies']
    psk_node_acc = layer_acc.get('digital_psk', 0)

    results.append({
        'name': exp_name,
        'dims': feat_dim,
        'overall_acc': result['overall_accuracy'],
        'psk_acc': psk_node_acc,
    })

    print(f"  [{exp_name:>25s}]  {feat_dim:>2d}维  "
          f"总体={result['overall_accuracy']:.4f}  "
          f"PSK子节点={psk_node_acc:.4f}")

# ---------- 汇总输出 ----------
print("\n" + "=" * 60)
print("消融实验汇总")
print("=" * 60)
print(f"{'特征组合':>28s} | {'维度':>3s} | {'总体':>6s} | {'PSK子节点':>10s}")
print("-" * 55)
for r in results:
    print(f"{r['name']:>28s} | {r['dims']:>3d} | {r['overall_acc']:.4f} | {r['psk_acc']:.4f}")
print("-" * 55)
print()

# 找最优
best = max(results, key=lambda r: r['psk_acc'])
print(f"🏆 PSK 子节点最优: {best['name']} ({best['dims']}维, PSK准确率={best['psk_acc']:.4f})")
print()
print("✅ 消融实验完成")
