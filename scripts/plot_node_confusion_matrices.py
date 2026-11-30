# ============================================================
# 绘制 Digital Family 和 PSK 节点混淆矩阵
# ============================================================
# GPT 建议：
# 1. 画 Digital Family 混淆矩阵（第一层家族分类）
# 2. 画 PSK 节点混淆矩阵（第二层PSK子节点分类）
# ============================================================

import sys, os, time, json, warnings
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, accuracy_score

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
from src.feature_extraction.psk_c80_features import extract_psk_c80_features
from src.classification.hierarchical import (
    HierarchicalClassifier, TREE_CONFIG_2018, RML2018_UNIQUE_TYPES
)
from src.data_loading.dataset import RadioMLDataset

warnings.filterwarnings('ignore')

DATA_PATH = r"E:\datasets\GOLD_XYZ_OSC.0001_1024.hdf5"
OUTPUT_DIR = os.path.join(project_root, "results", "hierarchical_2018")

# ============================================================
# 1. 数据加载（与 train_hierarchical_2018.py 一致）
# ============================================================
modulation_types = RML2018_UNIQUE_TYPES
snr_list = list(range(16, 26, 2))
max_samples = 100

print("=" * 60)
print("加载数据: SNR=16-24, max_samples=100")
print("=" * 60)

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

print(f"训练集: {X_train.shape[0]}, 验证集: {X_val.shape[0]}, 测试集: {X_test.shape[0]}")

# ============================================================
# 2. 注册特征模块
# ============================================================
feature_modules = {
    'hoc': lambda X: extract_hoc_features(X, normalize=True, include_ratios=True),
    'constellation': extract_constellation_features,
    'spectral': lambda X: extract_spectral_features(X, n_fft=256),
    'instantaneous': extract_instantaneous_features,
    'envelope': extract_envelope_features,
    'cyclo': extract_cyclostationary_features,
    'trajectory': extract_trajectory_features,
    'amplitude_domain': extract_amplitude_domain_features,
    'phase_domain': extract_phase_domain_features,
    'cross_domain': extract_cross_domain_features,
    'psk_features': extract_psk_features,
    'psk_c80_features': extract_psk_c80_features,
}

# ============================================================
# 3. 创建并训练分层分类器
# ============================================================
print("\n创建分层分类器...")
classifier = HierarchicalClassifier(
    tree_config=TREE_CONFIG_2018,
    feature_modules=feature_modules,
    modulation_types=modulation_types,
    svm_kwargs={'kernel': 'rbf', 'class_weight': 'balanced', 'random_state': 42},
)

param_grid = {'C': [0.1, 1.0, 10, 100], 'gamma': ['scale', 'auto', 0.01, 0.1, 1.0]}

print("训练分层分类器...")
t0 = time.time()
classifier.train(
    X_train, y_train,
    X_val=X_val, y_val=y_val,
    do_grid_search=True,
    param_grid=param_grid,
    cv_folds=3,
    verbose=True,
)
print(f"\n训练耗时: {time.time() - t0:.2f}s")

# ============================================================
# 4. 完整测试集预测（全链路）
# ============================================================
print("\n" + "=" * 60)
print("生成混淆矩阵")
print("=" * 60)

y_test_pred = classifier.predict(X_test)
overall_acc = accuracy_score(y_test, y_test_pred)
print(f"总体准确率: {overall_acc:.4f}")

# ============================================================
# 5. 获取 Digital Family 节点中间预测
# ============================================================
def get_node_intermediate_predictions(classifier, node_name, X, y):
    """
    获取指定节点的中间预测（不递归到叶子）
    返回:
      y_true_coarse: 该节点真实粗标签
      y_pred_coarse: 该节点预测粗标签
      child_names: 子节点名称列表
      sample_mask: 哪些样本到达了该节点
    """
    node = classifier.tree_config[node_name]
    children = node.get('children', [])
    label_map = classifier._get_node_label_map(node_name)

    # 真实粗标签
    y_coarse = np.full(len(y), -1, dtype=np.int32)
    for mod_idx, child_idx in label_map.items():
        y_coarse[y == mod_idx] = child_idx

    # 有效样本（属于该节点管辖范围）
    valid_mask = y_coarse >= 0

    # 获取该节点预测
    clf_info = classifier.node_classifiers.get(node_name)
    if clf_info is None or clf_info['type'] == 'passthrough':
        return None, None, children, valid_mask  # 无有效分类器

    if clf_info['type'] == 'svm':
        feat_names = clf_info['feature_names']
        X_feat = classifier._extract_selected_features(X, feat_names)
        pred_coarse = clf_info['classifier'].predict(X_feat)
    elif clf_info['type'] == 'rule':
        rule_func = clf_info['rule_func']
        rule_params = clf_info['rule_params']
        pred_coarse = rule_func(X, **rule_params)
    else:
        return None, None, children, valid_mask

    return y_coarse, pred_coarse, children, valid_mask


def plot_confusion_matrix_custom(y_true, y_pred, class_names, title, save_path, normalize=True):
    """绘制混淆矩阵"""
    cm = confusion_matrix(y_true, y_pred)
    if normalize:
        cm_display = cm.astype('float') / (cm.sum(axis=1, keepdims=True) + 1e-12)
        fmt = '.2f'
    else:
        cm_display = cm
        fmt = 'd'

    fig, ax = plt.subplots(figsize=(10, 8), dpi=150)
    sns.heatmap(cm_display, annot=True, fmt=fmt, cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                ax=ax, cbar_kws={'shrink': 0.8}, annot_kws={'fontsize': 9})
    ax.set_xlabel('Predicted', fontsize=12)
    ax.set_ylabel('True', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', fontsize=10)
    plt.setp(ax.get_yticklabels(), rotation=0, fontsize=10)
    plt.tight_layout()
    fig.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f"  [Save] {save_path}")
    print(f"  准确率: {accuracy_score(y_true, y_pred):.4f}")


# ---- 5a. Digital Family 混淆矩阵 ----
print("\n--- [1/2] Digital Family 混淆矩阵 ---")

# 需要的是 root 分类为 digital 且测试集真实为 digital 的样本
# 先通过 root 节点过滤
root_clf = classifier.node_classifiers['root']
root_feat_names = root_clf['feature_names']
X_test_root_feat = classifier._extract_selected_features(X_test, root_feat_names)
root_pred = root_clf['classifier'].predict(X_test_root_feat)

# root 的 child index: 0=analog, 1=digital
digital_mask = root_pred == 1
print(f"Root 分类为 digital 的样本: {digital_mask.sum()} / {len(X_test)}")

# 在这些样本上获取 digital 家族预测
y_coarse_digital, pred_coarse_digital, children_digital, valid_digital = \
    get_node_intermediate_predictions(classifier, 'digital', X_test, y_test)

# 只考虑 root 分出 digital 且属于 digital 家族的样本
digital_effective_mask = digital_mask & valid_digital
print(f"真正 digital 样本: {valid_digital.sum()}, "
      f"其中 root 分对的: {digital_effective_mask.sum()}")

# 可选的两种 view:
# A) 只看 root 正确分到 digital 的样本（条件概率）
# B) 所有 digital 家族的样本（无条件概率）
# GPT 建议看家族分类器本身的能力，所以用所有 digital 样本
# 但更实用的是看在分层流程中实际到达 digital 节点的那些样本
# 我选 B —— 看所有 digital 样本，排除 root 误分类的影响

y_true_family = y_coarse_digital[valid_digital]
y_pred_family = pred_coarse_digital[valid_digital]

family_names = [f"{c}: {TREE_CONFIG_2018[c]['name']}" for c in children_digital]
# 缩写版
family_short = ['ASK', 'PSK', 'APSK', 'QAM', 'CPM']

# 映射 child_idx -> 原始调制类型名（细粒度）
# 构建调制类型 -> family 的映射
mod_to_family = {}
for mod_idx, child_idx in classifier._get_node_label_map('digital').items():
    mod_name = modulation_types[mod_idx]
    family_name = family_short[child_idx]
    if mod_name not in mod_to_family:
        mod_to_family[mod_name] = family_name

# 打印每种 digital 调制的 family 分配
print("\nDigital Family 映射:")
unique_mods = sorted(set(y_test[valid_digital]))
for mod_idx in unique_mods:
    mod_name = modulation_types[mod_idx]
    family = mod_to_family.get(mod_name, '?')
    print(f"  {mod_name:>12s} -> {family}")

# 构建细粒度混淆矩阵：真实调制类型 -> 预测家族
# 这样能看出每种调制类型被分到了哪个家族
# 收集所有数字调制类型
digital_mod_types = sorted(set(y_test[valid_digital]))
digital_mod_names = [modulation_types[i] for i in digital_mod_types]

y_true_original = y_test[valid_digital]
y_pred_family_labels = [family_short[p] for p in y_pred_family]

# 混合矩阵：行=原始调制类型，列=预测家族
from sklearn.preprocessing import LabelEncoder
le_family = LabelEncoder()
le_family.fit(family_short)
y_pred_family_encoded = le_family.transform(y_pred_family_labels)

# Ground truth with family labels
y_true_family_from_original = np.array([
    le_family.transform([mod_to_family[modulation_types[t]]])[0]
    for t in y_true_original
])

plot_confusion_matrix_custom(
    y_true_family_from_original,
    y_pred_family_encoded,
    family_short,
    title=f'Digital Family 混淆矩阵\n(准确率: {accuracy_score(y_true_family_from_original, y_pred_family_encoded):.2%})',
    save_path=os.path.join(OUTPUT_DIR, 'confusion_matrix_digital_family.png'),
)

# ---- 5b. 细粒度 Digital Family 混淆矩阵 ----
# 行 = 原始调制类型，列 = 预测家族
cm_fine = confusion_matrix(y_true_original, y_pred_family_encoded)

# 归一化
cm_fine_norm = cm_fine.astype('float') / (cm_fine.sum(axis=1, keepdims=True) + 1e-12)

fig, ax = plt.subplots(figsize=(12, 10), dpi=150)
sns.heatmap(cm_fine_norm, annot=True, fmt='.2f', cmap='Blues',
            xticklabels=family_short, yticklabels=digital_mod_names,
            ax=ax, cbar_kws={'shrink': 0.8}, annot_kws={'fontsize': 9})
ax.set_xlabel('Predicted Family', fontsize=12)
ax.set_ylabel('True Modulation Type', fontsize=12)
ax.set_title('Digital Family 细粒度混淆矩阵\n(真实调制类型 → 预测家族)', fontsize=14, fontweight='bold')
plt.setp(ax.get_xticklabels(), rotation=45, ha='right', fontsize=10)
plt.setp(ax.get_yticklabels(), rotation=0, fontsize=10)
plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, 'confusion_matrix_digital_family_fine.png'), 
            bbox_inches='tight', dpi=150)
plt.close(fig)
print(f"\n  Digital Family 细粒度准确率: {accuracy_score(y_true_original, y_pred_family_encoded):.4f}")

# ---- 6. PSK 节点混淆矩阵 ----
print("\n--- [2/2] PSK 节点混淆矩阵 ---")

# 需要真实属于 PSK 家族 且 被 digital 节点正确路由到 PSK 的样本
# 从 digital 有效样本中过滤出 PSK 样本
psk_child_idx = children_digital.index('digital_psk')
psk_mod_indices = [mod_idx for mod_idx, child_idx in 
                   classifier._get_node_label_map('digital').items()
                   if child_idx == psk_child_idx]
psk_mask = np.isin(y_test, psk_mod_indices)

# 同时需要 digital 预测为 PSK
psk_pred_mask = pred_coarse_digital == psk_child_idx

# 有效 PSK 样本（真实为 PSK 且到达 digital 节点）
psk_effective_mask = valid_digital & psk_mask & psk_pred_mask
print(f"总算 PSK 样本: {psk_mask.sum()}, "
      f"digital 正确路由到 PSK: {(psk_mask & (pred_coarse_digital == psk_child_idx)).sum()}, "
      f"有效 PSK 样本（到达 PSK 节点）: {psk_effective_mask.sum()}")

if psk_effective_mask.sum() >= 10:
    y_coarse_psk, pred_coarse_psk, children_psk, valid_psk = \
        get_node_intermediate_predictions(classifier, 'digital_psk', X_test, y_test)

    # 取到达 PSK 节点的样本
    psk_node_mask = psk_effective_mask & valid_psk
    print(f"PSK 节点有效样本: {psk_node_mask.sum()}")

    if psk_node_mask.sum() >= 10:
        y_true_psk = y_coarse_psk[psk_node_mask]
        y_pred_psk = pred_coarse_psk[psk_node_mask]

        # PSK 子类型名称
        psk_child_names = [TREE_CONFIG_2018[c]['name'] for c in children_psk]
        psk_child_short = [TREE_CONFIG_2018[c]['name'] for c in children_psk]

        # 先把 child idx 转成真实调制类型名
        # 先映射 child_idx -> 叶子节点的调制类型名
        psk_label_map = classifier._get_node_label_map('digital_psk')
        child_to_mods = {}
        for mod_idx, child_idx in psk_label_map.items():
            if child_idx not in child_to_mods:
                child_to_mods[child_idx] = []
            child_to_mods[child_idx].append(modulation_types[mod_idx])

        for ci, cn in enumerate(children_psk):
            mods_in_child = child_to_mods.get(ci, [])
            print(f"  {cn} ({TREE_CONFIG_2018[cn]['name']}): {mods_in_child}")

        # 绘制 PSK 子节点混淆矩阵
        plot_confusion_matrix_custom(
            y_true_psk, y_pred_psk,
            psk_child_short,
            title=f'PSK 节点混淆矩阵\n(准确率: {accuracy_score(y_true_psk, y_pred_psk):.2%})',
            save_path=os.path.join(OUTPUT_DIR, 'confusion_matrix_psk_node.png'),
        )

        # 细粒度：真实 PSK 调制类型 → 预测 PSK 子类型
        y_true_psk_original = y_test[psk_node_mask]
        psk_mod_names = sorted(set(y_true_psk_original))
        psk_mod_str_names = [modulation_types[i] for i in psk_mod_names]

        # 预测转成 PSK 子类型名称
        y_pred_psk_labels = [children_psk[p] for p in y_pred_psk]
        y_pred_psk_str = [TREE_CONFIG_2018[n]['name'] for n in y_pred_psk_labels]

        # 注意这里 true 是原始细粒度调制类型，pred 是 PSK 子节点名
        # 所以 y_true 是原始类型，y_pred 是预测的子节点
        # 这不对称，让我们构建一个：
        # true: 真实调制类型名
        # pred: 叶子节点名
        # We need to map child_pred -> leaf name
        import itertools
        psk_leaf_names = []
        for ci, cn in enumerate(children_psk):
            leaf_node = classifier._collect_leaves(cn)
            for leaf_name in leaf_node:
                psk_leaf_names.append(TREE_CONFIG_2018[leaf_name]['name'])

        # 把 child idx 映射回叶子节点名（选该 child 下第一个叶子）
        def child_to_leaf_name(child_idx):
            cn = children_psk[child_idx]
            leaf_set = sorted(classifier._collect_leaves(cn))
            return TREE_CONFIG_2018[leaf_set[0]]['name']

        y_pred_leaf_names = [child_to_leaf_name(p) for p in y_pred_psk]

        # 构建混淆矩阵（原始调制类型 vs 预测）
        cm_psk = confusion_matrix(y_true_psk_original, y_pred_psk)
        cm_psk_norm = cm_psk.astype('float') / (cm_psk.sum(axis=1, keepdims=True) + 1e-12)

        fig, ax = plt.subplots(figsize=(8, 7), dpi=150)
        sns.heatmap(cm_psk_norm, annot=True, fmt='.2f', cmap='Blues',
                    xticklabels=psk_child_short, yticklabels=psk_mod_str_names,
                    ax=ax, cbar_kws={'shrink': 0.8}, annot_kws={'fontsize': 10})
        ax.set_xlabel('Predicted', fontsize=12)
        ax.set_ylabel('True', fontsize=12)
        ax.set_title(f'PSK 节点细粒度混淆矩阵\n(准确率: {accuracy_score(y_true_psk_original, y_pred_psk):.4f})',
                     fontsize=14, fontweight='bold')
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right', fontsize=10)
        plt.setp(ax.get_yticklabels(), rotation=0, fontsize=10)
        plt.tight_layout()
        fig.savefig(os.path.join(OUTPUT_DIR, 'confusion_matrix_psk_node_fine.png'),
                    bbox_inches='tight', dpi=150)
        plt.close(fig)

        print(f"  PSK 节点准确率: {accuracy_score(y_true_psk, y_pred_psk):.4f}")
        print(f"  PSK 细粒度准确率: {accuracy_score(y_true_psk_original, y_pred_psk):.4f}")
    else:
        print("  PSK 节点样本不足，跳过")
else:
    print("  PSK 有效样本不足，尝试放宽约束...")
    # 放宽：只看真实属于 PSK 的样本（即使 digital 没分对）
    psk_loose_mask = valid_digital & psk_mask
    print(f"  放宽后样本数: {psk_loose_mask.sum()}")
    if psk_loose_mask.sum() >= 10:
        y_coarse_psk, pred_coarse_psk, children_psk, valid_psk = \
            get_node_intermediate_predictions(classifier, 'digital_psk', X_test, y_test)
        psk_node_mask = psk_loose_mask & valid_psk
        if psk_node_mask.sum() >= 10:
            y_true_psk = y_coarse_psk[psk_node_mask]
            y_pred_psk = pred_coarse_psk[psk_node_mask]
            psk_child_short = [TREE_CONFIG_2018[c]['name'] for c in children_psk]
            plot_confusion_matrix_custom(
                y_true_psk, y_pred_psk, psk_child_short,
                title=f'PSK 节点混淆矩阵 (宽松)\n(准确率: {accuracy_score(y_true_psk, y_pred_psk):.2%})',
                save_path=os.path.join(OUTPUT_DIR, 'confusion_matrix_psk_node.png'),
            )
            print(f"  PSK 节点准确率: {accuracy_score(y_true_psk, y_pred_psk):.4f}")

# ---- 7. 保存训练结果 ----
# 更新 layer_accuracies JSON
if hasattr(classifier, 'training_times'):
    layer_results = classifier.evaluate(X_test, y_test)
    layer_json_path = os.path.join(OUTPUT_DIR, 'layer_accuracies_2018.json')
    with open(layer_json_path, 'w', encoding='utf-8') as f:
        json.dump({
            'layer_accuracies': layer_results['layer_accuracies'],
            'overall_accuracy': layer_results['overall_accuracy'],
            'overall_f1': layer_results['overall_f1'],
            'training_times': classifier.training_times,
            'total_training_time': classifier.total_training_time,
        }, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存至: {layer_json_path}")

print("\n" + "=" * 60)
print("Done!")
print("=" * 60)
