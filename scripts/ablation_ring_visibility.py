"""
Ring Visibility Features 消融实验

评估每个 Ring Visibility 特征单独加到 94 维基线后对 16APSK 识别的提升。

实验流程:
  1. Baseline   — 只用 94 维特征训练 5 类家族 SVM
  2. Single     — 逐一加入每个 RV 特征（95 维）
  3. Pairs      — 最佳单特征两两组合（96 维）
  4. Top-3      — 最佳 3 个特征一起加（97 维）

输出: analysis/ring_visibility_ablation/
"""

import os, sys, json, csv, time, warnings, itertools
import numpy as np

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from src.feature_extraction.hoc import extract_hoc_features
from src.feature_extraction.constellation import extract_constellation_features
from src.feature_extraction.spectral import extract_spectral_features
from src.feature_extraction.instantaneous import extract_instantaneous_features
from src.feature_extraction.envelope import extract_envelope_features
from src.feature_extraction.cyclostationary import extract_cyclostationary_features
from src.feature_extraction.ring_visibility import extract_ring_visibility_features, RING_VISIBILITY_FEATURE_NAMES
from src.data_loading.dataset import RadioMLDataset

warnings.filterwarnings('ignore')

DATA_PATH = r"E:\datasets\GOLD_XYZ_OSC.0001_1024.hdf5"
OUTPUT_DIR = os.path.join(project_root, "analysis", "ring_visibility_ablation")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 18 类数字调制
DIGITAL_TYPES = [
    'OOK', '4ASK', '8ASK', 'BPSK', 'QPSK', '8PSK', '16APSK', '32PSK',
    '32APSK', '64APSK', '128APSK', '16QAM', '32QAM', '64QAM', '128QAM',
    '256QAM', 'GMSK', 'OQPSK',
]

# 家族映射
FAMILY_MAP = {
    'OOK': 'ASK', '4ASK': 'ASK', '8ASK': 'ASK',
    'BPSK': 'PSK', 'QPSK': 'PSK', '8PSK': 'PSK', '32PSK': 'PSK',
    '16APSK': 'APSK', '32APSK': 'APSK', '64APSK': 'APSK', '128APSK': 'APSK',
    '16QAM': 'QAM', '32QAM': 'QAM', '64QAM': 'QAM', '128QAM': 'QAM', '256QAM': 'QAM',
    'GMSK': 'CPM', 'OQPSK': 'CPM',
}
FAMILY_ORDER = ['ASK', 'PSK', 'APSK', 'QAM', 'CPM']


def family_label(y, types):
    """将调制类型索引映射为家族标签（0-4）"""
    family_to_idx = {f: i for i, f in enumerate(FAMILY_ORDER)}
    return np.array([family_to_idx[FAMILY_MAP[types[i]]] for i in y])


def extract_all_features(X):
    """提取 94 维基线特征"""
    feats = [
        extract_hoc_features(X, normalize=True, include_ratios=True),
        extract_constellation_features(X, amplitude_bins=20, phase_bins=16),
        extract_spectral_features(X, n_fft=256),
        extract_instantaneous_features(X),
        extract_envelope_features(X),
        extract_cyclostationary_features(X),
    ]
    features = np.concatenate(feats, axis=1)
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    return features


def train_eval_family_svm(X_train, y_train, X_test, y_test, apsk16_test_mask):
    """
    训练 5 类家族 SVM，返回评估指标。

    Parameters
    ----------
    X_train, X_test : np.ndarray, 标准化前特征
    y_train, y_test : np.ndarray, 家族标签
    apsk16_test_mask : np.ndarray[bool], 测试集中 16APSK 样本掩码

    Returns
    -------
    dict with keys:
      family_acc, apsk16_correct_rate, apsk16_total, apsk16_correct_count
    """
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    clf = SVC(kernel='rbf', C=100, gamma='scale', class_weight='balanced',
              random_state=42, cache_size=1000)
    clf.fit(X_train_s, y_train)
    y_pred = clf.predict(X_test_s)

    family_acc = accuracy_score(y_test, y_pred)

    # 16APSK 评估
    apsk16_pred = y_pred[apsk16_test_mask]
    apsk16_true = y_test[apsk16_test_mask]
    apsk16_total = int(apsk16_test_mask.sum())

    # 16APSK 正确 = 被分配到 APSK (index 2)
    apsk16_correct_count = int(np.sum(apsk16_pred == FAMILY_ORDER.index('APSK')))
    apsk16_correct_rate = apsk16_correct_count / apsk16_total if apsk16_total > 0 else 0.0

    return {
        'family_acc': float(family_acc),
        'apsk16_correct_rate': float(apsk16_correct_rate),
        'apsk16_total': apsk16_total,
        'apsk16_correct_count': apsk16_correct_count,
    }


# ──────────────────────────────────────────────────────────────────
# 1. 加载数据
# ──────────────────────────────────────────────────────────────────
print("=" * 70)
print("  Ring Visibility Features — 消融实验")
print("=" * 70)

snr_list = list(range(16, 26, 2))
print(f"\n[1/5] 加载数字调制数据 (SNR={snr_list})...")
t0 = time.time()

dataset = RadioMLDataset(
    data_path=DATA_PATH,
    modulation_types=DIGITAL_TYPES,
    snr_filter=snr_list,
    max_samples_per_snr_class=200,
    test_size=0.2,
    val_size=0.0,
    random_state=42,
)
X_all, y_all, snrs_all = dataset.load()
print(f"  总样本: {X_all.shape[0]}, 耗时: {time.time()-t0:.1f}s")

# ──────────────────────────────────────────────────────────────────
# 2. 提取基线特征 + RV 特征
# ──────────────────────────────────────────────────────────────────
print(f"\n[2/5] 提取特征...")
t0 = time.time()

X_base = extract_all_features(X_all)
print(f"  基线特征: {X_base.shape[1]} 维, 耗时: {time.time()-t0:.1f}s")

X_rv = extract_ring_visibility_features(X_all)
if X_rv.ndim == 1:
    X_rv = X_rv.reshape(1, -1)
print(f"  RV 特征: {X_rv.shape[1]} 维")

# ──────────────────────────────────────────────────────────────────
# 3. 准备标签和拆分
# ──────────────────────────────────────────────────────────────────
y_family = family_label(y_all, DIGITAL_TYPES)

train_idx, test_idx = train_test_split(
    np.arange(len(y_all)), test_size=0.2, random_state=42, stratify=y_family,
)

X_base_tr, X_base_te = X_base[train_idx], X_base[test_idx]
X_rv_tr, X_rv_te = X_rv[train_idx], X_rv[test_idx]
y_fam_tr, y_fam_te = y_family[train_idx], y_family[test_idx]

# 16APSK 在测试集中的掩码
apsk16_cls = DIGITAL_TYPES.index('16APSK')
y_mod_te = y_all[test_idx]
apsk16_test_mask = (y_mod_te == apsk16_cls)

print(f"  训练集: {len(train_idx)}, 测试集: {len(test_idx)}")
print(f"  测试集 16APSK 样本数: {apsk16_test_mask.sum()}")

# ──────────────────────────────────────────────────────────────────
# 4. Baseline
# ──────────────────────────────────────────────────────────────────
print(f"\n[3/5] Baseline — 94 维家族 SVM...")
t0 = time.time()

baseline_result = train_eval_family_svm(
    X_base_tr, y_fam_tr, X_base_te, y_fam_te, apsk16_test_mask,
)
print(f"  家族准确率: {baseline_result['family_acc']:.4f}")
print(f"  16APSK→APSK 正确率: {baseline_result['apsk16_correct_rate']:.4f} "
      f"({baseline_result['apsk16_correct_count']}/{baseline_result['apsk16_total']})")
print(f"  耗时: {time.time()-t0:.1f}s")

# ──────────────────────────────────────────────────────────────────
# 5. 消融实验
# ──────────────────────────────────────────────────────────────────
print(f"\n[4/5] Single-feature ablation...")

results = {
    'baseline': baseline_result,
    'single': [],
    'pairs': [],
    'top3': None,
}

# 5a. Single-feature ablation
for i, feat_name in enumerate(RING_VISIBILITY_FEATURE_NAMES):
    feat_col_tr = X_rv_tr[:, i:i+1]
    feat_col_te = X_rv_te[:, i:i+1]

    X_aug_tr = np.concatenate([X_base_tr, feat_col_tr], axis=1)
    X_aug_te = np.concatenate([X_base_te, feat_col_te], axis=1)

    r = train_eval_family_svm(X_aug_tr, y_fam_tr, X_aug_te, y_fam_te, apsk16_test_mask)
    r['feature'] = feat_name
    r['n_dims'] = X_aug_tr.shape[1]
    r['family_acc_delta'] = r['family_acc'] - baseline_result['family_acc']
    r['apsk16_correct_delta'] = r['apsk16_correct_rate'] - baseline_result['apsk16_correct_rate']
    results['single'].append(r)

    print(f"  [{feat_name:<25s}] 家族准确率={r['family_acc']:.4f} ({r['family_acc_delta']:+.4f})  "
          f"16APSK正确率={r['apsk16_correct_rate']:.4f} ({r['apsk16_correct_delta']:+.4f})  "
          f"({r['apsk16_correct_count']}/{r['apsk16_total']})")

# 按 16APSK 正确率排序，取 top 特征
single_sorted = sorted(results['single'], key=lambda r: r['apsk16_correct_rate'], reverse=True)
top3_features = [r['feature'] for r in single_sorted[:3]]
print(f"\n  Top-3 单特征: {top3_features}")

# 5b. Pair ablation (top 6 single features → 6 choose 2 = 15)
print(f"\n[5/5] Pair ablation...")

top6_features = [r['feature'] for r in single_sorted[:6]]
top6_indices = [RING_VISIBILITY_FEATURE_NAMES.index(f) for f in top6_features]

for (f1, i1), (f2, i2) in itertools.combinations(zip(top6_features, top6_indices), 2):
    pair_name = f"{f1}+{f2}"
    feat_col_tr = np.concatenate([X_rv_tr[:, i1:i1+1], X_rv_tr[:, i2:i2+1]], axis=1)
    feat_col_te = np.concatenate([X_rv_te[:, i1:i1+1], X_rv_te[:, i2:i2+1]], axis=1)

    X_aug_tr = np.concatenate([X_base_tr, feat_col_tr], axis=1)
    X_aug_te = np.concatenate([X_base_te, feat_col_te], axis=1)

    r = train_eval_family_svm(X_aug_tr, y_fam_tr, X_aug_te, y_fam_te, apsk16_test_mask)
    r['pair'] = pair_name
    r['feature1'] = f1
    r['feature2'] = f2
    r['n_dims'] = X_aug_tr.shape[1]
    r['family_acc_delta'] = r['family_acc'] - baseline_result['family_acc']
    r['apsk16_correct_delta'] = r['apsk16_correct_rate'] - baseline_result['apsk16_correct_rate']
    results['pairs'].append(r)

    print(f"  [{pair_name:<50s}] 家族准确率={r['family_acc']:.4f} ({r['family_acc_delta']:+.4f})  "
          f"16APSK正确率={r['apsk16_correct_rate']:.4f} ({r['apsk16_correct_delta']:+.4f})")

# 5c. Top-3 combo
print(f"\n  Top-3 combo: {top3_features}...")
top3_indices = [RING_VISIBILITY_FEATURE_NAMES.index(f) for f in top3_features]

feat_col_tr = np.concatenate([X_rv_tr[:, i:i+1] for i in top3_indices], axis=1)
feat_col_te = np.concatenate([X_rv_te[:, i:i+1] for i in top3_indices], axis=1)

X_aug_tr = np.concatenate([X_base_tr, feat_col_tr], axis=1)
X_aug_te = np.concatenate([X_base_te, feat_col_te], axis=1)

top3_result = train_eval_family_svm(X_aug_tr, y_fam_tr, X_aug_te, y_fam_te, apsk16_test_mask)
top3_result['features'] = top3_features
top3_result['n_dims'] = X_aug_tr.shape[1]
top3_result['family_acc_delta'] = top3_result['family_acc'] - baseline_result['family_acc']
top3_result['apsk16_correct_delta'] = top3_result['apsk16_correct_rate'] - baseline_result['apsk16_correct_rate']
results['top3'] = top3_result

print(f"  [Top-3: {', '.join(top3_features)}] 家族准确率={top3_result['family_acc']:.4f} "
      f"({top3_result['family_acc_delta']:+.4f})  "
      f"16APSK正确率={top3_result['apsk16_correct_rate']:.4f} "
      f"({top3_result['apsk16_correct_delta']:+.4f})")

print(f"\n 总耗时: {time.time()-t0:.1f}s")

# ──────────────────────────────────────────────────────────────────
# 6. 输出结果
# ──────────────────────────────────────────────────────────────────
print(f"\n[6] 保存结果到 {OUTPUT_DIR}...")

# 6a. results.json
results_json = {
    'baseline': {
        'family_acc': baseline_result['family_acc'],
        'apsk16_correct_rate': baseline_result['apsk16_correct_rate'],
        'apsk16_total': baseline_result['apsk16_total'],
        'apsk16_correct_count': baseline_result['apsk16_correct_count'],
    },
    'single': [
        {
            'feature': r['feature'],
            'n_dims': r['n_dims'],
            'family_acc': r['family_acc'],
            'family_acc_delta': r['family_acc_delta'],
            'apsk16_correct_rate': r['apsk16_correct_rate'],
            'apsk16_correct_delta': r['apsk16_correct_delta'],
            'apsk16_correct_count': r['apsk16_correct_count'],
            'apsk16_total': r['apsk16_total'],
        }
        for r in single_sorted
    ],
    'pairs': [
        {
            'pair': r['pair'],
            'feature1': r['feature1'],
            'feature2': r['feature2'],
            'n_dims': r['n_dims'],
            'family_acc': r['family_acc'],
            'family_acc_delta': r['family_acc_delta'],
            'apsk16_correct_rate': r['apsk16_correct_rate'],
            'apsk16_correct_delta': r['apsk16_correct_delta'],
            'apsk16_correct_count': r['apsk16_correct_count'],
            'apsk16_total': r['apsk16_total'],
        }
        for r in sorted(results['pairs'], key=lambda r: r['apsk16_correct_rate'], reverse=True)
    ],
    'top3': {
        'features': top3_features,
        'n_dims': top3_result['n_dims'],
        'family_acc': top3_result['family_acc'],
        'family_acc_delta': top3_result['family_acc_delta'],
        'apsk16_correct_rate': top3_result['apsk16_correct_rate'],
        'apsk16_correct_delta': top3_result['apsk16_correct_delta'],
        'apsk16_correct_count': top3_result['apsk16_correct_count'],
        'apsk16_total': top3_result['apsk16_total'],
    },
}

with open(os.path.join(OUTPUT_DIR, 'results.json'), 'w', encoding='utf-8') as f:
    json.dump(results_json, f, ensure_ascii=False, indent=2)

# 6b. ablation_single.csv
csv_single_path = os.path.join(OUTPUT_DIR, 'ablation_single.csv')
with open(csv_single_path, 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f)
    w.writerow([
        'feature', 'n_dims', 'family_acc', 'family_acc_delta',
        'apsk16_correct_rate', 'apsk16_correct_delta',
        'apsk16_correct_count', 'apsk16_total',
    ])
    for r in single_sorted:
        w.writerow([
            r['feature'], r['n_dims'],
            f"{r['family_acc']:.6f}", f"{r['family_acc_delta']:+.6f}",
            f"{r['apsk16_correct_rate']:.6f}", f"{r['apsk16_correct_delta']:+.6f}",
            r['apsk16_correct_count'], r['apsk16_total'],
        ])

# 6c. ablation_pairs.csv
pairs_sorted = sorted(results['pairs'], key=lambda r: r['apsk16_correct_rate'], reverse=True)
csv_pairs_path = os.path.join(OUTPUT_DIR, 'ablation_pairs.csv')
with open(csv_pairs_path, 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f)
    w.writerow([
        'pair', 'feature1', 'feature2', 'n_dims',
        'family_acc', 'family_acc_delta',
        'apsk16_correct_rate', 'apsk16_correct_delta',
        'apsk16_correct_count', 'apsk16_total',
    ])
    for r in pairs_sorted:
        w.writerow([
            r['pair'], r['feature1'], r['feature2'], r['n_dims'],
            f"{r['family_acc']:.6f}", f"{r['family_acc_delta']:+.6f}",
            f"{r['apsk16_correct_rate']:.6f}", f"{r['apsk16_correct_delta']:+.6f}",
            r['apsk16_correct_count'], r['apsk16_total'],
        ])

# 6d. ablation_summary.txt
summary_path = os.path.join(OUTPUT_DIR, 'ablation_summary.txt')
with open(summary_path, 'w', encoding='utf-8') as f:
    f.write("Ring Visibility Features — 消融实验总结\n")
    f.write("=" * 70 + "\n\n")

    f.write(f"基线 (94维):\n")
    f.write(f"  家族准确率: {baseline_result['family_acc']:.4f}\n")
    f.write(f"  16APSK→APSK 正确率: {baseline_result['apsk16_correct_rate']:.4f} "
            f"({baseline_result['apsk16_correct_count']}/{baseline_result['apsk16_total']})\n\n")

    f.write("单特征消融 (95维, 按16APSK正确率降序):\n")
    f.write(f"{'Feature':<25s}  {'Family Acc':>10s}  {'ΔAcc':>8s}  {'16APSK→APSK':>13s}  {'ΔRate':>8s}\n")
    f.write("-" * 70 + "\n")
    for r in single_sorted:
        f.write(f"{r['feature']:<25s}  {r['family_acc']:>10.4f}  "
                f"{r['family_acc_delta']:>+8.4f}  "
                f"{r['apsk16_correct_rate']:>13.4f}  "
                f"{r['apsk16_correct_delta']:>+8.4f}\n")
    f.write("\n")

    f.write("双特征组合 (96维, Top-6特征两两组合, 按16APSK正确率降序):\n")
    f.write(f"{'Pair':<50s}  {'Family Acc':>10s}  {'ΔAcc':>8s}  {'16APSK→APSK':>13s}  {'ΔRate':>8s}\n")
    f.write("-" * 90 + "\n")
    for r in pairs_sorted:
        f.write(f"{r['pair']:<50s}  {r['family_acc']:>10.4f}  "
                f"{r['family_acc_delta']:>+8.4f}  "
                f"{r['apsk16_correct_rate']:>13.4f}  "
                f"{r['apsk16_correct_delta']:>+8.4f}\n")
    f.write("\n")

    f.write("Top-3 组合 (97维):\n")
    f.write(f"  特征: {', '.join(top3_features)}\n")
    f.write(f"  家族准确率: {top3_result['family_acc']:.4f} ({top3_result['family_acc_delta']:+.4f})\n")
    f.write(f"  16APSK→APSK 正确率: {top3_result['apsk16_correct_rate']:.4f} "
            f"({top3_result['apsk16_correct_delta']:+.4f}) "
            f"({top3_result['apsk16_correct_count']}/{top3_result['apsk16_total']})\n")

print(f"  -> results.json")
print(f"  -> ablation_single.csv")
print(f"  -> ablation_pairs.csv")
print(f"  -> ablation_summary.txt")

# 简要结论
print(f"\n{'='*70}")
print(f"  结论:")
print(f"  基线 16APSK→APSK 正确率: {baseline_result['apsk16_correct_rate']:.4f}")
best_single = single_sorted[0]
print(f"  最佳单特征 [{best_single['feature']}]: 16APSK→APSK = {best_single['apsk16_correct_rate']:.4f} "
      f"({best_single['apsk16_correct_delta']:+.4f})")
best_pair = pairs_sorted[0]
print(f"  最佳双特征 [{best_pair['pair']}]: 16APSK→APSK = {best_pair['apsk16_correct_rate']:.4f} "
      f"({best_pair['apsk16_correct_delta']:+.4f})")
print(f"  Top-3 组合: 16APSK→APSK = {top3_result['apsk16_correct_rate']:.4f} "
      f"({top3_result['apsk16_correct_delta']:+.4f})")
print(f"{'='*70}")
print(f"✅ 消融实验完成! 结果保存在: {OUTPUT_DIR}")
