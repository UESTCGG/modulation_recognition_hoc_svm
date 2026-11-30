"""
16APSK 误分 PSK 的深入距离分析与特征重要性排序

分析目标：
1. 在数字家族分类器（94维特征空间）中，16APSK 到 PSK 家族的距离 vs 到 APSK 家族的距离
2. 16APSK 误分样本与正确样本在特征空间中的位置差异
3. 针对 16APSK 与 PSK 区分的特征贡献度排序

输出：
  - analysis/16apsk_psk_analysis/
    * distance_analysis.json：距离分析
    * binary_importance.csv：针对 16APSK vs PSK 的特征重要性
    * pca_2d_projection.png： PCA 可视化
    * 16apsk_feature_profile.png：特征分布对比
"""

import os, sys, time, json, csv, warnings
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import defaultdict

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.decomposition import PCA
from sklearn.inspection import permutation_importance

from src.feature_extraction.hoc import extract_hoc_features
from src.feature_extraction.constellation import extract_constellation_features
from src.feature_extraction.spectral import extract_spectral_features
from src.feature_extraction.instantaneous import extract_instantaneous_features
from src.feature_extraction.envelope import extract_envelope_features
from src.feature_extraction.cyclostationary import extract_cyclostationary_features
from src.data_loading.dataset import RadioMLDataset

warnings.filterwarnings('ignore')

DATA_PATH = r"E:\datasets\GOLD_XYZ_OSC.0001_1024.hdf5"
OUTPUT_DIR = os.path.join(project_root, "analysis", "16apsk_psk_analysis")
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

# ─── 特征名称 ───
FEATURE_NAMES = [
    'hoc_C20_real','hoc_C20_imag','hoc_C21_real','hoc_C21_imag',
    'hoc_C40_real','hoc_C40_imag','hoc_C41_real','hoc_C41_imag',
    'hoc_C42_real','hoc_C42_imag','hoc_C60_real','hoc_C60_imag',
    'hoc_C61_real','hoc_C61_imag','hoc_C63_real','hoc_C63_imag',
    'hoc_C80_real','hoc_C80_imag',
    'hoc_absC40_div_absC42','hoc_absC60_div_absC63','hoc_absC40_norm',
    'hoc_absC42_norm','hoc_absC60_norm','hoc_absC63_norm',
] + [f'const_amp_hist_bin{i:02d}' for i in range(20)] \
  + [f'const_phase_hist_bin{i:02d}' for i in range(16)] \
  + ['const_amp_mean','const_amp_var','const_amp_skew','const_amp_kurt',
     'const_circ_mean','const_circ_var'] \
  + ['spec_kurtosis','spec_skewness','spec_entropy','spec_max_pos',
     'spec_symmetry','spec_concentration','spec_bw_3db_ratio',
     'spec_rolloff','spec_psd_mean','spec_peak_mean_ratio'] \
  + ['inst_papr','inst_sigma_aa','inst_amp_skew','inst_amp_kurt',
     'inst_ifreq_mean','inst_ifreq_std','inst_ifreq_skew','inst_ifreq_kurt',
     'inst_sigma_dp','inst_phase_mean'] \
  + ['env_mean','env_std','env_var_norm','env_papr','env_crest',
     'env_skew','env_kurt','cyclo_peak_ratio']

FEATURE_GROUPS = {
    'hoc': (0, 24), 'constellation': (24, 66), 'spectral': (66, 76),
    'instantaneous': (76, 86), 'envelope': (86, 93), 'cyclo': (93, 94),
}
GROUP_NAMES = ['hoc', 'constellation', 'spectral', 'instantaneous', 'envelope', 'cyclo']

def get_group(idx):
    for g in GROUP_NAMES:
        s, e = FEATURE_GROUPS[g]
        if s <= idx < e:
            return g
    return '?'

def family_label(y, types):
    """将调制类型索引映射为家族标签（0-4）"""
    family_to_idx = {f: i for i, f in enumerate(FAMILY_ORDER)}
    fam = np.array([family_to_idx[FAMILY_MAP[types[i]]] for i in y])
    return fam

def extract_all_features(X):
    """提取94维特征"""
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

# ──────────────────────────────────────────────────────────────────
# 1. 加载数据
# ──────────────────────────────────────────────────────────────────
print("=" * 70)
print("  16APSK 误分 PSK 距离分析")
print("=" * 70)

snr_list = list(range(16, 26, 2))
print(f"\n[1/6] 加载数字调制数据 (SNR={snr_list})...")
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
# 2. 提取特征
# ──────────────────────────────────────────────────────────────────
print(f"\n[2/6] 提取94维特征...")
t0 = time.time()
X_feat = extract_all_features(X_all)
print(f"  特征维度: {X_feat.shape[1]}, 耗时: {time.time()-t0:.1f}s")

# ──────────────────────────────────────────────────────────────────
# 3. 训练家族分类器 → 找出误分样本
# ──────────────────────────────────────────────────────────────────
print(f"\n[3/6] 训练数字家族分类器 (5类: ASK/PSK/APSK/QAM/CPM)...")
t0 = time.time()

y_family = family_label(y_all, DIGITAL_TYPES)

# 分层拆分
from sklearn.model_selection import train_test_split
train_idx, test_idx = train_test_split(
    np.arange(len(y_all)), test_size=0.2, random_state=42, stratify=y_family,
)

X_tr, X_te = X_feat[train_idx], X_feat[test_idx]
y_tr, y_te = y_all[train_idx], y_all[test_idx]
y_fam_tr, y_fam_te = y_family[train_idx], y_family[test_idx]

# 标准化
scaler = StandardScaler()
X_tr_s = scaler.fit_transform(X_tr)
X_te_s = scaler.transform(X_te)

# 5类家族 SVM
fam_clf = SVC(kernel='rbf', C=100, gamma='scale', class_weight='balanced',
              random_state=42, cache_size=1000, probability=True)
fam_clf.fit(X_tr_s, y_fam_tr)
fam_pred = fam_clf.predict(X_te_s)
fam_acc = accuracy_score(y_fam_te, fam_pred)
print(f"  家族分类器准确率: {fam_acc:.4f}, 耗时: {time.time()-t0:.1f}s")

# 找出测试集中 16APSK 样本及其家族预测
apsk16_idx_te = np.where(y_te == DIGITAL_TYPES.index('16APSK'))[0]

apsk16_fam_true = y_fam_te[apsk16_idx_te]  # 应该全是 2 (APSK)
apsk16_fam_pred = fam_pred[apsk16_idx_te]

correct_mask = (apsk16_fam_pred == 2)
wrong_mask = ~correct_mask

apsk16_correct = apsk16_idx_te[correct_mask]
apsk16_wrong = apsk16_idx_te[wrong_mask]

n_correct = len(apsk16_correct)
n_wrong = len(apsk16_wrong)
n_total = len(apsk16_idx_te)

print(f"\n  16APSK 测试样本总数: {n_total}")
print(f"    正确分到 APSK: {n_correct} ({n_correct/n_total*100:.1f}%)")
print(f"    误分到其他家族: {n_wrong} ({n_wrong/n_total*100:.1f}%)")

if n_wrong > 0:
    wrong_fam_counts = defaultdict(int)
    for p in apsk16_fam_pred[wrong_mask]:
        wrong_fam_counts[FAMILY_ORDER[p]] += 1
    print(f"    误分分布: {dict(wrong_fam_counts)}")

# ──────────────────────────────────────────────────────────────────
# 4. 距离分析
# ──────────────────────────────────────────────────────────────────
print(f"\n[4/6] 距离分析...")

def compute_center(feats, labels, class_val):
    """计算某个类的特征质心"""
    mask = labels == class_val
    if mask.sum() == 0:
        return None
    return feats[mask].mean(axis=0)

def compute_distances(feats, center):
    """计算到质心的欧氏距离"""
    if center is None:
        return np.array([])
    return np.sqrt(((feats - center) ** 2).sum(axis=1))

# 各种类的索引
psk_types_idx = [DIGITAL_TYPES.index(t) for t in ['BPSK', 'QPSK', '8PSK', '32PSK']]
apsk_types_idx = [DIGITAL_TYPES.index(t) for t in ['32APSK', '64APSK', '128APSK']]

psk_mask_te = np.isin(y_te, psk_types_idx)
apsk_mask_te = np.isin(y_te, apsk_types_idx)

# PSK 和 APSK 的质心（在标准化空间中）
psk_center = compute_center(X_te_s, y_fam_te, FAMILY_ORDER.index('PSK'))
apsk_center = compute_center(X_te_s, y_fam_te, FAMILY_ORDER.index('APSK'))

distance_report = {}

if apsk16_correct.shape[0] > 0:
    d_correct_to_psk = compute_distances(X_te_s[apsk16_correct], psk_center)
    d_correct_to_apsk = compute_distances(X_te_s[apsk16_correct], apsk_center)
    distance_report['correct_to_psk_mean'] = float(d_correct_to_psk.mean())
    distance_report['correct_to_psk_std'] = float(d_correct_to_psk.std())
    distance_report['correct_to_apsk_mean'] = float(d_correct_to_apsk.mean())
    distance_report['correct_to_apsk_std'] = float(d_correct_to_apsk.std())
    dist_ratio_correct = d_correct_to_psk / (d_correct_to_apsk + 1e-15)
    distance_report['correct_dist_ratio_mean'] = float(dist_ratio_correct.mean())
    print(f"\n  正确分到 APSK 的 16APSK ({len(apsk16_correct)} 个):")
    print(f"    到 PSK 质心距离: {d_correct_to_psk.mean():.4f} ± {d_correct_to_psk.std():.4f}")
    print(f"    到 APSK 质心距离: {d_correct_to_apsk.mean():.4f} ± {d_correct_to_apsk.std():.4f}")
    print(f"    距离比 (PSK/APSK): {dist_ratio_correct.mean():.4f}")
else:
    distance_report['correct_to_psk_mean'] = None
    distance_report['correct_to_apsk_mean'] = None

if apsk16_wrong.shape[0] > 0:
    d_wrong_to_psk = compute_distances(X_te_s[apsk16_wrong], psk_center)
    d_wrong_to_apsk = compute_distances(X_te_s[apsk16_wrong], apsk_center)
    distance_report['wrong_to_psk_mean'] = float(d_wrong_to_psk.mean())
    distance_report['wrong_to_psk_std'] = float(d_wrong_to_psk.std())
    distance_report['wrong_to_apsk_mean'] = float(d_wrong_to_apsk.mean())
    distance_report['wrong_to_apsk_std'] = float(d_wrong_to_apsk.std())
    dist_ratio_wrong = d_wrong_to_psk / (d_wrong_to_apsk + 1e-15)
    distance_report['wrong_dist_ratio_mean'] = float(dist_ratio_wrong.mean())
    print(f"\n  误分的 16APSK ({len(apsk16_wrong)} 个):")
    print(f"    到 PSK 质心距离: {d_wrong_to_psk.mean():.4f} ± {d_wrong_to_psk.std():.4f}")
    print(f"    到 APSK 质心距离: {d_wrong_to_apsk.mean():.4f} ± {d_wrong_to_apsk.std():.4f}")
    print(f"    距离比 (PSK/APSK): {dist_ratio_wrong.mean():.4f}")
else:
    distance_report['wrong_to_psk_mean'] = None
    distance_report['wrong_to_apsk_mean'] = None

# 全量 PSK 和 APSK 的类内距离（参考）
psk_samples = X_te_s[psk_mask_te]
apsk_samples = X_te_s[apsk_mask_te]
if psk_samples.shape[0] > 0:
    psk_self_dist = np.sqrt(((psk_samples - psk_center) ** 2).sum(axis=1))
    distance_report['psk_within_class_dist_mean'] = float(psk_self_dist.mean())
    distance_report['psk_within_class_dist_std'] = float(psk_self_dist.std())
    print(f"\n  PSK 类内距离: {psk_self_dist.mean():.4f} ± {psk_self_dist.std():.4f}")

if apsk_samples.shape[0] > 0:
    apsk_self_dist = np.sqrt(((apsk_samples - apsk_center) ** 2).sum(axis=1))
    distance_report['apsk_within_class_dist_mean'] = float(apsk_self_dist.mean())
    distance_report['apsk_within_class_dist_std'] = float(apsk_self_dist.std())
    print(f"  APSK 类内距离 (不含16APSK): {apsk_self_dist.mean():.4f} ± {apsk_self_dist.std():.4f}")

# 16APSK 整体到 PSK 和 APSK 的距离
apsk16_all = X_te_s[apsk16_idx_te]
d_all_to_psk = compute_distances(apsk16_all, psk_center)
d_all_to_apsk = compute_distances(apsk16_all, apsk_center)
distance_report['all_16apsk_to_psk_mean'] = float(d_all_to_psk.mean())
distance_report['all_16apsk_to_apsk_mean'] = float(d_all_to_apsk.mean())

# 决策边界距离分析（SVM decision values）
# 计算每个16APSK样本到 PSK vs APSK 的决策边界距离
print(f"\n  SVM 决策值分析 (PSK vs APSK)...")
# 用 one-vs-one 决策值：PSK(1) vs APSK(2)
# SVC decision_function 返回 (n_samples, n_classes) 的 one-vs-one 投票
dec_values = fam_clf.decision_function(X_te_s[apsk16_idx_te])
# 提取 PSK(1) vs APSK(2) 的决策值 — 需要知道内部索引顺序
# sklearn SVC OVO: 每对 (i,j) 单独分类器，decision_function 列索引按 (0,1),(0,2),...,(1,2),...
# 对于 5类: 列顺序 (0,1),(0,2),(0,3),(0,4),(1,2),(1,3),(1,4),(2,3),(2,4),(3,4)
# PSK=1, APSK=2 → (1,2) 在第 5 列 (0-indexed: 4)
psk_vs_apsk_dec = dec_values[:, 4]  # PSK(+) vs APSK(-) 的决策值
apsk16_dec_correct = psk_vs_apsk_dec[correct_mask]
apsk16_dec_wrong = psk_vs_apsk_dec[wrong_mask]

if len(apsk16_dec_correct) > 0:
    distance_report['correct_psk_vs_apsk_dec_mean'] = float(apsk16_dec_correct.mean())
    print(f"    正确样本 PSK vs APSK 决策值 (正=偏向PSK): {apsk16_dec_correct.mean():+.4f}")

if len(apsk16_dec_wrong) > 0:
    distance_report['wrong_psk_vs_apsk_dec_mean'] = float(apsk16_dec_wrong.mean())
    print(f"    误分样本 PSK vs APSK 决策值 (正=偏向PSK): {apsk16_dec_wrong.mean():+.4f}")

# 保存距离报告
with open(os.path.join(OUTPUT_DIR, 'distance_analysis.json'), 'w') as f:
    json.dump(distance_report, f, ensure_ascii=False, indent=2)

# ──────────────────────────────────────────────────────────────────
# 5. 针对 16APSK vs PSK 的特征贡献度排序
# ──────────────────────────────────────────────────────────────────
print(f"\n[5/6] 特征贡献度排序 (16APSK vs PSK 二元分类)...")
t0 = time.time()

# 构建 16APSK vs PSK 的二元数据集
# 16APSK class index
apsk16_cls = DIGITAL_TYPES.index('16APSK')
psk_clss = [DIGITAL_TYPES.index(t) for t in ['BPSK', 'QPSK', '8PSK', '32PSK']]

# 从全部数据中选取 16APSK + 各 PSK
apsk16_mask = y_all == apsk16_cls
psk_mask = np.isin(y_all, psk_clss)

# 限制数量使二元分类平衡
n_apsk16 = apsk16_mask.sum()
n_psk = psk_mask.sum()
print(f"  16APSK 样本数: {n_apsk16}, PSK 样本数: {n_psk}")

# 提取二元分类数据
X_bin = np.vstack([X_feat[apsk16_mask], X_feat[psk_mask]])
y_bin = np.hstack([np.zeros(n_apsk16, dtype=int), np.ones(n_psk, dtype=int)])

# 拆分训练/测试
X_bin_tr, X_bin_te, y_bin_tr, y_bin_te = train_test_split(
    X_bin, y_bin, test_size=0.2, random_state=42, stratify=y_bin,
)
print(f"  训练集: {X_bin_tr.shape[0]}, 测试集: {X_bin_te.shape[0]}")

# 标准化
scaler_bin = StandardScaler()
X_bin_tr_s = scaler_bin.fit_transform(X_bin_tr)
X_bin_te_s = scaler_bin.transform(X_bin_te)

# 训练二元 SVM
svm_bin = SVC(kernel='rbf', C=100, gamma='scale', class_weight='balanced',
              random_state=42, cache_size=1000)
svm_bin.fit(X_bin_tr_s, y_bin_tr)
bin_acc = accuracy_score(y_bin_te, svm_bin.predict(X_bin_te_s))
print(f"  16APSK vs PSK 二元分类准确率: {bin_acc:.4f}")
print(f"  耗时: {time.time()-t0:.1f}s")

# --- 方法 A: Permutation Importance ---
print(f"\n  计算 Permutation Importance...")
t_perm = time.time()

perm_result = permutation_importance(
    svm_bin, X_bin_te_s, y_bin_te,
    n_repeats=10, random_state=42, n_jobs=-1,
)

perm_imps = perm_result.importances_mean
perm_stds = perm_result.importances_std

print(f"  耗时: {time.time()-t_perm:.1f}s")

# --- 方法 B: Linear SVM 权重 ---
print(f"\n  计算 Linear SVM 权重...")
t_lin = time.time()

from sklearn.svm import LinearSVC
svm_lin = LinearSVC(C=1.0, class_weight='balanced', dual='auto',
                    random_state=42, max_iter=10000)
svm_lin.fit(X_bin_tr_s, y_bin_tr)
lin_acc = accuracy_score(y_bin_te, svm_lin.predict(X_bin_te_s))
print(f"  LinearSVM 准确率: {lin_acc:.4f}")

lin_weights = np.abs(svm_lin.coef_).flatten()
print(f"  耗时: {time.time()-t_lin:.1f}s")

# --- 构建排序结果 ---
results = []
for i, name in enumerate(FEATURE_NAMES):
    results.append({
        'name': name,
        'group': get_group(i),
        'index': i,
        'perm_imp': float(perm_imps[i]),
        'perm_std': float(perm_stds[i]),
        'lin_weight': float(lin_weights[i]),
    })

# 按排列重要性排序
results.sort(key=lambda r: r['perm_imp'], reverse=True)
for rank, r in enumerate(results, 1):
    r['perm_rank'] = rank

# 按线性权重排序
by_lin = sorted(results, key=lambda r: r['lin_weight'], reverse=True)
for rank, r in enumerate(by_lin, 1):
    r['lin_rank'] = rank

# 综合排名
for r in results:
    r['avg_rank'] = (r['perm_rank'] + r['lin_rank']) / 2.0
results.sort(key=lambda r: r['avg_rank'])

print(f"\n  == 16APSK vs PSK Top-15 最重要特征:")
print(f"  {'排名':>4s} | {'特征':<30s} | {'组':<12s} | {'Perm Imp':>10s} | {'Lin W':>10s}")
print("  " + "-"*72)
for r in results[:15]:
    print(f"  {r['avg_rank']:>4.0f} | {r['name']:<30s} | {r['group']:<12s} | {r['perm_imp']:>10.6f} | {r['lin_weight']:>10.6f}")

print(f"\n  == 16APSK vs PSK Bottom-10 (最不重要):")
for r in results[-10:]:
    print(f"  {r['avg_rank']:>4.0f} | {r['name']:<30s} | {r['group']:<12s} | {r['perm_imp']:>10.6f} | {r['lin_weight']:>10.6f}")

# 各组统计
print(f"\n  == 各组特征平均重要性 (16APSK vs PSK):")
group_stats = defaultdict(list)
for r in results:
    group_stats[r['group']].append(r['perm_imp'])
for g in GROUP_NAMES:
    if g in group_stats and group_stats[g]:
        vals = group_stats[g]
        print(f"    [{g:>12s}] 平均={np.mean(vals):.6f}  最大={np.max(vals):.6f}  特征数={len(vals)}")

# 保存 CSV
csv_path = os.path.join(OUTPUT_DIR, 'binary_importance.csv')
with open(csv_path, 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['avg_rank', 'name', 'group', 'index',
                'perm_imp', 'perm_std', 'perm_rank',
                'lin_weight', 'lin_rank', '16apsk_mean', 'psk_mean'])
    # 计算特征的类均值
    X_apsk16 = X_bin_te_s[y_bin_te == 0]
    X_psk = X_bin_te_s[y_bin_te == 1]
    apsk16_means = X_apsk16.mean(axis=0) if X_apsk16.shape[0] > 0 else np.zeros(len(FEATURE_NAMES))
    psk_means = X_psk.mean(axis=0) if X_psk.shape[0] > 0 else np.zeros(len(FEATURE_NAMES))
    for r in results:
        w.writerow([r['avg_rank'], r['name'], r['group'], r['index'],
                    r['perm_imp'], r['perm_std'], r['perm_rank'],
                    r['lin_weight'], r['lin_rank'],
                    apsk16_means[r['index']], psk_means[r['index']]])
print(f"  -> {csv_path}")

# ──────────────────────────────────────────────────────────────────
# 6. 可视化
# ──────────────────────────────────────────────────────────────────
print(f"\n[6/6] 生成可视化...")
t0 = time.time()

# 6a. PCA 投影
pca = PCA(n_components=2)
X_te_pca = pca.fit_transform(X_te_s)

fig, ax = plt.subplots(1, 1, figsize=(10, 8))

# 绘制各家族的轮廓（仅绘制部分点避免太密）
colors = {'PSK': '#2196F3', 'APSK': '#FF9800', 'ASK': '#4CAF50', 'QAM': '#9C27B0', 'CPM': '#F44336'}
markers = {'PSK': 'o', 'APSK': 's', 'ASK': '^', 'QAM': 'D', 'CPM': 'v'}

for fam in FAMILY_ORDER:
    mask = y_fam_te == FAMILY_ORDER.index(fam)
    # 采样不超过200个
    pts = X_te_pca[mask]
    if pts.shape[0] > 200:
        idxs = np.random.RandomState(42).choice(pts.shape[0], 200, replace=False)
        pts = pts[idxs]
    ax.scatter(pts[:, 0], pts[:, 1], c=colors.get(fam, '#999'),
               marker=markers.get(fam, '.'), label=fam, alpha=0.5, s=20, edgecolors='none')

# 高亮 16APSK
apsk16_pts = X_te_pca[apsk16_idx_te]
apsk16_correct_pts = X_te_pca[apsk16_correct]
apsk16_wrong_pts = X_te_pca[apsk16_wrong]

if len(apsk16_correct_pts) > 0:
    ax.scatter(apsk16_correct_pts[:, 0], apsk16_correct_pts[:, 1],
               c='green', marker='*', s=150, label='16APSK→APSK (correct)',
               edgecolors='black', linewidth=1, zorder=5)
if len(apsk16_wrong_pts) > 0:
    ax.scatter(apsk16_wrong_pts[:, 0], apsk16_wrong_pts[:, 1],
               c='red', marker='X', s=200, label='16APSK→PSK (misclass)',
               edgecolors='black', linewidth=1, zorder=5)

ax.set_title(f'Feature Space PCA (Family Acc={fam_acc:.2%})', fontsize=14)
ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})')
ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')
ax.legend(fontsize=10, loc='best')
ax.grid(True, alpha=0.3)

pca_path = os.path.join(OUTPUT_DIR, 'pca_2d_projection.png')
fig.savefig(pca_path, dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"  -> {pca_path}")

# 6b. 特征分布对比图（Top-15 特征的16APSK vs PSK分布）
print(f"  Top-15 特征分布图...")
top15_names = [r['name'] for r in results[:15]]
top15_idxs = [r['index'] for r in results[:15]]

fig, axes = plt.subplots(3, 5, figsize=(20, 12))
axes = axes.flatten()

for i, (idx, name) in enumerate(zip(top15_idxs, top15_names)):
    ax = axes[i]
    apsk16_vals = X_bin_te_s[y_bin_te == 0, idx]
    psk_vals = X_bin_te_s[y_bin_te == 1, idx]

    ax.hist(apsk16_vals, bins=30, alpha=0.7, label='16APSK', color='#FF9800', density=True)
    ax.hist(psk_vals, bins=30, alpha=0.7, label='PSK', color='#2196F3', density=True)
    ax.set_title(name, fontsize=9)
    ax.tick_params(labelsize=7)

axes[-1].axis('off')
axes[-2].axis('off')
fig.suptitle(f'Top-15 特征: 16APSK vs PSK 分布对比 (16APSK→PSK 二元分类器)', fontsize=14)

profile_path = os.path.join(OUTPUT_DIR, 'feature_profile_top15.png')
fig.savefig(profile_path, dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"  -> {profile_path}")

# 6c. 距离分布图
print(f"  距离分布图...")
fig, ax = plt.subplots(figsize=(10, 6))

if apsk16_correct.shape[0] > 0:
    ax.hist(d_correct_to_psk, bins=30, alpha=0.6, label='Correct→PSK center',
            color='#4CAF50', density=True)
    ax.hist(d_correct_to_apsk, bins=30, alpha=0.6, label='Correct→APSK center',
            color='#8BC34A', density=True)
if apsk16_wrong.shape[0] > 0:
    ax.hist(d_wrong_to_psk, bins=30, alpha=0.6, label='Misclass→PSK center',
            color='#F44336', density=True)
    ax.hist(d_wrong_to_apsk, bins=30, alpha=0.6, label='Misclass→APSK center',
            color='#FF7043', density=True)

ax.set_xlabel('Euclidean Distance')
ax.set_ylabel('Density')
ax.set_title('16APSK to Family Centers Distance Distribution')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)

dist_path = os.path.join(OUTPUT_DIR, 'distance_distribution.png')
fig.savefig(dist_path, dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"  -> {dist_path}")

print(f"\n 总耗时: {time.time()-t0:.1f}s")
print(f"✅ 分析完成! 结果保存在: {OUTPUT_DIR}")
