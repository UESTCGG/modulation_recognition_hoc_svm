"""
误分类 16APSK 分析：振幅/相位 Histogram 对比

比较 16APSK 误分到 PSK 的样本 vs 正确分到 APSK 的样本，
在幅度直方图和相位直方图上的差异。

如果发现：
- 幅度直方图几乎一样 → 环结构没丢
- 相位直方图明显偏向 PSK → 问题在相位域

论文结论：16APSK 误分类并非幅度环结构丢失，而是相位统计特征与 PSK 重叠。
"""

import os, sys, time, warnings, json
import numpy as np

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from src.feature_extraction.hoc import extract_hoc_features
from src.feature_extraction.constellation import extract_constellation_features
from src.feature_extraction.spectral import extract_spectral_features
from src.feature_extraction.instantaneous import extract_instantaneous_features
from src.feature_extraction.envelope import extract_envelope_features
from src.feature_extraction.cyclostationary import extract_cyclostationary_features
from src.data_loading.dataset import RadioMLDataset

warnings.filterwarnings('ignore')

DATA_PATH = r"E:\datasets\GOLD_XYZ_OSC.0001_1024.hdf5"
OUTPUT_DIR = os.path.join(project_root, "analysis", "misclassified_16apsk_analysis")
os.makedirs(OUTPUT_DIR, exist_ok=True)

DIGITAL_TYPES = [
    'OOK', '4ASK', '8ASK', 'BPSK', 'QPSK', '8PSK', '16APSK', '32PSK',
    '32APSK', '64APSK', '128APSK', '16QAM', '32QAM', '64QAM', '128QAM',
    '256QAM', 'GMSK', 'OQPSK',
]

FAMILY_MAP = {
    'OOK': 'ASK', '4ASK': 'ASK', '8ASK': 'ASK',
    'BPSK': 'PSK', 'QPSK': 'PSK', '8PSK': 'PSK', '32PSK': 'PSK',
    '16APSK': 'APSK', '32APSK': 'APSK', '64APSK': 'APSK', '128APSK': 'APSK',
    '16QAM': 'QAM', '32QAM': 'QAM', '64QAM': 'QAM', '128QAM': 'QAM', '256QAM': 'QAM',
    'GMSK': 'CPM', 'OQPSK': 'CPM',
}
FAMILY_ORDER = ['ASK', 'PSK', 'APSK', 'QAM', 'CPM']

snr_list = list(range(16, 26, 2))

# ── 1. 加载数据 ──
print("=" * 60)
print("  误分类 16APSK 分析")
print("=" * 60)

print(f"\n[1/5] 加载数据 (SNR={snr_list})...")
dataset = RadioMLDataset(
    data_path=DATA_PATH,
    modulation_types=DIGITAL_TYPES,
    snr_filter=snr_list,
    max_samples_per_snr_class=200,
    test_size=0.2,
    val_size=0.0,
    random_state=42,
)
X_all, y_all, _ = dataset.load()
print(f"  总样本: {X_all.shape[0]}")

# ── 2. 提取特征 → 家族分类 → 分正确/误分 ──
print(f"\n[2/5] 训练家族分类器...")

family_to_idx = {f: i for i, f in enumerate(FAMILY_ORDER)}
y_family = np.array([family_to_idx[FAMILY_MAP[DIGITAL_TYPES[i]]] for i in y_all])

train_idx, test_idx = train_test_split(
    np.arange(len(y_all)), test_size=0.2, random_state=42, stratify=y_family,
)

# 提取 94 维特征
feats = [
    extract_hoc_features(X_all, normalize=True, include_ratios=True),
    extract_constellation_features(X_all, amplitude_bins=20, phase_bins=16),
    extract_spectral_features(X_all, n_fft=256),
    extract_instantaneous_features(X_all),
    extract_envelope_features(X_all),
    extract_cyclostationary_features(X_all),
]
X_feat = np.nan_to_num(np.concatenate(feats, axis=1))

X_tr, X_te = X_feat[train_idx], X_feat[test_idx]
y_tr, y_te = y_family[train_idx], y_family[test_idx]

scaler = StandardScaler()
X_tr_s = scaler.fit_transform(X_tr)
X_te_s = scaler.transform(X_te)

clf = SVC(kernel='rbf', C=100, gamma='scale', class_weight='balanced',
          random_state=42, cache_size=1000)
clf.fit(X_tr_s, y_tr)
y_pred = clf.predict(X_te_s)

# ── 3. 找出 16APSK 正确/误分样本 ──
apsk16_idx = DIGITAL_TYPES.index('16APSK')
y_mod_te = y_all[test_idx]
apsk16_mask = y_mod_te == apsk16_idx
apsk16_pred = y_pred[apsk16_mask]

correct_mask = (apsk16_pred == family_to_idx['APSK'])
wrong_mask = (apsk16_pred != family_to_idx['APSK'])

apsk16_correct_idx = np.where(apsk16_mask)[0][correct_mask]
apsk16_wrong_idx = np.where(apsk16_mask)[0][wrong_mask]

# 对应的 IQ 数据
X_apsk16 = X_all[test_idx][apsk16_mask]
X_correct = X_apsk16[correct_mask]
X_wrong = X_apsk16[wrong_mask]

# 对应的特征
feat_correct = X_feat[test_idx][apsk16_mask][correct_mask]
feat_wrong = X_feat[test_idx][apsk16_mask][wrong_mask]

print(f"\n  16APSK 测试样本: {apsk16_mask.sum()}")
print(f"    正确 → APSK: {correct_mask.sum()} ({correct_mask.mean()*100:.1f}%)")
print(f"    误分 → PSK: {wrong_mask.sum()} ({wrong_mask.mean()*100:.1f}%)")

# 检查误分去向
wrong_dest = apsk16_pred[wrong_mask]
wrong_fams = [FAMILY_ORDER[p] for p in wrong_dest]
from collections import Counter
print(f"    误分去向分布: {dict(Counter(wrong_fams))}")

# ── 4. 提取 Amplitude Histogram + Phase Histogram ──
print(f"\n[3/5] 提取直方图特征...")

N_AMP_BINS = 20
N_PHASE_BINS = 16

def get_histograms(X):
    """提取 20-bin 幅度直方图 + 16-bin ΔPhase 直方图（原始数值，不标准化）"""
    z = X[:, 0, :] + 1j * X[:, 1, :]
    amplitude = np.abs(z)
    delta_phase = np.angle(z[:, 1:] * np.conj(z[:, :-1]))

    # 归一化幅度
    amp_max = np.max(amplitude, axis=-1, keepdims=True)
    amp_max = np.where(amp_max < 1e-12, 1.0, amp_max)
    amp_norm = amplitude / amp_max

    # 全量点展开
    amp_all = amp_norm.reshape(-1)
    phase_all = delta_phase.reshape(-1)

    amp_hist, _ = np.histogram(amp_all, bins=N_AMP_BINS, range=(0.0, 1.0), density=True)
    phase_hist, _ = np.histogram(phase_all, bins=N_PHASE_BINS, range=(-np.pi, np.pi), density=True)

    return amp_hist, phase_hist

# 整批样本的直方图
amp_correct, phase_correct = get_histograms(X_correct)
amp_wrong, phase_wrong = get_histograms(X_wrong)

# PSK 参考（取同数据集中 PSK 样本）
psk_types_idx = [DIGITAL_TYPES.index(t) for t in ['BPSK', 'QPSK', '8PSK', '32PSK']]
psk_mask = np.isin(y_all[test_idx], psk_types_idx)
X_psk = X_all[test_idx][psk_mask]
if len(X_psk) > 100:
    # 平衡样本数
    np.random.seed(42)
    X_psk = X_psk[np.random.choice(len(X_psk), min(500, len(X_psk)), replace=False)]
amp_psk, phase_psk = get_histograms(X_psk)

amp_bin_edges = np.linspace(0.0, 1.0, N_AMP_BINS + 1)
phase_bin_edges = np.linspace(-np.pi, np.pi, N_PHASE_BINS + 1)
amp_bin_centers = (amp_bin_edges[:-1] + amp_bin_edges[1:]) / 2
phase_bin_centers = (phase_bin_edges[:-1] + phase_bin_edges[1:]) / 2

print(f"  正确样本直方图: {len(X_correct)} 个信号")
print(f"  误分样本直方图: {len(X_wrong)} 个信号")

# ── 5. 量化分析 ──
print(f"\n[4/5] 量化分析...")

# 幅度直方图相似度（余弦相似度 + L2距离）
from sklearn.metrics.pairwise import cosine_similarity
cos_amp_correct_vs_wrong = cosine_similarity(amp_correct.reshape(1, -1), amp_wrong.reshape(1, -1))[0][0]
cos_amp_correct_vs_psk = cosine_similarity(amp_correct.reshape(1, -1), amp_psk.reshape(1, -1))[0][0]
l2_amp_correct_vs_wrong = np.sqrt(np.sum((amp_correct - amp_wrong)**2))
l2_amp_correct_vs_psk = np.sqrt(np.sum((amp_correct - amp_psk)**2))

# 相位直方图相似度
cos_phase_correct_vs_wrong = cosine_similarity(phase_correct.reshape(1, -1), phase_wrong.reshape(1, -1))[0][0]
cos_phase_correct_vs_psk = cosine_similarity(phase_correct.reshape(1, -1), phase_psk.reshape(1, -1))[0][0]
l2_phase_correct_vs_wrong = np.sqrt(np.sum((phase_correct - phase_wrong)**2))
l2_phase_correct_vs_psk = np.sqrt(np.sum((phase_correct - phase_psk)**2))

print(f"\n  == 幅度直方图相似度 ==")
print(f"    正确 vs 误分:  cos={cos_amp_correct_vs_wrong:.4f}  L2={l2_amp_correct_vs_wrong:.4f}")
print(f"    正确 vs PSK:   cos={cos_amp_correct_vs_psk:.4f}  L2={l2_amp_correct_vs_psk:.4f}")

print(f"\n  == 相位直方图 (ΔPhase) 相似度 ==")
print(f"    正确 vs 误分:  cos={cos_phase_correct_vs_wrong:.4f}  L2={l2_phase_correct_vs_wrong:.4f}")
print(f"    正确 vs PSK:   cos={cos_phase_correct_vs_psk:.4f}  L2={l2_phase_correct_vs_psk:.4f}")

# 保存量化结果
quant = {
    'n_correct': int(correct_mask.sum()),
    'n_wrong': int(wrong_mask.sum()),
    'amp_hist_similarity': {
        'correct_vs_wrong_cos': float(cos_amp_correct_vs_wrong),
        'correct_vs_wrong_l2': float(l2_amp_correct_vs_wrong),
        'correct_vs_psk_cos': float(cos_amp_correct_vs_psk),
        'correct_vs_psk_l2': float(l2_amp_correct_vs_psk),
    },
    'phase_hist_similarity': {
        'correct_vs_wrong_cos': float(cos_phase_correct_vs_wrong),
        'correct_vs_wrong_l2': float(l2_phase_correct_vs_wrong),
        'correct_vs_psk_cos': float(cos_phase_correct_vs_psk),
        'correct_vs_psk_l2': float(l2_phase_correct_vs_psk),
    },
}
json_path = os.path.join(OUTPUT_DIR, 'misclassification_analysis.json')
with open(json_path, 'w') as f:
    json.dump(quant, f, indent=2)
print(f"\n  -> {json_path}")

# ── 6. 绘图 ──
print(f"\n[5/5] 绘图...")

# 6a. 幅度直方图对比
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 幅度
ax = axes[0]
ax.bar(amp_bin_centers - 0.01, amp_correct, width=0.02, alpha=0.7,
       label=f'Correct→APSK (n={correct_mask.sum()})', color='#FF9800')
ax.bar(amp_bin_centers + 0.01, amp_wrong, width=0.02, alpha=0.6,
       label=f'Misclass→PSK (n={wrong_mask.sum()})', color='#F44336')
ax.bar(amp_bin_centers, amp_psk, width=0.015, alpha=0.4,
       label='PSK (avg)', color='#2196F3')
ax.set_xlabel('Normalized Amplitude', fontsize=11)
ax.set_ylabel('Density', fontsize=11)
ax.set_title('Amplitude Histogram (20 bins)', fontsize=13)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.2)

# 相位
ax = axes[1]
ax.bar(phase_bin_centers - 0.1, phase_correct, width=0.2, alpha=0.7,
       label=f'Correct→APSK (n={correct_mask.sum()})', color='#FF9800')
ax.bar(phase_bin_centers + 0.1, phase_wrong, width=0.2, alpha=0.6,
       label=f'Misclass→PSK (n={wrong_mask.sum()})', color='#F44336')
ax.bar(phase_bin_centers, phase_psk, width=0.15, alpha=0.4,
       label='PSK (avg)', color='#2196F3')
ax.set_xlabel('ΔPhase (rad)', fontsize=11)
ax.set_ylabel('Density', fontsize=11)
ax.set_title('ΔPhase Histogram (16 bins)', fontsize=13)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.2)

plt.suptitle('16APSK: Correct vs Misclassified — Amplitude & Phase Histogram (SNR 16-24dB)',
             fontsize=14, y=1.02)
plt.tight_layout()

hist_path = os.path.join(OUTPUT_DIR, 'histogram_comparison.png')
fig.savefig(hist_path, dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"  -> {hist_path}")

# 6b. 差异图（误分 − 正确）
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

# 幅度差异
ax = axes[0]
diff_amp = amp_wrong - amp_correct
colors_amp = ['#F44336' if v < 0 else '#4CAF50' for v in diff_amp]
ax.bar(amp_bin_centers, diff_amp, width=0.035, color=colors_amp, alpha=0.8)
ax.axhline(y=0, color='gray', linewidth=0.5)
ax.set_xlabel('Normalized Amplitude', fontsize=11)
ax.set_ylabel('Density Difference (Misclass − Correct)', fontsize=11)
ax.set_title(f'Amplitude Histogram Difference\nCos={cos_amp_correct_vs_wrong:.3f}, L2={l2_amp_correct_vs_wrong:.3f}',
             fontsize=12)
ax.grid(True, alpha=0.2)

# 相位差异
ax = axes[1]
diff_phase = phase_wrong - phase_correct
colors_phase = ['#F44336' if v < 0 else '#4CAF50' for v in diff_phase]
ax.bar(phase_bin_centers, diff_phase, width=0.3, color=colors_phase, alpha=0.8)
ax.axhline(y=0, color='gray', linewidth=0.5)
ax.set_xlabel('ΔPhase (rad)', fontsize=11)
ax.set_ylabel('Density Difference (Misclass − Correct)', fontsize=11)
ax.set_title(f'ΔPhase Histogram Difference\nCos={cos_phase_correct_vs_wrong:.3f}, L2={l2_phase_correct_vs_wrong:.3f}',
             fontsize=12)
ax.grid(True, alpha=0.2)

plt.suptitle('Misclassified − Correct 16APSK: Difference Profile (SNR 16-24dB)',
             fontsize=14, y=1.02)
plt.tight_layout()

diff_path = os.path.join(OUTPUT_DIR, 'histogram_difference.png')
fig.savefig(diff_path, dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"  -> {diff_path}")

# 6c. 关键 bin 可视化（对比正确/误分/PSK 在 bin06 和 bin03 上的分布）
# 从标准化特征中直接取相位 bin06 和幅度 bin03 的分布
feat_correct_s = scaler.transform(X_feat[test_idx][apsk16_mask][correct_mask])
feat_wrong_s = scaler.transform(X_feat[test_idx][apsk16_mask][wrong_mask])

# 参数已知：相位 bin06 在特征索引 50，幅度 bin03 在特征索引 27
phase_bin06_idx = 50  # const_amp_hist_bin00..19 (24) + const_phase_hist_bin00..15 (20..35 offset for 24-hoc) = actually 24 hoc + 20 amp = 44, so phase starts at 44, bin06 = 44+6 = 50
amp_bin03_idx = 27   # 24 hoc + 3 = 27

# 也取 PSK 样本的特征
psk_mask_te = np.isin(y_mod_te, psk_types_idx)
feat_psk_s = scaler.transform(X_feat[test_idx][psk_mask_te])

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Phase bin06
ax = axes[0]
data_groups = [
    (feat_correct_s[:, phase_bin06_idx], 'Correct→APSK', '#FF9800', 0.7),
    (feat_wrong_s[:, phase_bin06_idx], 'Misclass→PSK', '#F44336', 0.7),
    (feat_psk_s[:, phase_bin06_idx], 'PSK', '#2196F3', 0.5),
]
for data, label, color, alpha in data_groups:
    ax.hist(data, bins=20, alpha=alpha, color=color, label=label, density=True)
ax.set_xlabel(f'const_phase_hist_bin06 (standardized)', fontsize=11)
ax.set_ylabel('Density', fontsize=11)
ax.set_title('Phase Bin06 (Top-1 Feature)', fontsize=12)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.2)

# Amplitude bin03
ax = axes[1]
data_groups = [
    (feat_correct_s[:, amp_bin03_idx], 'Correct→APSK', '#FF9800', 0.7),
    (feat_wrong_s[:, amp_bin03_idx], 'Misclass→PSK', '#F44336', 0.7),
    (feat_psk_s[:, amp_bin03_idx], 'PSK', '#2196F3', 0.5),
]
for data, label, color, alpha in data_groups:
    ax.hist(data, bins=20, alpha=alpha, color=color, label=label, density=True)
ax.set_xlabel(f'const_amp_hist_bin03 (standardized)', fontsize=11)
ax.set_ylabel('Density', fontsize=11)
ax.set_title('Amplitude Bin03 (Top-2 Feature)', fontsize=12)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.2)

plt.suptitle('Top Features Distribution: Correct vs Misclassified 16APSK vs PSK',
             fontsize=14, y=1.02)
plt.tight_layout()

top_feat_path = os.path.join(OUTPUT_DIR, 'top_features_distribution.png')
fig.savefig(top_feat_path, dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"  -> {top_feat_path}")

# ── 结论 ──
print(f"\n{'='*70}")
print(f"  结论:")
print(f"  {'':>4s}幅度直方图: 正确 vs 误分 cos={cos_amp_correct_vs_wrong:.4f}")
print(f"  {'':>4s}相位直方图: 正确 vs 误分 cos={cos_phase_correct_vs_wrong:.4f}")
print(f"  {'':>4s}幅度直方图: 正确 vs PSK  cos={cos_amp_correct_vs_psk:.4f}")
print(f"  {'':>4s}相位直方图: 正确 vs PSK  cos={cos_phase_correct_vs_psk:.4f}")
print()
if cos_amp_correct_vs_wrong > cos_phase_correct_vs_wrong:
    print(f"  结论: 误分样本幅度直方图更接近正确样本，但相位直方图发生偏移 → 问题在相位域")
else:
    print(f"  结论: 相位直方图偏移更大 → 确认问题在相位域")
print(f"{'='*70}")

print(f"\n✅ 完成! 结果保存在: {OUTPUT_DIR}")
