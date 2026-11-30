"""
16APSK 误分率 vs SNR 分析

对不同 SNR 下 16APSK 的家族分类正确率进行统计。
检验误分是否集中在低 SNR，还是全 SNR 范围都存在。
"""

import os, sys, time, json, warnings
import numpy as np

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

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
OUTPUT_DIR = os.path.join(project_root, "analysis", "16apsk_vs_snr")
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

SNR_LIST = list(range(-8, 32, 2))  # -8dB ~ +30dB, 步进 2

def family_label(y):
    family_to_idx = {f: i for i, f in enumerate(FAMILY_ORDER)}
    return np.array([family_to_idx[FAMILY_MAP[DIGITAL_TYPES[i]]] for i in y])

print("=" * 60)
print("  16APSK 误分率 vs SNR 分析")
print("=" * 60)

results = []

for snr in SNR_LIST:
    t0 = time.time()
    print(f"\n  SNR = {snr:+3d} dB ...", end=' ', flush=True)

    dataset = RadioMLDataset(
        data_path=DATA_PATH,
        modulation_types=DIGITAL_TYPES,
        snr_filter=[snr],
        max_samples_per_snr_class=500,
        test_size=0.2,
        val_size=0.0,
        random_state=42,
    )
    X_all, y_all, snrs_all = dataset.load()
    if X_all.shape[0] < 100:
        print(f"样本不足 ({X_all.shape[0]}), 跳过")
        continue

    # 提取94维
    feats = [
        extract_hoc_features(X_all, normalize=True, include_ratios=True),
        extract_constellation_features(X_all, amplitude_bins=20, phase_bins=16),
        extract_spectral_features(X_all, n_fft=256),
        extract_instantaneous_features(X_all),
        extract_envelope_features(X_all),
        extract_cyclostationary_features(X_all),
    ]
    X_feat = np.nan_to_num(np.concatenate(feats, axis=1))

    y_fam = family_label(y_all)

    # 拆分
    train_idx, test_idx = train_test_split(
        np.arange(len(y_all)), test_size=0.2, random_state=42, stratify=y_fam,
    )
    X_tr, X_te = X_feat[train_idx], X_feat[test_idx]
    y_tr, y_te = y_fam[train_idx], y_fam[test_idx]

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    clf = SVC(kernel='rbf', C=100, gamma='scale', class_weight='balanced',
              random_state=42, cache_size=500)
    clf.fit(X_tr_s, y_tr)
    y_pred = clf.predict(X_te_s)

    # 16APSK 评估
    apsk16_idx = DIGITAL_TYPES.index('16APSK')
    apsk16_mask = y_all[test_idx] == apsk16_idx
    apsk16_pred = y_pred[apsk16_mask]
    apsk16_total = apsk16_mask.sum()
    apsk16_correct = int(np.sum(apsk16_pred == FAMILY_ORDER.index('APSK')))

    # 误分去向
    wrong_preds = apsk16_pred[apsk16_pred != FAMILY_ORDER.index('APSK')]
    wrong_to_psk = int(np.sum(wrong_preds == FAMILY_ORDER.index('PSK'))) if len(wrong_preds) > 0 else 0
    wrong_to_other = len(wrong_preds) - wrong_to_psk

    correct_rate = apsk16_correct / apsk16_total if apsk16_total > 0 else 0.0
    psk_rate = wrong_to_psk / apsk16_total if apsk16_total > 0 else 0.0

    row = {
        'snr': snr,
        'apsk16_total': int(apsk16_total),
        'apsk16_correct': apsk16_correct,
        'correct_rate': round(correct_rate, 4),
        'wrong_to_psk': wrong_to_psk,
        'wrong_to_other': wrong_to_other,
        'psk_rate': round(psk_rate, 4),
        'family_acc': round(float(np.mean(y_pred == y_te)), 4),
        'n_total': X_all.shape[0],
    }
    results.append(row)
    print(f"n={apsk16_total}  correct={correct_rate:.2%}  →PSK={psk_rate:.2%}  "
          f"fam_acc={row['family_acc']:.2%}  ({time.time()-t0:.0f}s)")

# 保存 JSON
json_path = os.path.join(OUTPUT_DIR, 'apsk16_vs_snr.json')
with open(json_path, 'w') as f:
    json.dump(results, f, indent=2)
print(f"\n  -> {json_path}")

# 打印总结表
print("\n" + "=" * 70)
print("  SNR  总样本  16APSK数  正确率    →PSK    其他误分  家族准确率")
print("-" * 70)
for r in results:
    print(f"  {r['snr']:+3d}  {r['n_total']:>6d}  {r['apsk16_total']:>5d}    "
          f"{r['correct_rate']:.2%}   {r['psk_rate']:.2%}     "
          f"{r['wrong_to_other']:<5d}  {r['family_acc']:.2%}")

print("=" * 70)
print(f"✅ 完成! 结果保存在: {OUTPUT_DIR}")
