"""只跑 Permutation Importance（复用缓存特征）"""
import os, sys, time, json, warnings
import numpy as np
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score
warnings.filterwarnings('ignore')

CACHE = r"C:\Users\59825\OneDrive\python\modulation_recognition_hoc_svm\results\digital_feature_importance\_features_cache.npz"
OUT = r"C:\Users\59825\OneDrive\python\modulation_recognition_hoc_svm\results\digital_feature_importance"

data = np.load(CACHE)
X_tr, X_te, y_tr, y_te = data['X_train_feat'], data['X_test_feat'], data['y_train'], data['y_test']

scaler = StandardScaler()
X_tr_s = scaler.fit_transform(X_tr)
X_te_s = scaler.transform(X_te)

print("[Permutation Importance] 训练 SVC(RBF, C=100, gamma='scale')...")
t = time.time()
clf = SVC(kernel='rbf', C=100, gamma='scale', class_weight='balanced',
          random_state=42, cache_size=1000)
clf.fit(X_tr_s, y_tr)
base_acc = accuracy_score(y_te, clf.predict(X_te_s))
print(f"  基准: {base_acc:.4f}, 训练耗时: {time.time()-t:.1f}s")

print("  计算 Permutation Importance (n_repeats=5, n_jobs=1)...")
t = time.time()
r = permutation_importance(clf, X_te_s, y_te, n_repeats=5, random_state=42, n_jobs=1)
print(f"  计算耗时: {time.time()-t:.1f}s")

# 特征名称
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

GROUPS = {'hoc':0,'constellation':24,'spectral':66,'instantaneous':76,'envelope':86,'cyclo':93}

def group_of(idx):
    for g, s in sorted(GROUPS.items(), key=lambda x: -x[1]):
        if idx >= s: return g
    return '?'

results = []
for i, name in enumerate(FEATURE_NAMES):
    results.append({
        'feature_name': name, 'feature_group': group_of(i),
        'imp_mean': float(r.importances_mean[i]),
        'imp_std': float(r.importances_std[i]),
    })
results.sort(key=lambda x: x['imp_mean'], reverse=True)
for rank, r in enumerate(results, 1):
    r['rank'] = rank

print("\n=== Top-20 最重要 ===")
for r in results[:20]:
    print(f"  #{r['rank']:>3d} [{r['feature_group']:>12s}] {r['feature_name']:<30s}  {r['imp_mean']:.6f}±{r['imp_std']:.6f}")

print("\n=== Bottom-10 最不重要 (可能的噪声) ===")
for r in results[-10:]:
    print(f"  #{r['rank']:>3d} [{r['feature_group']:>12s}] {r['feature_name']:<30s}  {r['imp_mean']:.6f}±{r['imp_std']:.6f}")

# 保存
combined = {'permutation_results': results}
json_path = os.path.join(OUT, 'permutation_only.json')
with open(json_path, 'w') as f:
    json.dump(combined, f, indent=2)
print(f"\n已保存 -> {json_path}")
print("✅ 完成")
