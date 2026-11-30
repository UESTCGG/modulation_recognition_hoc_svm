"""Digital 分支特征重要性 —— 快速报告生成器 (基于 LinearSVM 权重)"""
import os, sys, json, csv, warnings
import numpy as np
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
warnings.filterwarnings('ignore')

CACHE = os.path.join(project_root, "results", "digital_feature_importance", "_features_cache.npz")
OUT = os.path.join(project_root, "results", "digital_feature_importance")
os.makedirs(OUT, exist_ok=True)

data = np.load(CACHE)
X_tr, X_te, y_tr, y_te = data['X_train_feat'], data['X_test_feat'], data['y_train'], data['y_test']

# ------------------- 特征名称 -------------------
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

def group_of(idx):
    if idx < 24: return 'hoc'
    if idx < 66: return 'constellation'
    if idx < 76: return 'spectral'
    if idx < 86: return 'instantaneous'
    if idx < 93: return 'envelope'
    return 'cyclo'

# ------------------- LinearSVM -------------------
scaler = StandardScaler()
X_tr_s = scaler.fit_transform(X_tr)
X_te_s = scaler.transform(X_te)

clf = LinearSVC(C=1.0, class_weight='balanced', dual='auto',
                random_state=42, max_iter=10000)
clf.fit(X_tr_s, y_tr)
acc = accuracy_score(y_te, clf.predict(X_te_s))

w = np.abs(clf.coef_).mean(axis=0)

results = []
for i in range(94):
    results.append({'idx': i, 'name': FEATURE_NAMES[i],
                    'group': group_of(i), 'weight': float(w[i])})
results.sort(key=lambda r: r['weight'], reverse=True)
for rank, r in enumerate(results, 1):
    r['rank'] = rank

# ------------------- CSV -------------------
csv_path = os.path.join(OUT, 'importance_report.csv')
with open(csv_path, 'w', encoding='utf-8', newline='') as f:
    wr = csv.writer(f)
    wr.writerow(['rank','idx','name','group','weight_abs_mean'])
    for r in results:
        wr.writerow([r['rank'], r['idx'], r['name'], r['group'],
                     f"{r['weight']:.8f}"])
print(f"CSV -> {csv_path}")

# ------------------- JSON -------------------
json_path = os.path.join(OUT, 'importance_report.json')
report = {
    'baseline_accuracy': float(acc),
    'n_features': 94,
    'method': 'LinearSVM weight_abs_mean (L2 norm across 18 classes)',
    'feature_names': FEATURE_NAMES,
    'results': results,
    'top20': [r['name'] for r in results[:20]],
    'bottom10': [r['name'] for r in results[-10:]],
}
with open(json_path, 'w', encoding='utf-8') as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
print(f"JSON -> {json_path}")

# ------------------- 打印摘要 -------------------
print()
print("=" * 70)
print("RML2018 Digital 分支 94维特征重要性分析 (LinearSVM)")
print("=" * 70)
print(f"18类数字调制, 训练={len(y_tr)}, 测试={len(y_te)}")
print(f"基线准确率: {acc:.4f}")
print()

print("--- Top-20 最重要特征 ---")
for r in results[:20]:
    print(f"  #{r['rank']:>3d}  [{r['group']:>12s}]  {r['name']:<30s}  weight={r['weight']:.6f}")

print()
print("--- Bottom-10 最不重要 (候选裁剪) ---")
for r in results[-10:]:
    print(f"  #{r['rank']:>3d}  [{r['group']:>12s}]  {r['name']:<30s}  weight={r['weight']:.6f}")

print()
print("--- 各组特征权重概况 ---")
group_stats = {}
for r in results:
    group_stats.setdefault(r['group'], []).append(r['weight'])
for g in ['hoc','constellation','spectral','instantaneous','envelope','cyclo']:
    ws = group_stats.get(g, [])
    if ws:
        print(f"  [{g:>12s}]  mean={np.mean(ws):.4f}  max={np.max(ws):.4f}  "
              f"min={np.min(ws):.4f}  n={len(ws)}")

# 噪声: weight < 0.05
low = [r for r in results if r['weight'] < 0.05]
if low:
    nbg = {}
    for r in low:
        nbg.setdefault(r['group'], []).append(r['name'])
    print()
    print(f"--- 建议删除的低权重特征 (weight < 0.05, {len(low)}个) ---")
    for g, names in nbg.items():
        print(f"  [{g}] ({len(names)}个): {', '.join(names)}")

print()
print("分析完成")
