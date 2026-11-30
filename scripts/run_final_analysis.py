"""手动计算 Permutation Importance + 合并线性权重结果"""
import os, sys, time, json, warnings
import numpy as np
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)
from sklearn.svm import SVC, LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
warnings.filterwarnings('ignore')

CACHE = os.path.join(project_root, "results", "digital_feature_importance", "_features_cache.npz")
OUT = os.path.join(project_root, "results", "digital_feature_importance")

data = np.load(CACHE)
X_tr, X_te, y_tr, y_te = data['X_train_feat'], data['X_test_feat'], data['y_train'], data['y_test']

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

GROUPS_ORDER = ['hoc','constellation','spectral','instantaneous','envelope','cyclo']
GROUP_STARTS = {'hoc':0,'constellation':24,'spectral':66,'instantaneous':76,'envelope':86,'cyclo':93}
def group_of(idx):
    for g in reversed(GROUPS_ORDER):
        if idx >= GROUP_STARTS[g]: return g
    return '?'

# ======== 1. LinearSVM 权重分析 ========
print("="*60)
print("1. LinearSVM 权重分析")
print("="*60)
t0 = time.time()
scaler = StandardScaler()
X_tr_s = scaler.fit_transform(X_tr)
X_te_s = scaler.transform(X_te)

clf_lin = LinearSVC(C=1.0, class_weight='balanced', dual='auto',
                    random_state=42, max_iter=10000)
clf_lin.fit(X_tr_s, y_tr)
acc_lin = accuracy_score(y_te, clf_lin.predict(X_te_s))
print(f"  准确率: {acc_lin:.4f}, 耗时: {time.time()-t0:.1f}s")

w_abs = np.abs(clf_lin.coef_).mean(axis=0)
lin_results = []
for i, (name, w) in enumerate(zip(FEATURE_NAMES, w_abs)):
    lin_results.append({'rank':0, 'name':name, 'group':group_of(i),
                        'weight':float(w), 'method':'linear'})
lin_results.sort(key=lambda r: r['weight'], reverse=True)
for rank, r in enumerate(lin_results, 1):
    r['rank'] = rank

# ======== 2. 手动 Permutation Importance ========
print("\n"+"="*60)
print("2. 手动 Permutation Importance (n_repeats=3)")
print("="*60)
t0 = time.time()

# 用小批次训练（加速预测）
clf_rbf = SVC(kernel='rbf', C=100, gamma='scale', class_weight='balanced',
              random_state=42, cache_size=1000)
clf_rbf.fit(X_tr_s, y_tr)
base_acc = accuracy_score(y_te, clf_rbf.predict(X_te_s))
print(f"  基准准确率: {base_acc:.4f}")
print(f"  SVM训练耗时: {time.time()-t0:.1f}s")

n_features = X_te_s.shape[1]
n_repeats = 3
perm_imps = np.zeros((n_features, n_repeats))

t_start = time.time()
for i in range(n_features):
    X_perm = X_te_s.copy()
    for rep in range(n_repeats):
        np.random.seed(42 + rep)
        X_perm[:, i] = np.random.permutation(X_te_s[:, i])
        perm_imps[i, rep] = base_acc - accuracy_score(y_te, clf_rbf.predict(X_perm))
        X_perm[:, i] = X_te_s[:, i]  # restore

    if (i+1) % 20 == 0 or i == 0:
        elapsed = time.time() - t_start
        eta = elapsed / (i+1) * (n_features - i - 1)
        print(f"  [{i+1:>2d}/{n_features}] 耗时={elapsed:.0f}s, 预计剩余={eta:.0f}s")

print(f"  总耗时: {time.time()-t_start:.1f}s")

perm_results = []
for i, name in enumerate(FEATURE_NAMES):
    perm_results.append({'rank':0, 'name':name, 'group':group_of(i),
                         'imp_mean':float(perm_imps[i].mean()),
                         'imp_std':float(perm_imps[i].std()),
                         'method':'permutation'})
perm_results.sort(key=lambda r: r['imp_mean'], reverse=True)
for rank, r in enumerate(perm_results, 1):
    r['rank'] = rank

# ======== 3. 合并排名 ========
print("\n"+"="*60)
print("3. 综合分析")
print("="*60)

consensus = []
for name in FEATURE_NAMES:
    lr = next(r for r in lin_results if r['name']==name)
    pr = next(r for r in perm_results if r['name']==name)
    avg_rank = (lr['rank'] + pr['rank']) / 2.0
    consensus.append({
        'name': name, 'group': group_of(FEATURE_NAMES.index(name)),
        'linear_rank': lr['rank'], 'linear_weight': lr['weight'],
        'perm_rank': pr['rank'], 'perm_imp': pr['imp_mean'],
        'avg_rank': avg_rank,
    })
consensus.sort(key=lambda r: r['avg_rank'])

# 一致性：两种方法都排最后的特征
lin_bottom = {r['name'] for r in lin_results[-15:]}
perm_bottom = {r['name'] for r in perm_results[-15:]}
noise_candidates = lin_bottom & perm_bottom

print(f"\n📈 Top-20 最重要的特征:")
for c in consensus[:20]:
    print(f"  [{c['group']:>12s}] {c['name']:<30s}  avg_rank={c['avg_rank']:.1f}  "
          f"(lin_w={c['linear_weight']:.4f}, perm_imp={c['perm_imp']:.6f})")

print(f"\n🗑️  两种方法一致认为最不重要的特征（候选删除）:")
for c in consensus:
    if c['name'] in noise_candidates:
        print(f"  [{c['group']:>12s}] {c['name']:<30s}  "
              f"lin_rank={c['linear_rank']}, perm_rank={c['perm_rank']}")

# 各组统计
print(f"\n📊 各组特征平均排名:")
group_stats = {}
for c in consensus:
    g = c['group']
    if g not in group_stats: group_stats[g] = []
    group_stats[g].append(c['avg_rank'])
for g in GROUPS_ORDER:
    if g in group_stats and group_stats[g]:
        ranks = group_stats[g]
        print(f"  [{g:>12s}] 平均排名={np.mean(ranks):.1f}  "
              f"中位数={np.median(ranks):.1f}  特征数={len(ranks)}")

# ======== 保存 ========
print(f"\n💾 保存结果...")
report = {
    'baseline_accuracy': base_acc,
    'linear_svm_accuracy': acc_lin,
    'n_features': n_features,
    'methods': {
        'linear_weight': lin_results,
        'permutation': perm_results,
    },
    'consensus': {
        'top20_names': [c['name'] for c in consensus[:20]],
        'noise_candidates': sorted(noise_candidates),
    }
}
json_path = os.path.join(OUT, 'importance_report.json')
with open(json_path, 'w', encoding='utf-8') as f:
    json.dump(report, f, ensure_ascii=False, indent=2)

# CSV
csv_path = os.path.join(OUT, 'importance_report.csv')
import csv
with open(csv_path, 'w', encoding='utf-8', newline='') as f:
    w = csv.writer(f)
    w.writerow(['rank','name','group','linear_weight','linear_rank','perm_imp','perm_rank','avg_rank'])
    for c in consensus:
        w.writerow([c['avg_rank'], c['name'], c['group'],
                    c['linear_weight'], c['linear_rank'],
                    c['perm_imp'], c['perm_rank'], c['avg_rank']])

print(f"  -> {json_path}")
print(f"  -> {csv_path}")

noise_groups = {}
for name in noise_candidates:
    g = group_of(FEATURE_NAMES.index(name))
    noise_groups[g] = noise_groups.get(g, 0) + 1

print(f"\n💡 建议:")
if noise_groups:
    for g, cnt in noise_groups.items():
        print(f"  考虑从数字分支移除 {g} 组中 {cnt} 个特征")
    other_noise = sum(c for g,c in noise_groups.items()) - max(noise_groups.values())
    if noise_groups:
        worst_group = max(noise_groups, key=noise_groups.get)
        print(f"  最严重的: {worst_group} 组 ({noise_groups[worst_group]} 个噪声特征)")
else:
    print("  没有强烈建议删除的特征")

print("\n✅ 分析完成!")
