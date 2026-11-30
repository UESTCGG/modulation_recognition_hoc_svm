# ============================================================
# Digital 分支特征重要性 —— 快速分析版
# 先提取并缓存特征，然后做三种快速分析
# ============================================================
# 用法: python scripts/analyze_fast.py
# ============================================================

import os, sys, time, json, warnings
import numpy as np

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from src.feature_extraction.hoc import extract_hoc_features
from src.feature_extraction.constellation import extract_constellation_features
from src.feature_extraction.spectral import extract_spectral_features
from src.feature_extraction.instantaneous import extract_instantaneous_features
from src.feature_extraction.envelope import extract_envelope_features
from src.feature_extraction.cyclostationary import extract_cyclostationary_features
from src.data_loading.dataset import RadioMLDataset
from sklearn.svm import SVC, LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings('ignore')
DATA_PATH = r"E:\datasets\GOLD_XYZ_OSC.0001_1024.hdf5"
OUTPUT_DIR = os.path.join(project_root, "results", "digital_feature_importance")
os.makedirs(OUTPUT_DIR, exist_ok=True)

DIGITAL_TYPES = [
    'OOK', '4ASK', '8ASK', 'BPSK', 'QPSK', '8PSK',
    '16APSK', '32PSK', '32APSK', '64APSK', '128APSK',
    '16QAM', '32QAM', '64QAM', '128QAM', '256QAM',
    'GMSK', 'OQPSK',
]

# ===== 特征名称 =====
def build_feature_names():
    names = []
    hoc_keys = ['C20','C21','C40','C41','C42','C60','C61','C63','C80']
    for k in hoc_keys:
        names.append(f'hoc_{k}_real')
        names.append(f'hoc_{k}_imag')
    for n in ['absC40_div_absC42', 'absC60_div_absC63', 'absC40_norm',
              'absC42_norm', 'absC60_norm', 'absC63_norm']:
        names.append(f'hoc_{n}')
    for i in range(20):
        names.append(f'const_amp_hist_bin{i:02d}')
    for i in range(16):
        names.append(f'const_phase_hist_bin{i:02d}')
    names.extend(['const_amp_mean','const_amp_var','const_amp_skew','const_amp_kurt',
                  'const_circ_mean','const_circ_var'])
    names.extend(['spec_kurtosis','spec_skewness','spec_entropy','spec_max_pos',
                  'spec_symmetry','spec_concentration','spec_bw_3db_ratio',
                  'spec_rolloff','spec_psd_mean','spec_peak_mean_ratio'])
    names.extend(['inst_papr','inst_sigma_aa','inst_amp_skew','inst_amp_kurt',
                  'inst_ifreq_mean','inst_ifreq_std','inst_ifreq_skew','inst_ifreq_kurt',
                  'inst_sigma_dp','inst_phase_mean'])
    names.extend(['env_mean','env_std','env_var_norm','env_papr','env_crest',
                  'env_skew','env_kurt'])
    names.append('cyclo_peak_ratio')
    return names

FEATURE_NAMES = build_feature_names()
FEATURE_GROUPS = {
    'hoc': (0,24), 'constellation': (24,66), 'spectral': (66,76),
    'instantaneous': (76,86), 'envelope': (86,93), 'cyclo': (93,94),
}

def group_of(idx):
    for g,(s,e) in FEATURE_GROUPS.items():
        if s <= idx < e:
            return g
    return '?'

# ===== 数据加载 + 特征提取 =====
CACHE_PATH = os.path.join(OUTPUT_DIR, '_features_cache.npz')

def load_and_extract(force=False):
    if not force and os.path.exists(CACHE_PATH):
        print("[缓存] 加载缓存特征...")
        data = np.load(CACHE_PATH)
        return (data['X_train_feat'], data['X_test_feat'],
                data['y_train'], data['y_test'])

    print("[阶段 1] 加载数据...")
    dataset = RadioMLDataset(
        data_path=DATA_PATH,
        modulation_types=DIGITAL_TYPES,
        snr_filter=list(range(16, 26, 2)),
        max_samples_per_snr_class=200,
        test_size=0.2, val_size=0.0, random_state=42,
    )
    X_all, y_all, _ = dataset.load()
    train_idx, test_idx = train_test_split(
        np.arange(len(y_all)), test_size=0.2, random_state=42, stratify=y_all,
    )
    X_train, X_test = X_all[train_idx], X_all[test_idx]
    y_train, y_test = y_all[train_idx], y_all[test_idx]
    print(f"  训练={len(X_train)}, 测试={len(X_test)}")

    print("[阶段 2] 提取 94 维特征...")
    def _extract(X):
        return np.concatenate([
            extract_hoc_features(X, True, True),
            extract_constellation_features(X, 20, 16),
            extract_spectral_features(X, 256),
            extract_instantaneous_features(X),
            extract_envelope_features(X),
            extract_cyclostationary_features(X),
        ], axis=1)

    X_train_feat = _extract(X_train)
    X_test_feat = _extract(X_test)
    X_train_feat = np.nan_to_num(X_train_feat, nan=0, posinf=0, neginf=0)
    X_test_feat = np.nan_to_num(X_test_feat, nan=0, posinf=0, neginf=0)
    print(f"  特征维度: {X_train_feat.shape[1]}")

    np.savez(CACHE_PATH, X_train_feat=X_train_feat, X_test_feat=X_test_feat,
             y_train=y_train, y_test=y_test)
    print(f"[缓存] 已保存 -> {CACHE_PATH}")
    return X_train_feat, X_test_feat, y_train, y_test


# ===== 方法1: 线性SVM权重分析 =====
def method_linear_weights(X_train, y_train, X_test, y_test):
    print("\n" + "="*60)
    print("方法1: LinearSVM 权重分析 (L2正则化 + 类别权重)")
    print("="*60)
    t0 = time.time()

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train)

    # 一对多，看每个类别的权重绝对值
    clf = LinearSVC(C=1.0, class_weight='balanced', dual='auto',
                    random_state=42, max_iter=10000)
    clf.fit(X_tr, y_train)

    X_te = scaler.transform(X_test)
    acc = accuracy_score(y_test, clf.predict(X_te))
    print(f"  线性SVM准确率: {acc:.4f}")

    # 权重绝对值按特征取平均（跨类别）
    w_abs = np.abs(clf.coef_).mean(axis=0)  # (n_features,)
    results = []
    for i, (name, w) in enumerate(zip(FEATURE_NAMES, w_abs)):
        results.append({
            'feature_name': name, 'feature_group': group_of(i),
            'weight_abs_mean': float(w), 'method': 'linear_weight',
        })
    results.sort(key=lambda r: r['weight_abs_mean'], reverse=True)
    for rank, r in enumerate(results, 1):
        r['rank'] = rank

    print("  Top-10 重要特征:")
    for r in results[:10]:
        print(f"    #{r['rank']:>3d} [{r['feature_group']:>12s}] {r['feature_name']:<30s}  w={r['weight_abs_mean']:.6f}")
    print("  Bottom-10 最不重要:")
    for r in results[-10:]:
        print(f"    #{r['rank']:>3d} [{r['feature_group']:>12s}] {r['feature_name']:<30s}  w={r['weight_abs_mean']:.6f}")

    print(f"  耗时: {time.time()-t0:.1f}s")
    return results


# ===== 方法2: 单特征消融 =====
def method_ablation(X_train, y_train, X_test, y_test):
    print("\n" + "="*60)
    print("方法2: 单特征消融 (One-At-A-Time Ablation)")
    print("="*60)
    t0 = time.time()
    nf = X_train.shape[1]

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train)
    X_te = scaler.transform(X_test)

    # 基准
    base_clf = SVC(kernel='rbf', C=100, gamma='scale', class_weight='balanced',
                   random_state=42, cache_size=1000)
    base_clf.fit(X_tr, y_train)
    base_acc = accuracy_score(y_test, base_clf.predict(X_te))
    print(f"  基准准确率 (94维): {base_acc:.4f}")

    results = []
    for i in range(nf):
        if i % 10 == 9:
            print(f"  [进度] {i+1}/{nf}...")
        mask = np.ones(nf, dtype=bool)
        mask[i] = False
        s2 = StandardScaler()
        X_tr2 = s2.fit_transform(X_tr[:, mask])
        X_te2 = s2.transform(X_te[:, mask])
        clf = SVC(kernel='rbf', C=100, gamma='scale', class_weight='balanced',
                  random_state=42, cache_size=500)
        clf.fit(X_tr2, y_train)
        acc = accuracy_score(y_test, clf.predict(X_te2))
        drop = base_acc - acc
        results.append({
            'rank': 0,
            'feature_name': FEATURE_NAMES[i],
            'feature_group': group_of(i),
            'feature_index': i,
            'acc_drop': float(drop),
            'acc_without': float(acc),
            'is_noise': drop < -0.001,
            'method': 'ablation',
        })

    results.sort(key=lambda r: r['acc_drop'], reverse=True)
    for rank, r in enumerate(results, 1):
        r['rank'] = rank

    noise = [r for r in results if r['is_noise']]
    print(f"\n  Top-10 重要 (去掉后下降最多):")
    for r in results[:10]:
        print(f"    #{r['rank']:>3d} [{r['feature_group']:>12s}] {r['feature_name']:<30s}  ↓{r['acc_drop']:.4f}")
    print(f"\n  噪声特征 (去掉后准确率↑, ↓<0): {len(noise)} 个:")
    for r in noise:
        print(f"    [{r['feature_group']:>12s}] {r['feature_name']:<30s}  ↑{-r['acc_drop']:.4f}")

    print(f"\n  耗时: {time.time()-t0:.1f}s")
    return results


# ===== 方法3: Randomized Permutation Importance =====
def method_permutation_importance(X_train, y_train, X_test, y_test):
    print("\n" + "="*60)
    print("方法3: Permutation Importance (n_repeats=5)")
    print("="*60)
    from sklearn.inspection import permutation_importance
    t0 = time.time()

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train)
    X_te = scaler.transform(X_test)
    clf = SVC(kernel='rbf', C=100, gamma='scale', class_weight='balanced',
              random_state=42, cache_size=1000)
    clf.fit(X_tr, y_train)
    base_acc = accuracy_score(y_test, clf.predict(X_te))
    print(f"  基准准确率: {base_acc:.4f}")
    print(f"  计算 Permutation Importance (n_repeats=5, n_jobs=2)...")

    r = permutation_importance(clf, X_te, y_test, n_repeats=5,
                               random_state=42, n_jobs=2)
    results = []
    for i, name in enumerate(FEATURE_NAMES):
        results.append({
            'feature_name': name, 'feature_group': group_of(i),
            'imp_mean': float(r.importances_mean[i]),
            'imp_std': float(r.importances_std[i]),
            'method': 'permutation',
        })
    results.sort(key=lambda r: r['imp_mean'], reverse=True)
    for rank, r in enumerate(results, 1):
        r['rank'] = rank

    print("  Top-10:")
    for r in results[:10]:
        print(f"    #{r['rank']:>3d} [{r['feature_group']:>12s}] {r['feature_name']:<30s}  imp={r['imp_mean']:.6f}±{r['imp_std']:.6f}")
    print("  Bottom-10:")
    for r in results[-10:]:
        print(f"    #{r['rank']:>3d} [{r['feature_group']:>12s}] {r['feature_name']:<30s}  imp={r['imp_mean']:.6f}±{r['imp_std']:.6f}")

    print(f"  耗时: {time.time()-t0:.1f}s")
    return results


# ===== 汇总输出 =====
def save_and_summarize(all_results):
    # 合并数据
    perm = all_results.get('permutation', [])
    linear = all_results.get('linear_weight', [])
    ablation = all_results.get('ablation', [])

    # 平均排名
    n = len(FEATURE_NAMES)
    consensus = []
    for name in FEATURE_NAMES:
        ranks = []
        for r in perm:
            if r['feature_name'] == name: ranks.append(r['rank'])
        for r in linear:
            if r['feature_name'] == name: ranks.append(r['rank'])
        for r in ablation:
            if r['feature_name'] == name: ranks.append(r['rank'])
        avg = sum(ranks) / len(ranks) if ranks else n
        is_noise = False
        for r in ablation:
            if r['feature_name'] == name and r.get('is_noise'):
                is_noise = True
                break
        consensus.append({'name': name, 'group': group_of(FEATURE_NAMES.index(name)),
                          'avg_rank': avg, 'is_noise': is_noise})
    consensus.sort(key=lambda r: r['avg_rank'])

    # CSV
    csv_path = os.path.join(OUTPUT_DIR, 'importance_report.csv')
    with open(csv_path, 'w', encoding='utf-8') as f:
        headers = ['idx','name','group',
                   'linear_rank','linear_weight',
                   'ablation_rank','ablation_drop','ablation_noise',
                   'perm_rank','perm_imp']
        f.write(','.join(headers) + '\n')
        lookup = {}
        for r in perm: lookup[f'perm_{r["feature_name"]}'] = r
        for r in linear: lookup[f'lin_{r["feature_name"]}'] = r
        for r in ablation: lookup[f'abl_{r["feature_name"]}'] = r

        for i, name in enumerate(FEATURE_NAMES):
            l = lookup.get(f'lin_{name}', {})
            a = lookup.get(f'abl_{name}', {})
            p = lookup.get(f'perm_{name}', {})
            row = [str(i), name, group_of(i),
                   str(l.get('rank','')), f"{l.get('weight_abs_mean',0):.8f}",
                   str(a.get('rank','')), f"{a.get('acc_drop',0):.8f}", str(a.get('is_noise',False)),
                   str(p.get('rank','')), f"{p.get('imp_mean',0):.8f}"]
            f.write(','.join(row) + '\n')

    # JSON
    json_path = os.path.join(OUTPUT_DIR, 'importance_report.json')
    report = {
        'feature_names': FEATURE_NAMES,
        'feature_groups': {g: (s,e) for g,(s,e) in FEATURE_GROUPS.items()},
        'methods': {
            'linear_weight': linear,
            'ablation': ablation,
            'permutation': perm,
        },
        'consensus': {
            'top20': [c['name'] for c in consensus[:20]],
            'noise_features': [c['name'] for c in consensus if c['is_noise']],
        }
    }
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\n[保存] CSV -> {csv_path}")
    print(f"[保存] JSON -> {json_path}")

    # 汇总打印
    print("\n" + "="*60)
    print("📊 分析汇总")
    print("="*60)
    print("\nTop-20 最重要特征 (平均排名):")
    for c in consensus[:20]:
        mark = " 🗑️噪声" if c['is_noise'] else ""
        print(f"  [{c['group']:>12s}] {c['name']:<30s}  平均排名={c['avg_rank']:.1f}{mark}")
    print("\n🗑️ 建议删除的特征 (消融法确认噪声):")
    noise_list = [c for c in consensus if c['is_noise']]
    if noise_list:
        for c in noise_list:
            print(f"  [{c['group']:>12s}] {c['name']}")
    else:
        print("  (暂无)")


# ===== 主函数 =====
def main():
    print("="*70)
    print("  RML2018 Digital 分支 94维特征重要性分析 [快速版]")
    print("="*70)
    print(f"  数字调制18类: {DIGITAL_TYPES}")
    print(f"  特征维度: {len(FEATURE_NAMES)}")

    X_tr, X_te, y_tr, y_te = load_and_extract()

    all_results = {}

    all_results['linear_weight'] = method_linear_weights(X_tr, y_tr, X_te, y_te)
    all_results['ablation'] = method_ablation(X_tr, y_tr, X_te, y_te)
    all_results['permutation'] = method_permutation_importance(X_tr, y_tr, X_te, y_te)

    save_and_summarize(all_results)
    print("\n✅ 分析完成!")

if __name__ == '__main__':
    main()
