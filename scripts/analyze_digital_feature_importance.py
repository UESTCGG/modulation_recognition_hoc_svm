# ============================================================
# Digital 分支 94维特征重要性分析
# ============================================================
# 功能：对 RML2018 数据集的 18 类数字调制进行特征重要性分析
#
# 特征组成（共94维）：
#   - HOC（高阶累积量）：24维
#     * C20, C21, C40, C41, C42, C60, C61, C63, C80 的实部和虚部（18维）
#     * 6个累积量比值特征（6维）
#   - Constellation（星座图）：42维
#     * 幅度直方图（20维）
#     * 相位直方图（16维）
#     * 幅度统计量（4维）：均值、方差、偏度、峰度
#     * 相位统计量（2维）：循环均值、循环方差
#   - Spectral（谱特征）：10维
#     * 谱峰度、谱偏度、谱熵、最大谱位置、对称性、集中度
#     * 3dB带宽比、滚降系数、频谱均值、峰值均值比
#   - Instantaneous（瞬时特征）：10维
#     * PAPR、σ_aa、幅度偏度/峰度、瞬时频率统计（4维）
#     * σ_dp、phase_mean
#   - Envelope（包络特征）：7维
#     * env_mean, env_std, env_var_norm, env_papr, env_crest, env_skew, env_kurt
#   - Cyclostationary（循环谱特征）：1维
#     * cycle_peak_ratio
#
# 分析方法：
#   1. Permutation Importance：排列重要性（SVM RBF, n_repeats=10）
#   2. RFECV：递归特征消除交叉验证（SVM Linear, cv=5）
#   3. Ablation Study：单特征消融（逐个移除特征观察准确率变化）
#
# 用法：
#   python scripts/analyze_digital_feature_importance.py
#   python scripts/analyze_digital_feature_importance.py --method permutation
#   python scripts/analyze_digital_feature_importance.py --snr-min 10 --max-samples 100
# ============================================================

import argparse
import os
import sys
import time
import json
import warnings
from typing import Dict, List, Tuple, Optional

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
from sklearn.svm import SVC
from sklearn.inspection import permutation_importance
from sklearn.feature_selection import RFECV
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')

DATA_PATH = r"E:\datasets\GOLD_XYZ_OSC.0001_1024.hdf5"
OUTPUT_DIR = os.path.join(project_root, "analysis")

# 数字调制 18 类（RML2018 树配置中的 digital 分支子节点）
DIGITAL_TYPES = [
    'OOK', '4ASK', '8ASK', 'BPSK', 'QPSK', '8PSK', '16APSK', '32PSK',
    '32APSK', '64APSK', '128APSK', '16QAM', '32QAM', '64QAM', '128QAM',
    '256QAM', 'GMSK', 'OQPSK',
]

# ============================================================
# 特征名称构建
# ============================================================

def build_feature_names() -> List[str]:
    """
    构建 94 维特征的可读名称列表。

    维度明细：
      hoc         24维: C20_real, C20_imag, ..., C80_real, C80_imag + 6个比值
      constellation 42维: 20幅度bins + 16相位bins + 4幅度统计 + 2相位统计
      spectral    10维: 谱峰度, 谱偏度, 谱熵, 最大谱位置, 对称性, 集中度,
                        3dB带宽比, 滚降系数, 频谱均值, 峰值均值比
      instantaneous 10维: PAPR, σ_aa, amp_skew, amp_kurt, ifreq_mean,
                         ifreq_std, ifreq_skew, ifreq_kurt, σ_dp, phase_mean
      envelope     7维: env_mean, env_std, env_var_norm, env_papr, env_crest,
                        env_skew, env_kurt
      cyclo        1维: cycle_peak_ratio
    """
    names = []

    # ---- HOC 24维 ----
    hoc_cumulant_keys = ['C20', 'C21', 'C40', 'C41', 'C42', 'C60', 'C61', 'C63', 'C80']
    for key in hoc_cumulant_keys:
        names.append(f'hoc_{key}_real')
        names.append(f'hoc_{key}_imag')
    hoc_ratio_names = [
        'hoc_absC40_div_absC42',
        'hoc_absC60_div_absC63',
        'hoc_absC40_norm',
        'hoc_absC42_norm',
        'hoc_absC60_norm',
        'hoc_absC63_norm',
    ]
    names.extend(hoc_ratio_names)

    # ---- 星座图 42维 ----
    for i in range(20):
        names.append(f'const_amp_hist_bin{i:02d}')
    for i in range(16):
        names.append(f'const_phase_hist_bin{i:02d}')
    names.extend([
        'const_amp_mean',
        'const_amp_var',
        'const_amp_skew',
        'const_amp_kurt',
        'const_circ_mean',
        'const_circ_var',
    ])

    # ---- 谱特征 10维 ----
    names.extend([
        'spec_kurtosis',
        'spec_skewness',
        'spec_entropy',
        'spec_max_pos',
        'spec_symmetry',
        'spec_concentration',
        'spec_bandwidth_3db_ratio',
        'spec_rolloff',
        'spec_psd_mean',
        'spec_peak_to_mean_ratio',
    ])

    # ---- 瞬时特征 10维 ----
    names.extend([
        'inst_papr',
        'inst_sigma_aa',
        'inst_amp_skew',
        'inst_amp_kurt',
        'inst_ifreq_mean',
        'inst_ifreq_std',
        'inst_ifreq_skew',
        'inst_ifreq_kurt',
        'inst_sigma_dp',
        'inst_phase_mean',
    ])

    # ---- 包络特征 7维 ----
    names.extend([
        'env_mean',
        'env_std',
        'env_var_norm',
        'env_papr',
        'env_crest',
        'env_skew',
        'env_kurt',
    ])

    # ---- 循环谱 1维 ----
    names.append('cyclo_peak_ratio')

    return names


FEATURE_NAMES = build_feature_names()
FEATURE_GROUPS = {
    'hoc': (0, 24),
    'constellation': (24, 66),
    'spectral': (66, 76),
    'instantaneous': (76, 86),
    'envelope': (86, 93),
    'cyclo': (93, 94),
}


def get_feature_group(idx: int) -> str:
    """返回某个索引所属的特征组名"""
    for group, (start, end) in FEATURE_GROUPS.items():
        if start <= idx < end:
            return group
    return 'unknown'


# ============================================================
# 数据加载
# ============================================================

def load_digital_data(
    snr_min: int = 16,
    snr_max: int = 24,
    max_samples: int = 200,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    加载数字调制数据。

    返回: X_train, X_test, y_train, y_test
    """
    snr_list = list(range(snr_min, snr_max + 2, 2))
    print(f"[数据] SNR范围={snr_list}, 每类最多={max_samples}")

    dataset = RadioMLDataset(
        data_path=DATA_PATH,
        modulation_types=DIGITAL_TYPES,
        snr_filter=snr_list,
        max_samples_per_snr_class=max_samples,
        test_size=0.2,
        val_size=0.0,
        random_state=42,
    )

    X_all, y_all, snrs_all = dataset.load()
    print(f"[数据] 总样本数={X_all.shape[0]}")

    # 手动划分训练/测试集（避免 val_size=0.0 导致 get_split_indices 报错）
    from sklearn.model_selection import train_test_split as tts
    train_idx, test_idx = tts(
        np.arange(len(y_all)),
        test_size=0.2,
        random_state=42,
        stratify=y_all,
    )

    X_train = X_all[train_idx]
    y_train = y_all[train_idx]
    X_test = X_all[test_idx]
    y_test = y_all[test_idx]

    print(f"[数据] 训练集={X_train.shape[0]}, 测试集={X_test.shape[0]}")

    return X_train, X_test, y_train, y_test


# ============================================================
# 特征提取
# ============================================================

def extract_all_features(X: np.ndarray) -> np.ndarray:
    """
    提取完整的 94 维特征向量。
    """
    feats = []

    t0 = time.time()
    feats.append(extract_hoc_features(X, normalize=True, include_ratios=True))
    t1 = time.time()
    feats.append(extract_constellation_features(X, amplitude_bins=20, phase_bins=16))
    t2 = time.time()
    feats.append(extract_spectral_features(X, n_fft=256))
    t3 = time.time()
    feats.append(extract_instantaneous_features(X))
    t4 = time.time()
    feats.append(extract_envelope_features(X))
    t5 = time.time()
    feats.append(extract_cyclostationary_features(X))
    t6 = time.time()

    features = np.concatenate(feats, axis=1)

    print(f"[特征] HOC({feats[0].shape[1]}d)={t1-t0:.2f}s, 星座图({feats[1].shape[1]}d)={t2-t1:.2f}s, "
          f"谱({feats[2].shape[1]}d)={t3-t2:.2f}s, 瞬时({feats[3].shape[1]}d)={t4-t3:.2f}s, "
          f"包络({feats[4].shape[1]}d)={t5-t4:.2f}s, 循环谱({feats[5].shape[1]}d)={t6-t5:.2f}s")
    print(f"[特征] 总维度={features.shape[1]}")

    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    return features


# ============================================================
# 方法A: Permutation Importance
# ============================================================

def run_permutation_importance(
    X_train: np.ndarray, y_train: np.ndarray,
    X_test: np.ndarray, y_test: np.ndarray,
) -> List[Dict]:
    """使用排列重要性评估特征重要性。"""
    print("\n" + "=" * 60)
    print("方法A: Permutation Importance")
    print("=" * 60)

    t_start = time.time()

    # 特征标准化（Permutation Importance 对尺度不敏感，但 SVM RBF 需要）
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 训练 SVM
    clf = SVC(kernel='rbf', C=100, gamma='scale', class_weight='balanced',
              random_state=42, cache_size=1000)

    print("[训练] SVM RBF(C=100, gamma='scale'), 样本数:", X_train_scaled.shape[0])
    clf.fit(X_train_scaled, y_train)
    baseline_acc = accuracy_score(y_test, clf.predict(X_test_scaled))
    print(f"[基准] 测试准确率: {baseline_acc:.4f}")

    # Permutation Importance
    print("[分析] 计算 Permutation Importance (n_repeats=10)...")
    result = permutation_importance(
        clf, X_test_scaled, y_test,
        n_repeats=10, random_state=42,
        n_jobs=1,  # 单线程避免并行死锁
    )

    results = []
    for i, name in enumerate(FEATURE_NAMES):
        results.append({
            'rank': 0,  # 稍后排序赋值
            'feature_name': name,
            'feature_group': get_feature_group(i),
            'feature_index': i,
            'importance_mean': float(result.importances_mean[i]),
            'importance_std': float(result.importances_std[i]),
            'method': 'permutation',
        })

    # 按重要性降序排序并赋值 rank
    results.sort(key=lambda r: r['importance_mean'], reverse=True)
    for rank, r in enumerate(results, 1):
        r['rank'] = rank

    elapsed = time.time() - t_start
    print(f"[完成] Permutation Importance 耗时: {elapsed:.1f}s")

    _print_top_features(results, method_name="Permutation Importance")
    return results


# ============================================================
# 方法B: RFECV
# ============================================================

def run_rfecv(
    X_train: np.ndarray, y_train: np.ndarray,
) -> List[Dict]:
    """使用 RFECV 评估特征重要性。"""
    print("\n" + "=" * 60)
    print("方法B: RFECV（Recursive Feature Elimination with CV）")
    print("=" * 60)

    t_start = time.time()

    # 标准化
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # 使用线性 SVM（需要 coef_ 来排序特征）
    estimator = SVC(kernel='linear', C=1.0, class_weight='balanced',
                    random_state=42, cache_size=1000)

    # 对于 94 维 vs 样本数，使用较小的 step
    step = max(1, X_train_scaled.shape[1] // 10)

    print(f"[训练] RFECV(linear SVM), 特征数={X_train_scaled.shape[1]}, step={step}, cv=5")

    rfecv = RFECV(
        estimator=estimator,
        step=step,
        cv=StratifiedKFold(5, shuffle=True, random_state=42),
        scoring='accuracy',
        n_jobs=-1,
    )

    rfecv.fit(X_train_scaled, y_train)

    n_selected = np.sum(rfecv.support_)
    print(f"[结果] 最优特征子集: {n_selected}/{X_train_scaled.shape[1]} 维")
    print(f"[结果] 交叉验证得分: {rfecv.cv_results_['mean_test_score'].max():.4f}")

    # 淘汰顺序：ranking 越大的越先被淘汰，ranking=1 为保留
    results = []
    for i, name in enumerate(FEATURE_NAMES):
        results.append({
            'rank': int(rfecv.ranking_[i]),
            'feature_name': name,
            'feature_group': get_feature_group(i),
            'feature_index': i,
            'selected': bool(rfecv.support_[i]),
            'cv_score_with': float(rfecv.cv_results_['mean_test_score'][
                np.minimum(rfecv.ranking_[i] - 1, len(rfecv.cv_results_['mean_test_score']) - 1)
            ]) if rfecv.ranking_[i] <= len(rfecv.cv_results_['mean_test_score']) else 0.0,
            'method': 'rfecv',
        })

    _print_top_features(results, method_name="RFECV", key='rank', ascending=True)

    elapsed = time.time() - t_start
    print(f"[完成] RFECV 耗时: {elapsed:.1f}s")
    return results


# ============================================================
# 方法C: 单特征消融
# ============================================================

def run_ablation(
    X_train: np.ndarray, y_train: np.ndarray,
    X_test: np.ndarray, y_test: np.ndarray,
) -> List[Dict]:
    """逐个去掉每个特征，观察准确率变化。"""
    print("\n" + "=" * 60)
    print("方法C: 单特征消融 (One-At-A-Time Ablation)")
    print("=" * 60)

    t_start = time.time()
    n_features = X_train.shape[1]

    # 标准化
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 基准准确率
    baseline_clf = SVC(kernel='rbf', C=100, gamma='scale', class_weight='balanced',
                       random_state=42, cache_size=1000)
    baseline_clf.fit(X_train_scaled, y_train)
    baseline_acc = accuracy_score(y_test, baseline_clf.predict(X_test_scaled))
    print(f"[基准] 完整 94维 准确率: {baseline_acc:.4f}")

    # 逐个去掉特征
    # 为了加速，不用 GridSearch，固定参数 C=100, gamma='scale'
    results = []
    for i in range(n_features):
        if i % 10 == 0:
            print(f"[进度] 消融 {i+1}/{n_features}...")

        mask = np.ones(n_features, dtype=bool)
        mask[i] = False

        X_train_drop = X_train_scaled[:, mask]
        X_test_drop = X_test_scaled[:, mask]

        # 对去掉特征后的子集重新标准化（可选，但为了结果稳定，再做一次）
        scaler_sub = StandardScaler()
        X_train_sub = scaler_sub.fit_transform(X_train_drop)
        X_test_sub = scaler_sub.transform(X_test_drop)

        clf = SVC(kernel='rbf', C=100, gamma='scale', class_weight='balanced',
                  random_state=42, cache_size=1000)
        clf.fit(X_train_sub, y_train)
        acc = accuracy_score(y_test, clf.predict(X_test_sub))

        drop = baseline_acc - acc  # 准确率下降量

        results.append({
            'rank': 0,
            'feature_name': FEATURE_NAMES[i],
            'feature_group': get_feature_group(i),
            'feature_index': i,
            'accuracy_drop': float(drop),
            'accuracy_without': float(acc),
            'is_noise': drop < -0.001,  # 准确率反而上升（负下降）→ 噪声
            'method': 'ablation',
        })

    # 按准确率下降量降序排列（下降越多→越重要）
    results.sort(key=lambda r: r['accuracy_drop'], reverse=True)
    for rank, r in enumerate(results, 1):
        r['rank'] = rank

    _print_top_features(results, method_name="Ablation")

    elapsed = time.time() - t_start
    print(f"[完成] 单特征消融 耗时: {elapsed:.1f}s")
    return results


# ============================================================
# 输出与报告
# ============================================================

def _print_top_features(results: List[Dict], method_name: str,
                        key: str = 'rank', ascending: bool = False):
    """打印 Top-10 和 Bottom-10 特征。"""
    sorted_by_rank = sorted(results, key=lambda r: r[key], reverse=not ascending)

    print(f"\n  {method_name} — Top-10 重要特征:")
    for r in sorted_by_rank[:10]:
        val = r.get('importance_mean', r.get('accuracy_drop', r.get('rank', 0)))
        print(f"    #{r['rank']:>3d}  [{r['feature_group']:>12s}] {r['feature_name']:<30s}  "
              f"{'重要度=' + f'{val:.6f}' if 'importance_mean' in r else '下降=' + f'{val:.4f}' if 'accuracy_drop' in r else '排名=' + f'{int(val)}'}")

    print(f"\n  {method_name} — Bottom-10 最不重要特征:")
    for r in sorted_by_rank[-10:]:
        val = r.get('importance_mean', r.get('accuracy_drop', r.get('rank', 0)))
        print(f"    #{r['rank']:>3d}  [{r['feature_group']:>12s}] {r['feature_name']:<30s}  "
              f"{'重要度=' + f'{val:.6f}' if 'importance_mean' in r else '下降=' + f'{val:.4f}' if 'accuracy_drop' in r else '排名=' + f'{int(val)}'}")


def _find_noise_features(ablation_results: List[Dict]) -> List[str]:
    """从消融结果中找出噪声特征（去掉后准确率反而上升的）。"""
    noise = [r['feature_name'] for r in ablation_results if r.get('is_noise', False)]
    return noise


def compute_consensus(
    perm_results: List[Dict],
    rfe_results: List[Dict],
    ablation_results: List[Dict],
) -> Dict:
    """
    计算三种方法的一致性分析。
    """
    # 特征名 -> 排名（三种方法各自归一化到 0-1）
    n = len(FEATURE_NAMES)

    name_to_perm_rank = {r['feature_name']: r['rank'] for r in perm_results}
    name_to_rfe_rank = {r['feature_name']: r['rank'] for r in rfe_results}
    name_to_abl_rank = {r['feature_name']: r['rank'] for r in ablation_results}

    # 每个特征的平均排名
    consensus_list = []
    for name in FEATURE_NAMES:
        avg_rank = (name_to_perm_rank.get(name, n) + name_to_rfe_rank.get(name, n)
                    + name_to_abl_rank.get(name, n)) / 3.0
        group = get_feature_group(FEATURE_NAMES.index(name))
        consensus_list.append({
            'feature_name': name,
            'feature_group': group,
            'avg_rank': avg_rank,
            'perm_rank': name_to_perm_rank.get(name, n),
            'rfe_rank': name_to_rfe_rank.get(name, n),
            'abl_rank': name_to_abl_rank.get(name, n),
        })

    consensus_list.sort(key=lambda r: r['avg_rank'])

    # 三种方法都认为最重要的特征
    all_top20_names = set()
    for r in perm_results[:20]:
        all_top20_names.add(r['feature_name'])
    for r in rfe_results[:20]:
        all_top20_names.add(r['feature_name'])
    for r in ablation_results[:20]:
        all_top20_names.add(r['feature_name'])

    consensus_top20 = [r for r in consensus_list if r['feature_name'] in all_top20_names][:20]

    # 被至少两种方法判定为噪声的特征
    noise_by_perm = {r['feature_name'] for r in perm_results[-10:]}
    noise_by_rfe = {r['feature_name'] for r in rfe_results[-10:]}
    noise_by_abl = {r['feature_name'] for r in ablation_results if r.get('is_noise', False)}

    noise_consensus_names = (noise_by_perm & noise_by_abl) | (noise_by_rfe & noise_by_abl)

    return {
        'consensus_ranking': consensus_list,
        'consensus_top20': consensus_top20,
        'noise_features': sorted(noise_consensus_names),
        'noise_by_perm_only': sorted(noise_by_perm - noise_by_abl),
        'noise_by_rfe_only': sorted(noise_by_rfe - noise_by_abl),
        'noise_by_ablation_only': sorted(noise_by_abl - noise_by_perm - noise_by_rfe),
    }


def save_report(
    perm_results: List[Dict],
    rfe_results: List[Dict],
    ablation_results: List[Dict],
    consensus: Dict,
    baseline_acc: float,
):
    """保存 CSV 和 JSON 报告。"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ---- JSON ----
    report = {
        'baseline_accuracy': baseline_acc,
        'n_features': len(FEATURE_NAMES),
        'feature_names': FEATURE_NAMES,
        'feature_groups': {g: {'start': s, 'end': e, 'count': e - s}
                           for g, (s, e) in FEATURE_GROUPS.items()},
        'methods': {
            'permutation_importance': {
                'description': 'Permutation Importance (SVM RBF, n_repeats=10)',
                'results': perm_results,
            },
            'rfecv': {
                'description': 'RFECV (SVM Linear, cv=5)',
                'results': rfe_results,
            },
            'ablation': {
                'description': '单特征消融（去掉后训练SVM RBF，基准准确率变化量）',
                'results': ablation_results,
            },
        },
        'consensus': {
            'noise_features': consensus['noise_features'],
            'noise_by_perm_only': consensus['noise_by_perm_only'],
            'noise_by_rfe_only': consensus['noise_by_rfe_only'],
            'noise_by_ablation_only': consensus['noise_by_ablation_only'],
            'consensus_top20_names': [r['feature_name'] for r in consensus['consensus_top20']],
        },
    }

    json_path = os.path.join(OUTPUT_DIR, 'importance_report.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n[保存] JSON 报告 -> {json_path}")

    # ---- CSV ----
    csv_path = os.path.join(OUTPUT_DIR, 'importance_report.csv')
    with open(csv_path, 'w', encoding='utf-8') as f:
        # Header
        f.write('feature_index,feature_name,feature_group,'
                'perm_rank,perm_importance_mean,perm_importance_std,'
                'rfe_rank,rfe_selected,'
                'abl_rank,abl_accuracy_drop,abl_is_noise,'
                'consensus_avg_rank\n')

        name_to_consensus = {r['feature_name']: r['avg_rank'] for r in consensus['consensus_ranking']}
        perm_lookup = {r['feature_name']: r for r in perm_results}
        rfe_lookup = {r['feature_name']: r for r in rfe_results}
        abl_lookup = {r['feature_name']: r for r in ablation_results}

        for i, name in enumerate(FEATURE_NAMES):
            p = perm_lookup.get(name, {})
            r = rfe_lookup.get(name, {})
            a = abl_lookup.get(name, {})
            f.write(f'{i},{name},{get_feature_group(i)},'
                    f'{p.get("rank", 99)},{p.get("importance_mean", 0.0):.8f},{p.get("importance_std", 0.0):.8f},'
                    f'{r.get("rank", 99)},{r.get("selected", False)},'
                    f'{a.get("rank", 99)},{a.get("accuracy_drop", 0.0):.8f},{a.get("is_noise", False)},'
                    f'{name_to_consensus.get(name, 99):.4f}\n')

    print(f"[保存] CSV 报告 -> {csv_path}")


# ============================================================
# 控制台总结
# ============================================================

def print_summary(consensus: Dict):
    """打印分析总结。"""
    print("\n" + "=" * 60)
    print("分析总结")
    print("=" * 60)

    # Top-20 一致重要特征
    print("\n📈 三种方法一致认可的 Top-20 重要特征:")
    for r in consensus['consensus_top20'][:20]:
        print(f"  [{r['feature_group']:>12s}] {r['feature_name']:<30s}  "
              f"平均排名={r['avg_rank']:.1f} "
              f"(perm={r['perm_rank']}, rfe={r['rfe_rank']}, abl={r['abl_rank']})")

    # 噪声特征
    print("\n🗑️  建议删除的噪声特征（同时被排列重要性和消融法标记为不重要的）:")
    if consensus['noise_features']:
        for name in consensus['noise_features']:
            group = get_feature_group(FEATURE_NAMES.index(name))
            print(f"  [{group:>12s}] {name}")
    else:
        print("  (无强烈建议删除的特征)")

    # 各组特征的平均重要性
    print("\n📊 各组特征的平均排名（越低越好）:")
    group_ranks = {}
    for r in consensus['consensus_ranking']:
        g = r['feature_group']
        if g not in group_ranks:
            group_ranks[g] = []
        group_ranks[g].append(r['avg_rank'])
    for group, ranks in sorted(group_ranks.items(), key=lambda x: np.mean(x[1])):
        print(f"  [{group:>12s}] 平均排名={np.mean(ranks):.1f}  "
              f"中位数排名={np.median(ranks):.1f}  "
              f"最低排名={max(ranks):.1f}  "
              f"特征数={len(ranks)}")

    # 结论建议
    print("\n💡 结论与建议:")
    noise_groups = {}
    for name in consensus['noise_features']:
        g = get_feature_group(FEATURE_NAMES.index(name))
        noise_groups[g] = noise_groups.get(g, 0) + 1
    if noise_groups:
        print("  建议从数字分支中移除以下特征组中的噪声特征：")
        for g, cnt in noise_groups.items():
            print(f"    - {g}: 移除 {cnt} 维")
        print("  移除后训练新模型，对比准确率变化。")

    print("\n" + "=" * 60)


# ============================================================
# 主函数
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description='Digital 分支 94维特征重要性分析'
    )
    parser.add_argument('--method', type=str, default='all',
                        choices=['all', 'permutation', 'rfe', 'ablation'],
                        help='分析方法 (default: all)')
    parser.add_argument('--snr-min', type=int, default=16,
                        help='最小信噪比 (default: 16)')
    parser.add_argument('--snr-max', type=int, default=24,
                        help='最大信噪比 (default: 24)')
    parser.add_argument('--max-samples', type=int, default=200,
                        help='每个SNR每类最多样本数 (default: 200)')
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 70)
    print("  RML2018 Digital 分支 94维特征重要性分析")
    print("=" * 70)
    print(f"  数字调制类型 ({len(DIGITAL_TYPES)} 类): {DIGITAL_TYPES}")
    print(f"  特征维度: {len(FEATURE_NAMES)}")
    print(f"  特征分组:")
    for group, (start, end) in FEATURE_GROUPS.items():
        print(f"    {group:>16s}: 索引 {start:>2d}-{end-1:>2d} ({end-start:>2d} 维)")
    print()

    # ---- 1. 加载数据 ----
    print("[阶段 1/4] 加载数字调制数据...")
    t_data = time.time()
    X_train, X_test, y_train, y_test = load_digital_data(
        snr_min=args.snr_min, snr_max=args.snr_max,
        max_samples=args.max_samples,
    )
    print(f"  数据加载耗时: {time.time() - t_data:.1f}s")

    # ---- 2. 提取特征 ----
    print(f"\n[阶段 2/4] 提取 94 维特征...")
    t_feat = time.time()
    X_train_feat = extract_all_features(X_train)
    X_test_feat = extract_all_features(X_test)
    print(f"  特征提取耗时: {time.time() - t_feat:.1f}s")

    assert X_train_feat.shape[1] == 94, f"特征维度错误: {X_train_feat.shape[1]} ≠ 94"

    # ---- 3. 运行分析方法 ----
    print(f"\n[阶段 3/4] 运行分析方法 (method={args.method})...")

    perm_results = None
    rfe_results = None
    ablation_results = None

    if args.method in ('all', 'permutation'):
        perm_results = run_permutation_importance(
            X_train_feat, y_train, X_test_feat, y_test,
        )

    if args.method in ('all', 'rfe'):
        rfe_results = run_rfecv(X_train_feat, y_train)

    if args.method in ('all', 'ablation'):
        ablation_results = run_ablation(
            X_train_feat, y_train, X_test_feat, y_test,
        )

    # ---- 4. 汇总与输出 ----
    print(f"\n[阶段 4/4] 汇总与输出...")

    # 计算基准准确率（用于报告）
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train_feat)
    X_te = scaler.transform(X_test_feat)
    baseline_clf = SVC(kernel='rbf', C=100, gamma='scale',
                       class_weight='balanced', random_state=42, cache_size=1000)
    baseline_clf.fit(X_tr, y_train)
    baseline_acc = accuracy_score(y_test, baseline_clf.predict(X_te))

    # 一致性分析
    consensus = compute_consensus(perm_results or [], rfe_results or [], ablation_results or [])

    # 保存报告
    save_report(perm_results or [], rfe_results or [], ablation_results or [], consensus, baseline_acc)

    # 打印总结
    print_summary(consensus)

    print("\n✅ 分析完成!")


if __name__ == '__main__':
    main()
