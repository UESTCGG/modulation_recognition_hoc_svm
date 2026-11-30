#!/usr/bin/env python
"""
12类分层 SVM 调制识别训练入口

目标类型：
  AM / FM / BPSK / ASK / 2FSK / 4FSK / MSK / GMSK / QPSK / 8PSK / 16QAM / 64QAM

数据来源：
  - RML2018 HDF5（含9类：AM/FM/BPSK/ASK/GMSK/QPSK/8PSK/16QAM/64QAM）
  - FSK/MSK 补充 HDF5（含3类：2FSK/4FSK/MSK）

用法：
  python scripts/train_12class.py
  python scripts/train_12class.py --snr-min 0 --quick --no-grid-search
"""

import argparse
import os
import sys
import time
import json
import warnings

import numpy as np

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import yaml

from src.feature_extraction.hoc import extract_hoc_features
from src.feature_extraction.constellation import extract_constellation_features
from src.feature_extraction.spectral import extract_spectral_features
from src.feature_extraction.instantaneous import extract_instantaneous_features
from src.feature_extraction.envelope import extract_envelope_features
from src.feature_extraction.cyclostationary import extract_cyclostationary_features
from src.feature_extraction.trajectory import extract_trajectory_features
from src.feature_extraction.selectors import extract_amplitude_domain_features, extract_phase_domain_features, extract_cross_domain_features
from src.feature_extraction.psk_features import extract_psk_features
from src.data_loading.dataset import load_merged_12class, split_merged_data
from src.classification.hierarchical import HierarchicalClassifier, TREE_CONFIG_12CLASS
from src.evaluation.metrics import Evaluator

warnings.filterwarnings('ignore')

# 默认路径（来自 config_12class.yaml）
CONFIG_PATH = os.path.join(project_root, "config", "config_12class.yaml")
DEFAULT_PRIMARY = r"E:\datasets\GOLD_XYZ_OSC.0001_1024.hdf5"
DEFAULT_SUPPLEMENT = r"E:\datasets\RML2018_FSK_MSK_supplement.hdf5"
DEFAULT_MOD_TYPES = [
    "AM", "FM", "BPSK", "ASK", "2FSK", "4FSK", "MSK",
    "GMSK", "QPSK", "8PSK", "16QAM", "64QAM",
]
OUTPUT_DIR = os.path.join(project_root, "results", "12class")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ─── 特征注册表 ─────────────────────────────────
FEATURE_MODULES = {
    'hoc':              extract_hoc_features,
    'constellation':    extract_constellation_features,
    'spectral':         extract_spectral_features,
    'instantaneous':    extract_instantaneous_features,
    'envelope':         extract_envelope_features,
    'cyclo':            extract_cyclostationary_features,
    'trajectory':       extract_trajectory_features,
    'amplitude_domain': extract_amplitude_domain_features,
    'phase_domain':     extract_phase_domain_features,
    'cross_domain':     extract_cross_domain_features,
    'psk_features':     extract_psk_features,
}


def parse_args():
    parser = argparse.ArgumentParser(description='12类分层 SVM 调制识别训练')
    parser.add_argument('--config', type=str, default=CONFIG_PATH,
                        help=f'配置文件路径 (default: {CONFIG_PATH})')
    parser.add_argument('--primary', type=str, default=DEFAULT_PRIMARY,
                        help='RML2018 HDF5 路径')
    parser.add_argument('--supplement', type=str, default=DEFAULT_SUPPLEMENT,
                        help='FSK/MSK 补充 HDF5 路径')
    parser.add_argument('--snr-min', type=int, default=-20,
                        help='最小信噪比 (default: -20)')
    parser.add_argument('--snr-max', type=int, default=30,
                        help='最大信噪比 (default: 30)')
    parser.add_argument('--max-samples', type=int, default=2000,
                        help='每个 SNR 每类最多样本数 (default: 2000)')
    parser.add_argument('--no-grid-search', action='store_true',
                        help='跳过 GridSearchCV')
    parser.add_argument('--quick', action='store_true',
                        help='快速模式: SNR 0~24, 每类200样本')
    parser.add_argument('--log-name', type=str, default='',
                        help='实验日志文件名')
    parser.add_argument('--log-desc', type=str, default='',
                        help='实验描述')
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 70)
    print("  12类分层 SVM 调制识别训练")
    print(f"  目标: {', '.join(DEFAULT_MOD_TYPES)}")
    print("=" * 70)

    # ─── 1. 数据加载与合并 ───
    if args.quick:
        snr_list = list(range(0, 26, 2))  # 0,2,...,24
        max_samples = 200
    else:
        snr_list = list(range(args.snr_min, args.snr_max + 2, 2))
        max_samples = args.max_samples

    print(f"\n数据参数: SNR={snr_list[0]}~{snr_list[-1]}dB ({len(snr_list)}级), "
          f"每(类,SNR)最多 {max_samples} 样本")

    X, y, snrs = load_merged_12class(
        primary_path=args.primary,
        supplement_path=args.supplement,
        modulation_types=DEFAULT_MOD_TYPES,
        snr_range=(snr_list[0], snr_list[-1]),
        snr_filter=snr_list,
        max_samples_per_snr_class=max_samples,
        normalize=True,
        random_state=42,
    )

    # ─── 2. 训练/验证/测试切分 ───
    X_train, X_val, X_test, y_train, y_val, y_test = split_merged_data(
        X, y, snrs, DEFAULT_MOD_TYPES,
        test_size=0.2, val_size=0.1, random_state=42,
    )

    print(f"\n训练集: {X_train.shape[0]} 样本")
    print(f"验证集: {X_val.shape[0]} 样本")
    print(f"测试集: {X_test.shape[0]} 样本")

    # ─── 3. 构建分层分类器 ───
    print("\n" + "=" * 70)
    print("  构建分层分类器")
    print("=" * 70)

    clf = HierarchicalClassifier(
        tree_config=TREE_CONFIG_12CLASS,
        feature_modules=FEATURE_MODULES,
        modulation_types=DEFAULT_MOD_TYPES,
        svm_kwargs={
            'kernel': 'rbf',
            'class_weight': 'balanced',
            'random_state': 42,
        },
    )

    # ─── 4. 训练 ───
    print("\n" + "=" * 70)
    print("  开始训练")
    print("=" * 70)

    param_grid = {
        'C': [0.1, 1.0, 10, 100],
        'gamma': ['scale', 'auto', 0.01, 0.1, 1.0],
    }

    t_start = time.time()
    clf.train(
        X_train, y_train,
        X_val=X_val, y_val=y_val,
        do_grid_search=not args.no_grid_search,
        param_grid=param_grid,
        cv_folds=5,
        verbose=True,
    )
    train_time = time.time() - t_start

    # ─── 5. 评估 ───
    print("\n" + "=" * 70)
    print("  评估")
    print("=" * 70)

    results = clf.evaluate(X_test, y_test)

    print(f"\n总体准确率: {results['overall_accuracy']:.4f}")
    print(f"总体加权 F1: {results['overall_f1']:.4f}")

    print("\n" + "-" * 50)
    print("分类报告:")
    print("-" * 50)
    print(results['classification_report'])

    # 逐层准确率
    print("\n逐层准确率:")
    for node_name, acc in results['layer_accuracies'].items():
        config = TREE_CONFIG_12CLASS.get(node_name, {})
        name = config.get('name', node_name)
        print(f"  [{node_name:>15s}] {name:<30s} {acc:.4f}")

    # ─── 6. 混淆矩阵 ───
    from sklearn.metrics import confusion_matrix
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import seaborn as sns

    y_pred = clf.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    cm_norm = np.nan_to_num(cm_norm)

    plt.figure(figsize=(12, 10))
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=DEFAULT_MOD_TYPES,
                yticklabels=DEFAULT_MOD_TYPES)
    plt.title(f'12类混淆矩阵 (总体准确率: {results["overall_accuracy"]:.4f})')
    plt.xlabel('预测')
    plt.ylabel('真实')
    plt.tight_layout()

    cm_path = os.path.join(OUTPUT_DIR, 'confusion_matrix_12class.png')
    plt.savefig(cm_path, dpi=150)
    plt.close()

    print(f"\n混淆矩阵已保存: {cm_path}")

    # ─── 7. 保存结果 ───
    results_serializable = {
        'overall_accuracy': float(results['overall_accuracy']),
        'overall_f1': float(results['overall_f1']),
        'layer_accuracies': {k: float(v) for k, v in results['layer_accuracies'].items()},
        'layer_distribution': results['layer_distribution'],
        'classification_report': results['classification_report'],
        'training_time_s': float(train_time),
        'modulation_types': DEFAULT_MOD_TYPES,
        'snr_range': (snr_list[0], snr_list[-1]),
        'max_samples_per_snr_class': max_samples,
        'test_samples': int(X_test.shape[0]),
    }

    json_path = os.path.join(OUTPUT_DIR, 'results_12class.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(results_serializable, f, indent=2, ensure_ascii=False)
    print(f"结果已保存: {json_path}")

    # ─── 8. 实验日志（可选） ───
    if args.log_name:
        log_path = os.path.join(OUTPUT_DIR, f'{args.log_name}.md')
        desc = args.log_desc or '12类分层SVM训练'
        with open(log_path, 'w', encoding='utf-8') as f:
            f.write(f"# 实验: {args.log_name}\n\n")
            f.write(f"- **日期**: 2026-07-15\n")
            f.write(f"- **描述**: {desc}\n")
            f.write(f"- **调制类型**: {', '.join(DEFAULT_MOD_TYPES)}\n")
            f.write(f"- **SNR 范围**: {snr_list[0]} ~ {snr_list[-1]} dB\n")
            f.write(f"- **每(类,SNR)样本**: {max_samples}\n")
            f.write(f"- **GridSearch**: {'否' if args.no_grid_search else '是'}\n\n")
            f.write("## 结果\n\n")
            f.write(f"- **总体准确率**: {results['overall_accuracy']:.4f}\n")
            f.write(f"- **总体加权 F1**: {results['overall_f1']:.4f}\n")
            f.write(f"- **训练时间**: {train_time:.1f}s\n\n")

            f.write("### 逐层准确率\n\n")
            f.write("| 节点 | 名称 | 准确率 |\n")
            f.write("|------|------|--------|\n")
            for node_name in sorted(results['layer_accuracies'].keys()):
                config = TREE_CONFIG_12CLASS.get(node_name, {})
                name = config.get('name', node_name)
                acc = results['layer_accuracies'][node_name]
                f.write(f"| {node_name} | {name} | {acc:.4f} |\n")

            f.write("\n### 分类报告\n\n```\n")
            f.write(results['classification_report'])
            f.write("\n```\n")

        print(f"实验日志已保存: {log_path}")

    # ─── 总结 ───
    print("\n" + "=" * 70)
    print(f"  训练完成！总耗时: {train_time:.1f}s")
    print(f"  准确率: {results['overall_accuracy']:.4f}")
    print("=" * 70)

    return results


if __name__ == '__main__':
    main()
