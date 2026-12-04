# ============================================================
# RML2018 23类分层 SVM 调制识别 —— 训练入口
# ============================================================
# 用法：
#   python scripts/train_hierarchical_2018.py
#   python scripts/train_hierarchical_2018.py --snr-min 10 --no-grid-search
# ============================================================

import argparse
import os
import sys
import time
import json
import warnings

import numpy as np

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from src.classification.hierarchical import (
    HierarchicalClassifier, TREE_CONFIG_2018, RML2018_UNIQUE_TYPES
)
from src.classification.radioml2018 import create_radioml2018_feature_modules
from src.data_loading.dataset import RadioMLDataset
from src.evaluation.metrics import Evaluator

warnings.filterwarnings('ignore')

DATA_PATH = r"E:\datasets\GOLD_XYZ_OSC.0001_1024.hdf5"
DEFAULT_OUTPUT_DIR = os.path.join(project_root, "results", "hierarchical_2018")
DEFAULT_MODEL_PATH = os.path.join(project_root, "models", "hierarchical_2018_model.joblib")


def parse_args():
    parser = argparse.ArgumentParser(description='RML2018 分层 SVM 训练')
    parser.add_argument('--snr-min', type=int, default=10,
                        help='最小信噪比 (default: 10)')
    parser.add_argument('--snr-max', type=int, default=30,
                        help='最大信噪比 (default: 30)')
    parser.add_argument('--max-samples', type=int, default=200,
                        help='每个 SNR 每类最多样本数 (default: 200)')
    parser.add_argument('--exclude-modulations', nargs='+',
                        choices=RML2018_UNIQUE_TYPES, default=[],
                        help='从训练中排除的调制类型')
    parser.add_argument('--output-dir', type=str, default=DEFAULT_OUTPUT_DIR,
                        help='评估结果输出目录')
    parser.add_argument('--no-grid-search', action='store_true',
                        help='跳过 GridSearchCV')
    parser.add_argument('--quick', action='store_true',
                        help='快速模式: 仅高SNR(16-24), 每类100个样本')
    parser.add_argument('--log-name', type=str, default='',
                        help='实验日志名称（自动在结果目录生成md）')
    parser.add_argument('--log-desc', type=str, default='',
                        help='实验描述（可选，会写入日志）')
    parser.add_argument('--model-path', type=str, default=DEFAULT_MODEL_PATH,
                        help='训练模型保存路径')
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = os.path.abspath(args.output_dir)

    print("=" * 70)
    print("  RML2018 分层 SVM 调制识别训练")
    print("=" * 70)

    # ---- 1. 数据加载 ----
    excluded_modulations = set(args.exclude_modulations)
    modulation_types = [
        mod for mod in RML2018_UNIQUE_TYPES
        if mod not in excluded_modulations
    ]
    if len(modulation_types) < 2:
        raise ValueError("排除后必须至少保留两种调制类型")
    n_classes = len(modulation_types)
    if excluded_modulations:
        print(f"  排除调制类型: {', '.join(args.exclude_modulations)}")

    if args.quick:
        snr_list = list(range(16, 26, 2))  # 16,18,20,22,24
        max_samples = 100
    else:
        snr_list = list(range(args.snr_min, args.snr_max + 2, 2))
        max_samples = args.max_samples

    print(f"\n[阶段 1/5] 加载数据: SNR={snr_list}, max_samples={max_samples}")
    print(f"  调制类型 ({n_classes} 类): {modulation_types[:5]}...{modulation_types[-5:]}")

    dataset = RadioMLDataset(
        data_path=DATA_PATH,
        modulation_types=modulation_types,
        snr_filter=snr_list,
        max_samples_per_snr_class=max_samples,
        test_size=0.2,
        val_size=0.1,
        random_state=42,
    )

    X_all, y_all, snrs_all = dataset.load()
    X_train, X_val, X_test, y_train, y_val, y_test = dataset.get_train_val_test()

    print(f"  训练集: {X_train.shape[0]}, 验证集: {X_val.shape[0]}, 测试集: {X_test.shape[0]}")

    # ---- 2. 注册特征模块 ----
    print(f"\n[阶段 2/5] 注册特征模块...")
    feature_modules = create_radioml2018_feature_modules()
    for name in feature_modules:
        print(f"  [{name}] 已注册")

    # ---- 3. 创建分层分类器 ----
    print(f"\n[阶段 3/5] 创建分层分类器 (RML2018 {n_classes}类树)...")

    classifier = HierarchicalClassifier(
        tree_config=TREE_CONFIG_2018,
        feature_modules=feature_modules,
        modulation_types=modulation_types,
        svm_kwargs={
            'kernel': 'rbf',
            'class_weight': 'balanced',
            'random_state': 42,
        },
    )

    # 打印树结构
    print("\n树结构:")
    _print_tree(TREE_CONFIG_2018, 'root', '')

    # ---- 4. 训练 ----
    print(f"\n[阶段 4/5] 训练分层分类器...")

    param_grid = {
        'C': [0.1, 1.0, 10, 100],
        'gamma': ['scale', 'auto', 0.01, 0.1, 1.0],
    }

    classifier.train(
        X_train, y_train,
        X_val=X_val, y_val=y_val,
        do_grid_search=not args.no_grid_search,
        param_grid=param_grid,
        cv_folds=3,
        verbose=True,
    )
    saved_model_path = classifier.save(
        args.model_path,
        metadata={
            'dataset': 'RadioML 2018.01A',
            'modulation_types': modulation_types,
            'snr_values_db': snr_list,
            'max_samples_per_snr_class': max_samples,
            'training_samples': int(len(y_train)),
        },
    )
    print(f"\n[模型] 分层模型已保存至: {saved_model_path}")

    # ---- 5. 评估 ----
    print(f"\n[阶段 5/5] 评估模型...")
    evaluator = Evaluator(class_names=modulation_types, figsize=(18, 15))

    # 验证集
    print("\n--- 验证集评估 ---")
    y_val_pred = classifier.predict(X_val)
    val_metrics = evaluator.compute_metrics(y_val, y_val_pred)
    evaluator.print_metrics(val_metrics)

    # 测试集
    print("\n--- 测试集评估 ---")
    y_test_pred = classifier.predict(X_test)
    test_metrics = evaluator.compute_metrics(y_test, y_test_pred)
    evaluator.print_metrics(test_metrics)

    # 逐层评估
    print("\n--- 逐层准确率 ---")
    layer_results = classifier.evaluate(X_test, y_test)
    print(f"{'节点':>18s} | {'任务':<30s} | {'类型':<8s} | {'准确率':>8s}")
    print("-" * 72)
    for node_name, acc in sorted(layer_results['layer_accuracies'].items()):
        cfg = TREE_CONFIG_2018.get(node_name, {})
        name = cfg.get('name', node_name)
        ntype = cfg.get('type', 'svm')
        print(f"{node_name:>18s} | {name:<30s} | {ntype:<8s} | {acc:>7.2%}")
    print("-" * 72)
    print(f"{'总体准确率':>18s} | {'':<30s} | {'':<8s} | {layer_results['overall_accuracy']:>7.2%}")

    # ---- 保存结果 ----
    os.makedirs(output_dir, exist_ok=True)

    # 混淆矩阵
    cm_path = os.path.join(output_dir, 'confusion_matrix_hierarchical_2018.png')
    evaluator.plot_confusion_matrix(
        y_test, y_test_pred, save_path=cm_path,
        title=f'RML2018 {n_classes}类分层分类混淆矩阵',
    )

    # 评估报告
    report_path = os.path.join(output_dir, 'eval_report_hierarchical_2018.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(f"RML2018 {n_classes}类分层 SVM 评估报告\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"测试集准确率：{test_metrics['accuracy']:.4f}\n")
        f.write(f"测试集 F1：{test_metrics['f1']:.4f}\n")
        f.write(f"训练总耗时：{classifier.total_training_time:.2f}s\n\n")
        f.write("逐层准确率：\n")
        for node_name, acc in sorted(layer_results['layer_accuracies'].items()):
            cfg = TREE_CONFIG_2018.get(node_name, {})
            name = cfg.get('name', node_name)
            f.write(f"  {node_name:>16s} ({name}): {acc:.4f}\n")
        f.write(f"\n  总体: {layer_results['overall_accuracy']:.4f}\n\n")
        f.write("训练时间：\n")
        for node_name, t in classifier.training_times.items():
            cfg = TREE_CONFIG_2018.get(node_name, {})
            name = cfg.get('name', node_name)
            f.write(f"  {node_name:>16s} ({name}): {t:.2f}s\n")
        f.write(f"\n  总训练时间: {classifier.total_training_time:.2f}s\n\n")
        f.write("分类报告：\n")
        f.write(test_metrics['classification_report'])

    print(f"\n[报告] 评估报告已保存至: {report_path}")
    print(f"[报告] 混淆矩阵已保存至: {cm_path}")

    # SNR 曲线（如果有 SNR 标签）
    if snrs_all is not None:
        _, _, test_idx = dataset.get_split_indices()
        test_snrs = snrs_all[test_idx]

        snr_curve_path = os.path.join(output_dir, 'accuracy_vs_snr.png')
        evaluator.plot_accuracy_vs_snr(
            y_test, y_test_pred, test_snrs,
            save_path=snr_curve_path,
            title=f'RML2018 {n_classes}类分层分类 SNR 准确率曲线',
        )
        print(f"[报告] SNR 准确率曲线已保存至: {snr_curve_path}")

    # 保存层准确率 JSON
    layer_json_path = os.path.join(output_dir, 'layer_accuracies_2018.json')
    with open(layer_json_path, 'w', encoding='utf-8') as f:
        json.dump({
            'layer_accuracies': layer_results['layer_accuracies'],
            'overall_accuracy': layer_results['overall_accuracy'],
            'overall_f1': layer_results['overall_f1'],
            'training_times': classifier.training_times,
            'total_training_time': classifier.total_training_time,
        }, f, ensure_ascii=False, indent=2)
    print(f"[报告] 层准确率已保存至: {layer_json_path}")

    # ---- 6. 自动生成实验日志 ----
    if args.log_name:
        _generate_experiment_log(
            log_name=args.log_name,
            log_desc=args.log_desc,
            layer_accuracies=layer_results['layer_accuracies'],
            overall_accuracy=layer_results['overall_accuracy'],
            overall_f1=layer_results['overall_f1'],
            total_training_time=classifier.total_training_time,
            training_times=classifier.training_times,
        )

    print("\n" + "=" * 70)
    print("  训练完成！")
    print("=" * 70)


def _generate_experiment_log(log_name, log_desc, layer_accuracies, overall_accuracy,
                               overall_f1, total_training_time, training_times):
    """自动生成实验日志 Markdown 文件"""
    from datetime import datetime
    date_str = datetime.now().strftime("%Y-%m-%d")
    file_name = f"{date_str}_{log_name.replace(' ', '_')}.md"
    log_dir = os.path.join(project_root, "results", "experiment_log")
    os.makedirs(log_dir, exist_ok=True)
    file_path = os.path.join(log_dir, file_name)

    if os.path.exists(file_path):
        base, ext = os.path.splitext(file_name)
        i = 1
        while os.path.exists(os.path.join(log_dir, f"{base}_{i}{ext}")):
            i += 1
        file_path = os.path.join(log_dir, f"{base}_{i}{ext}")

    # 节点名称映射
    node_names = {
        'root': '模拟 vs 数字',
        'analog': 'FM vs AM',
        'am_mods': 'AM 4类',
        'digital': '家族分类 (ASK/PSK/APSK/QAM/CPM)',
        'digital_ask': 'ASK子分类',
        'digital_psk': 'PSK子分类',
        'digital_apsk': 'APSK子分类',
        'digital_qam': 'QAM子分类',
        'digital_gmsk_oqpsk': 'GMSK/OQPSK',
    }

    lines = [
        f"# {log_name}",
        "",
        "## 基本信息",
        f"- **日期**: {date_str}",
        f"- **脚本**: scripts/train_hierarchical_2018.py",
        f"- **配置**: TREE_CONFIG_2018",
        "",
    ]
    if log_desc:
        lines += ["## 实验目的", log_desc, ""]

    lines += [
        "## 实验结果",
        "",
        "### 核心指标",
        f"| 指标 | 值 |",
        f"|:----|:--:|",
        f"| 总体准确率 | {overall_accuracy:.4f} |",
        f"| 总体F1 | {overall_f1:.4f} |",
        f"| 总训练时间 | {total_training_time:.2f}s |",
        "",
        "### 逐层准确率",
        "| 节点 | 任务 | 准确率 |",
        "|:----|:----|:-----:|",
    ]
    for node, acc in sorted(layer_accuracies.items()):
        name_lbl = node_names.get(node, node)
        lines.append(f"| {node:>16s} | {name_lbl} | **{acc:.2%}** |")

    lines += [
        "",
        "### 训练时间",
        "| 节点 | 时间 |",
        "|:----|:---:|",
    ]
    for node, t in sorted(training_times.items()):
        lines.append(f"| {node:>16s} | {t:.2f}s |")

    lines += [
        "",
        "## 分析",
        "_待补充_",
        "",
        "## 发现",
        "_待补充_",
        "",
        "## 下一步",
        "- [ ] 待补充",
        "",
    ]

    content = "\n".join(lines)
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(content)

    print(f"\n[实验日志] 已自动保存: {file_path}")


def _print_tree(tree_config, node_name, indent=''):
    """递归打印树结构"""
    node = tree_config[node_name]
    if node.get('leaf', False):
        print(f"{indent}└── [{node_name}] {node.get('name', '')} (leaf)")
        return

    ntype = node.get('type', 'svm')
    features = node.get('features', [])
    children = node.get('children', [])
    type_label = {'rule': '[规则]', 'svm': '[SVM]'}
    label = type_label.get(ntype, ntype)

    feat_str = f' [{", ".join(features)}]' if features else ''
    print(f"{indent}├── [{node_name}] {node.get('name', '')} ({label}){feat_str}")

    for i, child in enumerate(children):
        prefix = indent + ('    ' if i == len(children) - 1 else '│   ')
        _print_tree(tree_config, child, prefix)


if __name__ == '__main__':
    main()
