# ============================================================
# 分层 SVM 调制识别 —— 训练入口
# ============================================================
# 用法：
#   python scripts/train_hierarchical.py --config config/config.yaml
#   python scripts/train_hierarchical.py --no-grid-search
# ============================================================

import argparse
import os
import sys
import time
import yaml
import warnings
import json

import numpy as np

# 将项目根目录加入 sys.path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from src.feature_extraction.hoc import extract_hoc_features
from src.feature_extraction.constellation import extract_constellation_features
from src.feature_extraction.spectral import extract_spectral_features
from src.feature_extraction.instantaneous import extract_instantaneous_features, extract_instantaneous_fine_features
from src.feature_extraction.spectral import extract_spectral_fine_features
from src.feature_extraction.hoc_fine import extract_hoc_fine_features
from src.classification.hierarchical import HierarchicalClassifier, TREE_CONFIG
from src.data_loading.dataset import RadioMLDataset, DEFAULT_MODULATION_TYPES
from src.evaluation.metrics import Evaluator

warnings.filterwarnings('ignore')


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='分层 SVM 调制识别训练')

    parser.add_argument('--config', type=str, default=None,
                        help='YAML 配置文件路径')
    parser.add_argument('--no-grid-search', action='store_true',
                        help='跳过 GridSearchCV 自动调参')

    return parser.parse_args()


def load_config(args) -> dict:
    """
    加载配置

    参数
    ----------
    args : argparse.Namespace
        命令行参数

    返回
    -------
    config : dict
        配置字典
    """
    config = {
        'data': {
            'path': './data/train-00000-of-00001.parquet',
            'modulation_types': DEFAULT_MODULATION_TYPES,
            'snr_range': [-20, 30],
            'test_size': 0.2,
            'val_size': 0.1,
            'normalize': True,
            'max_length': 1024,
        },
        'features': {
            'normalize_cumulants': True,
            'include_ratios': True,
            'constellation': {'enabled': True, 'amplitude_bins': 20, 'phase_bins': 16},
            'spectral': {'enabled': True, 'n_fft': 256},
            'instantaneous': {'enabled': True},
        },
        'model': {
            'kernel': 'rbf',
            'class_weight': 'balanced',
            'random_state': 42,
        },
        'training': {
            'use_grid_search': True,
            'cv_folds': 5,
            'param_grid': {
                'C': [0.1, 1.0, 10, 100],
                'gamma': ['scale', 'auto', 0.01, 0.1, 1.0],
            },
        },
        'output': {
            'model_dir': './models',
            'result_dir': './results',
        },
    }

    if args.config and os.path.exists(args.config):
        with open(args.config, 'r', encoding='utf-8') as f:
            yaml_config = yaml.safe_load(f)
        if yaml_config:
            _deep_merge(config, yaml_config)
        print(f"[配置] 已加载配置文件：{args.config}")

    if args.no_grid_search:
        config['training']['use_grid_search'] = False

    return config


def _deep_merge(base: dict, override: dict):
    """递归合并两个字典"""
    for key, value in override.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value


def main():
    """主训练流程"""
    args = parse_args()
    config = load_config(args)
    np.random.seed(config['model']['random_state'])

    print("=" * 60)
    print("分层 SVM 调制识别训练")
    print("=" * 60)

    # ==================== 1. 加载数据 ====================
    print("\n[阶段 1/5] 加载数据...")
    data_cfg = config['data']

    dataset = RadioMLDataset(
        data_path=data_cfg['path'],
        modulation_types=data_cfg['modulation_types'],
        snr_range=tuple(data_cfg['snr_range']),
        test_size=data_cfg['test_size'],
        val_size=data_cfg['val_size'],
        random_state=config['model']['random_state'],
        max_length=data_cfg.get('max_length', 1024),
    )

    X_all, y_all, snrs_all = dataset.load()
    X_train, X_val, X_test, y_train, y_val, y_test = dataset.get_train_val_test()

    modulation_types = data_cfg['modulation_types']
    n_classes = len(modulation_types)

    print(f"[数据] 调制类型 ({n_classes} 类): {modulation_types}")

    # ==================== 2. 构建特征模块注册表 ====================
    print("\n[阶段 2/5] 注册特征提取模块...")

    feature_modules = {}
    feat_cfg = config['features']

    # HOC 始终启用
    def hoc_extractor(X):
        return extract_hoc_features(
            X,
            normalize=feat_cfg['normalize_cumulants'],
            include_ratios=feat_cfg['include_ratios'],
        )
    feature_modules['hoc'] = hoc_extractor
    print(f"  [hoc] 已注册 (normalize={feat_cfg['normalize_cumulants']}, ratios={feat_cfg['include_ratios']})")

    # 可选特征模块
    const_cfg = feat_cfg.get('constellation', {})
    if const_cfg.get('enabled', False):
        def const_extractor(X, ab=const_cfg.get('amplitude_bins', 20), pb=const_cfg.get('phase_bins', 16)):
            return extract_constellation_features(X, amplitude_bins=ab, phase_bins=pb)
        feature_modules['constellation'] = const_extractor
        print(f"  [constellation] 已注册 (bins={const_cfg.get('amplitude_bins', 20)}/{const_cfg.get('phase_bins', 16)})")
    else:
        print("  [constellation] 未启用")

    spec_cfg = feat_cfg.get('spectral', {})
    if spec_cfg.get('enabled', False):
        def spec_extractor(X, nfft=spec_cfg.get('n_fft', 256)):
            return extract_spectral_features(X, n_fft=nfft)
        feature_modules['spectral'] = spec_extractor
        print(f"  [spectral] 已注册 (n_fft={spec_cfg.get('n_fft', 256)})")
    else:
        print("  [spectral] 未启用")

    inst_cfg = feat_cfg.get('instantaneous', {})
    if inst_cfg.get('enabled', False):
        feature_modules['instantaneous'] = extract_instantaneous_features
        feature_modules['instantaneous_fine'] = extract_instantaneous_fine_features
        feature_modules['spectral_fine'] = extract_spectral_fine_features
        feature_modules['hoc_fine'] = extract_hoc_fine_features
        print("  [instantaneous] 已注册")
        print("  [instantaneous_fine] 已注册（AM-DSB vs WBFM 专用）")
        print("  [spectral_fine] 已注册（AM-DSB vs WBFM 专用）")
        print("  [hoc_fine] 已注册（AM-DSB vs WBFM C60/C40 特征）")
    else:
        print("  [instantaneous] 未启用")

    print(f"  共注册 {len(feature_modules)} 个特征模块")

    # ==================== 3. 创建分层分类器 ====================
    print("\n[阶段 3/5] 创建分层分类器...")

    model_cfg = config['model']
    train_cfg = config['training']

    classifier = HierarchicalClassifier(
        tree_config=TREE_CONFIG,
        feature_modules=feature_modules,
        modulation_types=modulation_types,
        svm_kwargs={
            'kernel': model_cfg['kernel'],
            'class_weight': model_cfg['class_weight'],
            'random_state': model_cfg['random_state'],
        },
    )

    # 打印树结构
    print("\n树结构：")
    _print_tree(TREE_CONFIG, 'root', indent='')

    # ==================== 4. 训练 ====================
    print("\n[阶段 4/5] 训练分层分类器...")

    classifier.train(
        X_train, y_train,
        X_val=X_val, y_val=y_val,
        do_grid_search=train_cfg['use_grid_search'],
        param_grid=config['training'].get('param_grid'),
        cv_folds=train_cfg['cv_folds'],
        verbose=True,
    )

    # ==================== 5. 评估 ====================
    print("\n[阶段 5/5] 评估模型...")
    evaluator = Evaluator(class_names=modulation_types)

    # ---- 5a. 在验证集上评估 ----
    print("\n--- 验证集评估 ---")
    y_val_pred = classifier.predict(X_val)
    val_metrics = evaluator.compute_metrics(y_val, y_val_pred)
    evaluator.print_metrics(val_metrics)

    # ---- 5b. 在测试集上评估 ----
    print("\n--- 测试集评估 ---")
    y_test_pred = classifier.predict(X_test)
    test_metrics = evaluator.compute_metrics(y_test, y_test_pred)
    evaluator.print_metrics(test_metrics)

    # ---- 5c. 逐层评估 ----
    print("\n--- 逐层评估 ---")
    layer_results = classifier.evaluate(X_test, y_test)
    print(f"{'节点':>14s} | {'任务':<20s} | {'准确率':>8s}")
    print("-" * 50)
    for node_name, acc in layer_results['layer_accuracies'].items():
        name = TREE_CONFIG[node_name]['name']
        print(f"{node_name:>14s} | {name:<20s} | {acc:>7.2%}")
    print("-" * 50)
    print(f"{'总体':>14s} | {'':<20s} | {layer_results['overall_accuracy']:>7.2%}")

    # ---- 5d. 对比报告 ----
    print("\n--- 分层 vs 直出 SVM 对比 ---")
    _print_comparison(test_metrics, val_metrics, layer_results)

    # ==================== 保存 ====================
    output_cfg = config['output']
    os.makedirs(output_cfg['model_dir'], exist_ok=True)
    os.makedirs(output_cfg['result_dir'], exist_ok=True)

    # 保存混淆矩阵
    cm_path = os.path.join(output_cfg['result_dir'], 'confusion_matrix_hierarchical.png')
    evaluator.plot_confusion_matrix(y_test, y_test_pred, save_path=cm_path,
                                    title='分层分类混淆矩阵')

    # 保存报告
    report_path = os.path.join(
        output_cfg['result_dir'], 'eval_report_hierarchical.txt'
    )
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("分层 SVM 调制识别评估报告\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"测试集准确率：{test_metrics['accuracy']:.4f}\n")
        f.write(f"测试集 F1：{test_metrics['f1']:.4f}\n")
        f.write(f"训练总耗时：{classifier.total_training_time:.2f}s\n\n")

        f.write("逐层准确率：\n")
        for node_name, acc in sorted(layer_results['layer_accuracies'].items()):
            name = TREE_CONFIG[node_name]['name']
            f.write(f"  {node_name:>12s} ({name}): {acc:.4f}\n")
        f.write(f"\n  总体: {layer_results['overall_accuracy']:.4f}\n\n")

        f.write("每层训练时间：\n")
        for node_name, t in classifier.training_times.items():
            name = TREE_CONFIG[node_name]['name']
            f.write(f"  {node_name:>12s} ({name}): {t:.2f}s\n")
        f.write(f"\n  总训练时间: {classifier.total_training_time:.2f}s\n\n")

        f.write("分类报告：\n")
        f.write(test_metrics['classification_report'])

    print(f"\n[报告] 评估报告已保存至：{report_path}")

    # 保存层准确率 JSON
    layer_json_path = os.path.join(
        output_cfg['result_dir'], 'layer_accuracies.json'
    )
    with open(layer_json_path, 'w', encoding='utf-8') as f:
        json.dump({
            'layer_accuracies': layer_results['layer_accuracies'],
            'overall_accuracy': layer_results['overall_accuracy'],
            'training_times': classifier.training_times,
            'total_training_time': classifier.total_training_time,
        }, f, ensure_ascii=False, indent=2)
    print(f"[报告] 层准确率已保存至：{layer_json_path}")

    print("\n" + "=" * 60)
    print("分层训练完成！")
    print("=" * 60)


def _print_tree(tree_config, node_name, indent=''):
    """递归打印树结构"""
    node = tree_config[node_name]
    if node.get('leaf', False):
        print(f"{indent}└── [{node_name}] {node.get('name', '')} (leaf)")
        return

    features = node.get('features', [])
    children = node.get('children', [])
    print(f"{indent}├── [{node_name}] {node.get('name', '')} [{', '.join(features)}]")

    for i, child in enumerate(children):
        prefix = indent + ('    ' if i == len(children) - 1 else '│   ')
        _print_tree(tree_config, child, prefix)


def _print_comparison(test_metrics, val_metrics, layer_results):
    """打印与原有方法的对比"""
    print(f"  {'指标':<20s} {'原有方法':>10s} {'分层方法':>10s} {'改进':>10s}")
    print("-" * 55)

    # 从 eval_report.txt 读取原有准确率（如果有）
    original_acc = None
    report_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'results', 'eval_report.txt',
    )
    if os.path.exists(report_path):
        with open(report_path, 'r', encoding='utf-8', errors='replace') as f:
            for line in f:
                if '测试集准确率' in line:
                    try:
                        original_acc = float(line.split('：')[-1].strip())
                    except (ValueError, IndexError):
                        pass
                    break

    original_acc = original_acc or 0.8667
    hier_acc = test_metrics['accuracy']
    diff = hier_acc - original_acc

    print(f"  {'测试准确率':<20s} {original_acc:>9.2%} {hier_acc:>9.2%} {diff:>+9.2%}")

    # 按类别比较 F1
    print(f"\n  各类别 F1 对比：")
    if 'f1_per_class' in test_metrics.get('f1_per_class', []):
        for i, f1 in enumerate(test_metrics['f1_per_class']):
            class_name = test_metrics.get('class_names', [''])[i] if 'class_names' in test_metrics else str(i)
            print(f"    {class_name:>8s}: {f1:.4f}")


if __name__ == '__main__':
    main()
