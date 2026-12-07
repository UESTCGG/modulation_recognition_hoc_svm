# ============================================================
# RML2018 23类分层 SVM 调制识别 —— 训练入口
# ============================================================
# 用法：
#   python scripts/train_hierarchical_2018.py
#   python scripts/train_hierarchical_2018.py --snr-min 10 --no-grid-search
# ============================================================

import argparse
import copy
import hashlib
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
from src.classification.radioml2018 import (
    create_radioml2018_feature_modules,
    create_radioml2018_hybrid_modules,
)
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
    parser.add_argument(
        '--qam-hybrid-config', type=str, default='',
        help='启用 digital_qam 混合节点的纯 JSON 配置路径；'
             '仅在给定 13 类配置使用')
    parser.add_argument(
        '--skip-test-eval', action='store_true',
        help='保存模型后只评估 val，不计算任何 test 指标（正式测试另跑）')
    parser.add_argument(
        '--split-manifest', type=str,
        default=os.path.join(
            project_root, 'results', 'qam85_iq', 'manifest',
            'split_all13.npz'),
        help='--qam-hybrid-config 模式下用于核对的 fixed split 清单')
    return parser.parse_args()


def _sha256_raw_x_sorted(X_loaded: np.ndarray) -> str:
    """按 manifest 指纹定义计算 (n,2,1024) 原始 HDF5 字节 SHA256。

    已加载帧是 (n,2,1024)，manifest 的 x_raw_sha256 是对 HDF5 原始
    (n,1024,2) C-order 字节计算的；这里转置回去。
    """
    raw = np.ascontiguousarray(X_loaded.transpose(0, 2, 1))
    return hashlib.sha256(raw.tobytes(order='C')).hexdigest()


def _load_legacy_train_val_only(
    data_path: str,
    modulation_types,
    snr_list,
    max_samples: int,
    split_manifest_path: str,
    seed: int = 42,
    test_size: float = 0.2,
    val_size: float = 0.1,
):
    """只读 train/val 波形，复刻 legacy RadioMLDataset 划分与顺序。

    - 用 Z/Y 重建 13 类行号（不读 X）；
    - 用与 RadioMLDataset.get_split_indices 相同的两次
      train_test_split 复刻 train/val/test 位置索引；
    - 与 split_all13.npz 的行号/标签/SNR 逐项比对；
    - 只用 load_rows_as_iq 读 train/val 的 X，并按 legacy train_idx /
      val_idx 顺序还原；test 波形完全不读。
    """
    from sklearn.model_selection import train_test_split
    from src.classification.qam_iq_85 import (
        RML2018_13_TYPES,
        reconstruct_13class_row_ids,
        load_rows_as_iq,
        sha256_row_ids,
        sha256_file,
    )

    if list(modulation_types) != list(RML2018_13_TYPES):
        raise ValueError(
            "QAM 混合树只允许精确 13 类且顺序固定；"
            f"实际 {list(modulation_types)}")
    if list(snr_list) != list(range(10, 32, 2)):
        raise ValueError(
            f"QAM 混合树只允许 SNR 10..30 步长 2；实际 {list(snr_list)}")
    if int(max_samples) != 200:
        raise ValueError(
            f"QAM 混合树只允许每 SNR 每类 200 帧；实际 {max_samples}")

    row_ids, y_all, snr_all = reconstruct_13class_row_ids(
        data_path=data_path,
        modulation_types=list(modulation_types),
        snr_list=list(snr_list),
        max_samples_per_snr_class=int(max_samples),
        seed=seed,
    )
    indices = np.arange(len(y_all), dtype=np.int64)
    train_val_idx, test_idx = train_test_split(
        indices, test_size=test_size, random_state=seed, stratify=y_all)
    train_idx, val_idx = train_test_split(
        train_val_idx, test_size=val_size / (1.0 - test_size),
        random_state=seed, stratify=y_all[train_val_idx])
    split_idx = {'train': train_idx, 'val': val_idx, 'test': test_idx}
    counts = {name: int(len(idx)) for name, idx in split_idx.items()}
    if counts != {'train': 20020, 'val': 2860, 'test': 5720}:
        raise AssertionError(f"legacy split 规模异常: {counts}")

    # 与 fixed manifest 逐项比对（test 只比行号/标签/SNR，不读波形）。
    if not os.path.isfile(split_manifest_path):
        raise FileNotFoundError(f"split manifest 缺失: {split_manifest_path}")
    man = np.load(split_manifest_path, allow_pickle=False)
    if 'modulation_types' in man.files:
        man_types = [str(v) for v in man['modulation_types'].tolist()]
        if man_types != list(modulation_types):
            raise AssertionError(
                f"manifest 类顺序与训练类顺序不一致: {man_types}")
    manifest_match = {}
    fingerprints_path = os.path.join(
        os.path.dirname(os.path.abspath(split_manifest_path)),
        'fingerprints.json')
    fingerprints = {}
    if os.path.isfile(fingerprints_path):
        with open(fingerprints_path, 'r', encoding='utf-8') as f:
            fingerprints = json.load(f)
    for name in ('train', 'val', 'test'):
        pos = np.sort(split_idx[name])
        ids = row_ids[pos]
        y = y_all[pos]
        snr = snr_all[pos]
        man_ids = man[f'{name}_row_ids'].astype(np.int64)
        man_y = man[f'{name}_y13'].astype(np.int64)
        man_snr = man[f'{name}_snr'].astype(np.float32)
        if not np.array_equal(ids, man_ids):
            raise AssertionError(f"{name} row_ids 与 manifest 不一致")
        if not np.array_equal(y, man_y):
            raise AssertionError(f"{name} 标签与 manifest 不一致")
        if not np.array_equal(snr, man_snr):
            raise AssertionError(f"{name} SNR 与 manifest 不一致")
        manifest_match[name] = {
            'row_ids_equal': True,
            'labels_equal': True,
            'snr_equal': True,
            'row_ids_sha256': sha256_row_ids(ids),
        }
    man.close()

    # 只读取 train/val 波形。load_rows_as_iq 要求 row_ids 严格升序。
    sorted_train_ids = np.sort(row_ids[train_idx])
    sorted_val_ids = np.sort(row_ids[val_idx])
    X_train_sorted = load_rows_as_iq(data_path, sorted_train_ids)
    X_val_sorted = load_rows_as_iq(data_path, sorted_val_ids)
    # 恢复 legacy train_idx / val_idx 顺序（与旧 dataset 的 X[train_idx] 一致）。
    train_rank = np.searchsorted(sorted_train_ids, row_ids[train_idx])
    val_rank = np.searchsorted(sorted_val_ids, row_ids[val_idx])
    X_train = np.ascontiguousarray(X_train_sorted[train_rank])
    X_val = np.ascontiguousarray(X_val_sorted[val_rank])
    y_train = y_all[train_idx].astype(np.int32)
    y_val = y_all[val_idx].astype(np.int32)

    audit = {
        'legacy_split_counts': counts,
        'waveforms_loaded': ['train', 'val'],
        'test_waveforms_loaded': False,
        'manifest_path': os.path.abspath(split_manifest_path),
        'manifest_sha256': sha256_file(split_manifest_path),
        'manifest_match': manifest_match,
        'train_row_ids_sha256': sha256_row_ids(
            row_ids[np.sort(train_idx)]),
        'val_row_ids_sha256': sha256_row_ids(
            row_ids[np.sort(val_idx)]),
        'test_row_ids_sha256': sha256_row_ids(
            row_ids[np.sort(test_idx)]),
        'train_x_raw_sha256': _sha256_raw_x_sorted(X_train_sorted),
        'val_x_raw_sha256': _sha256_raw_x_sorted(X_val_sorted),
        'test_x_raw_sha256': 'not_loaded_by_protocol',
    }
    if fingerprints:
        for name, xkey in (
                ('train', 'train_x_raw_sha256'),
                ('val', 'val_x_raw_sha256')):
            expected = fingerprints.get('all13', {}).get(name, {}).get(
                'x_raw_sha256')
            if expected and audit[xkey] != expected:
                raise AssertionError(
                    f"{name} 原始 IQ SHA256 与 fingerprints 不一致："
                    f"{audit[xkey]} != {expected}")
            audit[f'{name}_x_raw_sha256_expected'] = expected
    return X_train, y_train, X_val, y_val, audit


def main():
    args = parse_args()
    output_dir = os.path.abspath(args.output_dir)
    qam_hybrid_enabled = bool(args.qam_hybrid_config)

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

    # 混合树模式在读任何波形前先收紧本轮协议。
    if qam_hybrid_enabled:
        from src.classification.qam_iq_85 import (
            RML2018_13_TYPES,
            SNR_LIST,
            MAX_SAMPLES_PER_SNR_CLASS,
        )
        if list(modulation_types) != list(RML2018_13_TYPES):
            raise ValueError(
                "QAM 混合树只允许本轮精确 13 类且顺序固定；"
                f"实际 {modulation_types}")
        if args.quick:
            raise ValueError("QAM 混合树正式训练不允许 --quick")
        if list(snr_list) != list(SNR_LIST):
            raise ValueError(
                f"QAM 混合树只允许 SNR {SNR_LIST}；实际 {snr_list}")
        if int(max_samples) != int(MAX_SAMPLES_PER_SNR_CLASS):
            raise ValueError(
                "QAM 混合树只允许每 SNR 每类 "
                f"{MAX_SAMPLES_PER_SNR_CLASS} 帧；实际 {max_samples}")
        if args.no_grid_search:
            raise ValueError(
                "QAM 混合树正式训练必须保留 GridSearchCV（3 折）")
        if not args.skip_test_eval:
            raise ValueError(
                "QAM 混合树训练必须使用 --skip-test-eval；"
                "test 由模型冻结后的独立验收脚本计分")
        if '256QAM' in modulation_types:
            raise ValueError("本轮 13 类树不允许 256QAM")
        missing_qam = [m for m in ('16QAM', '32QAM', '64QAM', '128QAM')
                       if m not in modulation_types]
        if missing_qam:
            raise ValueError(f"13 类树缺少 QAM 候选: {missing_qam}")
        print("  [协议] 13 类 / SNR 10..30 步长 2 / 每格 200 / "
              "GridSearchCV 3 折 / 仅读 train+val 波形")

    print(f"\n[阶段 1/5] 加载数据: SNR={snr_list}, max_samples={max_samples}")
    print(f"  调制类型 ({n_classes} 类): {modulation_types[:5]}...{modulation_types[-5:]}")

    if qam_hybrid_enabled:
        X_train, y_train, X_val, y_val, split_audit = \
            _load_legacy_train_val_only(
                data_path=DATA_PATH,
                modulation_types=modulation_types,
                snr_list=snr_list,
                max_samples=max_samples,
                split_manifest_path=args.split_manifest,
            )
        X_test = y_test = None
        snrs_all = None
        dataset = None
        os.makedirs(output_dir, exist_ok=True)
        split_audit_path = os.path.join(
            output_dir, 'split_audit_svm.json')
        with open(split_audit_path, 'w', encoding='utf-8') as f:
            json.dump(split_audit, f, ensure_ascii=False, indent=2)
        print(f"  训练集: {X_train.shape[0]}, 验证集: {X_val.shape[0]}, "
              f"测试集: 未加载（正式验收脚本冻结后读取）")
        print(f"  [协议] train/val 原始 IQ SHA256 与 manifest 已核对；"
              f"audit={split_audit_path}")
    else:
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
        X_train, X_val, X_test, y_train, y_val, y_test = \
            dataset.get_train_val_test()

        print(f"  训练集: {X_train.shape[0]}, 验证集: "
              f"{X_val.shape[0]}, 测试集: {X_test.shape[0]}")

    # ---- 2. 注册特征模块 ----
    print(f"\n[阶段 2/5] 注册特征模块...")
    feature_modules = create_radioml2018_feature_modules()
    for name in feature_modules:
        print(f"  [{name}] 已注册")

    # ---- 3. 创建分层分类器 ----
    print(f"\n[阶段 3/5] 创建分层分类器 (RML2018 {n_classes}类树)...")

    tree_config = TREE_CONFIG_2018
    hybrid_modules = None
    if qam_hybrid_enabled:
        hybrid_config_path = os.path.abspath(args.qam_hybrid_config)
        if not os.path.isfile(hybrid_config_path):
            raise FileNotFoundError(
                f"混合节点配置缺失: {hybrid_config_path}")
        with open(hybrid_config_path, 'r', encoding='utf-8') as f:
            hybrid_config = json.load(f)
        if hybrid_config.get('kind') != 'qam_iq_hybrid':
            raise ValueError(
                "仅支持 digital_qam 的 qam_iq_hybrid 节点，"
                f"实际 kind={hybrid_config.get('kind')!r}")
        tree_config = copy.deepcopy(TREE_CONFIG_2018)
        tree_config['digital_qam']['type'] = 'hybrid'
        tree_config['digital_qam']['hybrid'] = hybrid_config
        tree_config['digital_qam']['name'] = \
            'QAM 四阶混合判决 (IQ ResNet + 幅度 Rice)'
        hybrid_modules = create_radioml2018_hybrid_modules()
        print(f"  [hybrid] digital_qam 已启用 QAM IQ 混合判决")
        print(f"  [hybrid] checkpoint_sha256 = "
              f"{hybrid_config.get('checkpoint_sha256')}")
        print(f"  [hybrid] best_epoch = {hybrid_config.get('best_epoch')}, "
              f"seed = {hybrid_config.get('seed')}")

    model_dir = os.path.dirname(os.path.abspath(args.model_path))
    classifier = HierarchicalClassifier(
        tree_config=tree_config,
        feature_modules=feature_modules,
        modulation_types=modulation_types,
        svm_kwargs={
            'kernel': 'rbf',
            'class_weight': 'balanced',
            'random_state': 42,
        },
        hybrid_modules=hybrid_modules,
        model_dir=model_dir,
    )

    # 打印树结构
    print("\n树结构:")
    _print_tree(tree_config, 'root', '')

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
            'qam_hybrid_enabled': qam_hybrid_enabled,
            'qam_hybrid_node': 'digital_qam' if qam_hybrid_enabled else None,
            'qam_hybrid_best_epoch': (
                hybrid_config.get('best_epoch')
                if qam_hybrid_enabled else None),
            'qam_hybrid_seed': (
                hybrid_config.get('seed')
                if qam_hybrid_enabled else None),
        },
    )
    print(f"\n[模型] 分层模型已保存至: {saved_model_path}")

    # ---- 5. 评估 ----
    print(f"\n[阶段 5/5] 评估模型...")
    evaluator = Evaluator(class_names=modulation_types, figsize=(18, 15))
    os.makedirs(output_dir, exist_ok=True)

    # 验证集
    print("\n--- 验证集评估 ---")
    y_val_pred = classifier.predict(X_val)
    val_metrics = evaluator.compute_metrics(y_val, y_val_pred)
    evaluator.print_metrics(val_metrics)

    if args.skip_test_eval:
        print("\n[协议] --skip-test-eval：只评估 val，不计算任何 test 指标")
        layer_results = classifier.evaluate(X_val, y_val)
        print(f"{'节点':>18s} | {'任务':<30s} | {'类型':<8s} | {'准确率':>8s}")
        print("-" * 72)
        for node_name, acc in sorted(layer_results['layer_accuracies'].items()):
            cfg = tree_config.get(node_name, {})
            name = cfg.get('name', node_name)
            ntype = cfg.get('type', 'svm')
            print(f"{node_name:>18s} | {name:<30s} | {ntype:<8s} | {acc:>7.2%}")
        print("-" * 72)
        print(f"{'验证集准确率':>18s} | {'':<30s} | {'':<8s} | "
              f"{layer_results['overall_accuracy']:>7.2%}")
        report_path = os.path.join(output_dir, 'eval_report_val.txt')
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(f"RML2018 {n_classes}类分层模型验证集评估报告\n")
            f.write("=" * 70 + "\n\n")
            f.write(f"验证集准确率：{val_metrics['accuracy']:.4f}\n")
            f.write(f"验证集 F1：{val_metrics['f1']:.4f}\n")
            f.write(f"训练总耗时：{classifier.total_training_time:.2f}s\n\n")
            f.write("逐层准确率（验证集）：\n")
            for node_name, acc in sorted(
                    layer_results['layer_accuracies'].items()):
                cfg = tree_config.get(node_name, {})
                name = cfg.get('name', node_name)
                f.write(f"  {node_name:>16s} ({name}): {acc:.4f}\n")
            f.write(f"\n  总体: {layer_results['overall_accuracy']:.4f}\n\n")
            f.write("训练时间：\n")
            for node_name, t in classifier.training_times.items():
                cfg = tree_config.get(node_name, {})
                name = cfg.get('name', node_name)
                f.write(f"  {node_name:>16s} ({name}): {t:.2f}s\n")
            f.write(f"\n  总训练时间: "
                    f"{classifier.total_training_time:.2f}s\n\n")
            f.write("分类报告：\n")
            f.write(val_metrics['classification_report'])
        layer_json_path = os.path.join(
            output_dir, 'layer_accuracies_val.json')
        with open(layer_json_path, 'w', encoding='utf-8') as f:
            json.dump({
                'layer_accuracies': layer_results['layer_accuracies'],
                'layer_distribution': layer_results['layer_distribution'],
                'overall_accuracy': layer_results['overall_accuracy'],
                'overall_f1': layer_results['overall_f1'],
                'training_times': classifier.training_times,
                'total_training_time': classifier.total_training_time,
                'qam_hybrid_enabled': qam_hybrid_enabled,
            }, f, ensure_ascii=False, indent=2)
        print(f"[报告] 验证集逐层结果已保存至: {layer_json_path}")
    else:
        # 测试集（正式计分；本任务默认跳过，由独立验收脚本在冻结后运行）
        print("\n--- 测试集评估 ---")
        y_test_pred = classifier.predict(X_test)
        test_metrics = evaluator.compute_metrics(y_test, y_test_pred)
        evaluator.print_metrics(test_metrics)

        # 逐层评估
        print("\n--- 逐层准确率 ---")
        layer_results = classifier.evaluate(X_test, y_test)
        print(f"{'节点':>18s} | {'任务':<30s} | {'类型':<8s} | {'准确率':>8s}")
        print("-" * 72)
        for node_name, acc in sorted(
                layer_results['layer_accuracies'].items()):
            cfg = tree_config.get(node_name, {})
            name = cfg.get('name', node_name)
            ntype = cfg.get('type', 'svm')
            print(f"{node_name:>18s} | {name:<30s} | {ntype:<8s} | {acc:>7.2%}")
        print("-" * 72)
        print(f"{'总体准确率':>18s} | {'':<30s} | {'':<8s} | "
              f"{layer_results['overall_accuracy']:>7.2%}")

        # 混淆矩阵
        cm_path = os.path.join(
            output_dir, 'confusion_matrix_hierarchical_2018.png')
        evaluator.plot_confusion_matrix(
            y_test, y_test_pred, save_path=cm_path,
            title=f'RML2018 {n_classes}类分层分类混淆矩阵',
        )

        # 评估报告
        report_path = os.path.join(
            output_dir, 'eval_report_hierarchical_2018.txt')
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(f"RML2018 {n_classes}类分层模型评估报告\n")
            f.write("=" * 70 + "\n\n")
            f.write(f"测试集准确率：{test_metrics['accuracy']:.4f}\n")
            f.write(f"测试集 F1：{test_metrics['f1']:.4f}\n")
            f.write(f"训练总耗时：{classifier.total_training_time:.2f}s\n\n")
            f.write("逐层准确率：\n")
            for node_name, acc in sorted(
                    layer_results['layer_accuracies'].items()):
                cfg = tree_config.get(node_name, {})
                name = cfg.get('name', node_name)
                f.write(f"  {node_name:>16s} ({name}): {acc:.4f}\n")
            f.write(f"\n  总体: {layer_results['overall_accuracy']:.4f}\n\n")
            f.write("训练时间：\n")
            for node_name, t in classifier.training_times.items():
                cfg = tree_config.get(node_name, {})
                name = cfg.get('name', node_name)
                f.write(f"  {node_name:>16s} ({name}): {t:.2f}s\n")
            f.write(f"\n  总训练时间: "
                    f"{classifier.total_training_time:.2f}s\n\n")
            f.write("分类报告：\n")
            f.write(test_metrics['classification_report'])

        print(f"\n[报告] 评估报告已保存至: {report_path}")
        print(f"[报告] 混淆矩阵已保存至: {cm_path}")

        # SNR 曲线（如果有 SNR 标签）
        if snrs_all is not None:
            _, _, test_idx = dataset.get_split_indices()
            test_snrs = snrs_all[test_idx]

            snr_curve_path = os.path.join(
                output_dir, 'accuracy_vs_snr.png')
            evaluator.plot_accuracy_vs_snr(
                y_test, y_test_pred, test_snrs,
                save_path=snr_curve_path,
                title=f'RML2018 {n_classes}类分层分类 SNR 准确率曲线',
            )
            print(f"[报告] SNR 准确率曲线已保存至: {snr_curve_path}")

        # 保存层准确率 JSON
        layer_json_path = os.path.join(
            output_dir, 'layer_accuracies_2018.json')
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
    type_label = {'rule': '[规则]', 'svm': '[SVM]', 'hybrid': '[混合]'}
    label = type_label.get(ntype, ntype)

    feat_str = f' [{", ".join(features)}]' if features else ''
    print(f"{indent}├── [{node_name}] {node.get('name', '')} ({label}){feat_str}")

    for i, child in enumerate(children):
        prefix = indent + ('    ' if i == len(children) - 1 else '│   ')
        _print_tree(tree_config, child, prefix)


if __name__ == '__main__':
    main()
