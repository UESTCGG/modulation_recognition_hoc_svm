"""
分层调制识别分类器（Hierarchical SVM + Rule Classifier）

支持三种节点类型：
  - 'rule': 阈值规则节点（包络检测、谱对称性、载波检测），无训练
  - 'svm': SVM 节点，使用 scikit-learn SVC，自动 GridSearch
  - 'hybrid': 外部运行时节点（如 QAM IQ 混合判决），经典模型中只存纯配置

支持两个数据集：
  - RML2016 11 类（TREE_CONFIG_2016）
  - RML2018 23 类（TREE_CONFIG_2018）

RML2018 23类树结构：
  root: 模拟 vs 数字 (SVM, 98维特征: 24+42+10+10+7+1+4)
    ├── analog: FM vs AM (SVM, 25维双域特征: 10+10+5)
    │   ├── fm_leaf (FM)
    │   └── am_mods: AM 4类 (SVM, 25维双域特征: 10+10+5)
    │       ├── am_ssb_wc
    │       ├── am_ssb_sc
    │       ├── am_dsb_wc
    │       └── am_dsb_sc
    └── digital: 18类数字调制 (SVM, 94维特征: 24+42+10+10+7+1)
"""

import time
import os
import tempfile
import numpy as np
import joblib
from typing import Dict, List, Optional, Tuple, Callable, Union

from sklearn.metrics import accuracy_score, f1_score, classification_report

from .svm_classifier import SVMClassifier


# ============================================================
# 规则函数注册表
# ============================================================

def _import_rule_functions():
    """延迟导入规则函数，避免循环依赖"""
    # 使用绝对导入，因为 src/ 被加到 sys.path 中
    from src.feature_extraction.envelope import classify_by_envelope  # type: ignore
    from src.feature_extraction.spectral import classify_by_spectral_symmetry, classify_by_carrier  # type: ignore
    return {
        'classify_by_envelope': classify_by_envelope,
        'classify_by_spectral_symmetry': classify_by_spectral_symmetry,
        'classify_by_carrier': classify_by_carrier,
    }


RULE_REGISTRY = _import_rule_functions()


# ============================================================
# RML2018 23 类常量
# ============================================================

RML2018_24_TYPES = [
    'OOK', '4ASK', '8ASK', 'BPSK', 'QPSK', '8PSK', '16APSK', '32PSK',
    '32APSK', '64APSK', '128APSK', '16QAM', '32QAM', '64QAM', '128QAM',
    '256QAM', 'AM-SSB-WC', 'AM-SSB-SC', 'AM-DSB-WC', 'AM-DSB-SC', 'FM',
    'GMSK', 'OQPSK',
    '16APSK',  # col 23: 与 col6 重复
]
RML2018_UNIQUE_TYPES = RML2018_24_TYPES[:23]  # 23 个唯一类型


# ============================================================
# 树配置
# ============================================================

# ---- RML2018 23 类分层树 ----
TREE_CONFIG_2018: Dict = {
    'root': {
        'name': '模拟 vs 数字 (SVM + 轨迹连续特征)',
        'type': 'svm',
        'children': ['analog', 'digital'],
        'features': ['hoc', 'constellation', 'spectral', 'instantaneous', 'envelope', 'cyclo', 'trajectory'],
        # 24 + 42 + 10 + 10 + 7 + 1 + 4 = 98 维
    },
    'analog': {
        'name': 'FM vs AM (SVM, 双域特征)',
        'type': 'svm',
        'children': ['fm_leaf', 'am_mods'],
        'features': ['amplitude_domain', 'phase_domain', 'cross_domain'],
        # 10 + 10 + 5 = 25 维（双域+跨域）
    },
    'fm_leaf': {
        'leaf': True,
        'name': 'FM',
    },
    'am_mods': {
        'name': 'AM 4 类分类 (SSB-WC/SC, DSB-WC/SC)',
        'type': 'svm',
        'children': ['am_ssb_wc', 'am_ssb_sc', 'am_dsb_wc', 'am_dsb_sc'],
        'features': ['amplitude_domain', 'phase_domain', 'cross_domain'],
        # 10 + 10 + 5 = 25 维（双域+跨域）
    },
    'am_ssb_wc': {'leaf': True, 'name': 'AM-SSB-WC'},
    'am_ssb_sc': {'leaf': True, 'name': 'AM-SSB-SC'},
    'am_dsb_wc': {'leaf': True, 'name': 'AM-DSB-WC'},
    'am_dsb_sc': {'leaf': True, 'name': 'AM-DSB-SC'},
    'digital': {
        'name': '数字调制家族分类 (ASK/PSK/APSK/QAM/CPM)',
        'type': 'svm',
        'children': ['digital_ask', 'digital_psk', 'digital_apsk', 'digital_qam', 'digital_gmsk_oqpsk'],
        'features': ['hoc', 'constellation', 'spectral', 'instantaneous', 'envelope', 'cyclo'],
        'dual_routing': {'pair': (1, 2)},  # PSK(child=1) ↔ APSK(child=2)
        # 94 维
    },
    'digital_ask': {
        'name': 'ASK 子分类 (OOK/4ASK/8ASK)',
        'type': 'svm',
        'children': ['ook', 'ask4', 'ask8'],
        'features': ['hoc', 'constellation', 'spectral', 'instantaneous', 'envelope', 'cyclo'],
        # 94 维
    },
    'digital_psk': {
        'name': 'PSK 子分类 (BPSK/QPSK/8PSK/32PSK + 16APSK纠正)',
        'type': 'svm',
        'children': ['bpsk', 'qpsk', 'psk8', 'psk32', 'apsk16'],
        'features': ['psk_trimmed_features'],
        'force_inject': {
            '16APSK': 'apsk16',  # Inject all 16APSK samples, label them as 'apsk16' leaf
        },
        # 46 维（PSK48+C80 修剪版, 去掉4个负贡献特征 + 5类含16APSK纠正）
    },
    'digital_apsk': {
        'name': 'APSK 子分类 (16/32/64/128APSK)',
        'type': 'svm',
        'children': ['apsk16', 'apsk32', 'apsk64', 'apsk128'],
        'features': ['hoc', 'constellation', 'spectral', 'instantaneous', 'envelope', 'cyclo'],
        # 94 维
    },
    'digital_qam': {
        'name': 'QAM 子分类 (16/32/64/128/256QAM)',
        'type': 'svm',
        'children': ['qam16', 'qam32', 'qam64', 'qam128', 'qam256'],
        'features': ['hoc', 'constellation', 'spectral', 'instantaneous', 'envelope', 'cyclo'],
        # 94 维
    },
    'digital_gmsk_oqpsk': {
        'name': 'GMSK/OQPSK 子分类',
        'type': 'svm',
        'children': ['gmsk', 'oqpsk'],
        'features': ['hoc', 'constellation', 'spectral', 'instantaneous', 'envelope', 'cyclo'],
        # 94 维
    },
    'ook':     {'leaf': True, 'name': 'OOK'},
    'ask4':    {'leaf': True, 'name': '4ASK'},
    'ask8':    {'leaf': True, 'name': '8ASK'},
    'bpsk':    {'leaf': True, 'name': 'BPSK'},
    'qpsk':    {'leaf': True, 'name': 'QPSK'},
    'psk8':    {'leaf': True, 'name': '8PSK'},
    'apsk16':  {'leaf': True, 'name': '16APSK'},
    'psk32':   {'leaf': True, 'name': '32PSK'},
    'apsk32':  {'leaf': True, 'name': '32APSK'},
    'apsk64':  {'leaf': True, 'name': '64APSK'},
    'apsk128': {'leaf': True, 'name': '128APSK'},
    'qam16':   {'leaf': True, 'name': '16QAM'},
    'qam32':   {'leaf': True, 'name': '32QAM'},
    'qam64':   {'leaf': True, 'name': '64QAM'},
    'qam128':  {'leaf': True, 'name': '128QAM'},
    'qam256':  {'leaf': True, 'name': '256QAM'},
    'gmsk':    {'leaf': True, 'name': 'GMSK'},
    'oqpsk':   {'leaf': True, 'name': 'OQPSK'},
}

# ---- RML2016 11 类分层树（向后兼容） ----
TREE_CONFIG_2016: Dict = {
    'root': {
        'name': '模拟 vs 数字',
        'type': 'svm',
        'children': ['analog', 'digital'],
        'features': ['hoc', 'constellation', 'spectral', 'instantaneous'],
    },
    'analog': {
        'name': 'AM-SSB vs 对称谱模拟调制',
        'type': 'svm',
        'children': ['am_ssb', 'dsb_vs_fm'],
        'features': ['spectral'],
    },
    'dsb_vs_fm': {
        'name': 'AM-DSB vs WBFM',
        'type': 'svm',
        'children': ['am_dsb', 'fm_wbfm'],
        'features': ['instantaneous_fine', 'spectral_fine', 'hoc_fine'],
    },
    'digital': {
        'name': '数字调制分类',
        'type': 'svm',
        'children': ['bpsk', 'qpsk', '8psk', 'cpfsk', 'gfsk', 'qam16', 'qam64', 'pam4'],
        'features': ['hoc', 'constellation', 'spectral', 'instantaneous'],
    },
    'bpsk':   {'leaf': True, 'name': 'BPSK'},
    'qpsk':   {'leaf': True, 'name': 'QPSK'},
    '8psk':   {'leaf': True, 'name': '8PSK'},
    'cpfsk':  {'leaf': True, 'name': 'CPFSK'},
    'gfsk':   {'leaf': True, 'name': 'GFSK'},
    'qam16':  {'leaf': True, 'name': 'QAM16'},
    'qam64':  {'leaf': True, 'name': 'QAM64'},
    'pam4':   {'leaf': True, 'name': 'PAM4'},
    'am_dsb': {'leaf': True, 'name': 'AM-DSB'},
    'am_ssb': {'leaf': True, 'name': 'AM-SSB'},
    'fm_wbfm': {'leaf': True, 'name': 'WBFM'},
}

# ============================================================
# 12 类分层树（用户项目：AM/FM/BPSK/ASK/2FSK/4FSK/MSK/GMSK/QPSK/8PSK/16QAM/64QAM）
# ============================================================

TREE_CONFIG_12CLASS: Dict = {
    'root': {
        'name': '模拟 vs 数字',
        'type': 'svm',
        'children': ['analog', 'digital'],
        'features': ['hoc', 'constellation', 'spectral', 'instantaneous', 'envelope', 'cyclo', 'trajectory'],
        # 94~98 维
    },
    'analog': {
        'name': 'AM vs FM',
        'type': 'svm',
        'children': ['am_leaf', 'fm_leaf'],
        'features': ['amplitude_domain', 'phase_domain', 'cross_domain'],
        # 25 维
    },
    'am_leaf':  {'leaf': True, 'name': 'AM'},
    'fm_leaf':  {'leaf': True, 'name': 'FM'},

    'digital': {
        'name': '数字调制家族分类 (ASK/PSK/FSK+CPM/QAM)',
        'type': 'svm',
        'children': ['ask_leaf', 'psk_group', 'fsk_cpm_group', 'qam_group'],
        'features': ['hoc', 'constellation', 'spectral', 'instantaneous', 'envelope', 'cyclo'],
        # 94 维
    },
    'ask_leaf':  {'leaf': True, 'name': 'ASK'},

    'psk_group': {
        'name': 'PSK 子分类 (BPSK/QPSK/8PSK)',
        'type': 'svm',
        'children': ['bpsk_leaf', 'qpsk_leaf', 'psk8_leaf'],
        'features': ['hoc', 'constellation', 'spectral', 'instantaneous', 'envelope', 'cyclo'],
        # 94 维
    },
    'fsk_cpm_group': {
        'name': 'FSK+CPM 子分类 (2FSK/4FSK/MSK/GMSK)',
        'type': 'svm',
        'children': ['fsk2_leaf', 'fsk4_leaf', 'msk_leaf', 'gmsk_leaf'],
        'features': ['hoc', 'constellation', 'spectral', 'instantaneous', 'envelope', 'cyclo'],
        # 94 维
    },
    'qam_group': {
        'name': 'QAM 子分类 (16QAM/64QAM)',
        'type': 'svm',
        'children': ['qam16_leaf', 'qam64_leaf'],
        'features': ['hoc', 'constellation', 'spectral', 'instantaneous', 'envelope', 'cyclo'],
        # 94 维
    },

    'bpsk_leaf':  {'leaf': True, 'name': 'BPSK'},
    'qpsk_leaf':  {'leaf': True, 'name': 'QPSK'},
    'psk8_leaf':  {'leaf': True, 'name': '8PSK'},
    'fsk2_leaf':  {'leaf': True, 'name': '2FSK'},
    'fsk4_leaf':  {'leaf': True, 'name': '4FSK'},
    'msk_leaf':   {'leaf': True, 'name': 'MSK'},
    'gmsk_leaf':  {'leaf': True, 'name': 'GMSK'},
    'qam16_leaf': {'leaf': True, 'name': '16QAM'},
    'qam64_leaf': {'leaf': True, 'name': '64QAM'},
}


# 默认树配置指向 2016（向后兼容）
TREE_CONFIG = TREE_CONFIG_2016


# 叶子节点名到调制类型名的映射（2016 版本）
LEAF_TO_MOD_NAME_2016: Dict[str, str] = {
    '8psk': '8PSK', 'am_dsb': 'AM-DSB', 'am_ssb': 'AM-SSB',
    'bpsk': 'BPSK', 'cpfsk': 'CPFSK', 'gfsk': 'GFSK',
    'pam4': 'PAM4', 'qam16': 'QAM16', 'qam64': 'QAM64',
    'qpsk': 'QPSK', 'fm_wbfm': 'WBFM',
}


class HierarchicalClassifier:
    """
    树状分层分类器

    每个内部节点可以是 SVM 二分类器或阈值规则节点。
    叶子节点给出最终预测。
    训练时用真实标签路由到对应子节点，推理时用预测标签路由。
    """

    def __init__(
        self,
        tree_config: Dict = TREE_CONFIG,
        feature_modules: Optional[Dict[str, Callable]] = None,
        modulation_types: Optional[List[str]] = None,
        svm_kwargs: Optional[Dict] = None,
        hybrid_modules: Optional[Dict[str, Callable]] = None,
        model_dir: Optional[str] = None,
    ):
        """
        Parameters
        ----------
        tree_config : dict
            树配置字典
        feature_modules : dict of str -> callable, optional
            特征提取函数字典，例如：
            {'hoc': hoc_func, 'constellation': const_func, ...}
        modulation_types : list of str, optional
            调制类型有序列表（从 config 读取）
        svm_kwargs : dict, optional
            SVM 默认参数（kernel, class_weight, random_state 等）
        hybrid_modules : dict of str -> callable, optional
            混合节点运行时工厂，签名为 factory(config, model_dir)。
            只有预测路由进入混合节点时才会调用。
        model_dir : str, optional
            模型目录；混合节点的相对 checkpoint 路径以此为基准。
        """
        self.tree_config = tree_config
        self.feature_modules = feature_modules or {}
        self.modulation_types = modulation_types
        self.svm_kwargs = svm_kwargs or {
            'kernel': 'rbf',
            'class_weight': 'balanced',
            'random_state': 42,
        }
        self.hybrid_modules = hybrid_modules or {}
        self.model_dir = (os.path.abspath(model_dir)
                          if model_dir is not None else None)
        # 每个混合节点只创建一个运行时；QAMHybrid85 内部只加载一次权重。
        self._hybrid_runtimes: Dict[str, object] = {}

        # ---- 构建标签映射 ----
        self.leaf_to_mod_idx: Dict[str, int] = {}
        self._build_leaf_mapping()

        # ---- 缓存树结构 ----
        self._node_leaves: Dict[str, set] = {}
        for node_name in tree_config:
            self._node_leaves[node_name] = self._collect_leaves(node_name)

        # 分类器存储
        # 每个内部节点存一个 dict:
        #   type='svm': {'type':'svm', 'classifier':SVMClassifier, 'feature_names':[...], 'children':[...]}
        #   type='rule': {'type':'rule', 'rule_func':callable, 'rule_params':dict, 'children':[...]}
        #   type='passthrough': {'type':'passthrough', 'child_for_all':int, 'children':[...]}
        self.node_classifiers: Dict[str, Dict] = {}
        self.is_trained: bool = False

        self.training_times: Dict[str, float] = {}
        self.total_training_time: float = 0.0

    # ---------------------------------------------------------------
    # 标签映射构建
    # ---------------------------------------------------------------

    def _build_leaf_mapping(self):
        """从 tree_config 的叶子节点和 modulation_types 构建索引映射"""
        if not self.modulation_types:
            raise ValueError("modulation_types 不能为空")

        mod_name_to_idx = {mod: idx for idx, mod in enumerate(self.modulation_types)}

        for node_name, node_info in self.tree_config.items():
            if node_info.get('leaf', False):
                display_name = node_info.get('name', '')
                if display_name in mod_name_to_idx:
                    self.leaf_to_mod_idx[node_name] = mod_name_to_idx[display_name]
                    continue

                # Fallback: try pre-defined mapping (for 2016)
                if node_name in LEAF_TO_MOD_NAME_2016:
                    fallback_name = LEAF_TO_MOD_NAME_2016[node_name]
                    if fallback_name in mod_name_to_idx:
                        self.leaf_to_mod_idx[node_name] = mod_name_to_idx[fallback_name]

        if not self.leaf_to_mod_idx:
            raise ValueError(
                "无法构建叶子节点到调制类型的映射。"
                f"叶子节点数: {len([n for n, v in tree_config.items() if v.get('leaf')])}, "
                f"调制类型数: {len(self.modulation_types)}"
            )

    def _collect_leaves(self, node_name: str) -> set:
        """递归收集某个节点下的所有叶子节点名"""
        node = self.tree_config[node_name]
        if node.get('leaf', False):
            return {node_name}

        leaves: set = set()
        for child in node.get('children', []):
            leaves |= self._collect_leaves(child)
        return leaves

    def _get_node_label_map(self, node_name: str) -> Dict[int, int]:
        """
        获取节点标签映射：modulation_type_index -> child_index
        """
        node = self.tree_config[node_name]
        children = node.get('children', [])
        child_leaf_sets = [self._node_leaves[child] for child in children]

        label_map: Dict[int, int] = {}
        for child_idx, leaf_set in enumerate(child_leaf_sets):
            for leaf_name in leaf_set:
                if leaf_name in self.leaf_to_mod_idx:
                    label_map[self.leaf_to_mod_idx[leaf_name]] = child_idx
        return label_map

    # ---------------------------------------------------------------
    # 特征提取
    # ---------------------------------------------------------------

    def _extract_selected_features(self, X: np.ndarray, feature_names: List[str]) -> np.ndarray:
        """只提取指定名称的特征子集并拼接"""
        feats = []
        for name in feature_names:
            if name in self.feature_modules:
                feats.append(self.feature_modules[name](X))
        if not feats:
            return np.zeros((X.shape[0], 0))
        return np.concatenate(feats, axis=1)

    # ---------------------------------------------------------------
    # 训练
    # ---------------------------------------------------------------

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        do_grid_search: bool = False,
        param_grid: Optional[Dict] = None,
        cv_folds: int = 5,
        verbose: bool = True,
    ):
        """
        递归训练所有节点。

        - SVM 节点：提取特征，训练 SVM
        - Rule 节点：无训练，直接存储规则配置
        - 叶子节点：跳过

        Parameters
        ----------
        X_train : np.ndarray, shape (n_samples, 2, N)
            训练 IQ 数据
        y_train : np.ndarray, shape (n_samples,)
            训练标签（调制类型索引）
        X_val, y_val : np.ndarray, optional
            验证数据（当前未使用）
        do_grid_search : bool, default=False
            是否执行 GridSearchCV
        param_grid : dict, optional
            SVM 超参数搜索空间
        cv_folds : int, default=5
            交叉验证折数
        verbose : bool, default=True
            是否打印训练过程
        """
        if verbose:
            print("=" * 60)
            print("分层分类器训练")
            print("=" * 60)

        self.total_training_time = 0.0
        self.training_times = {}
        self._full_X_train = X_train
        self._full_y_train = y_train

        t_total_start = time.time()
        self._train_node(
            'root', X_train, y_train,
            do_grid_search=do_grid_search,
            param_grid=param_grid,
            cv_folds=cv_folds,
            verbose=verbose,
        )
        self.total_training_time = time.time() - t_total_start
        self.is_trained = True

        if verbose:
            print("\n" + "=" * 60)
            print("分层训练完成")
            for node_name, t in self.training_times.items():
                config = self.tree_config.get(node_name, {})
                name = config.get('name', node_name)
                print(f"  [{node_name}] {name}: {t:.2f}s")
            print(f"  总训练时间: {self.total_training_time:.2f}s")
            print("=" * 60)

    def _train_node(
        self,
        node_name: str,
        X: np.ndarray,
        y: np.ndarray,
        do_grid_search: bool = False,
        param_grid: Optional[Dict] = None,
        cv_folds: int = 5,
        verbose: bool = True,
    ):
        """递归训练单个节点"""
        node = self.tree_config[node_name]

        # 叶子节点：无需训练
        if node.get('leaf', False):
            return

        children = node.get('children', [])
        label_map = self._get_node_label_map(node_name)

        if not label_map:
            if verbose:
                print(f"[{node_name}] 无有效标签映射，跳过")
            return

        # ---- 将细粒度标签转换为当前节点的粗标签 ----
        y_node = np.full(len(y), -1, dtype=np.int32)
        for mod_idx, child_idx in label_map.items():
            y_node[y == mod_idx] = child_idx

        valid_mask = y_node >= 0
        X_node = X[valid_mask]
        y_node = y_node[valid_mask]

        if X_node.shape[0] < 10:
            if verbose:
                print(f"[{node_name}] 训练样本不足 ({X_node.shape[0]})，跳过")
            return

        # ---- 根据节点类型处理 ----
        node_type = node.get('type', 'svm')
        t_start = time.time()

        if node_type == 'rule':
            self._train_rule_node(node_name, node, children, X_node, y_node, verbose)

        elif node_type == 'svm':
            self._train_svm_node(
                node_name, node, children, X_node, y_node,
                do_grid_search, param_grid, cv_folds, verbose,
            )

        elif node_type == 'hybrid':
            # 混合节点不拟合 SVM；经典模型只登记纯配置和类名到孩子索引映射。
            self._register_hybrid_node(node_name, node, children, verbose)

        else:
            raise ValueError(f"未知节点类型: {node_type}")

        t_elapsed = time.time() - t_start
        self.training_times[node_name] = t_elapsed

        # ---- 构建 Dual Routing 增强掩码 ----
        dual_override = {}
        if 'dual_routing' in node and node_name in self.node_classifiers:
            clf_info = self.node_classifiers[node_name]
            if clf_info.get('type') == 'svm' and '_train_feat' in clf_info:
                dr = node['dual_routing']
                c1, c2 = dr['pair']
                threshold = dr.get('threshold', 0.5)

                try:
                    n_cls = len(clf_info['classifier'].classes_)
                    # sklearn OVO pair index for (c1,c2) where c1 < c2
                    pidx = sum(n_cls - 1 - i for i in range(c1)) + (c2 - c1 - 1)
                    # SVMClassifier stores the sklearn SVC in .svm; features must be scaled first
                    svc = clf_info['classifier'].svm
                    scaler = clf_info['classifier'].scaler
                    X_scaled = scaler.transform(clf_info['_train_feat'])
                    dec = svc.decision_function(X_scaled)
                    ambig = np.abs(dec[:, pidx]) < threshold

                    mask_psk_to_apsk = ambig & (y_node == c1)
                    mask_apsk_to_psk = ambig & (y_node == c2)

                    dual_override[c1] = {'extra': mask_psk_to_apsk}
                    dual_override[c2] = {'extra': mask_apsk_to_psk}

                    if verbose:
                        n_psk2apsk = mask_psk_to_apsk.sum()
                        n_apsk2psk = mask_apsk_to_psk.sum()
                        print(f"  [dual_routing] PSK→APSK 增强: {int(n_psk2apsk)} 样本, APSK→PSK 增强: {int(n_apsk2psk)} 样本")
                except Exception as e:
                    if verbose:
                        print(f"  [dual_routing] 计算失败: {e}")

            # 释放训练特征内存
            clf_info.pop('_train_feat', None)
            clf_info.pop('_train_labels', None)

        # ---- Force injection: 强制注入指定调制类型样本到目标子节点 ----
        force_inject_map = {}  # child_idx -> list of modulation_type_indices
        if 'force_inject' in node:
            for mod_name, target_leaf in node['force_inject'].items():
                mod_names = [mod_name] if isinstance(mod_name, str) else mod_name
                for mn in mod_names:
                    mi = self.modulation_types.index(mn) if mn in self.modulation_types else -1
                    if mi < 0:
                        continue
                    for ci, cn in enumerate(children):
                        if target_leaf in self._node_leaves[cn]:
                            force_inject_map.setdefault(ci, []).append(mi)
                            break

        # ---- 递归训练子节点 ----
        for child_idx, child_name in enumerate(children):
            child_mask = y_node == child_idx

            # Dual routing: 添加来自配对子类的边界模糊样本
            if child_idx in dual_override:
                child_mask = child_mask | dual_override[child_idx]['extra']

            # Force injection: 从完整训练集注入额外样本
            force_injected = False
            if child_idx in force_inject_map:
                extra_X_list = []
                extra_y_list = []
                for mi in force_inject_map[child_idx]:
                    full_inject_mask = self._full_y_train == mi
                    n_extra = int(full_inject_mask.sum())
                    if n_extra > 0:
                        extra_X_list.append(self._full_X_train[full_inject_mask])
                        extra_y_list.append(self._full_y_train[full_inject_mask])
                        if verbose:
                            print(f"    [force_inject] +{n_extra} {self.modulation_types[mi]} samples to [{child_name}]")

                if extra_X_list:
                    X_base = X_node[child_mask]
                    y_base = y[valid_mask][child_mask]
                    X_child = np.concatenate([X_base] + extra_X_list)
                    y_child = np.concatenate([y_base] + extra_y_list)
                    force_injected = True

            if force_injected:
                if len(X_child) < 10:
                    if verbose:
                        print(f"    └── [{child_name}] 样本不足 ({len(X_child)})，跳过")
                    continue
            else:
                if child_mask.sum() < 10:
                    if verbose:
                        print(f"    └── [{child_name}] 样本不足 ({child_mask.sum()})，跳过")
                    continue
                X_child = X_node[child_mask]
                y_child = y[valid_mask][child_mask]

            self._train_node(
                child_name, X_child, y_child,
                do_grid_search=do_grid_search,
                param_grid=param_grid,
                cv_folds=cv_folds,
                verbose=verbose,
            )

    def _train_rule_node(
        self,
        node_name: str,
        node: Dict,
        children: List[str],
        X_node: np.ndarray,
        y_node: np.ndarray,
        verbose: bool,
    ):
        """训练规则节点（实际只做验证和存储）"""
        rule_name = node.get('rule', '')
        rule_params = node.get('params', {})

        if rule_name not in RULE_REGISTRY:
            raise ValueError(f"未知的规则函数: {rule_name}")

        rule_func = RULE_REGISTRY[rule_name]

        # 存储规则节点信息
        self.node_classifiers[node_name] = {
            'type': 'rule',
            'rule_func': rule_func,
            'rule_params': rule_params,
            'children': children,
        }

        if verbose:
            # 对规则节点做快速验证
            rule_pred = rule_func(X_node, **rule_params)
            acc = np.mean(rule_pred == y_node)
            unique, counts = np.unique(y_node, return_counts=True)
            label_desc = {children[int(l)]: int(c) for l, c in zip(unique, counts)}
            print(f"  [{node_name:>12s}] {node['name']:<20s} "
                  f"样本={X_node.shape[0]:>5d} 规则={rule_name:<20s} "
                  f"验证准确率={acc:.4f} 分布={label_desc}")

    def _train_svm_node(
        self,
        node_name: str,
        node: Dict,
        children: List[str],
        X_node: np.ndarray,
        y_node: np.ndarray,
        do_grid_search: bool,
        param_grid: Optional[Dict],
        cv_folds: int,
        verbose: bool,
    ):
        """训练 SVM 节点（提取特征 + SVM 训练）"""
        feature_names = node.get('features', [])
        X_node_feat = self._extract_selected_features(X_node, feature_names)

        n_classes = len(set(y_node))

        if n_classes < 2:
            # 单类别：透传
            if verbose:
                print(f"[{node_name}] 单类别，使用透传")
            self.node_classifiers[node_name] = {
                'type': 'passthrough',
                'child_for_all': int(y_node[0]),
                'children': children,
            }
            return

        clf = SVMClassifier(**self.svm_kwargs, verbose=False)
        clf.train(
            X_node_feat, y_node,
            do_grid_search=do_grid_search,
            param_grid=param_grid,
            cv_folds=cv_folds,
        )

        self.node_classifiers[node_name] = {
            'type': 'svm',
            'classifier': clf,
            'feature_names': feature_names,
            'children': children,
        }

        # Store training data for dual routing post-processing
        if 'dual_routing' in node:
            self.node_classifiers[node_name]['_train_feat'] = X_node_feat
            self.node_classifiers[node_name]['_train_labels'] = y_node

        if verbose:
            unique, counts = np.unique(y_node, return_counts=True)
            label_desc = {children[int(l)]: int(c) for l, c in zip(unique, counts)}
            n_feat = X_node_feat.shape[1]
            print(f"  [{node_name:>12s}] {node['name']:<20s} "
                  f"样本={X_node.shape[0]:>5d} 特征={n_feat:>2d} "
                  f"类别={label_desc}")

    def _register_hybrid_node(
        self,
        node_name: str,
        node: Dict,
        children: List[str],
        verbose: bool,
    ):
        """登记混合节点纯配置；不训练、不加载外部权重。"""
        from .qam_hybrid_node import (
            build_qam_class_to_child,
            validate_hybrid_config,
        )

        hybrid_config = node.get('hybrid')
        if not isinstance(hybrid_config, dict):
            raise ValueError(
                f"[{node_name}] type='hybrid' 但缺少纯配置字段 'hybrid'")
        kind = hybrid_config.get('kind')
        if kind not in self.hybrid_modules:
            raise ValueError(
                f"[{node_name}] 未提供混合节点运行时工厂: {kind!r}；"
                "训练/加载时必须传入 hybrid_modules")
        # 训练阶段只校验结构；checkpoint 文件在保存/加载时强制校验。
        validate_hybrid_config(
            hybrid_config, self.model_dir, check_checkpoint=False)
        class_names = hybrid_config.get('class_names') or hybrid_config.get(
            'gate_config', {}).get('class_names')
        class_to_child = build_qam_class_to_child(
            children, self.tree_config, class_names)

        self.node_classifiers[node_name] = {
            'type': 'hybrid',
            'kind': str(kind),
            'config': hybrid_config,
            'class_names': list(class_names),
            'class_to_child': class_to_child,
            'children': children,
        }
        if verbose:
            print(f"  [{node_name:>12s}] {node['name']:<20s} "
                  f"类型=hybrid 类别={list(class_names)} "
                  f"映射={class_to_child}")

    # ---------------------------------------------------------------
    # 预测
    # ---------------------------------------------------------------

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        递归预测，返回调制类型索引。

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, 2, N)
            待预测的 IQ 信号

        Returns
        -------
        y_pred : np.ndarray, shape (n_samples,)
            预测的调制类型索引
        """
        if not self.is_trained:
            raise RuntimeError("模型尚未训练，请先调用 train()")

        return self._batch_predict('root', X)

    def save(self, filepath: str, metadata: Optional[Dict] = None) -> str:
        """Save trained node classifiers and their configuration."""
        if not self.is_trained:
            raise RuntimeError("模型尚未训练，无法保存")

        if not filepath.endswith('.joblib'):
            filepath += '.joblib'

        directory = os.path.dirname(os.path.abspath(filepath))
        os.makedirs(directory, exist_ok=True)
        self.model_dir = directory
        has_hybrid = any(
            info.get('type') == 'hybrid'
            for info in self.node_classifiers.values()
        )
        if has_hybrid:
            # 保存前强制校验相对 checkpoint 存在且 SHA 匹配；禁止绝对路径。
            from .qam_hybrid_node import validate_hybrid_config
            for node_name, info in self.node_classifiers.items():
                if info.get('type') == 'hybrid':
                    validate_hybrid_config(
                        info['config'], directory, check_checkpoint=True)
        payload = {
            'format_version': 2 if has_hybrid else 1,
            'tree_config': self.tree_config,
            'modulation_types': self.modulation_types,
            'svm_kwargs': self.svm_kwargs,
            'node_classifiers': self.node_classifiers,
            'training_times': self.training_times,
            'total_training_time': self.total_training_time,
            'metadata': metadata or {},
        }

        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=directory, suffix='.joblib', delete=False
            ) as temp_file:
                temp_path = temp_file.name
            joblib.dump(payload, temp_path)
            os.replace(temp_path, filepath)
        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

        return filepath

    @classmethod
    def load(
        cls,
        filepath: str,
        feature_modules: Optional[Dict[str, Callable]] = None,
        hybrid_modules: Optional[Dict[str, Callable]] = None,
    ) -> 'HierarchicalClassifier':
        """Load a saved classifier, supplying its runtime feature functions.

        format_version 1（旧 SVM 模型）与 2（含混合节点纯配置）都接受。
        混合节点的 checkpoint 在加载时按模型目录解析并校验 SHA；PyTorch
        运行时仍延迟到第一次路由进入该节点时才加载。
        """
        payload = joblib.load(filepath)
        version = payload.get('format_version')
        if version not in (1, 2):
            raise ValueError(f"不支持的分层模型格式版本: {version}")

        model_dir = os.path.dirname(os.path.abspath(filepath))
        classifier = cls(
            tree_config=payload['tree_config'],
            feature_modules=feature_modules,
            modulation_types=payload['modulation_types'],
            svm_kwargs=payload['svm_kwargs'],
            hybrid_modules=hybrid_modules,
            model_dir=model_dir,
        )
        classifier.node_classifiers = payload['node_classifiers']
        classifier.training_times = payload['training_times']
        classifier.total_training_time = payload['total_training_time']
        classifier.is_trained = True

        if version >= 2:
            from .qam_hybrid_node import validate_hybrid_config
            for node_name, info in classifier.node_classifiers.items():
                if info.get('type') == 'hybrid':
                    validate_hybrid_config(
                        info['config'], model_dir, check_checkpoint=True)
        return classifier

    def _get_hybrid_runtime(self, node_name: str):
        """按节点创建唯一运行时；同一模型/节点只加载一次。"""
        if node_name in self._hybrid_runtimes:
            return self._hybrid_runtimes[node_name]
        info = self.node_classifiers.get(node_name)
        if info is None or info.get('type') != 'hybrid':
            raise ValueError(f"[{node_name}] 不是混合节点")
        kind = info.get('kind')
        factory = self.hybrid_modules.get(kind)
        if factory is None:
            raise RuntimeError(
                f"[{node_name}] 未提供混合节点运行时工厂 {kind!r}；"
                "请通过标准 loader（load_radioml2018_classifier）加载新模型"
            )
        if self.model_dir is None:
            raise RuntimeError(
                f"[{node_name}] 缺少模型目录，无法解析相对 checkpoint 路径")
        runtime = factory(info['config'], self.model_dir)
        self._hybrid_runtimes[node_name] = runtime
        return runtime

    def _map_hybrid_names(self, node_name: str, names) -> np.ndarray:
        info = self.node_classifiers[node_name]
        mapping = info['class_to_child']
        out = np.empty(len(names), dtype=np.int32)
        for i, name in enumerate(names):
            key = str(name)
            if key not in mapping:
                raise RuntimeError(
                    f"[{node_name}] 混合节点返回未知类别 {key!r}；"
                    f"允许类别 {list(mapping)}")
            out[i] = int(mapping[key])
        return out

    def _predict_node_children(
        self,
        node_name: str,
        X: np.ndarray,
        clf_info: Optional[Dict] = None,
    ) -> np.ndarray:
        """返回当前节点每个样本的孩子索引（不递归）。"""
        if clf_info is None:
            clf_info = self.node_classifiers[node_name]
        node_type = clf_info['type']
        if node_type == 'passthrough':
            return np.full(
                X.shape[0], clf_info['child_for_all'], dtype=np.int32)
        if node_type == 'rule':
            rule_func = clf_info['rule_func']
            return rule_func(X, **clf_info['rule_params'])
        if node_type == 'svm':
            X_feat = self._extract_selected_features(
                X, clf_info['feature_names'])
            return clf_info['classifier'].predict(X_feat)
        if node_type == 'hybrid':
            runtime = self._get_hybrid_runtime(node_name)
            names = runtime.predict_names(X)
            return self._map_hybrid_names(node_name, names)
        raise ValueError(f"未知分类器类型: {node_type}")

    def _predict_node_children_with_details(
        self,
        node_name: str,
        X: np.ndarray,
        clf_info: Optional[Dict] = None,
    ):
        """同 ``_predict_node_children``，混合节点额外返回原始输出。"""
        if clf_info is None:
            clf_info = self.node_classifiers[node_name]
        if clf_info['type'] != 'hybrid':
            return self._predict_node_children(node_name, X, clf_info), None
        runtime = self._get_hybrid_runtime(node_name)
        out = runtime.predict(X)
        child_preds = self._map_hybrid_names(node_name, out['final_names'])
        return child_preds, out

    def _batch_predict(self, node_name: str, X: np.ndarray) -> np.ndarray:
        """
        批量递归预测。

        - Rule 节点：直接调用规则函数（使用 IQ 数据）
        - SVM 节点：先提取特征，再调用 SVM 预测
        - Hybrid 节点：交给外部运行时（如 QAM 混合判决）
        - 叶子节点：返回对应调制类型索引
        """
        node = self.tree_config[node_name]

        # 叶子节点
        if node.get('leaf', False):
            mod_idx = self.leaf_to_mod_idx.get(node_name, -1)
            return np.full(X.shape[0], mod_idx, dtype=np.int32)

        clf_info = self.node_classifiers.get(node_name)
        if clf_info is None:
            # 没有分类器：返回该节点下的第一个叶子
            first_leaf = sorted(self._node_leaves[node_name])[0]
            return self._batch_predict(first_leaf, X)

        # ---- 获取子节点预测 ----
        if clf_info['type'] == 'passthrough':
            child_name = clf_info['children'][clf_info['child_for_all']]
            return self._batch_predict(child_name, X)

        children = clf_info['children']
        child_preds = self._predict_node_children(
            node_name, X, clf_info)

        # ---- 按预测结果路由到子节点 ----
        final_preds = np.full(X.shape[0], -1, dtype=np.int32)

        for child_idx, child_name in enumerate(children):
            mask = child_preds == child_idx
            if mask.sum() > 0:
                final_preds[mask] = self._batch_predict(child_name, X[mask])

        return final_preds

    def predict_detailed(self, X: np.ndarray) -> Dict:
        """一次递归预测并返回逐帧路由轨迹。

        返回
        ----
        final_pred : (n,) int32
        node_visited : {node: (n,) bool}
        node_child_pred : {node: (n,) int32}，未到达处为 -1
        hybrid : {node: {final_pred, final_names, branch, iq_pred,
                         iq_names, reasons, amplitude_pred}}
        所有数组均与输入批次顺序一一对应。
        """
        if not self.is_trained:
            raise RuntimeError("模型尚未训练，请先调用 train()")
        n = len(X)
        trace = {
            'final_pred': np.full(n, -1, dtype=np.int32),
            'node_visited': {},
            'node_child_pred': {},
            'hybrid': {},
        }
        self._batch_predict_detailed(
            'root', X, np.arange(n, dtype=np.int64), trace)
        return trace

    def _batch_predict_detailed(
        self,
        node_name: str,
        X: np.ndarray,
        positions: np.ndarray,
        trace: Dict,
    ) -> np.ndarray:
        node = self.tree_config[node_name]
        n_total = len(trace['final_pred'])

        if node.get('leaf', False):
            trace['node_visited'].setdefault(
                node_name, np.zeros(n_total, dtype=bool))[positions] = True
            mod_idx = self.leaf_to_mod_idx.get(node_name, -1)
            trace['final_pred'][positions] = mod_idx
            return trace['final_pred']

        clf_info = self.node_classifiers.get(node_name)
        if clf_info is None:
            first_leaf = sorted(self._node_leaves[node_name])[0]
            return self._batch_predict_detailed(
                first_leaf, X, positions, trace)

        trace['node_visited'].setdefault(
            node_name, np.zeros(n_total, dtype=bool))[positions] = True
        trace['node_child_pred'].setdefault(
            node_name, np.full(n_total, -1, dtype=np.int32))

        if clf_info['type'] == 'passthrough':
            child_name = clf_info['children'][clf_info['child_for_all']]
            trace['node_child_pred'][node_name][positions] = \
                clf_info['child_for_all']
            return self._batch_predict_detailed(
                child_name, X, positions, trace)

        children = clf_info['children']
        child_preds, details = self._predict_node_children_with_details(
            node_name, X, clf_info)
        trace['node_child_pred'][node_name][positions] = child_preds

        if details is not None:
            hybrid_trace = trace['hybrid'].setdefault(node_name, {
                'final_pred': np.full(n_total, -1, dtype=np.int32),
                'final_names': np.full(n_total, '', dtype=object),
                'branch': np.full(n_total, '', dtype=object),
                'iq_pred': np.full(n_total, -1, dtype=np.int32),
                'iq_names': np.full(n_total, '', dtype=object),
                'reasons': np.full(n_total, '', dtype=object),
                'amplitude_pred': np.full(n_total, -1, dtype=np.int32),
            })
            final = np.asarray(details['final_pred'], dtype=np.int32)
            iq_pred = np.asarray(details['iq_pred'], dtype=np.int32)
            class_names = list(details['class_names'])
            hybrid_trace['final_pred'][positions] = final
            hybrid_trace['final_names'][positions] = np.asarray(
                details['final_names'], dtype=object)
            hybrid_trace['branch'][positions] = np.asarray(
                details['branch'], dtype=object)
            hybrid_trace['iq_pred'][positions] = iq_pred
            hybrid_trace['iq_names'][positions] = np.asarray(
                [class_names[int(i)] for i in iq_pred], dtype=object)
            hybrid_trace['reasons'][positions] = np.asarray(
                details['reasons'], dtype=object)
            amp_pred = np.full(len(X), -1, dtype=np.int32)
            for j, amp in enumerate(details.get('amplitude') or []):
                if amp is not None and amp.get('pred_idx') is not None:
                    amp_pred[j] = int(amp['pred_idx'])
            hybrid_trace['amplitude_pred'][positions] = amp_pred

        for child_idx, child_name in enumerate(children):
            mask = child_preds == child_idx
            if mask.sum() > 0:
                self._batch_predict_detailed(
                    child_name, X[mask], positions[mask], trace)
        return trace['final_pred']

    def predict_hybrid_node(self, node_name: str, X: np.ndarray) -> Dict:
        """正式评估用：直接对指定混合节点跑原始 IQ，不经过上游路由。"""
        if not self.is_trained:
            raise RuntimeError("模型尚未训练，请先调用 train()")
        info = self.node_classifiers.get(node_name)
        if info is None or info.get('type') != 'hybrid':
            raise ValueError(f"[{node_name}] 不是混合节点")
        runtime = self._get_hybrid_runtime(node_name)
        return runtime.predict(X)

    # ---------------------------------------------------------------
    # 评估
    # ---------------------------------------------------------------

    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        return_trace: bool = False,
    ) -> Dict:
        """
        评估每一层的准确率和最终准确率。

        Parameters
        ----------
        X_test : np.ndarray, shape (n_samples, 2, N)
            测试 IQ 数据
        y_test : np.ndarray, shape (n_samples,)
            测试标签（调制类型索引）
        return_trace : bool, default=False
            是否在结果中附带逐帧路由轨迹（混合节点评估需要）

        Returns
        -------
        results : dict
            包含 'overall_accuracy', 'overall_f1',
            'layer_accuracies', 'classification_report'
        """
        trace = self.predict_detailed(X_test)
        y_pred = trace['final_pred']

        overall_acc = accuracy_score(y_test, y_pred)
        overall_f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

        report_str = classification_report(
            y_test, y_pred,
            labels=np.arange(len(self.modulation_types)),
            target_names=self.modulation_types,
            zero_division=0,
        )

        results = {
            'overall_accuracy': float(overall_acc),
            'overall_f1': float(overall_f1),
            'classification_report': report_str,
            'layer_accuracies': {},
            'layer_distribution': {},
        }

        self._evaluate_layers_from_trace(trace, y_test, results)
        if return_trace:
            results['trace'] = trace
        return results

    def _evaluate_layers_from_trace(
        self,
        trace: Dict,
        y: np.ndarray,
        results: Dict,
    ):
        """从一次 ``predict_detailed`` 的路由轨迹统计各层表现。"""
        for node_name, node in self.tree_config.items():
            if node.get('leaf', False):
                continue
            clf_info = self.node_classifiers.get(node_name)
            if clf_info is None:
                continue
            visited = trace['node_visited'].get(node_name)
            layer_pred = trace['node_child_pred'].get(node_name)
            if visited is None or layer_pred is None:
                continue

            label_map = self._get_node_label_map(node_name)
            y_layer = np.full(len(y), -1, dtype=np.int32)
            for mod_idx, child_idx in label_map.items():
                y_layer[y == mod_idx] = child_idx

            valid_mask = visited & (y_layer >= 0)
            if valid_mask.sum() < 2:
                continue

            acc = accuracy_score(
                y_layer[valid_mask], layer_pred[valid_mask])
            results['layer_accuracies'][node_name] = float(acc)

            dist = {}
            for child_idx, child_name in enumerate(clf_info['children']):
                dist[child_name] = int(np.sum(
                    visited & (layer_pred == child_idx)))
            results['layer_distribution'][node_name] = dist

    def _evaluate_layers(
        self,
        node_name: str,
        X: np.ndarray,
        y: np.ndarray,
        results: Dict,
        parent_pred: Optional[np.ndarray] = None,
    ):
        """
        递归评估每一层的预测准确率（兼容旧调用）。

        新代码优先使用 ``evaluate(return_trace=True)``，避免混合节点
        重复推理；本方法保留给外部直接调用。
        """
        node = self.tree_config[node_name]
        if node.get('leaf', False):
            return

        clf_info = self.node_classifiers.get(node_name)
        if clf_info is None:
            return

        # 获取当前层的地面真值标签
        label_map = self._get_node_label_map(node_name)
        y_layer = np.full(len(y), -1, dtype=np.int32)
        for mod_idx, child_idx in label_map.items():
            y_layer[y == mod_idx] = child_idx

        valid_mask = y_layer >= 0

        if valid_mask.sum() < 2:
            return

        # ---- 获取该层的预测 ----
        children = clf_info['children']
        try:
            layer_pred = self._predict_node_children(
                node_name, X, clf_info)
        except ValueError:
            return

        # 评估该层
        acc = accuracy_score(y_layer[valid_mask], layer_pred[valid_mask])
        results['layer_accuracies'][node_name] = float(acc)

        # 记录预测分布
        dist = {}
        for child_idx, child_name in enumerate(children):
            count = int(np.sum(layer_pred == child_idx))
            dist[child_name] = count
        results['layer_distribution'][node_name] = dist

        # 递归评估子节点
        for child_idx, child_name in enumerate(children):
            child_mask = valid_mask & (layer_pred == child_idx)
            if child_mask.sum() < 2:
                continue
            self._evaluate_layers(
                child_name, X[child_mask], y[child_mask],
                results,
                parent_pred=layer_pred[child_mask],
            )

    # ---------------------------------------------------------------
    # 保存 / 加载（SVM 模型序列化支持有限）
    # ---------------------------------------------------------------

    def get_node_info(self, node_name: str) -> Dict:
        """获取节点训练/配置信息"""
        info = {
            'config': self.tree_config.get(node_name, {}),
            'classifier_info': self.node_classifiers.get(node_name, None),
            'training_time_s': self.training_times.get(node_name, 0.0),
            'leaves': sorted(self._node_leaves.get(node_name, set())),
        }
        return info
