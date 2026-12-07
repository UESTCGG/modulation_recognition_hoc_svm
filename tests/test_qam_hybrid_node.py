# -*- coding: utf-8 -*-
"""分层树 QAM 混合节点的回归测试（不加载真实 PyTorch 权重）。

覆盖：
- 非 QAM 路由跳过混合节点，不实例化运行时；
- 四类名称到实际孩子索引的映射与批次顺序；
- 缺失 checkpoint、SHA 不匹配、绝对路径的明确错误；
- format_version=2 混合节点 save/load；
- format_version=1 旧 SVM joblib 继续加载。
"""

import hashlib
import json
import os
import sys

import joblib
import numpy as np
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.classification.hierarchical import HierarchicalClassifier
from src.classification.qam_hybrid_node import (
    QAM_NODE_CLASS_NAMES,
    QAMHybridNodeRuntime,
    build_qam_class_to_child,
    sha256_file,
    validate_hybrid_config,
)


def _valid_gate(sha: str):
    return {
        "version": 1,
        "gate_type": "simple_threshold",
        "checkpoint_path": "qam_iq.pt",
        "checkpoint_sha256": sha,
        "input_normalization":
            "per_frame_rms_to_checkpoint_train_two_channel_rms",
        "timing_backend": "frame85",
        "amplitude_starts": "reduced6",
        "frame_len": 1024,
        "class_names": list(QAM_NODE_CLASS_NAMES),
        "thresholds": {
            "n_est_min": 50,
            "timing_conc_min": 0.0,
            "r4_min": 0.0,
            "n_sym_min": 40,
            "margin_min": 0.01,
            "sigma_max": 0.08,
            "phase_quality_min": 0.0,
            "phase_residual_max": 1e9,
        },
        "feature_names": ["n_est_min"],
        "norm_stats": {"mean": [0.0, 0.0], "std": [0.708, 0.709]},
    }


def _valid_config(sha: str):
    gate = _valid_gate(sha)
    return {
        "kind": "qam_iq_hybrid",
        "format_version": 1,
        "checkpoint_path": "qam_iq.pt",
        "checkpoint_sha256": sha,
        "class_names": list(QAM_NODE_CLASS_NAMES),
        "gate_config": gate,
        "norm_stats": {"mean": [0.0, 0.0], "std": [0.708, 0.709]},
        "recipe": {"tag": "fake", "seed": 42, "best_epoch": 1},
        "seed": 42,
        "best_epoch": 1,
        "best_val_acc": 0.9,
    }


class _FakeRuntime:
    """按输入顺序返回固定 QAM 类名，用于测试映射/批次顺序。"""

    def __init__(self, config, model_dir):
        self.config = config
        self.names = ["64QAM", "16QAM", "32QAM", "128QAM"]
        self.n_calls = 0

    def predict_names(self, frames):
        self.n_calls += 1
        n = len(frames)
        return np.asarray([self.names[i % 4] for i in range(n)])

    def predict(self, frames):
        self.n_calls += 1
        n = len(frames)
        names = np.asarray([self.names[i % 4] for i in range(n)])
        pred = np.asarray([
            QAM_NODE_CLASS_NAMES.index(str(name)) for name in names],
            dtype=np.int64)
        return {
            "class_names": list(QAM_NODE_CLASS_NAMES),
            "final_names": names,
            "final_pred": pred,
            "branch": np.asarray(["iq"] * n),
            "iq_pred": pred.copy(),
            "reasons": np.asarray(["ok"] * n),
            "amplitude": [None] * n,
        }


def _four_qam_tree():
    return {
        "root": {
            "name": "root",
            "type": "passthrough",
            "children": ["digital_qam"],
        },
        "digital_qam": {
            "name": "QAM hybrid",
            "type": "hybrid",
            "children": ["qam16", "qam32", "qam64", "qam128"],
        },
        "qam16": {"leaf": True, "name": "16QAM"},
        "qam32": {"leaf": True, "name": "32QAM"},
        "qam64": {"leaf": True, "name": "64QAM"},
        "qam128": {"leaf": True, "name": "128QAM"},
    }


def _hybrid_node_info():
    return {
        "type": "hybrid",
        "kind": "qam_iq_hybrid",
        "config": {},
        "class_names": list(QAM_NODE_CLASS_NAMES),
        "class_to_child": {
            "16QAM": 0, "32QAM": 1, "64QAM": 2, "128QAM": 3,
        },
        "children": ["qam16", "qam32", "qam64", "qam128"],
    }


def test_non_qam_route_skips_hybrid():
    calls = {"factory": 0}

    def factory(config, model_dir):
        calls["factory"] += 1
        return _FakeRuntime(config, model_dir)

    tree = {
        "root": {
            "name": "root",
            "type": "passthrough",
            "children": ["analog", "digital"],
        },
        "analog": {"leaf": True, "name": "FM"},
        "digital": {
            "name": "QAM hybrid",
            "type": "hybrid",
            "children": ["qam16"],
        },
        "qam16": {"leaf": True, "name": "16QAM"},
    }
    clf = HierarchicalClassifier(
        tree_config=tree,
        modulation_types=["FM", "16QAM"],
        hybrid_modules={"qam_iq_hybrid": factory},
        model_dir=".",
    )
    clf.is_trained = True
    clf.node_classifiers = {
        "root": {
            "type": "passthrough", "child_for_all": 0,
            "children": ["analog", "digital"],
        },
        "digital": {
            **_hybrid_node_info(),
            "class_to_child": {"16QAM": 0},
            "children": ["qam16"],
        },
    }
    X = np.zeros((4, 2, 1024), dtype=np.float32)
    pred = clf.predict(X)
    assert np.all(pred == clf.modulation_types.index("FM"))
    assert calls["factory"] == 0
    assert clf._hybrid_runtimes == {}


def test_four_class_mapping_and_batch_order():
    tree = _four_qam_tree()
    # 故意打乱 13 类集合中的 QAM 标签顺序，确认映射按类名而非位置。
    mods = ["64QAM", "16QAM", "128QAM", "32QAM"]
    clf = HierarchicalClassifier(
        tree_config=tree,
        modulation_types=mods,
        hybrid_modules={"qam_iq_hybrid": lambda c, d: _FakeRuntime(c, d)},
        model_dir=".",
    )
    clf.is_trained = True
    clf.node_classifiers = {
        "root": {
            "type": "passthrough", "child_for_all": 0,
            "children": ["digital_qam"],
        },
        "digital_qam": _hybrid_node_info(),
    }
    X = np.zeros((4, 2, 1024), dtype=np.float32)
    pred = clf.predict(X)
    # fake 顺序 64,16,32,128 -> tree 调制索引 0,1,3,2
    assert pred.tolist() == [0, 1, 3, 2]

    trace = clf.predict_detailed(X)
    assert trace["final_pred"].tolist() == [0, 1, 3, 2]
    assert trace["node_visited"]["root"].all()
    assert trace["node_visited"]["digital_qam"].all()
    assert trace["hybrid"]["digital_qam"]["final_names"].tolist() == [
        "64QAM", "16QAM", "32QAM", "128QAM"]
    # 同一运行时只创建一次，且两次预测复用。
    assert len(clf._hybrid_runtimes) == 1


def test_class_to_child_mapping_is_by_name():
    tree = _four_qam_tree()
    mapping = build_qam_class_to_child(
        ["qam16", "qam32", "qam64", "qam128"], tree)
    assert mapping == {
        "16QAM": 0, "32QAM": 1, "64QAM": 2, "128QAM": 3}
    with pytest.raises(ValueError):
        build_qam_class_to_child(["qam16", "qam32", "qam64"], tree)


def test_missing_and_mismatched_checkpoint_errors(tmp_path):
    config = _valid_config("0" * 64)
    with pytest.raises(FileNotFoundError):
        validate_hybrid_config(config, str(tmp_path), check_checkpoint=True)

    ckpt = tmp_path / "qam_iq.pt"
    ckpt.write_bytes(b"fake checkpoint")
    sha = hashlib.sha256(b"fake checkpoint").hexdigest()
    config = _valid_config(sha)
    validate_hybrid_config(config, str(tmp_path), check_checkpoint=True)

    bad = _valid_config("1" * 64)
    with pytest.raises(RuntimeError, match="SHA256 不一致"):
        validate_hybrid_config(bad, str(tmp_path), check_checkpoint=True)

    abs_config = _valid_config(sha)
    abs_config["checkpoint_path"] = r"C:\tmp\qam_iq.pt"
    with pytest.raises(ValueError, match="相对模型目录"):
        validate_hybrid_config(
            abs_config, str(tmp_path), check_checkpoint=True)


def test_hybrid_save_load_roundtrip(tmp_path):
    ckpt = tmp_path / "qam_iq.pt"
    ckpt.write_bytes(b"fake hybrid checkpoint")
    sha = sha256_file(str(ckpt))
    config = _valid_config(sha)
    tree = _four_qam_tree()
    clf = HierarchicalClassifier(
        tree_config=tree,
        modulation_types=list(QAM_NODE_CLASS_NAMES),
        hybrid_modules={"qam_iq_hybrid": lambda c, d: _FakeRuntime(c, d)},
        model_dir=str(tmp_path),
    )
    clf.is_trained = True
    clf.node_classifiers = {
        "root": {
            "type": "passthrough", "child_for_all": 0,
            "children": ["digital_qam"],
        },
        "digital_qam": {**_hybrid_node_info(), "config": config},
    }
    clf.training_times = {}
    clf.total_training_time = 0.0
    model_path = os.path.join(tmp_path, "model.joblib")
    clf.save(model_path)

    payload = joblib.load(model_path)
    assert payload["format_version"] == 2
    assert "torch" not in json.dumps(payload["node_classifiers"])

    loaded = HierarchicalClassifier.load(
        model_path,
        feature_modules={},
        hybrid_modules={"qam_iq_hybrid": lambda c, d: _FakeRuntime(c, d)},
    )
    pred = loaded.predict(np.zeros((4, 2, 1024), dtype=np.float32))
    # fake 顺序 64,16,32,128 -> modulation_types 顺序 16,32,64,128 的索引
    assert pred.tolist() == [2, 0, 1, 3]


def test_old_v1_joblib_still_loads(tmp_path):
    tree = {
        "root": {
            "name": "root",
            "type": "passthrough",
            "children": ["analog", "digital"],
        },
        "analog": {"leaf": True, "name": "FM"},
        "digital": {"leaf": True, "name": "16QAM"},
    }
    payload = {
        "format_version": 1,
        "tree_config": tree,
        "modulation_types": ["FM", "16QAM"],
        "svm_kwargs": {},
        "node_classifiers": {
            "root": {
                "type": "passthrough", "child_for_all": 0,
                "children": ["analog", "digital"],
            },
        },
        "training_times": {},
        "total_training_time": 0.0,
        "metadata": {},
    }
    path = os.path.join(tmp_path, "old_v1.joblib")
    joblib.dump(payload, path)
    clf = HierarchicalClassifier.load(path, feature_modules={})
    pred = clf.predict(np.zeros((2, 2, 1024), dtype=np.float32))
    assert pred.tolist() == [0, 0]