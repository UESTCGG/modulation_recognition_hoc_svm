# -*- coding: utf-8 -*-
"""QAM 四阶混合节点在分层树中的运行时封装。

职责
----
- 校验树内嵌的纯配置（不依赖 torch/GPU 对象）；
- 按模型目录解析相对 checkpoint 路径并做 SHA256 校验；
- 首次预测时才加载 ``QAMHybrid85``，同一棵树只加载一次；
- 把 QAM 四类名称映射到树中实际的叶子子节点索引。

该模块刻意不把 PyTorch 模型、GPU 对象或机器绝对路径写进经典模型
joblib。树模型只保存 ``checkpoint_path``（相对模型目录）、
``checkpoint_sha256`` 和纯 JSON 门控配置。
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from typing import Dict, Optional, Sequence

import numpy as np

# 本节点只接受冻结的四阶 QAM 候选，顺序必须与 qam_iq_85.QAM_TYPES 一致。
QAM_NODE_CLASS_NAMES = ("16QAM", "32QAM", "64QAM", "128QAM")
FRAME_LEN = 1024
REQUIRED_THRESHOLD_KEYS = (
    "n_est_min",
    "timing_conc_min",
    "r4_min",
    "n_sym_min",
    "margin_min",
    "sigma_max",
    "phase_quality_min",
    "phase_residual_max",
)
VALID_TIMING_BACKENDS = ("frame85", "new_fallback")
VALID_AMPLITUDE_STARTS = ("full", "reduced6", "reduced4")
EXPECTED_INPUT_NORMALIZATION = (
    "per_frame_rms_to_checkpoint_train_two_channel_rms"
)


def sha256_file(path: str, chunk_size: int = 1 << 20) -> str:
    """流式 SHA256，避免把大文件整体读入内存。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _is_absolute_machine_path(path: str) -> bool:
    """判断是否 Windows/POSIX 绝对路径（模型内必须使用相对路径）。"""
    if os.path.isabs(path):
        return True
    return bool(re.match(r"^[A-Za-z]:[\\/]", path))


def resolve_checkpoint_path(config: Dict, model_dir: str) -> str:
    """把树内相对 checkpoint 路径解析为模型目录下的绝对路径。

    模型目录可整体搬移；禁止把训练机器绝对路径写入 joblib。
    """
    rel = config.get("checkpoint_path")
    if not rel or not isinstance(rel, str):
        raise ValueError("混合节点配置缺少 checkpoint_path")
    if _is_absolute_machine_path(rel):
        raise ValueError(
            "混合节点的 checkpoint_path 必须是相对模型目录的路径，"
            f"实际为 {rel!r}；绝对路径会破坏模型目录可搬移性"
        )
    if not model_dir:
        raise ValueError("加载混合节点时需要模型目录 model_dir")
    base = os.path.abspath(model_dir)
    path = os.path.abspath(os.path.join(base, rel))
    # 防止 ../ 跳出模型目录。
    if os.path.commonpath([base, path]) != base:
        raise ValueError(
            f"checkpoint_path 不能跳出模型目录：{rel!r} -> {path}"
        )
    return path


def _as_name_list(value) -> list:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    raise ValueError(f"class_names 必须是列表，实际为 {type(value).__name__}")


def validate_hybrid_config(
    config: Dict,
    model_dir: Optional[str] = None,
    check_checkpoint: bool = True,
) -> Optional[str]:
    """校验纯配置；返回解析后的 checkpoint 路径。

    ``check_checkpoint=False`` 只校验结构，不要求文件已经存在，供训练
    阶段注册节点使用。加载/保存模型时必须传入 True。
    """
    if not isinstance(config, dict):
        raise ValueError("混合节点配置必须是 dict")
    # 明确要求可 JSON 序列化，杜绝 torch/GPU 对象混入经典模型。
    try:
        json.dumps(config, ensure_ascii=False, sort_keys=True)
    except TypeError as exc:
        raise ValueError(f"混合节点配置不是纯 JSON 数据: {exc}") from exc

    if config.get("kind") != "qam_iq_hybrid":
        raise ValueError(
            f"未知混合节点 kind: {config.get('kind')!r}，"
            "本运行时只支持 'qam_iq_hybrid'"
        )

    gate = config.get("gate_config")
    if not isinstance(gate, dict):
        raise ValueError("混合节点配置缺少 gate_config")
    thresholds = gate.get("thresholds")
    if not isinstance(thresholds, dict):
        raise ValueError("gate_config 缺少 thresholds")
    missing = [key for key in REQUIRED_THRESHOLD_KEYS if key not in thresholds]
    if missing:
        raise ValueError(f"gate_config.thresholds 缺少字段: {missing}")

    class_names = _as_name_list(
        config.get("class_names") or gate.get("class_names"))
    if class_names != list(QAM_NODE_CLASS_NAMES):
        raise ValueError(
            "本混合节点只支持 QAM 四类且顺序固定为 "
            f"{list(QAM_NODE_CLASS_NAMES)}，实际为 {class_names}"
        )

    if gate.get("input_normalization") != EXPECTED_INPUT_NORMALIZATION:
        raise ValueError(
            "gate_config.input_normalization 必须为 "
            f"{EXPECTED_INPUT_NORMALIZATION!r}，实际为 "
            f"{gate.get('input_normalization')!r}"
        )
    if int(gate.get("frame_len", 0)) != FRAME_LEN:
        raise ValueError(
            f"gate_config.frame_len 必须为 {FRAME_LEN}，"
            f"实际为 {gate.get('frame_len')!r}"
        )
    if gate.get("timing_backend") not in VALID_TIMING_BACKENDS:
        raise ValueError(
            f"不支持的 timing_backend: {gate.get('timing_backend')!r}"
        )
    if gate.get("amplitude_starts") not in VALID_AMPLITUDE_STARTS:
        raise ValueError(
            f"不支持的 amplitude_starts: {gate.get('amplitude_starts')!r}"
        )

    sha = config.get("checkpoint_sha256") or gate.get("checkpoint_sha256")
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", sha):
        raise ValueError("混合节点 checkpoint_sha256 必须是 64 位十六进制")
    if (config.get("checkpoint_sha256")
            and gate.get("checkpoint_sha256")
            and config["checkpoint_sha256"].lower()
            != gate["checkpoint_sha256"].lower()):
        raise ValueError("节点配置与 gate_config 的 checkpoint_sha256 不一致")

    norm_stats = config.get("norm_stats") or gate.get("norm_stats")
    if norm_stats is not None:
        for key in ("mean", "std"):
            if key not in norm_stats:
                raise ValueError(f"norm_stats 缺少字段: {key}")
            values = np.asarray(norm_stats[key], dtype=np.float64).ravel()
            if values.size != 2 or not np.isfinite(values).all():
                raise ValueError(
                    f"norm_stats.{key} 必须是两个有限数值（I/Q 两通道）"
                )

    if not check_checkpoint:
        return None
    if model_dir is None:
        raise ValueError("校验 checkpoint 时必须提供 model_dir")
    path = resolve_checkpoint_path(config, model_dir)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"混合节点权重缺失：{path}。模型目录必须同时携带 "
            f"{config.get('checkpoint_path')!r}"
        )
    actual = sha256_file(path)
    expected = sha.lower()
    if actual != expected:
        raise RuntimeError(
            "混合节点 checkpoint SHA256 不一致："
            f"实际 {actual}，期望 {expected}，路径 {path}"
        )
    return path


def build_qam_class_to_child(
    children: Sequence[str],
    tree_config: Dict,
    class_names: Sequence[str] = QAM_NODE_CLASS_NAMES,
) -> Dict[str, int]:
    """按叶子展示名把 QAM 类名映射到实际孩子索引。

    不允许按位置猜测；每个类名必须唯一匹配一个孩子叶子。
    """
    mapping: Dict[str, int] = {}
    for name in class_names:
        matches = [
            idx for idx, child in enumerate(children)
            if tree_config.get(child, {}).get("name") == name
        ]
        if len(matches) != 1:
            raise ValueError(
                f"QAM 类 {name} 在节点孩子中匹配到 {len(matches)} 个叶"
                f"（children={list(children)}）；请检查树配置"
            )
        mapping[str(name)] = int(matches[0])
    if len(set(mapping.values())) != len(mapping):
        raise ValueError(f"QAM 类到孩子索引映射出现重复: {mapping}")
    return mapping


class QAMHybridNodeRuntime:
    """树内 QAM 混合节点运行时；首次预测时加载唯一一份模型。"""

    def __init__(
        self,
        config: Dict,
        model_dir: str,
        device: Optional[str] = None,
    ):
        self.config = copy.deepcopy(config)
        self.model_dir = os.path.abspath(model_dir)
        self.checkpoint_path = validate_hybrid_config(
            self.config, self.model_dir, check_checkpoint=True)
        self.gate_config = copy.deepcopy(self.config["gate_config"])
        # 统一由节点配置提供 SHA，避免树内两份配置不一致。
        self.gate_config["checkpoint_path"] = self.config["checkpoint_path"]
        self.gate_config["checkpoint_sha256"] = self.config[
            "checkpoint_sha256"]
        if device is None:
            device = os.environ.get("QAM_HYBRID_DEVICE", "cpu")
        self.device_name = str(device)
        self._classifier = None

    def _ensure_loaded(self):
        if self._classifier is not None:
            return self._classifier
        # 延迟导入，避免不支持 QAM 的旧模型加载时引入 torch。
        from src.classification.qam_hybrid_85 import QAMHybrid85

        clf = QAMHybrid85(
            gate_config=self.gate_config,
            device=self.device_name,
            checkpoint_path=self.checkpoint_path,
        )
        # 校验当前训练集归一化统计确实绑定到该 checkpoint。
        embedded = self.config.get("norm_stats") or self.gate_config.get(
            "norm_stats")
        if embedded is not None:
            for key in ("mean", "std"):
                want = np.asarray(embedded[key], dtype=np.float64).ravel()
                got = np.asarray(clf.stats[key], dtype=np.float64).ravel()
                if want.size != got.size or not np.allclose(
                        want, got, rtol=1e-6, atol=1e-7):
                    raise RuntimeError(
                        f"混合节点 norm_stats.{key} 与 checkpoint 内训练统计"
                        f"不一致：配置 {want.tolist()}，checkpoint "
                        f"{got.tolist()}"
                    )
        # 校验训练配方/epoch 绑定，防止误配其它权重。
        recipe = self.config.get("recipe")
        ckpt_cfg = clf.ckpt.get("train_config")
        if recipe is not None and isinstance(ckpt_cfg, dict):
            checked = (
                "tag", "use_amp_channel", "phase_aug", "epochs",
                "batch_size", "lr", "weight_decay", "seed", "patience",
            )
            mismatch = {
                key: (recipe.get(key), ckpt_cfg.get(key))
                for key in checked
                if key in recipe and key in ckpt_cfg
                and recipe[key] != ckpt_cfg[key]
            }
            if mismatch:
                raise RuntimeError(
                    f"混合节点 recipe 与 checkpoint 训练配置不一致: {mismatch}"
                )
        best_epoch = self.config.get("best_epoch")
        if best_epoch is not None and "best_epoch" in clf.ckpt:
            if int(best_epoch) != int(clf.ckpt["best_epoch"]):
                raise RuntimeError(
                    "混合节点 best_epoch 与 checkpoint 不一致："
                    f"{best_epoch} != {clf.ckpt['best_epoch']}"
                )
        ckpt_classes = clf.ckpt.get("qam_types")
        if ckpt_classes is not None and list(ckpt_classes) != list(
                self.config.get("class_names", QAM_NODE_CLASS_NAMES)):
            raise RuntimeError(
                f"checkpoint 类别顺序 {list(ckpt_classes)} 与节点配置不一致"
            )
        self._classifier = clf
        return clf

    @property
    def classifier(self):
        """公开只读入口，便于正式评估复用同一运行时。"""
        return self._ensure_loaded()

    def predict(self, frames: np.ndarray) -> Dict:
        """对原始 IQ 帧做一次混合判决，返回 QAMHybrid85 原始输出。"""
        return self._ensure_loaded().predict_frames(frames)

    def predict_names(self, frames: np.ndarray) -> np.ndarray:
        return np.asarray(self.predict(frames)["final_names"])