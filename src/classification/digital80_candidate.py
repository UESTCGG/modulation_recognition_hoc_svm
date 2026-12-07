# -*- coding: utf-8 -*-
"""digital80 整改候选的标准 Python 推理入口。

候选组成
--------
- 共享多尺度 IQ 残差编码器 + 分层多头网络（root / digital 家族 /
  各家族叶子 / 模拟二类 / 扁平 13 类辅助头），权重来自
  ``models/digital80_remediation_multirate``；
- QAM 节点保留原 ``qam_amplitude`` 星座幅度分支与门控：幅度分支
  给出 QAM 阶数时采用之，否则采用新的多速率 QAM IQ 头；
- 可选可旁路自适应速率前端（``frontend='adaptive'``），默认 raw。

只依赖帧内 IQ：不接受真实 Rs、标签、SNR、设备类别或录波上下文。
CPU 可直接运行；GPU 可用时自动使用。
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.classification.digital80_multirate import (
    ANALOG_CLASSES,
    ANALOG_CLASS_INDEX,
    CLASS_INDEX,
    FAMILY_CLASSES,
    FAMILY_ORDER,
    FAMILY_TREE_INDEX,
    FAMILY_LEAF_TREE_INDEX,
    MODEL_CLASSES,
    batch_to_model_input,
    build_network,
)
# QAM 幅度分支依赖项目既有 qam_hybrid_85/qam_iq_85（会带入
# sklearn/h5py 等重依赖）。这里延迟到真正需要幅度判决时导入，
# 保证纯 IQ 路径与模型加载在最小 CPU 依赖下可运行。
_QAM_GATE_FUNCS = None


def _qam_gate_functions():
    global _QAM_GATE_FUNCS
    if _QAM_GATE_FUNCS is None:
        from src.classification.qam_hybrid_85 import (
            compute_cheap_quality,
            gate_decision,
            run_amplitude_branch,
            stage1_pass,
        )
        _QAM_GATE_FUNCS = {
            "compute_cheap_quality": compute_cheap_quality,
            "gate_decision": gate_decision,
            "run_amplitude_branch": run_amplitude_branch,
            "stage1_pass": stage1_pass,
        }
    return _QAM_GATE_FUNCS

DEFAULT_MODEL_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))),
    "models", "digital80_remediation_multirate")
DEFAULT_QAM_GATE_SOURCE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))),
    "models", "hierarchical_2018_13class_qam_hybrid", "gate_config.json")

QAM_TYPES: List[str] = list(FAMILY_CLASSES["digital_qam"])
QAM_LOCAL_IN_FAMILY = FAMILY_ORDER.index("digital_qam")
QAM_TREE_FAMILY = int(FAMILY_TREE_INDEX["digital_qam"])
FRAME_LEN = 1024

_LOGIT_KEYS = ("root", "family", "ask", "psk", "qam", "gmsk_oqpsk",
               "analog", "flat")
_HEAD_BY_FAMILY = {
    "digital_ask": "ask",
    "digital_psk": "psk",
    "digital_qam": "qam",
    "digital_gmsk_oqpsk": "gmsk_oqpsk",
}


def sha256_file(path: str, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(tmp, path)


def _softmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    z = x - np.max(x, axis=1, keepdims=True)
    e = np.exp(z)
    return (e / np.sum(e, axis=1, keepdims=True)).astype(np.float32)


def load_qam_gate_config(model_dir: str) -> Tuple[Dict, str]:
    """读取模型目录内的 QAM 幅度门控配置（纯 JSON）。"""
    path = os.path.join(model_dir, "qam_gate_config.json")
    if not os.path.isfile(path):
        # 兼容：模型目录未打包门控配置时，回退到冻结 13 类模型的门控；
        # 正式交付目录必须自带该文件（构建脚本会复制）。
        path = DEFAULT_QAM_GATE_SOURCE
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"QAM 幅度门控配置缺失：{path}")
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    required = ("thresholds", "timing_backend", "amplitude_starts",
                "class_names", "frame_len")
    missing = [k for k in required if k not in cfg]
    if missing:
        raise ValueError(f"QAM 门控配置缺少字段: {missing}")
    if list(cfg["class_names"]) != QAM_TYPES:
        raise ValueError(
            f"QAM 门控类别顺序必须是 {QAM_TYPES}，实际 {cfg['class_names']}")
    return cfg, path


class Digital80Candidate:
    """digital80 整改候选运行时；首次构造即加载权重（CPU 可运行）。"""

    def __init__(
        self,
        model_dir: Optional[str] = None,
        device: Optional[str] = None,
        frontend: str = "raw",
        qam_amplitude: bool = True,
        qam_gate_cache: Optional[str] = None,
        cache: bool = False,
        batch_size: int = 512,
    ):
        self.model_dir = os.path.abspath(model_dir or DEFAULT_MODEL_DIR)
        self.config_path = os.path.join(
            self.model_dir, "digital80_candidate_config.json")
        if not os.path.isfile(self.config_path):
            raise FileNotFoundError(
                f"候选配置缺失：{self.config_path}")
        with open(self.config_path, "r", encoding="utf-8") as f:
            self.config = json.load(f)
        self.checkpoint_path = os.path.join(
            self.model_dir, self.config["checkpoint_path"])
        actual_sha = sha256_file(self.checkpoint_path)
        expected = str(self.config["checkpoint_sha256"]).lower()
        if actual_sha != expected:
            raise RuntimeError(
                "候选 checkpoint SHA256 不一致："
                f"实际 {actual_sha}，期望 {expected}")
        self.checkpoint_sha256 = actual_sha

        import torch
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        ckpt = torch.load(self.checkpoint_path, map_location="cpu",
                          weights_only=False)
        self.model_kwargs = ckpt["model_kwargs"]
        self.norm_stats = ckpt["norm_stats"]
        self.model = build_network(self.model_kwargs)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.to(self.device)
        self.model.eval()
        self.ckpt = ckpt
        self.class_order = list(ckpt.get("class_order", MODEL_CLASSES))
        if self.class_order != MODEL_CLASSES:
            raise RuntimeError(
                f"checkpoint 类别顺序不匹配：{self.class_order}")
        self.frontend = str(frontend)
        if self.frontend not in ("raw", "adaptive"):
            raise ValueError(
                f"frontend 必须是 raw/adaptive，实际 {self.frontend}")
        self.qam_amplitude = bool(qam_amplitude)
        self.batch_size = int(batch_size)
        self.qam_gate, self.qam_gate_path = load_qam_gate_config(
            self.model_dir)
        self.qam_gate_sha256 = sha256_file(self.qam_gate_path)
        # 发布/独立验收默认 cache=False：不做任何逐窗哈希查询，也不
        # 读写外部缓存文件；开发评估可显式打开以节省幅度分支耗时。
        self.cache_enabled = bool(cache)
        self._qam_cache: Dict[str, Dict] = {}
        self.qam_gate_cache_path = qam_gate_cache if cache else None
        if (self.cache_enabled and qam_gate_cache
                and os.path.isfile(qam_gate_cache)):
            try:
                with open(qam_gate_cache, "r", encoding="utf-8") as f:
                    self._qam_cache = json.load(f)
            except Exception:
                self._qam_cache = {}

    # ------------------------------------------------------------
    # 网络前向
    # ------------------------------------------------------------
    def _forward(self, frames: np.ndarray) -> Dict[str, np.ndarray]:
        import torch
        frames = np.asarray(frames)
        n = len(frames)
        chunks: Dict[str, List[np.ndarray]] = {k: [] for k in _LOGIT_KEYS}
        self.model.eval()
        with torch.no_grad():
            for start in range(0, n, self.batch_size):
                end = min(n, start + self.batch_size)
                x = batch_to_model_input(frames[start:end],
                                         self.norm_stats, train=False)
                xb = torch.from_numpy(x).to(self.device)
                if self.device.type == "cuda":
                    with torch.autocast(device_type="cuda",
                                        dtype=torch.float16):
                        out = self.model(xb)
                else:
                    out = self.model(xb)
                for k in _LOGIT_KEYS:
                    chunks[k].append(out[k].float().cpu().numpy())
        return {k: np.concatenate(v, axis=0) for k, v in chunks.items()}

    # ------------------------------------------------------------
    # QAM 幅度分支 + 新 IQ 后端
    # ------------------------------------------------------------
    def _qam_decision(
        self,
        raw_iq: np.ndarray,
        iq_prob: np.ndarray,
    ) -> Dict:
        """单帧 QAM 混合判决；幅度分支保留原门控，IQ 用新后端。"""
        key = (sha256_bytes(np.ascontiguousarray(
            raw_iq, dtype=np.float32).tobytes())
            if self.cache_enabled else None)
        if key is not None and key in self._qam_cache:
            rec = dict(self._qam_cache[key])
        else:
            rec = {
                "branch": "iq",
                "reason": "amplitude_disabled",
                "amplitude_pred": -1,
                "amplitude_success": False,
                "quality": None,
            }
            if self.qam_amplitude:
                funcs = _qam_gate_functions()
                x = (raw_iq[0].astype(np.float64)
                     + 1j * raw_iq[1].astype(np.float64))
                try:
                    q = funcs["compute_cheap_quality"](x)
                    amp = None
                    if funcs["stage1_pass"](
                            q, self.qam_gate["thresholds"]):
                        amp_dec = funcs["run_amplitude_branch"](
                            x,
                            timing_backend=self.qam_gate.get(
                                "timing_backend", "frame85"),
                            starts=self.qam_gate.get(
                                "amplitude_starts", "reduced6"))
                        amp = amp_dec
                        decision = funcs["gate_decision"](
                            q, amp_dec, self.qam_gate)
                    else:
                        decision = funcs["gate_decision"](
                            q, None, self.qam_gate)
                    rec = {
                        "branch": str(decision["branch"]),
                        "reason": str(decision["reason"]),
                        "amplitude_pred": int(
                            amp.pred_idx if amp is not None
                            and amp.success else -1),
                        "amplitude_success": bool(
                            amp is not None and amp.success),
                        "quality": {
                            "n_est_min": int(q.get("n_est_min", 0)),
                            "timing_conc_first": float(
                                q.get("timing_conc_first", float("nan"))),
                            "phase_lock_r4_first": float(
                                q.get("phase_lock_r4_first",
                                      float("nan"))),
                            "rs": float(q.get("rs", float("nan"))),
                        },
                    }
                except Exception as exc:  # pragma: no cover - 诊断
                    rec = {
                        "branch": "iq",
                        "reason": f"amplitude_exception:"
                                  f"{type(exc).__name__}",
                        "amplitude_pred": -1,
                        "amplitude_success": False,
                        "quality": None,
                    }
            if key is not None:
                self._qam_cache[key] = dict(rec)
        iq_pred = int(np.argmax(iq_prob))
        use_amp = (rec["branch"] == "amplitude"
                   and 0 <= int(rec["amplitude_pred"]) < len(QAM_TYPES))
        return {
            "branch": rec["branch"],
            "reason": rec["reason"],
            "iq_pred": iq_pred,
            "amplitude_pred": int(rec["amplitude_pred"]),
            "final_pred": (int(rec["amplitude_pred"]) if use_amp
                           else iq_pred),
            "amplitude_success": bool(rec["amplitude_success"]),
            "quality": rec.get("quality"),
        }

    def save_qam_cache(self) -> Optional[str]:
        if not self.qam_gate_cache_path:
            return None
        _atomic_write_json(self.qam_gate_cache_path, self._qam_cache)
        return self.qam_gate_cache_path

    # ------------------------------------------------------------
    # 完整树解码
    # ------------------------------------------------------------
    def predict_detailed_with_inputs(
        self,
        model_frames: np.ndarray,
        raw_frames: Optional[np.ndarray] = None,
        frontend_meta: Optional[Sequence[Dict]] = None,
    ) -> Dict:
        """用 ``model_frames`` 走网络、用 ``raw_frames`` 跑 QAM 幅度门控。

        这允许自适应前端把重采样后的窗喂给网络，同时保持 QAM 幅度
        分支看到原始发布帧。
        """
        model_frames = np.asarray(model_frames)
        if model_frames.ndim != 3 or model_frames.shape[1] != 2:
            raise ValueError(
                f"model_frames 形状必须是 (n,2,1024)，实际 "
                f"{model_frames.shape}")
        n = len(model_frames)
        if raw_frames is None:
            raw_frames = model_frames
        raw_frames = np.asarray(raw_frames)
        if len(raw_frames) != n:
            raise ValueError("raw_frames 与 model_frames 长度不一致")
        if model_frames.shape[2] != FRAME_LEN:
            raise ValueError(
                f"候选只接受 1024 点窗，实际 {model_frames.shape[2]}")

        logits = self._forward(model_frames)
        root_logits = logits["root"]
        root_pred = np.argmax(root_logits, axis=1).astype(np.int32)
        family_logits = logits["family"]
        family_local = np.argmax(family_logits, axis=1).astype(np.int32)
        family_tree = np.full(n, -1, dtype=np.int32)
        family_tree[root_pred == 1] = np.asarray(
            [FAMILY_TREE_INDEX[name] for name in FAMILY_ORDER],
            dtype=np.int32)[family_local[root_pred == 1]]

        # 各家族叶子头（局部索引）
        leaf_local_all: Dict[str, np.ndarray] = {}
        for fam_name in FAMILY_ORDER:
            key = _HEAD_BY_FAMILY[fam_name]
            leaf_local_all[fam_name] = np.argmax(
                logits[key], axis=1).astype(np.int32)

        final_pred = np.full(n, -1, dtype=np.int32)
        leaf_child_pred: Dict[str, np.ndarray] = {
            fam: np.full(n, -1, dtype=np.int32) for fam in FAMILY_ORDER
        }

        # 模拟分支
        analog_mask = root_pred == 0
        if np.any(analog_mask):
            a_local = np.argmax(
                logits["analog"][analog_mask], axis=1).astype(np.int32)
            final_pred[analog_mask] = np.asarray(
                ANALOG_CLASS_INDEX, dtype=np.int32)[a_local]

        # 数字分支
        digital_mask = root_pred == 1
        for fam_local, fam_name in enumerate(FAMILY_ORDER):
            fam_mask = digital_mask & (family_local == fam_local)
            if not np.any(fam_mask):
                continue
            local = leaf_local_all[fam_name][fam_mask]
            tree_children = np.asarray(
                FAMILY_LEAF_TREE_INDEX[fam_name], dtype=np.int32)
            leaf_child_pred[fam_name][fam_mask] = tree_children[local]
            if fam_name == "digital_qam":
                # QAM 由混合节点决定最终阶数；先占位，稍后覆盖。
                final_pred[fam_mask] = -1
            else:
                names = [FAMILY_CLASSES[fam_name][int(v)] for v in local]
                final_pred[fam_mask] = np.asarray(
                    [CLASS_INDEX[name] for name in names],
                    dtype=np.int32)

        # QAM 混合节点：保留原幅度分支门控，IQ 用新后端
        qam_mask = digital_mask & (family_local == QAM_LOCAL_IN_FAMILY)
        idx = np.flatnonzero(qam_mask)
        qam_probs = (_softmax(logits["qam"][idx]) if idx.size
                     else np.empty((0, len(QAM_TYPES)), dtype=np.float32))
        # QAM 混合轨迹始终存在（非 QAM 帧填空值），保证同帧单条与
        # 整批推理的 trace 结构一致；发布路径不依赖任何外部缓存。
        branch = np.full(n, "", dtype=object)
        reason = np.full(n, "", dtype=object)
        final_names = np.full(n, "", dtype=object)
        iq_names = np.full(n, "", dtype=object)
        iq_pred_arr = np.full(n, -1, dtype=np.int32)
        amp_pred_arr = np.full(n, -1, dtype=np.int32)
        amp_success = np.zeros(n, dtype=bool)
        quality: List[Optional[Dict]] = [None] * n
        for j, frame_idx in enumerate(idx):
            d = self._qam_decision(
                raw_frames[frame_idx], qam_probs[j])
            branch[frame_idx] = d["branch"]
            reason[frame_idx] = d["reason"]
            iq_pred_arr[frame_idx] = int(d["iq_pred"])
            amp_pred_arr[frame_idx] = int(d["amplitude_pred"])
            amp_success[frame_idx] = bool(d["amplitude_success"])
            quality[frame_idx] = d.get("quality")
            iq_names[frame_idx] = QAM_TYPES[int(d["iq_pred"])]
            local_final = int(d["final_pred"])
            final_names[frame_idx] = QAM_TYPES[local_final]
            final_pred[frame_idx] = CLASS_INDEX[
                QAM_TYPES[local_final]]
            # 关键：树内 digital_qam 子索引必须是混合节点最终阶数，
            # 而不是 IQ 头；iq_pred 只保留在 hybrid 诊断字段。
            leaf_child_pred["digital_qam"][frame_idx] = local_final
        hybrid_trace = {
            "class_names": list(QAM_TYPES),
            "branch": branch,
            "reasons": reason,
            "final_pred": np.asarray(
                [QAM_TYPES.index(final_names[i])
                 if final_names[i] else -1 for i in range(n)],
                dtype=np.int32),
            "final_names": final_names,
            "iq_pred": iq_pred_arr,
            "iq_names": iq_names,
            "amplitude_pred": amp_pred_arr,
            "amplitude_success": amp_success,
            "quality": quality,
            "gate_config_path": self.qam_gate_path,
            "gate_config_sha256": self.qam_gate_sha256,
        }

        # 路由轨迹：与 digital80.metrics 的字段约定一致
        node_visited = {
            "root": np.ones(n, dtype=bool),
            "digital": (root_pred == 1),
        }
        node_child_pred = {
            "root": root_pred,
            "digital": np.where(root_pred == 1, family_tree, -1).astype(
                np.int32),
        }
        for fam_name in FAMILY_ORDER:
            tree_idx = int(FAMILY_TREE_INDEX[fam_name])
            visited = (root_pred == 1) & (family_tree == tree_idx)
            node_visited[fam_name] = visited
            node_child_pred[fam_name] = np.where(
                visited, leaf_child_pred[fam_name], -1).astype(np.int32)

        trace = {
            "final_pred": final_pred,
            "node_visited": node_visited,
            "node_child_pred": node_child_pred,
            "hybrid": {"digital_qam": hybrid_trace},
            "logits": logits,
            "probs": {
                "root_analog": _softmax(root_logits)[:, 0],
                "root_digital": _softmax(root_logits)[:, 1],
                "family": _softmax(family_logits),
            },
            "frontend": (list(frontend_meta)
                         if frontend_meta is not None else None),
            "checkpoint_path": self.checkpoint_path,
            "checkpoint_sha256": self.checkpoint_sha256,
        }
        return trace

    def predict_detailed(
        self,
        frames: np.ndarray,
        frontend: Optional[str] = None,
    ) -> Dict:
        """默认入口：raw 或 reliability-gated adaptive 前端。"""
        frames = np.asarray(frames)
        mode = str(frontend or self.frontend)
        if mode == "raw":
            return self.predict_detailed_with_inputs(
                frames, frames, frontend_meta=None)
        if mode == "adaptive":
            from src.classification.digital80_adaptive import (
                align_frames_adaptive,
            )
            aligned, metas = align_frames_adaptive(frames)
            return self.predict_detailed_with_inputs(
                aligned, frames, frontend_meta=metas)
        raise ValueError(f"未知前端: {mode}")

    def predict_oracle_aligned(
        self,
        frames: np.ndarray,
        rho_true: float,
    ) -> Dict:
        """诊断入口：已知生成时钟的同窗重采样（不进入发布路径）。"""
        from src.classification.digital80_adaptive import (
            align_frames_oracle,
        )
        aligned, metas = align_frames_oracle(frames, rho_true)
        return self.predict_detailed_with_inputs(
            aligned, frames, frontend_meta=metas)

    def predict(self, frames: np.ndarray) -> np.ndarray:
        return self.predict_detailed(frames)["final_pred"]

    def predict_names(self, frames: np.ndarray) -> np.ndarray:
        pred = self.predict(frames)
        return np.asarray([MODEL_CLASSES[int(i)] for i in pred])

    def model_description(self) -> Dict:
        return {
            "kind": "digital80_multirate_hierarchical",
            "model_dir": self.model_dir,
            "checkpoint_path": self.checkpoint_path,
            "checkpoint_sha256": self.checkpoint_sha256,
            "qam_gate_config_path": self.qam_gate_path,
            "qam_gate_config_sha256": self.qam_gate_sha256,
            "frontend_default": self.frontend,
            "qam_amplitude_enabled": self.qam_amplitude,
            "device": str(self.device),
            "model_kwargs": self.model_kwargs,
            "class_order": self.class_order,
            "family_order": list(FAMILY_ORDER),
            "family_classes": FAMILY_CLASSES,
            "best_epoch": self.ckpt.get("best_epoch"),
            "val_metrics": self.ckpt.get("val_metrics"),
        }


def load_digital80_candidate(
    model_dir: Optional[str] = None,
    device: Optional[str] = None,
    frontend: str = "raw",
    qam_gate_cache: Optional[str] = None,
    cache: bool = False,
    batch_size: int = 512,
) -> Digital80Candidate:
    """标准加载入口：CPU 可运行，自动校验 checkpoint SHA256。

    发布/独立验收请保持 ``cache=False``（默认），不依赖任何逐窗
    哈希查询文件；只有开发评估需要节省幅度分支耗时时才显式打开。
    ``batch_size`` 控制 CPU 前向的批大小，便于独立验收限制内存。
    """
    return Digital80Candidate(
        model_dir=model_dir, device=device, frontend=frontend,
        qam_gate_cache=qam_gate_cache, cache=cache,
        batch_size=batch_size)


if __name__ == "__main__":
    # 最简自检：加载模型并打印描述；不生成、不评分任何正式窗。
    clf = load_digital80_candidate(device="cpu")
    print(json.dumps(clf.model_description(), ensure_ascii=False,
                     indent=2, default=str))