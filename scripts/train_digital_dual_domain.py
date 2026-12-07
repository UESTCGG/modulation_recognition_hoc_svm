# -*- coding: utf-8 -*-
"""双域混训：同一 13 类共享分层 IQ 模型（RadioML + 多速率合成）。

目标
----
从冻结多速率候选 ``models/digital80_remediation_multirate/
digital80_multirate_final.pt``（e25293d2…）初始化，把 RadioML 2018
train 帧（split_all13.npz 固定 20020 帧）与既有 multirate
``train_frames.npz``（169650 个可抽样帧）做域平衡监督微调，使同一
共享网络在两域验证上同时达标（各 ≥80%，并保留裕量）。

纪律
----
- 旧运行时/脚本保持原字节；本脚本只写
  ``models/digital_dual_domain`` 与 ``results/digital_dual_domain``；
- 严格只读 RadioML ``train/val`` 行（按 split_all13.npz），绝不读取
  test/sealed holdout 行；按类名对齐（RML 13 类顺序与 MODEL_CLASSES
  已核对一致，仍显式用类名建索引）；
- 多速率 train/val 复用 results/digital80_remediation/dataset，不重
  新生成，也不写回；
- 幅度门控配置 859b9bd0… 原样绑定（本训练只做 IQ 头微调，门控在推理
  入口叠加，不在梯度路径内）；
- 每 epoch 域平衡批次（默认 RML 20020 + 合成 24000，合成抽样向低速
  率与高阶 QAM 加权），小步长 3e-4~6e-4，AMP，6GB 显存预算；
- 每 epoch 在 RML val（2860，含 Q15 对照）与合成 val（5304，含低速
  率切片）上做 IQ-only 快速验证；以最弱一域得分为选择依据，两域均
  超过 80% + 裕量后短耐心早停，避免过拟合；
- RML Q15 对照：仅每帧正比例衰减（peak>0.9 才缩到 0.9）+ int16 往
  返，无削顶、无重采样（不改变符号率），同时报告原 Float32 帧准确率。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.classification.digital80_multirate import (  # noqa: E402
    ANALOG_CLASSES,
    ANALOG_CLASS_INDEX,
    CLASS_INDEX,
    DEFAULT_MODEL_KWARGS,
    FAMILY_CLASSES,
    FAMILY_ORDER,
    MODEL_CLASSES,
    batch_to_model_input,
    build_network,
    compute_channel_stats,
    decode_hierarchical,
    label_arrays_for_class,
    load_dataset,
)

RML_DATA_PATH = r"E:\datasets\GOLD_XYZ_OSC.0001_1024.hdf5"
RML_MANIFEST = os.path.join(
    PROJECT_ROOT, "results", "qam85_iq", "manifest", "split_all13.npz")
INIT_CKPT = os.path.join(
    PROJECT_ROOT, "models", "digital80_remediation_multirate",
    "digital80_multirate_final.pt")
INIT_CKPT_SHA = (
    "e25293d21c32206e78613d066ec825596772761392dd3244d5167d22eed0ff74")
SYN_DATA_DIR = os.path.join(
    PROJECT_ROOT, "results", "digital80_remediation", "dataset")
QAM_GATE_REF = os.path.join(
    PROJECT_ROOT, "models", "digital80_remediation_multirate",
    "qam_gate_config.json")
QAM_GATE_REF_SHA = (
    "859b9bd067475fd4f00f5ebd291831e278dc42b13f044e2dedd78da70e48ecd7")

DEFAULT_MODEL_DIR = os.path.join(
    PROJECT_ROOT, "models", "digital_dual_domain")
DEFAULT_RESULTS_DIR = os.path.join(
    PROJECT_ROOT, "results", "digital_dual_domain")

QAM_CLASSES = FAMILY_CLASSES["digital_qam"]
QAM_CLASS_INDICES = [CLASS_INDEX[name] for name in QAM_CLASSES]
LOSS_WEIGHTS = {
    "flat": 0.60,
    "root": 0.50,
    "family": 0.80,
    "leaf": 1.00,
    "analog": 0.30,
}
LOWRATE_VAL_RHO_MAX = 0.0955   # 合成 val 低速率切片（0.081/0.089）


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(
        timespec="seconds")


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _jsonable(obj):
    """把 NaN/Inf 转成 None，保证输出是严格 JSON。"""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    return obj


def write_json(path: str, obj) -> None:
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(_jsonable(obj), f, ensure_ascii=False, indent=2,
                  allow_nan=False)
    os.replace(tmp, path)


# ============================================================
# RML 数据
# ============================================================

def rml_q15_contrast(X: np.ndarray, peak_limit: float = 0.9) -> np.ndarray:
    """RML Q15 对照帧：每帧正比例衰减（peak>limit 才缩到 limit），
    随后 int16/32768 往返；无削顶、无重采样（符号率不变）。

    返回 float32 (n,2,1024)。
    """
    x = np.asarray(X, dtype=np.float32)
    peak = np.max(np.abs(x), axis=(1, 2), keepdims=True)
    scale = np.where(peak > peak_limit, peak_limit / np.maximum(peak, 1e-9),
                     1.0).astype(np.float32)
    xs = x * scale
    q = np.rint(np.clip(xs * 32768.0, -32768.0, 32767.0)) / 32768.0
    return q.astype(np.float32)


def load_rml_split(data_path: str, manifest_path: str,
                   split: str) -> Dict[str, np.ndarray]:
    """按 split_all13.npz 只读 train/val 波形与标签（严禁 test）。"""
    if split not in ("train", "val"):
        raise ValueError(f"只允许 train/val，实际 {split}")
    import h5py
    with np.load(manifest_path, allow_pickle=False) as z:
        raw_ids = np.asarray(z[f"{split}_row_ids"], dtype=np.int64)
        y13 = np.asarray(z[f"{split}_y13"], dtype=np.int64)
        snr = np.asarray(z[f"{split}_snr"], dtype=np.float32)
        classes = [str(v) for v in z["modulation_types"]]
    if classes != MODEL_CLASSES:
        raise RuntimeError(f"RML 类名顺序与 MODEL_CLASSES 不一致: {classes}")
    # h5py 只允许升序行号；标签按同一排序对齐
    order = np.argsort(raw_ids, kind="stable")
    ids = raw_ids[order]
    if np.any(np.diff(ids) <= 0):
        raise ValueError("row_ids 存在重复")
    y13 = y13[order]
    snr = snr[order]
    X = np.empty((len(ids), 1024, 2), dtype=np.float32)
    with h5py.File(data_path, "r") as f:
        ds = f["X"]
        for start in range(0, len(ids), 4096):
            X[start:start + 4096] = ds[ids[start:start + 4096]]
    X = np.ascontiguousarray(np.transpose(X, (0, 2, 1)))
    return {"X": X, "y13": y13, "snr": snr, "row_ids": ids,
            "classes": classes}


def rml_labels_from_y13(y13: np.ndarray) -> Dict[str, np.ndarray]:
    """把 13 类索引展开为 root/family/leaf/analog 分层标签。"""
    n = len(y13)
    root = np.empty(n, dtype=np.int64)
    family = np.empty(n, dtype=np.int64)
    leaf = np.empty(n, dtype=np.int64)
    analog = np.empty(n, dtype=np.int64)
    for k, cls in enumerate(MODEL_CLASSES):
        m = y13 == CLASS_INDEX[cls]
        lab = label_arrays_for_class(cls)
        root[m] = lab["root"]
        family[m] = lab["family"]
        leaf[m] = lab["leaf"]
        analog[m] = lab["analog"]
    return {"root": root, "family": family, "leaf": leaf, "analog": analog}


# ============================================================
# 合成域抽样权重（低速率 + 高阶 QAM 加权）
# ============================================================

def syn_sampling_weights(rate: np.ndarray, y13: np.ndarray) -> np.ndarray:
    """合成帧抽样权重：覆盖全域，低速率与高阶 QAM 加权。"""
    w = np.ones(len(rate), dtype=np.float64)
    # 速率：rho<0.10 → 3.0，0.10~0.13 → 2.0，其余 1.0
    w *= np.where(rate < 0.10, 3.0, np.where(rate < 0.13, 2.0, 1.0))
    qam_boost = {
        MODEL_CLASSES.index("16QAM"): 1.2,
        MODEL_CLASSES.index("32QAM"): 1.5,
        MODEL_CLASSES.index("64QAM"): 2.0,
        MODEL_CLASSES.index("128QAM"): 2.5,
    }
    cls_w = np.ones(len(w), dtype=np.float64)
    for idx, boost in qam_boost.items():
        cls_w[y13 == idx] = boost
    w *= cls_w
    return w


def sqrt_inv_weights(labels: np.ndarray, n_classes: int) -> np.ndarray:
    """按 sqrt 逆频率给类别权重，归一化到均值 1。"""
    counts = np.bincount(
        np.asarray(labels, dtype=np.int64), minlength=n_classes
    ).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    w = 1.0 / np.sqrt(counts / counts.sum())
    w = w / w.mean()
    return w.astype(np.float32)


def make_weights(syn_y13: np.ndarray, syn_root: np.ndarray,
                 syn_family: np.ndarray, syn_leaf: np.ndarray,
                 syn_analog: np.ndarray,
                 rml_y13: np.ndarray, rml_lab: Dict) -> Dict[str, np.ndarray]:
    """两域合并样本上的多头类别权重。"""
    y13 = np.concatenate([syn_y13, rml_y13]).astype(np.int64)
    root = np.concatenate([syn_root, rml_lab["root"]]).astype(np.int64)
    family = np.concatenate([syn_family, rml_lab["family"]]).astype(np.int64)
    leaf = np.concatenate([syn_leaf, rml_lab["leaf"]]).astype(np.int64)
    analog = np.concatenate([syn_analog, rml_lab["analog"]]).astype(np.int64)
    digital = root == 1
    weights = {
        "flat": sqrt_inv_weights(y13, len(MODEL_CLASSES)),
        "root": sqrt_inv_weights(root, 2),
        "family": sqrt_inv_weights(family[digital], len(FAMILY_ORDER)),
        "analog": sqrt_inv_weights(analog[root == 0], 2),
    }
    for fam_local, fam_name in enumerate(FAMILY_ORDER):
        m = digital & (family == fam_local)
        weights[f"leaf_{fam_name}"] = sqrt_inv_weights(
            leaf[m], len(FAMILY_CLASSES[fam_name]))
    return weights


# ============================================================
# 验证（IQ-only，分层解码）
# ============================================================

def forward_logits(model, frames: np.ndarray, stats: Dict, device,
                   batch_size: int = 512, use_amp: bool = True
                   ) -> Dict[str, np.ndarray]:
    import torch
    keys = ("root", "family", "ask", "psk", "qam", "gmsk_oqpsk",
            "analog", "flat")
    chunks: Dict[str, List[np.ndarray]] = {k: [] for k in keys}
    model.eval()
    n = len(frames)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            x = batch_to_model_input(frames[start:end], stats,
                                     rng=None, train=False)
            xb = torch.from_numpy(x).to(device)
            with torch.autocast(device_type=device.type,
                                enabled=(use_amp and device.type == "cuda")):
                out = model(xb)
            for k in keys:
                chunks[k].append(out[k].float().cpu().numpy())
    return {k: np.concatenate(v, axis=0) for k, v in chunks.items()}


def eval_set(model, frames: np.ndarray, y13: np.ndarray, root: np.ndarray,
             stats: Dict, device, batch_size: int, use_amp: bool,
             extra_masks: Optional[Dict[str, np.ndarray]] = None) -> Dict:
    """IQ-only 分层解码验证，返回总体/数字/模拟/逐类与附加切片指标。"""
    logits = forward_logits(model, frames, stats, device,
                            batch_size=batch_size, use_amp=use_amp)
    dec = decode_hierarchical(logits)
    y13 = np.asarray(y13, dtype=np.int64)
    pred = dec["final_pred"].astype(np.int64)
    digital = np.asarray(root, dtype=np.int64) == 1
    analog = ~digital

    def acc(mask: np.ndarray) -> float:
        if not np.any(mask):
            return float("nan")
        return float(np.mean(pred[mask] == y13[mask]))

    per_class = {}
    for name in MODEL_CLASSES:
        idx = CLASS_INDEX[name]
        m = y13 == idx
        per_class[name] = {
            "n": int(m.sum()),
            "correct": int(np.sum(pred[m] == idx)),
            "accuracy": float(np.mean(pred[m] == idx)) if m.any()
            else float("nan"),
        }
    overall = acc(np.ones_like(y13, dtype=bool))
    out = {
        "n": int(len(y13)),
        "overall_accuracy": overall,
        "digital_n": int(digital.sum()),
        "digital_accuracy": acc(digital),
        "analog_n": int(analog.sum()),
        "analog_accuracy": acc(analog),
        "root_accuracy": float(np.mean(dec["root_pred"] ==
                                        np.asarray(root, dtype=np.int64))),
        "per_class": per_class,
    }
    if extra_masks:
        out["slices"] = {name: {"n": int(np.sum(m)),
                                "accuracy": acc(m)}
                         for name, m in extra_masks.items()}
    return out


# ============================================================
# 主训练
# ============================================================

def training_loop(args, bundle: Dict) -> Dict:
    import torch
    import torch.nn.functional as F

    device = torch.device(args.device)
    use_amp = bool(args.amp and device.type == "cuda")

    init_ckpt = bundle["init_ckpt"]
    syn = bundle["syn"]
    rml_tr = bundle["rml_train"]
    rml_val_f = bundle["rml_val_f32"]
    rml_val_q = bundle["rml_val_q15"]
    syn_val = bundle["syn_val"]
    stats = bundle["norm_stats"]

    model_kwargs = dict(init_ckpt.get("model_kwargs")
                        or DEFAULT_MODEL_KWARGS)
    model = build_network(model_kwargs).to(device)
    model.load_state_dict(init_ckpt["model_state"])
    n_params = int(sum(p.numel() for p in model.parameters()))

    # 锚定教师：冻结的初始模型。冒烟证据（smoke1/2）表明 4e-4 下仅
    # 12 step 合成 val 就掉 8pt，而 RML 仅 +5pt；用合成批次上的
    # KL(teacher‖student) 锚定 + L2-SP 抑制灾难性遗忘，同时保留
    # RadioML 域学习速度。
    teacher = None
    init_param_vec = None
    if args.anchor_weight > 0 or args.l2sp > 0:
        teacher = build_network(model_kwargs).to(device)
        teacher.load_state_dict(init_ckpt["model_state"])
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        init_param_vec = [p.detach().clone() for p in model.parameters()]
    print(f"[model] 参数量 {n_params / 1e6:.3f} M，"
          f"初始化自 {os.path.basename(args.init_checkpoint)}", flush=True)

    weights_np = bundle["weights_np"]
    weights = {k: torch.from_numpy(v).to(device)
               for k, v in weights_np.items()}

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    rng = np.random.RandomState(args.seed)

    # 标签矩阵（训练域）
    rml_lab = rml_labels_from_y13(rml_tr["y13"])
    syn_lab = {k: syn[k].astype(np.int64)
               for k in ("root", "family", "leaf", "analog")}
    syn_y13 = syn["y13"].astype(np.int64)

    rbs = int(args.rml_per_batch) if args.rml_per_batch > 0 \
        else max(1, args.batch_size // 2)
    sbs = max(1, args.batch_size - rbs)
    n_rml = len(rml_tr["X"])
    n_syn = len(syn["frames"])
    syn_w = syn_sampling_weights(syn["rate"], syn["y13"].astype(np.int64))
    syn_p = syn_w / syn_w.sum()
    # 每步两域配额 rbs/sbs，步数取两域每轮需求的较大者
    steps_per_epoch = int(np.ceil(max(n_rml / rbs,
                                      args.syn_per_epoch / sbs)))
    print(f"[train] rml={n_rml} syn_pool={n_syn} syn/epoch="
          f"{args.syn_per_epoch} batch={args.batch_size} "
          f"(RML {rbs}/合成 {sbs}, ce_scale={args.rml_ce_scale}, "
          f"anchor={args.anchor_weight}) steps/epoch≈{steps_per_epoch} "
          f"epochs={args.epochs} lr={args.lr} amp={use_amp} "
          f"device={device}", flush=True)

    # 验证张量缓存（float16 合成帧按需转 float32）
    syn_val_f32 = np.ascontiguousarray(
        syn_val["frames"].astype(np.float32))
    rml_val_y = rml_val_f["y13"]
    rml_val_root = rml_labels_from_y13(rml_val_y)["root"]
    syn_val_y = syn_val["y13"].astype(np.int64)
    syn_val_root = syn_val["root"].astype(np.int64)
    low_mask = (np.asarray(syn_val["rate"], dtype=np.float64)
                <= LOWRATE_VAL_RHO_MAX)
    qam_mask = np.isin(syn_val_y, QAM_CLASS_INDICES_LOCAL())
    syn_masks = {"lowrate_slice": low_mask,
                 "qam_all": qam_mask}
    rml_masks = {"high_snr_20_30": rml_val_f["snr"] >= 20.0}

    ensure_dir(args.ckpt_dir)
    train_config_dict = {
        "tag": args.tag,
        "seed": int(args.seed),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "domain_split": "每批 50% RML + 50% 合成",
        "syn_per_epoch": int(args.syn_per_epoch),
        "syn_weight_policy": "rho<0.10→3x, 0.10-0.13→2x; QAM16/32/64/128 "
                             "→ 1.2/1.5/2.0/2.5",
        "lr": float(args.lr),
        "min_lr": float(args.min_lr),
        "weight_decay": float(args.weight_decay),
        "label_smoothing": float(args.label_smoothing),
        "grad_clip": float(args.grad_clip),
        "warmup_epochs": float(args.warmup_epochs),
        "anchor_weight": float(args.anchor_weight),
        "rml_per_batch": int(args.rml_per_batch),
        "rml_ce_scale": float(args.rml_ce_scale),
        "l2sp": float(args.l2sp),
        "bn_running_stats_frozen": True,
        "patience_after_pass": int(args.patience_after_pass),
        "target": float(args.target),
        "margin": float(args.margin),
        "amp": bool(args.amp),
        "device": str(args.device),
        "loss_weights": dict(LOSS_WEIGHTS),
        "selection_score": "min(RML val overall IQ-only, 合成 val overall "
                           "IQ-only)；同分看合成低速率切片",
        "init_checkpoint": os.path.abspath(args.init_checkpoint),
        "init_checkpoint_sha256": bundle["init_ckpt_sha"],
        "norm_stats_mode": bundle["norm_stats_mode"],
        "rml_manifest_sha256": bundle["rml_manifest_sha"],
        "syn_train_npz_sha256": bundle["syn_train_npz_sha"],
        "syn_val_npz_sha256": bundle["syn_val_npz_sha"],
    }
    environment_info = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu": (torch.cuda.get_device_name(0)
                if torch.cuda.is_available() else None),
        "numpy": np.__version__,
    }

    def write_snapshot(best: Dict, epoch: int, state: Dict,
                       history_rows: List[Dict]) -> Dict:
        """把当前最佳写成完整可加载 checkpoint + 候选配置（原子替换）。"""
        payload = {
            "format_version": 1,
            "kind": "digital80_multirate",   # 与冻结运行时一致
            "variant": "dual_domain",
            "created_at": now_iso(),
            "model_state": state,
            "model_kwargs": model_kwargs,
            "norm_stats": stats,
            "train_config": train_config_dict,
            "class_order": MODEL_CLASSES,
            "family_order": FAMILY_ORDER,
            "family_classes": FAMILY_CLASSES,
            "analog_classes": ANALOG_CLASSES,
            "analog_class_indices": ANALOG_CLASS_INDEX,
            "qam_classes": QAM_CLASSES,
            "best_epoch": int(epoch),
            "best_dual_score": float(best["dual_score"]),
            "rml_val_metrics": best["rml"],
            "rml_val_metrics_q15": best["rml_q15"],
            "multirate_val_metrics": best["mr"],
            "class_weights": {k: v.tolist() for k, v in weights_np.items()},
            "num_parameters": n_params,
            "dataset": bundle["dataset_info"],
            "environment": environment_info,
            "history": history_rows,
        }
        versioned = os.path.join(
            args.ckpt_dir, f"digital_dual_domain_e{int(epoch):02d}.pt")
        tmp = versioned + ".tmp"
        torch.save(payload, tmp)
        os.replace(tmp, versioned)
        sha = sha256_file(versioned)
        config_json = {
            "format_version": 1,
            "kind": "digital80_multirate",
            "variant": "dual_domain",
            "checkpoint_path": os.path.basename(versioned),
            "checkpoint_sha256": sha,
            "model_kwargs": model_kwargs,
            "norm_stats": stats,
            "class_order": MODEL_CLASSES,
            "family_order": FAMILY_ORDER,
            "family_classes": FAMILY_CLASSES,
            "family_tree_index": {
                "digital_ask": 0, "digital_psk": 1,
                "digital_qam": 3, "digital_gmsk_oqpsk": 4},
            "leaf_tree_index": {
                "digital_ask": [1, 2], "digital_psk": [0, 1, 2],
                "digital_qam": [0, 1, 2, 3],
                "digital_gmsk_oqpsk": [0, 1]},
            "analog_classes": ANALOG_CLASSES,
            "best_epoch": int(epoch),
            "best_dual_score": float(best["dual_score"]),
            "train_config": train_config_dict,
            "dataset": bundle["dataset_info"],
            "rml_val_metrics": best["rml"],
            "rml_val_metrics_q15": best["rml_q15"],
            "multirate_val_metrics": best["mr"],
            "channel_names": stats["channel_names"],
            "notes": ("双域混训候选：输入 1024 点 IQ 帧；RML 侧为原始 "
                      "Float32（Q15 对照另行报告），合成侧为 Q15 往返"
                      "帧；逐帧复 RMS 归一化构造 I/Q/包络/相位差四通道"
                      "；QAM 幅度门控在推理入口叠加，保持 859b9bd0… "
                      "原配置。"),
        }
        write_json(os.path.join(args.ckpt_dir,
                                "digital80_candidate_config.json"),
                   config_json)
        write_json(os.path.join(args.results_dir, "train_status.json"), {
            "schema": "digital_dual_domain.train_status.v1",
            "updated_at": now_iso(),
            "best_epoch": int(epoch),
            "best_dual_score": float(best["dual_score"]),
            "rml_val": best["rml"],
            "rml_val_q15": best["rml_q15"],
            "multirate_val": best["mr"],
            "checkpoint_path": versioned,
            "checkpoint_sha256": sha,
            "history": history_rows,
        })
        return {"sha": sha, "path": versioned}

    def lr_at(epoch_float: float) -> float:
        warmup = float(args.warmup_epochs)
        if warmup > 0 and epoch_float < warmup:
            return args.lr * (0.1 + 0.9 * epoch_float / warmup)
        p = (epoch_float - warmup) / max(1e-9, args.epochs - warmup)
        p = min(1.0, max(0.0, p))
        return args.lr * (0.5 * (1.0 + np.cos(np.pi * p))) + args.min_lr

    best = {"dual_score": -1.0, "epoch": -1, "rml": None,
            "rml_q15": None, "mr": None, "state": None}
    history: List[Dict] = []
    rml_hist_rows: List[Dict] = []
    t_start = time.time()
    bad_since_pass = 0
    passed = False

    for epoch in range(1, args.epochs + 1):
        model.train()
        # 冻结 BN 运行统计：域混合小批次下让 running stats 漂移会在
        # 极少步数内摧毁合成域验证（冒烟证据：6 step 后 0.91→0.71），
        # 微调阶段保留初始统计、只更新权重与仿射参数。
        for m in model.modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                m.eval()
        lr = lr_at(epoch - 1.0)
        for g in optimizer.param_groups:
            g["lr"] = lr
        rml_order = rng.permutation(n_rml)
        rml_ptr = 0
        run_loss = 0.0
        seen = 0
        for step_i in range(steps_per_epoch):
            # 域平衡批次：RML rbs + 合成 sbs
            if rml_ptr + rbs > n_rml:
                rml_order = rng.permutation(n_rml)
                rml_ptr = 0
            ridx = rml_order[rml_ptr:rml_ptr + rbs]
            rml_ptr += rbs
            sidx = rng.choice(n_syn, size=sbs, replace=True, p=syn_p)
            x_r = batch_to_model_input(
                rml_tr["X"][ridx], stats, rng=rng, train=True)
            x_s = batch_to_model_input(
                syn["frames"][sidx].astype(np.float32), stats,
                rng=rng, train=True)
            x = np.concatenate([x_r, x_s], axis=0)
            y13b = np.concatenate([rml_tr["y13"][ridx], syn_y13[sidx]])
            rootb = np.concatenate([rml_lab["root"][ridx],
                                    syn_lab["root"][sidx]])
            famb = np.concatenate([rml_lab["family"][ridx],
                                   syn_lab["family"][sidx]])
            leafb = np.concatenate([rml_lab["leaf"][ridx],
                                    syn_lab["leaf"][sidx]])
            ana = np.concatenate([rml_lab["analog"][ridx],
                                  syn_lab["analog"][sidx]])
            t = lambda a: torch.from_numpy(np.asarray(a,
                                                     dtype=np.int64))
            xb = torch.from_numpy(x.astype(np.float32)).to(device)
            yb = t(y13b).to(device)
            rb = t(rootb).to(device)
            fb = t(famb).to(device)
            lb = t(leafb).to(device)
            ab = t(ana).to(device)
            digital = rb == 1
            analog_m = rb == 0

            optimizer.zero_grad(set_to_none=True)
            n_r = len(x_r)
            # 两域逐行 loss 权重：RML 行可按 ce_scale 降权以抑制遗忘
            dws = torch.from_numpy(np.concatenate([
                np.full(n_r, args.rml_ce_scale, dtype=np.float32),
                np.ones(len(x_s), dtype=np.float32)])).to(device)

            def dom_ce(head_logits, target, weight, ls=0.0, mask=None):
                lg, tg = head_logits, target
                wrow = dws
                if mask is not None:
                    lg, tg, wrow = lg[mask], tg[mask], dws[mask]
                if int(tg.shape[0]) == 0:
                    return head_logits.sum() * 0.0
                per = F.cross_entropy(lg, tg, weight=weight,
                                      label_smoothing=ls,
                                      reduction="none")
                return (per * wrow).sum() / wrow.sum().clamp_min(1e-6)

            with torch.autocast(device_type=device.type, enabled=use_amp):
                out = model(xb)
                loss_flat = dom_ce(
                    out["flat"], yb, weights["flat"],
                    ls=args.label_smoothing)
                loss_root = dom_ce(out["root"], rb, weights["root"])
                loss_family = dom_ce(
                    out["family"], fb, weights["family"], mask=digital)
                leaf_terms = []
                for fam_local, fam_name in enumerate(FAMILY_ORDER):
                    m = digital & (fb == fam_local)
                    key = {"digital_ask": "ask", "digital_psk": "psk",
                           "digital_qam": "qam",
                           "digital_gmsk_oqpsk": "gmsk_oqpsk"}[fam_name]
                    leaf_terms.append(dom_ce(
                        out[key], lb, weights[f"leaf_{fam_name}"], mask=m))
                loss_leaf = sum(leaf_terms) / len(leaf_terms)
                loss_analog = dom_ce(
                    out["analog"], ab, weights["analog"], mask=analog_m)
                loss = (LOSS_WEIGHTS["flat"] * loss_flat
                        + LOSS_WEIGHTS["root"] * loss_root
                        + LOSS_WEIGHTS["family"] * loss_family
                        + LOSS_WEIGHTS["leaf"] * loss_leaf
                        + LOSS_WEIGHTS["analog"] * loss_analog)
                # 合成半批上的教师 KL 锚定（x 前半为 RML、后半为合成）
                if teacher is not None and args.anchor_weight > 0:
                    with torch.no_grad():
                        t_out = teacher(xb[n_r:])
                    kl_terms = []
                    for key in ("flat", "root", "family", "ask", "psk",
                                "qam", "gmsk_oqpsk", "analog"):
                        kl_terms.append(F.kl_div(
                            F.log_softmax(out[key][n_r:].float(), dim=1),
                            F.softmax(t_out[key].float(), dim=1),
                            reduction="batchmean"))
                    loss = loss + args.anchor_weight * torch.stack(
                        kl_terms).mean()
            if args.l2sp > 0:
                l2 = torch.zeros((), device=device)
                for p, p0 in zip(model.parameters(), init_param_vec):
                    l2 = l2 + (p - p0).pow(2).sum()
                loss = loss + args.l2sp * l2
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(),
                                           args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            run_loss += float(loss.detach()) * len(x)
            seen += len(x)
            if args.max_steps and step_i + 1 >= args.max_steps:
                break
            if (step_i + 1) % 20 == 0:
                print(f"  [epoch {epoch}] step {step_i + 1}/"
                      f"{steps_per_epoch} loss={run_loss / seen:.4f}",
                      flush=True)

        # ---- 每轮验证（GPU IQ-only 快速筛选）----
        rml_metrics = eval_set(
            model, rml_val_f["X"], rml_val_y, rml_val_root, stats, device,
            args.eval_batch_size, use_amp, extra_masks=rml_masks)
        rml_q15_metrics = eval_set(
            model, rml_val_q["X"], rml_val_y, rml_val_root, stats, device,
            args.eval_batch_size, use_amp)
        mr_metrics = eval_set(
            model, syn_val_f32, syn_val_y,
            syn_val_root, stats, device, args.eval_batch_size, use_amp,
            extra_masks=syn_masks)
        dual = min(rml_metrics["overall_accuracy"],
                   mr_metrics["overall_accuracy"])
        elapsed = time.time() - t_start
        row = {
            "epoch": epoch, "lr": lr, "elapsed_s": elapsed,
            "train_loss": run_loss / max(1, seen),
            "rml_overall": rml_metrics["overall_accuracy"],
            "rml_digital": rml_metrics["digital_accuracy"],
            "rml_analog": rml_metrics["analog_accuracy"],
            "rml_q15_overall": rml_q15_metrics["overall_accuracy"],
            "mr_overall": mr_metrics["overall_accuracy"],
            "mr_digital": mr_metrics["digital_accuracy"],
            "mr_analog": mr_metrics["analog_accuracy"],
            "mr_lowrate_slice": (mr_metrics["slices"]["lowrate_slice"]
                                 ["accuracy"]),
            "dual_score": dual,
            "passed_both": bool(dual >= args.target + args.margin),
        }
        history.append(row)
        for name, acc in rml_metrics["per_class"].items():
            rml_hist_rows.append({
                "epoch": epoch, "class": name, "n": acc["n"],
                "correct": acc["correct"], "accuracy": acc["accuracy"]})
        print(f"[epoch {epoch:02d}] loss={row['train_loss']:.4f} "
              f"rml={row['rml_overall']:.4f} "
              f"(q15={row['rml_q15_overall']:.4f}) "
              f"mr={row['mr_overall']:.4f} "
              f"mr_low={row['mr_lowrate_slice']:.4f} "
              f"dual={dual:.4f} ({elapsed:.1f}s)", flush=True)

        improved = dual > best["dual_score"] + 1e-4
        if improved:
            best = {
                "dual_score": float(dual),
                "epoch": int(epoch),
                "rml": rml_metrics,
                "rml_q15": rml_q15_metrics,
                "mr": mr_metrics,
                "state": {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()},
            }
            info = write_snapshot(best, epoch, best["state"], history)
            print(f"[snapshot] epoch {epoch} -> {info['path']} "
                  f"sha256={info['sha'][:16]}...", flush=True)
            bad_since_pass = 0
        else:
            bad_since_pass += 1

        if best["dual_score"] >= args.target + args.margin:
            # 两域均达标且保持裕量后，若连续 patience 轮无提升则停止
            if bad_since_pass >= args.patience_after_pass:
                print(f"[early-stop] 双域达标 "
                      f"(dual={best['dual_score']:.4f}) 且 "
                      f"{bad_since_pass} 轮无提升", flush=True)
                break
        write_json(os.path.join(args.results_dir, "epoch_history.json"),
                   history)

    # 用最佳权重复评一次，保证报告与快照一致
    model.load_state_dict(best["state"])
    best_rml = eval_set(model, rml_val_f["X"], rml_val_y, rml_val_root,
                        stats, device, args.eval_batch_size, use_amp,
                        extra_masks=rml_masks)
    best_rml_q15 = eval_set(model, rml_val_q["X"], rml_val_y, rml_val_root,
                            stats, device, args.eval_batch_size, use_amp)
    best_mr = eval_set(model, syn_val_f32, syn_val_y, syn_val_root, stats, device,
                       args.eval_batch_size, use_amp, extra_masks=syn_masks)
    best = {
        "dual_score": float(min(best_rml["overall_accuracy"],
                                best_mr["overall_accuracy"])),
        "epoch": best["epoch"],
        "rml": best_rml, "rml_q15": best_rml_q15, "mr": best_mr,
        "state": best["state"],
    }
    info = write_snapshot(best, best["epoch"], best["state"], history)

    with open(os.path.join(args.results_dir, "train_history.csv"), "w",
              encoding="utf-8", newline="") as f:
        fieldnames = list(history[0].keys()) if history else []
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in history:
            writer.writerow(r)
    with open(os.path.join(args.results_dir, "rml_val_per_class.csv"), "w",
              encoding="utf-8", newline="") as f:
        fieldnames = ["epoch", "class", "n", "correct", "accuracy"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rml_hist_rows:
            writer.writerow(r)

    summary = {
        "schema": "digital_dual_domain.train.v1",
        "created_at": now_iso(),
        "tag": args.tag,
        "checkpoint_path": info["path"],
        "checkpoint_sha256": info["sha"],
        "best_epoch": int(best["epoch"]),
        "best_dual_score": float(best["dual_score"]),
        "rml_val_metrics": best["rml"],
        "rml_val_metrics_q15": best["rml_q15"],
        "multirate_val_metrics": best["mr"],
        "history": history,
        "train_config": train_config_dict,
        "environment": environment_info,
        "num_parameters": n_params,
    }
    write_json(os.path.join(args.results_dir, "train_summary.json"),
               summary)
    print(f"[done] checkpoint={info['path']}", flush=True)
    print(f"[done] sha256={info['sha']}", flush=True)
    print(f"[done] best_epoch={best['epoch']} "
          f"rml={best_rml['overall_accuracy']:.4f} "
          f"q15={best_rml_q15['overall_accuracy']:.4f} "
          f"mr={best_mr['overall_accuracy']:.4f}", flush=True)
    return summary


def QAM_CLASS_INDICES_LOCAL():
    return [CLASS_INDEX[name] for name in QAM_CLASSES]


def main() -> int:
    ap = argparse.ArgumentParser(
        description="双域混训：RadioML + 多速率合成 13 类共享分层 IQ")
    ap.add_argument("--init-checkpoint", default=INIT_CKPT)
    ap.add_argument("--syn-data-dir", default=SYN_DATA_DIR)
    ap.add_argument("--rml-data", default=RML_DATA_PATH)
    ap.add_argument("--rml-manifest", default=RML_MANIFEST)
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    ap.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--tag", default="dual_domain_v1")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--eval-batch-size", type=int, default=512)
    ap.add_argument("--syn-per-epoch", type=int, default=24000)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--min-lr", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--grad-clip", type=float, default=5.0)
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--anchor-weight", type=float, default=1.0,
                    help="合成批次上 KL(初始模型‖当前模型) 权重；0 关闭")
    ap.add_argument("--l2sp", type=float, default=0.0,
                    help="L2-SP：λ‖θ−θ0‖² 权重；0 关闭")
    ap.add_argument("--rml-per-batch", type=int, default=0,
                    help="每批 RML 帧数（0=各半），其余为合成帧")
    ap.add_argument("--rml-ce-scale", type=float, default=1.0,
                    help="RML 行的 CE 损失权重缩放（<1 抑制遗忘）")
    ap.add_argument("--patience-after-pass", type=int, default=3)
    ap.add_argument("--target", type=float, default=0.80)
    ap.add_argument("--margin", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--amp", action="store_true", default=True)
    ap.add_argument("--no-amp", dest="amp", action="store_false")
    ap.add_argument("--recompute-norm-stats", action="store_true",
                    help="默认保留初始 norm_stats；此开关改为两域混合"
                         "重估（用于对照，默认关闭）")
    ap.add_argument("--smoke", action="store_true",
                    help="冒烟：2 epoch、少量 step、抽样减半")
    args = ap.parse_args()

    args.ckpt_dir = os.path.join(os.path.abspath(args.model_dir),
                                 "checkpoints")
    args.results_dir = os.path.abspath(args.results_dir)
    args.model_dir = os.path.abspath(args.model_dir)
    ensure_dir(args.ckpt_dir)
    ensure_dir(args.results_dir)

    if args.smoke:
        args.epochs = min(args.epochs, 2)
        args.max_steps = args.max_steps or 6
        args.syn_per_epoch = 4000

    import torch
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # ---- 初始 checkpoint 校验 ----
    init_sha = sha256_file(args.init_checkpoint)
    if init_sha != INIT_CKPT_SHA:
        raise RuntimeError(
            f"初始 checkpoint SHA256 不符预登记: {init_sha}")
    gate_sha = sha256_file(QAM_GATE_REF)
    if gate_sha != QAM_GATE_REF_SHA:
        raise RuntimeError(f"QAM 门控配置哈希不符: {gate_sha}")
    init_ckpt = torch.load(args.init_checkpoint, map_location="cpu",
                           weights_only=False)
    if list(init_ckpt.get("class_order", MODEL_CLASSES)) != MODEL_CLASSES:
        raise RuntimeError("初始 checkpoint 类序不一致")

    manifest_sha = sha256_file(args.rml_manifest)
    expected_manifest = "4998e845"
    if not manifest_sha.startswith(expected_manifest):
        raise RuntimeError(
            f"RML split 清单哈希不符: {manifest_sha}")

    # ---- 数据 ----
    print("[data] 载入合成 train/val npz ...", flush=True)
    syn = load_dataset(os.path.join(args.syn_data_dir, "train_frames.npz"))
    syn_val = load_dataset(os.path.join(args.syn_data_dir, "val_frames.npz"))
    syn_tr_npz_sha = sha256_file(
        os.path.join(args.syn_data_dir, "train_frames.npz"))
    syn_val_npz_sha = sha256_file(
        os.path.join(args.syn_data_dir, "val_frames.npz"))
    print(f"[data] syn train={len(syn['y13'])} val={len(syn_val['y13'])}",
          flush=True)
    print("[data] 载入 RML train/val（只读，禁止 test）...", flush=True)
    rml_train = load_rml_split(args.rml_data, args.rml_manifest, "train")
    rml_val_f32 = load_rml_split(args.rml_data, args.rml_manifest, "val")
    rml_val_q15 = {
        "X": rml_q15_contrast(rml_val_f32["X"]),
        "y13": rml_val_f32["y13"],
        "snr": rml_val_f32["snr"],
    }
    print(f"[data] rml train={len(rml_train['y13'])} "
          f"val={len(rml_val_f32['y13'])} "
          f"(q15 对照帧已生成，peak>0.9 正比衰减 + int16 往返)", flush=True)

    # ---- norm_stats：默认保留初始（缩短微调热身），并给出混合对照探针 ----
    if args.recompute_norm_stats:
        probe = np.concatenate(
            [syn["frames"][:12000].astype(np.float32), rml_train["X"][:8000]],
            axis=0)
        stats = compute_channel_stats(probe, max_frames=20000,
                                      seed=args.seed)
        norm_mode = "recomputed_mixed"
    else:
        stats = dict(init_ckpt["norm_stats"])
        norm_mode = "keep_init"
    rml_probe_stats = compute_channel_stats(
        rml_train["X"], max_frames=min(20000, len(rml_train["X"])),
        seed=args.seed)
    write_json(os.path.join(args.results_dir, "norm_stats_probe.json"), {
        "mode_selected": norm_mode,
        "init_stats": init_ckpt["norm_stats"],
        "rml_train_probe_stats": rml_probe_stats,
        "mixed_recomputed_stats_if_enabled": (
            stats if args.recompute_norm_stats else None),
        "note": ("默认保留初始 norm_stats（合成域口径，RML 经逐帧复 "
                 "RMS 归一化后通道分布接近；以每轮 RML 验证结果为数据"
                 "依据，必要时改用混合重估）。"),
    })

    weights_np = make_weights(
        syn["y13"].astype(np.int64), syn["root"].astype(np.int64),
        syn["family"].astype(np.int64), syn["leaf"].astype(np.int64),
        syn["analog"].astype(np.int64),
        rml_train["y13"], rml_labels_from_y13(rml_train["y13"]))

    dataset_info = {
        "init_checkpoint": os.path.abspath(args.init_checkpoint),
        "init_checkpoint_sha256": init_sha,
        "syn_train_npz": os.path.join(args.syn_data_dir,
                                      "train_frames.npz"),
        "syn_train_npz_sha256": syn_tr_npz_sha,
        "syn_train_frames": int(len(syn["y13"])),
        "syn_val_npz": os.path.join(args.syn_data_dir, "val_frames.npz"),
        "syn_val_npz_sha256": syn_val_npz_sha,
        "syn_val_frames": int(len(syn_val["y13"])),
        "rml_hdf5": os.path.abspath(args.rml_data),
        "rml_manifest": os.path.abspath(args.rml_manifest),
        "rml_manifest_sha256": manifest_sha,
        "rml_train_frames": int(len(rml_train["y13"])),
        "rml_val_frames": int(len(rml_val_f32["y13"])),
        "rml_train_snrs": sorted({float(v) for v in rml_train["snr"]}),
        "rml_val_snrs": sorted({float(v) for v in rml_val_f32["snr"]}),
        "class_order": MODEL_CLASSES,
        "qam_gate_config_sha256": gate_sha,
        "test_split_read": False,
    }

    bundle = {
        "init_ckpt": init_ckpt, "init_ckpt_sha": init_sha,
        "syn": syn, "syn_val": syn_val,
        "rml_train": rml_train,
        "rml_val_f32": rml_val_f32, "rml_val_q15": rml_val_q15,
        "norm_stats": stats, "norm_stats_mode": norm_mode,
        "weights_np": weights_np,
        "rml_manifest_sha": manifest_sha,
        "syn_train_npz_sha": syn_tr_npz_sha,
        "syn_val_npz_sha": syn_val_npz_sha,
        "dataset_info": dataset_info,
    }

    print("=" * 72, flush=True)
    print("双域混训（RadioML + 多速率合成）", flush=True)
    print(f"  model_dir={args.model_dir}", flush=True)
    print(f"  results_dir={args.results_dir}", flush=True)
    print(f"  tag={args.tag} seed={args.seed} device={args.device}",
          flush=True)
    print("=" * 72, flush=True)
    training_loop(args, bundle)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
