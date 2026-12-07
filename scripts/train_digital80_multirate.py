# -*- coding: utf-8 -*-
"""训练 digital80 多速率分层 IQ 候选（共享编码器 + 多任务头）。

纪律
----
- 只使用 ``digital80_multirate`` 生成的独立训练/验证录波；
- 正式 dev 只用于整改评估，不参与梯度与 checkpoint 选择；
- 终验 split / 终验种子命名空间从未使用；
- 不修改 ``src/digital80``、``results/digital80`` 或其它人的基线脚本。

用法示例
--------
    python scripts/train_digital80_multirate.py \
        --device cuda --epochs 30 --tag mh_v1

生成数据（首次运行或 --regenerate）约 10 分钟；训练 30 epoch 在
RTX 3060 上约 15-25 分钟。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import sys
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.classification.digital80_multirate import (  # noqa: E402
    ALL_CLASSES,
    ANALOG_CLASSES,
    ANALOG_CLASS_INDEX,
    CLASS_INDEX,
    DEFAULT_MODEL_KWARGS,
    DIGITAL_CLASSES,
    FAMILY_CLASSES,
    FAMILY_ORDER,
    MODEL_CLASSES,
    TRAIN_RATES,
    TRAIN_SNRS,
    VAL_RATES,
    VAL_SNRS,
    batch_to_model_input,
    build_network,
    build_plan,
    compute_channel_stats,
    decode_hierarchical,
    generate_dataset,
    generator_source_hashes,
    load_dataset,
)

DEFAULT_DATA_DIR = os.path.join(
    PROJECT_ROOT, "results", "digital80_remediation", "dataset")
DEFAULT_MODEL_DIR = os.path.join(
    PROJECT_ROOT, "models", "digital80_remediation_multirate")
DEFAULT_RESULTS_DIR = os.path.join(
    PROJECT_ROOT, "results", "digital80_remediation", "training")

QAM_CLASSES = FAMILY_CLASSES["digital_qam"]
QAM_CLASS_INDICES = [CLASS_INDEX[name] for name in QAM_CLASSES]
PSK_CLASSES = FAMILY_CLASSES["digital_psk"]
PSK_CLASS_INDICES = [CLASS_INDEX[name] for name in PSK_CLASSES]
ASK_CLASSES = FAMILY_CLASSES["digital_ask"]
GMSK_CLASSES = FAMILY_CLASSES["digital_gmsk_oqpsk"]

LOSS_WEIGHTS = {
    "flat": 0.60,
    "root": 0.50,
    "family": 0.80,
    "leaf": 1.00,
    "analog": 0.30,
}


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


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


def sha256_file(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sqrt_inv_weights(labels: np.ndarray, n_classes: int) -> np.ndarray:
    """按 sqrt 逆频率给类别权重，归一化到均值 1。"""
    counts = np.bincount(
        np.asarray(labels, dtype=np.int64), minlength=n_classes
    ).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    w = 1.0 / np.sqrt(counts / counts.sum())
    w = w / w.mean()
    return w.astype(np.float32)


def prepare_datasets(args) -> Dict:
    """生成或加载训练/验证数据集，返回数组与清单摘要。"""
    data_dir = ensure_dir(os.path.abspath(args.data_dir))
    train_npz = os.path.join(data_dir, "train_frames.npz")
    train_manifest = os.path.join(data_dir, "train_manifest.json")
    val_npz = os.path.join(data_dir, "val_frames.npz")
    val_manifest = os.path.join(data_dir, "val_manifest.json")

    need_train = args.regenerate or not (
        os.path.isfile(train_npz) and os.path.isfile(train_manifest))
    need_val = args.regenerate or not (
        os.path.isfile(val_npz) and os.path.isfile(val_manifest))

    # 生成器源文件/计划一旦变化，缓存数据自动重建，避免训练口径漂移。
    def _cache_matches(meta_path: str, split: str) -> bool:
        if not os.path.isfile(meta_path):
            return False
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception:
            return False
        if meta.get("generator_sources") != generator_source_hashes():
            return False
        plan_obj = build_plan(split)
        plan = plan_obj["cells"]
        stored = meta.get("plan", {})
        want = {
            "rates": sorted({float(c["rho"]) for c in plan}),
            "snrs_db": sorted({float(c["snr_db"]) for c in plan}),
            "recordings_per_cell": int(plan_obj["recordings_per_cell"]),
            "recording_index_base": int(
                plan_obj["recording_index_base"]),
            "frame_stride": int(plan_obj["frame_stride"]),
        }
        for key in ("rates", "snrs_db", "recordings_per_cell",
                    "recording_index_base", "frame_stride"):
            if stored.get(key) != want[key]:
                return False
        return True

    if not _cache_matches(train_manifest, "train"):
        need_train = True
    if not _cache_matches(val_manifest, "val"):
        need_val = True

    if need_train:
        print("[data] 生成训练集（独立 condition_id / 录波 index）...",
              flush=True)
        generate_dataset("train", train_npz, train_manifest, verbose=True)
    if need_val:
        print("[data] 生成验证集（速率插值 + 独立录波）...", flush=True)
        generate_dataset("val", val_npz, val_manifest, verbose=True)

    train = load_dataset(train_npz)
    val = load_dataset(val_npz)
    with open(train_manifest, "r", encoding="utf-8") as f:
        train_meta = json.load(f)
    with open(val_manifest, "r", encoding="utf-8") as f:
        val_meta = json.load(f)

    for name, meta, split in (("train", train_meta, "train"),
                              ("val", val_meta, "val")):
        if meta.get("split") != split:
            raise RuntimeError(f"{name} manifest split 不一致")
        if int(meta["total_frames"]) != int(len(train["y13"] if split ==
                                             "train" else val["y13"])):
            raise RuntimeError(f"{name} manifest 帧数不一致")
        if meta.get("failures"):
            raise RuntimeError(f"{name} 数据生成失败: {meta['failures'][:5]}")

    return {
        "train": train,
        "val": val,
        "train_manifest": train_meta,
        "val_manifest": val_meta,
        "train_npz_sha256": sha256_file(train_npz),
        "val_npz_sha256": sha256_file(val_npz),
        "train_manifest_sha256": sha256_file(train_manifest),
        "val_manifest_sha256": sha256_file(val_manifest),
    }


def build_loss_tables() -> Dict:
    """根据预登记类集构造各头的类别权重（实际频率在训练时统计）。"""
    return {
        "family_classes": FAMILY_CLASSES,
        "analog_classes": ANALOG_CLASSES,
        "qam_classes": QAM_CLASSES,
    }


def make_weights(train: Dict) -> Dict[str, np.ndarray]:
    y13 = train["y13"].astype(np.int64)
    root = train["root"].astype(np.int64)
    family = train["family"].astype(np.int64)
    digital = root == 1
    weights = {
        "flat": sqrt_inv_weights(y13, len(MODEL_CLASSES)),
        "root": sqrt_inv_weights(root, 2),
        "family": sqrt_inv_weights(family[digital], len(FAMILY_ORDER)),
        "analog": sqrt_inv_weights(
            train["analog"][root == 0].astype(np.int64), 2),
    }
    for fam_local, fam_name in enumerate(FAMILY_ORDER):
        m = digital & (family == fam_local)
        leaf = train["leaf"][m].astype(np.int64)
        weights[f"leaf_{fam_name}"] = sqrt_inv_weights(
            leaf, len(FAMILY_CLASSES[fam_name]))
    return weights


def evaluate(model, frames: np.ndarray, labels: Dict[str, np.ndarray],
             stats: Dict, device, batch_size: int = 512,
             use_amp: bool = True) -> Dict:
    """在验证/监控集上做完整树解码并返回分层指标。"""
    import torch

    model.eval()
    keys = ("root", "family", "ask", "psk", "qam", "gmsk_oqpsk",
            "analog", "flat")
    chunks: Dict[str, List[np.ndarray]] = {k: [] for k in keys}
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
    logits = {k: np.concatenate(v, axis=0) for k, v in chunks.items()}
    dec = decode_hierarchical(logits)
    y13 = labels["y13"].astype(np.int64)
    root = labels["root"].astype(np.int64)
    family = labels["family"].astype(np.int64)
    leaf = labels["leaf"].astype(np.int64)
    pred = dec["final_pred"].astype(np.int64)
    digital = root == 1
    analog = root == 0

    def acc(mask, pred_arr=pred):
        if not np.any(mask):
            return float("nan")
        return float(np.mean(pred_arr[mask] == y13[mask]))

    # 家族路由正确率（仅数字且 root 正确进入数字）
    fam_mask = digital & (dec["root_pred"] == 1)
    fam_tree = dec["family_pred_tree"]
    fam_expected = np.full(len(y13), -1, dtype=np.int64)
    for i, t in enumerate(y13):
        name = MODEL_CLASSES[int(t)]
        if name in C_FAMILY_OF_CLASS:
            fam_expected[i] = C_FAMILY_TREE_INDEX[
                C_FAMILY_OF_CLASS[name]]
    fam_acc = (float(np.mean(fam_tree[fam_mask] == fam_expected[fam_mask]))
               if np.any(fam_mask) else float("nan"))

    # 叶子正确率：在 root+family 都正确的前提下
    leaf_ok_mask = fam_mask & (fam_tree == fam_expected)
    leaf_acc = (float(np.mean(pred[leaf_ok_mask] == y13[leaf_ok_mask]))
                if np.any(leaf_ok_mask) else float("nan"))

    per_class = {}
    for name in MODEL_CLASSES:
        idx = CLASS_INDEX[name]
        m = y13 == idx
        per_class[name] = {
            "n": int(m.sum()),
            "correct": int(np.sum(pred[m] == idx)),
            "accuracy": float(np.mean(pred[m] == idx)) if np.any(m)
            else float("nan"),
        }

    digital_acc = acc(digital)
    analog_acc = acc(analog)
    overall_acc = acc(np.ones_like(y13, dtype=bool))
    root_acc = float(np.mean(dec["root_pred"] == root))

    # QAM 四阶 IQ 头单独准确率（诊断）
    qam_mask = np.isin(y13, QAM_CLASS_INDICES)
    qam_local_pred = np.argmax(logits["qam"], axis=1)
    qam_true_local = np.asarray(
        [QAM_CLASS_INDICES.index(int(v)) if int(v) in QAM_CLASS_INDICES
         else -1 for v in y13], dtype=np.int64)
    qam_acc = (float(np.mean(qam_local_pred[qam_mask] ==
                             qam_true_local[qam_mask]))
               if np.any(qam_mask) else float("nan"))
    # PSK 三阶 IQ 头单独准确率
    psk_mask = np.isin(y13, PSK_CLASS_INDICES)
    psk_local_pred = np.argmax(logits["psk"], axis=1)
    psk_true_local = np.asarray(
        [PSK_CLASS_INDICES.index(int(v)) if int(v) in PSK_CLASS_INDICES
         else -1 for v in y13], dtype=np.int64)
    psk_acc = (float(np.mean(psk_local_pred[psk_mask] ==
                             psk_true_local[psk_mask]))
               if np.any(psk_mask) else float("nan"))

    selection_score = digital_acc + 0.20 * analog_acc
    return {
        "n": int(n),
        "overall_accuracy": overall_acc,
        "digital_exact_accuracy": digital_acc,
        "analog_exact_accuracy": analog_acc,
        "root_accuracy": root_acc,
        "family_accuracy_given_digital": fam_acc,
        "leaf_accuracy_given_correct_family": leaf_acc,
        "qam_iq_accuracy": qam_acc,
        "psk_iq_accuracy": psk_acc,
        "selection_score": float(selection_score),
        "per_class": per_class,
        "logits": logits,
    }


def training_loop(args, data: Dict) -> Dict:
    import torch
    import torch.nn.functional as F

    device = torch.device(args.device)
    use_amp = bool(args.amp and device.type == "cuda")
    train = data["train"]
    val = data["val"]
    frames = train["frames"]
    y13 = train["y13"].astype(np.int64)
    root = train["root"].astype(np.int64)
    family = train["family"].astype(np.int64)
    leaf = train["leaf"].astype(np.int64)
    analog = train["analog"].astype(np.int64)

    stats = compute_channel_stats(frames, max_frames=args.stats_frames,
                                  seed=args.seed)
    weights_np = make_weights(train)
    weights = {k: torch.from_numpy(v).to(device)
               for k, v in weights_np.items()}

    model_kwargs = dict(DEFAULT_MODEL_KWARGS)
    model = build_network(model_kwargs).to(device)
    n_params = int(sum(p.numel() for p in model.parameters()))
    print(f"[model] 参数量 {n_params / 1e6:.3f} M", flush=True)

    init_ckpt = None
    if args.init_checkpoint:
        init_ckpt = torch.load(args.init_checkpoint, map_location="cpu",
                               weights_only=False)
        model.load_state_dict(init_ckpt["model_state"])
        print(f"[model] 从 {args.init_checkpoint} 初始化", flush=True)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    rng = np.random.RandomState(args.seed)

    n = len(frames)
    batches_per_epoch = int(np.ceil(n / args.batch_size))
    print(f"[train] frames={n} batches/epoch={batches_per_epoch} "
          f"epochs={args.epochs} batch={args.batch_size} "
          f"device={device} amp={use_amp}", flush=True)

    best = {"score": -1.0, "epoch": -1, "metrics": None, "state": None}
    history: List[Dict] = []
    t_start = time.time()
    patience_bad = 0

    ensure_dir(args.model_dir)
    config_path = os.path.join(args.model_dir,
                               "digital80_candidate_config.json")
    train_config_dict = {
        "tag": args.tag,
        "seed": int(args.seed),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "eval_batch_size": int(args.eval_batch_size),
        "lr": float(args.lr),
        "min_lr": float(args.min_lr),
        "weight_decay": float(args.weight_decay),
        "label_smoothing": float(args.label_smoothing),
        "grad_clip": float(args.grad_clip),
        "warmup_epochs": float(args.warmup_epochs),
        "patience": int(args.patience),
        "amp": bool(args.amp),
        "device": str(args.device),
        "loss_weights": dict(LOSS_WEIGHTS),
        "selection_score": "digital_exact + 0.20*analog_exact",
        "train_rates": [float(v) for v in TRAIN_RATES],
        "train_snrs_db": [float(v) for v in TRAIN_SNRS],
        "val_rates": [float(v) for v in VAL_RATES],
        "val_snrs_db": [float(v) for v in VAL_SNRS],
    }
    dataset_info = {
        "train_npz_sha256": data["train_npz_sha256"],
        "val_npz_sha256": data["val_npz_sha256"],
        "train_manifest_sha256": data["train_manifest_sha256"],
        "val_manifest_sha256": data["val_manifest_sha256"],
        "train_frames": int(len(train["y13"])),
        "val_frames": int(len(val["y13"])),
        "train_recordings": int(
            data["train_manifest"]["total_recordings"]),
        "val_recordings": int(
            data["val_manifest"]["total_recordings"]),
        "train_rates": [float(v) for v in TRAIN_RATES],
        "val_rates": [float(v) for v in VAL_RATES],
        "train_snrs_db": [float(v) for v in TRAIN_SNRS],
        "val_snrs_db": [float(v) for v in VAL_SNRS],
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

    def write_snapshot(metrics, epoch, state, history_rows):
        """把当前最佳写成完整可加载的 checkpoint + 候选配置。

        每个改善 epoch 立即落盘并原子替换，训练中断也不会丢失当前
        最优权重；发布/验收只需该 checkpoint 与候选配置。
        """
        payload = {
            "format_version": 1,
            "kind": "digital80_multirate",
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
            "best_selection_score": float(metrics["selection_score"]),
            "val_metrics": metrics,
            "class_weights": {k: v.tolist()
                              for k, v in weights_np.items()},
            "num_parameters": n_params,
            "dataset": dataset_info,
            "environment": environment_info,
            "init_checkpoint": args.init_checkpoint,
            "history": history_rows,
        }
        # 每个最佳 epoch 写不可变版本文件，配置原子指向它；外部探针
        # 读取配置后不会遇到同名 checkpoint 被后续 epoch 覆盖的竞态。
        versioned_path = os.path.join(
            args.model_dir, f"digital80_multirate_e{int(epoch):02d}.pt")
        tmp = versioned_path + ".tmp"
        torch.save(payload, tmp)
        os.replace(tmp, versioned_path)
        sha = sha256_file(versioned_path)
        config_json = {
            "format_version": 1,
            "kind": "digital80_multirate",
            "checkpoint_path": os.path.basename(versioned_path),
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
            "best_selection_score": float(
                metrics["selection_score"]),
            "train_config": train_config_dict,
            "dataset": dataset_info,
            "val_metrics": metrics,
            "channel_names": stats["channel_names"],
            "notes": (
                "输入为 1024 点 Q15 往返原始 IQ 帧；逐帧复 RMS 归一化"
                "后构造 I/Q/包络/相邻相位差四通道。QAM 叶子正式运行"
                "时还叠加原 QAM 幅度分支门控。"),
        }
        write_json(config_path, config_json)
        write_json(os.path.join(args.results_dir, "train_status.json"), {
            "schema": "digital80.remediation.train_status.v1",
            "updated_at": now_iso(),
            "best_epoch": int(epoch),
            "best_val_metrics": metrics,
            "checkpoint_path": versioned_path,
            "checkpoint_sha256": sha,
            "config_path": config_path,
            "config_sha256": sha256_file(config_path),
            "history": history_rows,
        })
        return sha, payload, config_json, versioned_path

    def lr_at(epoch_float: float) -> float:
        warmup = max(1.0, float(args.warmup_epochs))
        if epoch_float < warmup:
            return args.lr * (0.1 + 0.9 * epoch_float / warmup)
        p = (epoch_float - warmup) / max(1e-9, args.epochs - warmup)
        p = min(1.0, max(0.0, p))
        return args.lr * (0.5 * (1.0 + np.cos(np.pi * p))) + args.min_lr

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(n)
        run_loss = 0.0
        run_parts = {k: 0.0 for k in
                     ("flat", "root", "family", "leaf", "analog")}
        seen = 0
        lr = lr_at(epoch - 1 + 0.0)
        for g in optimizer.param_groups:
            g["lr"] = lr
        batch_i = 0
        for start in range(0, n, args.batch_size):
            if args.max_batches and batch_i >= args.max_batches:
                break
            idx = order[start:start + args.batch_size]
            x = batch_to_model_input(frames[idx], stats, rng=rng, train=True)
            xb = torch.from_numpy(x).to(device)
            yb = torch.from_numpy(y13[idx]).to(device)
            rb = torch.from_numpy(root[idx]).to(device)
            fb = torch.from_numpy(family[idx]).to(device)
            lb = torch.from_numpy(leaf[idx]).to(device)
            ab = torch.from_numpy(analog[idx]).to(device)
            digital = rb == 1
            analog_m = rb == 0

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                out = model(xb)
                loss_flat = F.cross_entropy(
                    out["flat"], yb, weight=weights["flat"],
                    label_smoothing=args.label_smoothing)
                loss_root = F.cross_entropy(
                    out["root"], rb, weight=weights["root"])
                if bool(digital.any()):
                    loss_family = F.cross_entropy(
                        out["family"][digital], fb[digital],
                        weight=weights["family"])
                else:
                    loss_family = out["family"].sum() * 0.0
                leaf_terms = []
                for fam_local, fam_name in enumerate(FAMILY_ORDER):
                    m = digital & (fb == fam_local)
                    if bool(m.any()):
                        key = {"digital_ask": "ask", "digital_psk": "psk",
                               "digital_qam": "qam",
                               "digital_gmsk_oqpsk": "gmsk_oqpsk"}[fam_name]
                        leaf_terms.append(F.cross_entropy(
                            out[key][m], lb[m],
                            weight=weights[f"leaf_{fam_name}"]))
                if leaf_terms:
                    loss_leaf = sum(leaf_terms) / len(leaf_terms)
                else:
                    loss_leaf = out["flat"].sum() * 0.0
                if bool(analog_m.any()):
                    loss_analog = F.cross_entropy(
                        out["analog"][analog_m], ab[analog_m],
                        weight=weights["analog"])
                else:
                    loss_analog = out["flat"].sum() * 0.0
                loss = (LOSS_WEIGHTS["flat"] * loss_flat
                        + LOSS_WEIGHTS["root"] * loss_root
                        + LOSS_WEIGHTS["family"] * loss_family
                        + LOSS_WEIGHTS["leaf"] * loss_leaf
                        + LOSS_WEIGHTS["analog"] * loss_analog)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(),
                                           args.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            bs = len(idx)
            run_loss += float(loss.detach()) * bs
            run_parts["flat"] += float(loss_flat.detach()) * bs
            run_parts["root"] += float(loss_root.detach()) * bs
            run_parts["family"] += float(loss_family.detach()) * bs
            run_parts["leaf"] += float(loss_leaf.detach()) * bs
            run_parts["analog"] += float(loss_analog.detach()) * bs
            seen += bs
            batch_i += 1
            if batch_i % 100 == 0:
                print(f"  [epoch {epoch}] batch {batch_i}/"
                      f"{batches_per_epoch} loss={run_loss / seen:.4f}",
                      flush=True)
        train_metrics = {"loss": run_loss / max(1, seen),
                         "parts": {k: v / max(1, seen)
                                   for k, v in run_parts.items()}}

        val_metrics = evaluate(
            model, val["frames"], val, stats, device,
            batch_size=args.eval_batch_size, use_amp=use_amp)
        logits = val_metrics.pop("logits")
        elapsed = time.time() - t_start
        row = {
            "epoch": epoch,
            "lr": lr,
            "elapsed_s": elapsed,
            "train_loss": train_metrics["loss"],
            **{f"train_{k}": v for k, v in train_metrics["parts"].items()},
            **{k: v for k, v in val_metrics.items() if k != "per_class"},
        }
        history.append(row)
        print(
            f"[epoch {epoch:02d}] loss={train_metrics['loss']:.4f} "
            f"val_digital={val_metrics['digital_exact_accuracy']:.4f} "
            f"val_analog={val_metrics['analog_exact_accuracy']:.4f} "
            f"val_root={val_metrics['root_accuracy']:.4f} "
            f"val_family={val_metrics['family_accuracy_given_digital']:.4f} "
            f"val_qam_iq={val_metrics['qam_iq_accuracy']:.4f} "
            f"score={val_metrics['selection_score']:.4f} "
            f"({elapsed:.1f}s)", flush=True)

        if val_metrics["selection_score"] > best["score"] + 1e-5:
            best = {
                "score": float(val_metrics["selection_score"]),
                "epoch": int(epoch),
                "metrics": {k: v for k, v in val_metrics.items()},
                "state": {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()},
            }
            sha_now, _, _, ckpt_now = write_snapshot(
                best["metrics"], best["epoch"], best["state"], history)
            print(f"[snapshot] epoch {epoch} -> {ckpt_now} "
                  f"sha256={sha_now[:16]}...", flush=True)
            patience_bad = 0
        else:
            patience_bad += 1
            if patience_bad >= args.patience:
                print(f"[early-stop] epoch {epoch} no improvement "
                      f"for {patience_bad} epochs", flush=True)
                break

    # 用最佳权重重新评估一次，保证报告与保存的 checkpoint 一致
    model.load_state_dict(best["state"])
    best_val = evaluate(model, val["frames"], val, stats, device,
                        batch_size=args.eval_batch_size, use_amp=use_amp)
    best_val.pop("logits", None)

    # 最终最佳权重与完整训练历史一起落盘（checkpoint/配置已可在
    # 每个改善 epoch 独立加载；这里只刷新最终指标与历史）。
    sha, payload, config_json, final_ckpt_path = write_snapshot(
        best_val, best["epoch"], best["state"], history)
    config_sha = sha256_file(config_path)

    summary = {
        "schema": "digital80.remediation.train.v1",
        "created_at": now_iso(),
        "tag": args.tag,
        "checkpoint_path": final_ckpt_path,
        "checkpoint_sha256": sha,
        "config_path": config_path,
        "config_sha256": config_sha,
        "best_epoch": int(best["epoch"]),
        "best_val_metrics": best_val,
        "history": history,
        "dataset": payload["dataset"],
        "num_parameters": n_params,
        "environment": payload["environment"],
    }
    write_json(os.path.join(args.results_dir, "train_summary.json"), summary)
    with open(os.path.join(args.results_dir, "train_history.csv"), "w",
              encoding="utf-8", newline="") as f:
        fieldnames = list(history[0].keys()) if history else []
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in history:
            writer.writerow(row)
    write_json(os.path.join(args.results_dir, "best_val_metrics.json"),
               best_val)
    print(f"[done] checkpoint={final_ckpt_path}", flush=True)
    print(f"[done] sha256={sha}", flush=True)
    print(f"[done] best_epoch={best['epoch']} "
          f"val_digital={best_val['digital_exact_accuracy']:.4f} "
          f"val_analog={best_val['analog_exact_accuracy']:.4f}", flush=True)
    return summary


# 家族名 -> 树内家族孩子索引（用于验证指标）
C_FAMILY_TREE_INDEX = {
    "digital_ask": 0, "digital_psk": 1, "digital_apsk": 2,
    "digital_qam": 3, "digital_gmsk_oqpsk": 4,
}
C_FAMILY_OF_CLASS = {
    "4ASK": "digital_ask", "8ASK": "digital_ask",
    "BPSK": "digital_psk", "QPSK": "digital_psk", "8PSK": "digital_psk",
    "16QAM": "digital_qam", "32QAM": "digital_qam",
    "64QAM": "digital_qam", "128QAM": "digital_qam",
    "GMSK": "digital_gmsk_oqpsk", "OQPSK": "digital_gmsk_oqpsk",
}


def main() -> int:
    ap = argparse.ArgumentParser(
        description="训练 digital80 多速率分层 IQ 候选")
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    ap.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--tag", default="digital80_multirate_v1")
    ap.add_argument("--device", default=("cuda" if _cuda_ok() else "cpu"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--eval-batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--grad-clip", type=float, default=5.0)
    ap.add_argument("--warmup-epochs", type=float, default=2.0)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--stats-frames", type=int, default=20000)
    ap.add_argument("--max-batches", type=int, default=0)
    ap.add_argument("--amp", action="store_true", default=True)
    ap.add_argument("--no-amp", dest="amp", action="store_false")
    ap.add_argument("--regenerate", action="store_true")
    ap.add_argument("--init-checkpoint", default=None)
    ap.add_argument("--smoke", action="store_true",
                    help="小规模冒烟：2 epoch、少量 batch")
    args = ap.parse_args()

    if args.smoke:
        args.epochs = min(args.epochs, 2)
        args.max_batches = args.max_batches or 20
    ensure_dir(os.path.abspath(args.model_dir))
    ensure_dir(os.path.abspath(args.results_dir))

    torch_seed = args.seed
    import torch
    np.random.seed(torch_seed)
    torch.manual_seed(torch_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(torch_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    print("=" * 72, flush=True)
    print("digital80 多速率分层 IQ 候选训练", flush=True)
    print(f"  data_dir={os.path.abspath(args.data_dir)}", flush=True)
    print(f"  model_dir={os.path.abspath(args.model_dir)}", flush=True)
    print(f"  results_dir={os.path.abspath(args.results_dir)}", flush=True)
    print(f"  tag={args.tag} seed={args.seed} device={args.device}",
          flush=True)
    print("=" * 72, flush=True)

    data = prepare_datasets(args)
    summary = training_loop(args, data)
    return 0


def _cuda_ok() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


if __name__ == "__main__":
    raise SystemExit(main())