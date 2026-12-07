# -*- coding: utf-8 -*-
"""冻结双域混训候选目录：models/digital_dual_domain。

组成（与现有 build_entry / 冻结运行时完全一致）：
- ``digital_dual_domain_final.pt``：选定的双域最佳 checkpoint；
- ``digital80_candidate_config.json``：绑定 checkpoint/norm_stats/
  门控哈希的候选配置；
- ``qam_gate_config.json``：字节级复制冻结门控配置（859b9bd0…），
  保持原样；
- ``model_manifest.json``：沿用现有 manifest 规则（目录内文件哈希
  清单、依赖、复跑命令、数据划分）。

旧运行时与接受脚本保持原字节；本脚本只写
``models/digital_dual_domain`` 与 ``results/digital_dual_domain``。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.classification.digital80_candidate import sha256_file  # noqa: E402
from src.classification.digital80_multirate import (  # noqa: E402
    ANALOG_CLASSES, FAMILY_CLASSES, FAMILY_ORDER, MODEL_CLASSES,
    generator_source_hashes,
)

DEFAULT_MODEL_DIR = os.path.join(
    PROJECT_ROOT, "models", "digital_dual_domain")
DEFAULT_RESULTS_DIR = os.path.join(
    PROJECT_ROOT, "results", "digital_dual_domain")
GATE_SRC = os.path.join(
    PROJECT_ROOT, "models", "digital80_remediation_multirate",
    "qam_gate_config.json")
GATE_SHA = (
    "859b9bd067475fd4f00f5ebd291831e278dc42b13f044e2dedd78da70e48ecd7")

FINAL_CKPT_NAME = "digital_dual_domain_final.pt"


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(
        timespec="seconds")


def write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def main() -> int:
    ap = argparse.ArgumentParser(description="冻结双域候选目录")
    ap.add_argument("--checkpoint", default=None,
                    help="选定的 epoch 快照 .pt；缺省读 train_status.json")
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    ap.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--train-status", default=None,
                    help="train_status.json 路径（默认取 --results-dir/"
                         "v1/train_status.json 再回退 results-dir 根）")
    ap.add_argument("--tag", default="dual_domain_v1")
    args = ap.parse_args()

    model_dir = os.path.abspath(args.model_dir)
    results_dir = os.path.abspath(args.results_dir)
    os.makedirs(model_dir, exist_ok=True)

    status_path = args.train_status
    if status_path is None:
        for cand in (os.path.join(results_dir, "v1", "train_status.json"),
                     os.path.join(results_dir, "train_status.json")):
            if os.path.isfile(cand):
                status_path = cand
                break
    ckpt_src = args.checkpoint
    if ckpt_src is None:
        if not status_path or not os.path.isfile(status_path):
            raise RuntimeError("缺少 train_status.json，且未指定 "
                               "--checkpoint")
        with open(status_path, "r", encoding="utf-8") as f:
            status = json.load(f)
        ckpt_src = status["checkpoint_path"]
    ckpt_src = os.path.abspath(ckpt_src)
    if not os.path.isfile(ckpt_src):
        raise FileNotFoundError(ckpt_src)
    if not ckpt_src.startswith(os.path.abspath(DEFAULT_MODEL_DIR) +
                               os.sep):
        raise RuntimeError("checkpoint 必须来自本候选 "
                           "models/digital_dual_domain 命名空间")

    # 门控必须字节级保持原样
    if sha256_file(GATE_SRC) != GATE_SHA:
        raise RuntimeError("QAM 门控源文件哈希不符 859b9bd0…")

    import torch
    payload = torch.load(ckpt_src, map_location="cpu", weights_only=False)
    if list(payload.get("class_order", [])) != MODEL_CLASSES:
        raise RuntimeError("checkpoint 类序不一致")

    final_path = os.path.join(model_dir, FINAL_CKPT_NAME)
    tmp = final_path + ".tmp"
    shutil.copyfile(ckpt_src, tmp)
    os.replace(tmp, final_path)
    ckpt_sha = sha256_file(final_path)

    gate_path = os.path.join(model_dir, "qam_gate_config.json")
    tmp = gate_path + ".tmp"
    shutil.copyfile(GATE_SRC, tmp)
    os.replace(tmp, gate_path)
    gate_sha = sha256_file(gate_path)
    if gate_sha != GATE_SHA:
        raise RuntimeError("复制后的门控哈希不一致")
    with open(gate_path, "r", encoding="utf-8") as f:
        gate = json.load(f)

    dataset_info = payload.get("dataset", {})
    train_config = payload.get("train_config", {})
    config = {
        "format_version": 1,
        "kind": "digital80_multirate",
        "variant": "dual_domain",
        "checkpoint_path": FINAL_CKPT_NAME,
        "checkpoint_sha256": ckpt_sha,
        "model_kwargs": payload["model_kwargs"],
        "norm_stats": payload["norm_stats"],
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
        "best_epoch": int(payload.get("best_epoch", -1)),
        "best_dual_score": float(payload.get("best_dual_score", -1.0)),
        "train_config": train_config,
        "dataset": dataset_info,
        "rml_val_metrics": payload.get("rml_val_metrics"),
        "rml_val_metrics_q15": payload.get("rml_val_metrics_q15"),
        "multirate_val_metrics": payload.get("multirate_val_metrics"),
        "channel_names": payload["norm_stats"]["channel_names"],
        "qam_gate": {
            "path": "qam_gate_config.json",
            "sha256": gate_sha,
            "source_path": os.path.relpath(GATE_SRC, PROJECT_ROOT),
            "source_sha256": GATE_SHA,
            "thresholds": gate.get("thresholds"),
            "timing_backend": gate.get("timing_backend"),
            "amplitude_starts": gate.get("amplitude_starts"),
            "class_names": gate.get("class_names"),
            "note": ("QAM 星座幅度门控保持 859b9bd0… 原字节；IQ 分支为"
                     "本双域候选的 QAM 头。"),
        },
        "frozen_at": now_iso(),
        "tag": args.tag,
        "generator_sources": generator_source_hashes(),
        "notes": ("双域候选：同一共享分层 IQ 网络同时面向 RadioML "
                  "2018 与多速率合成域；RML 输入为原始 Float32 帧"
                  "（Q15 正比衰减对照另行报告），合成输入为 Q15 往返"
                  "帧；逐帧复 RMS 归一化后构造 I/Q/包络/相位差 4 通道"
                  "；推理固定 CPU 可运行、无窗口缓存。"),
    }
    config_path = os.path.join(model_dir, "digital80_candidate_config.json")
    write_json(config_path, config)
    config_sha = sha256_file(config_path)

    files = []
    for name in sorted(os.listdir(model_dir)):
        path = os.path.join(model_dir, name)
        if os.path.isfile(path) and name != "model_manifest.json":
            files.append({
                "name": name,
                "size_bytes": int(os.path.getsize(path)),
                "sha256": sha256_file(path),
            })
    manifest = {
        "schema": "digital_dual_domain.model_manifest.v1",
        "created_at": now_iso(),
        "tag": args.tag,
        "model_dir": model_dir,
        "checkpoint_sha256": ckpt_sha,
        "candidate_config_path": "digital80_candidate_config.json",
        "candidate_config_sha256": config_sha,
        "qam_gate_config_sha256": gate_sha,
        "qam_gate_source_sha256": GATE_SHA,
        "init_checkpoint": dataset_info.get("init_checkpoint"),
        "init_checkpoint_sha256": dataset_info.get(
            "init_checkpoint_sha256"),
        "dataset": dataset_info,
        "train_manifest_path": os.path.relpath(
            os.path.join(PROJECT_ROOT, "results", "digital80_remediation",
                         "dataset", "train_manifest.json"), PROJECT_ROOT),
        "generator_sources": generator_source_hashes(),
        "files": files,
        "dependencies": {
            "python": "3.11",
            "torch": ">=2.0",
            "numpy": ">=1.24,<2.0",
            "scipy": ">=1.10",
            "note": ("CPU 推理只需 torch/numpy/scipy 与本仓库 src/；"
                     "QAM 幅度分支复用项目既有 qam_amplitude/"
                     "qam_hybrid_85 模块。"),
        },
        "inference_entry": (
            "python scripts/digital80_candidate_entry.py "
            f"--model-dir {model_dir} --device cpu --frontend raw "
            "--require-manifest --check  # 或 import build_entry: "
            "scripts/digital80_candidate_entry.py::build_entry("
            f"model_path=r'{final_path}')"),
        "reproduce_commands": {
            "train": (
                "python scripts/train_digital_dual_domain.py --tag "
                "dual_domain_v1 --epochs 14 --lr 4e-4 --min-lr 2e-5 "
                "--warmup-epochs 0 --syn-per-epoch 26000 --rml-per-batch "
                "224 --anchor-weight 2.0 --rml-ce-scale 1.0 --l2sp 0 "
                "--patience-after-pass 3 --margin 0.02 --seed 20261207 "
                "--results-dir results/digital_dual_domain/v1 "
                f"--model-dir {os.path.relpath(model_dir, PROJECT_ROOT)}"),
            "freeze": (
                f"python scripts/freeze_digital_dual_domain.py "
                f"--checkpoint {ckpt_src} --tag {args.tag}"),
            "adapter_check": (
                "python scripts/digital80_candidate_entry.py --model-dir "
                f"{model_dir} --device cpu --frontend raw "
                "--require-manifest --check --out "
                "results/digital_dual_domain/adapter_entry_check.json"),
            "rml_val_gated": (
                "python scripts/evaluate_digital80_rml_regression.py "
                f"--candidate-dir {model_dir} --out-dir "
                "results/digital_dual_domain/rml_val --device cpu "
                "--skip-baseline --skip-adaptive"),
            "dual_entry_eval": (
                "python scripts/evaluate_digital_dual_domain.py "
                f"--model-dir {model_dir} --out-dir "
                "results/digital_dual_domain/entry_eval --device cpu"),
            "dev_grid_gated": (
                "python scripts/evaluate_digital80_remediation.py "
                f"--candidate-dir {model_dir} --out-dir "
                "results/digital_dual_domain/dev_eval --device cpu "
                "--skip-baseline --skip-adaptive --skip-oracle-same-window"
                " --skip-continuous-oracle --also-iq-only"),
            "lowrate_slice_gated": (
                "python scripts/evaluate_digital80_lowrate_slice.py "
                f"--candidate-dir {model_dir} --out-dir "
                "results/digital_dual_domain/slices --device cpu"),
        },
        "scope_note": (
            "只写 models/digital_dual_domain 与 "
            "results/digital_dual_domain；不覆盖旧模型/旧结果，"
            "不构建发布包；RadioML test / 终验向量 / 实采从未读取。"),
    }
    write_json(os.path.join(model_dir, "model_manifest.json"), manifest)
    write_json(os.path.join(results_dir, "model_manifest.json"), manifest)
    print(f"[freeze] model_dir={model_dir}")
    print(f"[freeze] checkpoint_sha256={ckpt_sha}")
    print(f"[freeze] config_sha256={config_sha}")
    print(f"[freeze] qam_gate_sha256={gate_sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
