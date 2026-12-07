# -*- coding: utf-8 -*-
"""冻结 digital80 整改候选目录：补齐 QAM 门控配置、清单与哈希。

本脚本只写 ``models/digital80_remediation_multirate`` 与
``results/digital80_remediation`` 命名空间，不覆盖任何旧模型/旧结果。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from typing import Dict

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.classification.digital80_candidate import (  # noqa: E402
    DEFAULT_QAM_GATE_SOURCE,
    sha256_file,
)
from src.classification.digital80_multirate import (  # noqa: E402
    generator_source_hashes,
)

DEFAULT_MODEL_DIR = os.path.join(
    PROJECT_ROOT, "models", "digital80_remediation_multirate")
DEFAULT_RESULTS_DIR = os.path.join(
    PROJECT_ROOT, "results", "digital80_remediation")


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="冻结 digital80 整改候选模型目录")
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    ap.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--qam-gate-source", default=DEFAULT_QAM_GATE_SOURCE)
    ap.add_argument("--tag", default="digital80_multirate_v1")
    args = ap.parse_args()

    model_dir = os.path.abspath(args.model_dir)
    config_path = os.path.join(model_dir,
                               "digital80_candidate_config.json")
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"候选配置缺失: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    ckpt_path = os.path.join(model_dir, config["checkpoint_path"])
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"候选权重缺失: {ckpt_path}")
    ckpt_sha = sha256_file(ckpt_path)
    if ckpt_sha != str(config["checkpoint_sha256"]).lower():
        raise RuntimeError("checkpoint SHA256 与候选配置不一致")

    # 冻结时复制为不可变版本文件，配置指向它，避免训练继续写同名
    # checkpoint 时外部探针读到“新权重 + 旧 SHA”的竞态。
    final_name = "digital80_multirate_final.pt"
    final_path = os.path.join(model_dir, final_name)
    if os.path.abspath(ckpt_path) != os.path.abspath(final_path):
        shutil.copyfile(ckpt_path, final_path)
    ckpt_sha = sha256_file(final_path)
    config["checkpoint_path"] = final_name
    config["checkpoint_sha256"] = ckpt_sha

    # 复制冻结的 QAM 幅度门控配置（只读源，不修改源目录）。
    if not os.path.isfile(args.qam_gate_source):
        raise FileNotFoundError(
            f"QAM 门控源缺失: {args.qam_gate_source}")
    source_sha = sha256_file(args.qam_gate_source)
    with open(args.qam_gate_source, "r", encoding="utf-8") as f:
        gate = json.load(f)
    gate_out = dict(gate)
    gate_out["source"] = {
        "path": os.path.relpath(
            os.path.abspath(args.qam_gate_source), PROJECT_ROOT),
        "sha256": source_sha,
        "note": ("只复制门控阈值/幅度分支配置；不使用旧 QAM IQ "
                 "checkpoint，QAM IQ 判决改由本候选多速率后端给出。"),
    }
    gate_path = os.path.join(model_dir, "qam_gate_config.json")
    tmp = gate_path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(gate_out, f, ensure_ascii=False, indent=2)
    os.replace(tmp, gate_path)
    gate_sha = sha256_file(gate_path)

    config["qam_gate"] = {
        "path": "qam_gate_config.json",
        "sha256": gate_sha,
        "source_path": gate_out["source"]["path"],
        "source_sha256": source_sha,
        "thresholds": gate_out.get("thresholds"),
        "timing_backend": gate_out.get("timing_backend"),
        "amplitude_starts": gate_out.get("amplitude_starts"),
        "class_names": gate_out.get("class_names"),
        "note": ("QAM 星座幅度门控保留；IQ 分支为本候选的多速率 "
                 "QAM 头，不是旧 checkpoint。"),
    }
    config["frozen_at"] = now_iso()
    config["tag"] = args.tag
    config["generator_sources"] = generator_source_hashes()
    write_json(config_path, config)
    config_sha = sha256_file(config_path)

    train_manifest = os.path.join(
        PROJECT_ROOT, "results", "digital80_remediation", "dataset",
        "train_manifest.json")
    val_manifest = os.path.join(
        PROJECT_ROOT, "results", "digital80_remediation", "dataset",
        "val_manifest.json")
    files = []
    for name in sorted(os.listdir(model_dir)):
        path = os.path.join(model_dir, name)
        if os.path.isfile(path):
            files.append({
                "name": name,
                "size_bytes": int(os.path.getsize(path)),
                "sha256": sha256_file(path),
            })
    manifest = {
        "schema": "digital80.remediation.model_manifest.v1",
        "created_at": now_iso(),
        "tag": args.tag,
        "model_dir": model_dir,
        "checkpoint_sha256": ckpt_sha,
        "candidate_config_path": "digital80_candidate_config.json",
        "candidate_config_sha256": config_sha,
        "qam_gate_config_sha256": gate_sha,
        "qam_gate_source_sha256": source_sha,
        "dataset": config.get("dataset"),
        "train_manifest_path": os.path.relpath(train_manifest, PROJECT_ROOT),
        "train_manifest_sha256": (sha256_file(train_manifest)
                                  if os.path.isfile(train_manifest)
                                  else None),
        "val_manifest_path": os.path.relpath(val_manifest, PROJECT_ROOT),
        "val_manifest_sha256": (sha256_file(val_manifest)
                                if os.path.isfile(val_manifest) else None),
        "generator_sources": generator_source_hashes(),
        "files": files,
        "dependencies": {
            "python": "3.11",
            "torch": ">=2.0",
            "numpy": ">=1.24,<2.0",
            "scipy": ">=1.10",
            "note": ("CPU 推理只需 torch/numpy/scipy 与本仓库 src/；"
                     "QAM 幅度分支复用项目既有 qam_amplitude/"
                     "qam_frame_85/qam_capture 模块，因此还需其现有"
                     "依赖（scikit-learn 不参与本候选前向）。"),
        },
        "inference_entry": (
            "from src.classification.digital80_candidate import "
            "load_digital80_candidate; clf=load_digital80_candidate("
            f"model_dir=r'{model_dir}', device='cpu'); "
            "clf.predict_detailed(frames_2x1024)"),
        "reproduce_commands": {
            "train": (
                "python scripts/train_digital80_multirate.py "
                "--device cuda --epochs 24 --patience 6 --tag "
                f"{args.tag}"),
            "freeze": (
                "python scripts/freeze_digital80_candidate.py "
                f"--model-dir {model_dir} --tag {args.tag}"),
            "evaluate_dev": (
                "python scripts/evaluate_digital80_remediation.py "
                "--device cpu"),
            "evaluate_dev_with_cache": (
                "python scripts/evaluate_digital80_remediation.py "
                "--device cpu --use-qam-cache"),
            "consistency": (
                "python scripts/check_digital80_inference_consistency.py "
                "--device cpu"),
            "rml_val_regression": (
                "python scripts/evaluate_digital80_rml_regression.py "
                "--device cpu"),
        },
        "scope_note": (
            "只写 models/digital80_remediation_multirate 与 "
            "results/digital80_remediation；不覆盖旧模型/旧结果，"
            "不构建发布包。"),
    }
    manifest_path = os.path.join(model_dir, "model_manifest.json")
    write_json(manifest_path, manifest)
    # 同步一份到结果目录，便于审阅（不覆盖旧模型/旧结果）。
    results_dir = os.path.abspath(args.results_dir)
    os.makedirs(results_dir, exist_ok=True)
    write_json(os.path.join(results_dir, "model_manifest.json"), manifest)
    print(f"[freeze] model_dir={model_dir}")
    print(f"[freeze] checkpoint_sha256={ckpt_sha}")
    print(f"[freeze] config_sha256={config_sha}")
    print(f"[freeze] qam_gate_sha256={gate_sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())