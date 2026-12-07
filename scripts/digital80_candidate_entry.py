# -*- coding: utf-8 -*-
"""digital80 整改候选的轻量 CPU 推理适配入口。

用途
----
把 ``src.classification.digital80_candidate.load_digital80_candidate``
包装成独立验收脚本可直接使用的对象：

- ``predict(X)`` 与 ``predict_detailed(X)`` 的签名都只接受 ``X``；
- 构造时锁定 ``frontend='raw'`` 或 ``'adaptive'``，之后不可逐次切换；
- 固定 ``device='cpu'``，``cache=False``，禁止逐窗哈希缓存；
- 校验模型目录内 ``checkpoint``、``digital80_candidate_config.json``
  与 ``qam_gate_config.json`` 的存在性及 SHA256；若存在
  ``model_manifest.json``，交叉校验其冻结哈希；
- 不做任何数据生成、评分或终验窗访问。

作为独立验收脚本的 custom entry 使用
------------------------------------
    python scripts/accept_digital80.py --stage precheck \
        --output-dir results/digital80_acceptance \
        --model-path models/digital80_remediation_multirate/\
digital80_multirate.pt \
        --entry custom \
        --entry-module scripts/digital80_candidate_entry.py \
        --entry-factory build_entry \
        --device cpu --frontend raw

``build_entry`` 工厂接受 ``device/frontend/use_cache/cache`` 关键字；
``use_cache/cache=True`` 会被拒绝，确保验收始终无缓存。

单独检查（不生成 IQ、不评分）
-----------------------------
    python scripts/digital80_candidate_entry.py \
        --model-dir models/digital80_remediation_multirate \
        --device cpu --frontend raw --check \
        --out results/digital80_acceptance/candidate_entry_raw.json

前端选择记录位置
----------------
- 本入口 ``describe()`` 输出 ``frontend`` / ``device`` /
  ``cache_enabled`` / checkpoint 与 QAM 门控 SHA；
- 独立验收脚本的 ``precheck.json`` 在 ``model_check.loader`` 与
  ``model_check.frontend`` 记录实际选择；
- ``freeze_candidate.json`` 与 ``freeze_manifest.json`` 的
  ``selected_model`` / ``selected_artifacts.model`` 记录冻结值。
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import sys
from typing import Dict, Optional

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

CANDIDATE_CONFIG_NAME = "digital80_candidate_config.json"
CANDIDATE_MANIFEST_NAME = "model_manifest.json"
QAM_GATE_NAME = "qam_gate_config.json"
FRAME_LEN = 1024


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _load_json(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: str, obj: Dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


class Digital80CandidateEntry:
    """CPU 推理适配器；构造后前端/设备/缓存策略固定。"""

    def __init__(
        self,
        model_dir: str,
        *,
        model_path: Optional[str] = None,
        frontend: str = "raw",
        device: str = "cpu",
        expected_checkpoint_sha256: Optional[str] = None,
        expected_qam_gate_sha256: Optional[str] = None,
        expected_config_sha256: Optional[str] = None,
        require_manifest: bool = False,
    ):
        if str(device).lower() != "cpu":
            raise ValueError(
                "独立验收适配入口固定 device='cpu'，"
                f"实际 {device!r}")
        if str(frontend) not in ("raw", "adaptive"):
            raise ValueError(
                f"frontend 必须是 raw/adaptive，实际 {frontend!r}")
        self.model_dir = os.path.abspath(model_dir)
        self.frontend = str(frontend)
        self.device = "cpu"
        self.cache_enabled = False
        self.config_path = os.path.join(
            self.model_dir, CANDIDATE_CONFIG_NAME)
        if not os.path.isfile(self.config_path):
            raise FileNotFoundError(
                f"候选配置缺失: {self.config_path}")
        self.config = _load_json(self.config_path)
        self.config_sha256 = sha256_file(self.config_path)

        checkpoint_name = str(self.config.get("checkpoint_path", ""))
        if not checkpoint_name:
            raise ValueError("候选配置缺少 checkpoint_path")
        self.checkpoint_path = os.path.abspath(
            os.path.join(self.model_dir, checkpoint_name))
        if os.path.dirname(self.checkpoint_path) != self.model_dir:
            raise RuntimeError(
                "checkpoint 必须与候选配置同目录，拒绝越界路径: "
                f"{self.checkpoint_path}")
        if not os.path.isfile(self.checkpoint_path):
            raise FileNotFoundError(
                f"候选 checkpoint 缺失: {self.checkpoint_path}")
        if (model_path and os.path.isfile(model_path)
                and os.path.abspath(model_path) != self.checkpoint_path):
            raise RuntimeError(
                "传入的 model_path 不是候选配置声明的 checkpoint："
                f"{os.path.abspath(model_path)} != {self.checkpoint_path}")
        self.checkpoint_sha256 = sha256_file(self.checkpoint_path)
        expected_ckpt = str(
            self.config.get("checkpoint_sha256", "")).lower()
        if expected_ckpt and self.checkpoint_sha256 != expected_ckpt:
            raise RuntimeError(
                "候选 checkpoint SHA256 与配置不一致: "
                f"{self.checkpoint_sha256} != {expected_ckpt}")

        # 严格要求 QAM 门控与候选同目录；不接受旧模型目录回退。
        self.qam_gate_path = os.path.join(
            self.model_dir, QAM_GATE_NAME)
        if not os.path.isfile(self.qam_gate_path):
            raise FileNotFoundError(
                "候选目录缺少同目录 QAM 门控配置 "
                f"{QAM_GATE_NAME}: {self.qam_gate_path}；请先运行 "
                "scripts/freeze_digital80_candidate.py")
        self.qam_gate_sha256 = sha256_file(self.qam_gate_path)
        gate_cfg = self.config.get("qam_gate") or {}
        if gate_cfg.get("sha256"):
            if str(gate_cfg["sha256"]).lower() != self.qam_gate_sha256:
                raise RuntimeError(
                    "QAM 门控 SHA256 与候选配置不一致: "
                    f"{self.qam_gate_sha256} != {gate_cfg['sha256']}")
        if gate_cfg.get("path") and os.path.basename(
                str(gate_cfg["path"])) != QAM_GATE_NAME:
            raise RuntimeError(
                "候选配置 qam_gate.path 不是同目录 "
                f"{QAM_GATE_NAME}: {gate_cfg['path']}")

        # 若存在候选冻结清单，交叉校验其哈希。
        self.manifest_path = os.path.join(
            self.model_dir, CANDIDATE_MANIFEST_NAME)
        self.manifest = None
        if os.path.isfile(self.manifest_path):
            self.manifest = _load_json(self.manifest_path)
            self.manifest_sha256 = sha256_file(self.manifest_path)
            checks = {
                "checkpoint_sha256": self.checkpoint_sha256,
                "candidate_config_sha256": self.config_sha256,
                "qam_gate_config_sha256": self.qam_gate_sha256,
            }
            for key, actual in checks.items():
                expected = self.manifest.get(key)
                if expected and str(expected).lower() != actual:
                    raise RuntimeError(
                        f"model_manifest.json 的 {key} 不一致: "
                        f"{actual} != {expected}")
            files = {
                str(item.get("name")): str(item.get("sha256"))
                for item in (self.manifest.get("files") or [])
                if isinstance(item, dict)
            }
            for name, expected in files.items():
                path = os.path.join(self.model_dir, name)
                if not os.path.isfile(path):
                    raise FileNotFoundError(
                        f"model_manifest 列出的文件缺失: {path}")
                actual = sha256_file(path)
                if actual != expected:
                    raise RuntimeError(
                        f"model_manifest 文件哈希不一致: {name}")
        else:
            self.manifest_sha256 = None
            if require_manifest:
                raise FileNotFoundError(
                    f"要求候选冻结清单但缺失: {self.manifest_path}")

        for label, expected, actual in (
                ("checkpoint", expected_checkpoint_sha256,
                 self.checkpoint_sha256),
                ("qam_gate", expected_qam_gate_sha256,
                 self.qam_gate_sha256),
                ("candidate_config", expected_config_sha256,
                 self.config_sha256)):
            if expected and str(expected).lower() != actual:
                raise RuntimeError(
                    f"预登记 {label} SHA256 不一致: "
                    f"{actual} != {expected}")

        # 延迟导入候选运行时；此处只加载权重，不生成任何数据。
        from src.classification.digital80_candidate import (
            load_digital80_candidate,
        )
        self._clf = load_digital80_candidate(
            model_dir=self.model_dir, device="cpu",
            frontend=self.frontend, qam_gate_cache=None, cache=False)
        if str(getattr(self._clf, "device", "")) != "cpu":
            raise RuntimeError(
                f"候选运行时设备不是 cpu: {self._clf.device}")
        if bool(getattr(self._clf, "cache_enabled", True)):
            raise RuntimeError("候选运行时缓存必须关闭")
        if str(getattr(self._clf, "frontend", "")) != self.frontend:
            raise RuntimeError(
                "候选运行时前端与构造选择不一致: "
                f"{self._clf.frontend} != {self.frontend}")
        if getattr(self._clf, "qam_gate_sha256", None) != (
                self.qam_gate_sha256):
            raise RuntimeError("候选运行时 QAM 门控哈希不一致")
        if getattr(self._clf, "checkpoint_sha256", None) != (
                self.checkpoint_sha256):
            raise RuntimeError("候选运行时 checkpoint 哈希不一致")
        self.modulation_types = list(
            getattr(self._clf, "class_order", []))

    # 只接受 X；前端在构造时锁定，禁止逐次切换。
    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self._clf.predict(X), dtype=np.int64)

    def predict_detailed(self, X: np.ndarray) -> Dict:
        return self._clf.predict_detailed(X)

    def describe(self) -> Dict:
        return {
            "kind": "digital80_candidate_cpu_entry",
            "model_dir": self.model_dir,
            "config_path": self.config_path,
            "config_sha256": self.config_sha256,
            "checkpoint_path": self.checkpoint_path,
            "checkpoint_sha256": self.checkpoint_sha256,
            "qam_gate_path": self.qam_gate_path,
            "qam_gate_sha256": self.qam_gate_sha256,
            "manifest_path": (self.manifest_path
                              if os.path.isfile(self.manifest_path)
                              else None),
            "manifest_sha256": self.manifest_sha256,
            "manifest_present": bool(self.manifest is not None),
            "frontend": self.frontend,
            "device": self.device,
            "cache_enabled": False,
            "modulation_types": self.modulation_types,
            "predict_signature": str(inspect.signature(self.predict)),
            "predict_detailed_signature": str(
                inspect.signature(self.predict_detailed)),
            "predict_params": list(
                inspect.signature(self.predict).parameters),
            "predict_detailed_params": list(
                inspect.signature(self.predict_detailed).parameters),
            "frame_len": FRAME_LEN,
            "input": (
                "float32 (n,2,1024) Q15 frame / 32768; raw or locked "
                "adaptive frontend selected at construction"),
            "frontend_record_locations": [
                "precheck.json:model_check.loader.frontend",
                "precheck.json:model_check.frontend",
                "freeze_candidate.json:selected_model.frontend",
                "freeze_manifest.json:selected_artifacts.model.frontend",
            ],
            "model_description": self._clf.model_description(),
        }


def build_entry(
    model_path: Optional[str] = None,
    model_dir: Optional[str] = None,
    *,
    device: str = "cpu",
    frontend: str = "raw",
    use_cache: bool = False,
    cache: bool = False,
    expected_checkpoint_sha256: Optional[str] = None,
    expected_qam_gate_sha256: Optional[str] = None,
    expected_config_sha256: Optional[str] = None,
    require_manifest: bool = False,
    **kwargs,
) -> Digital80CandidateEntry:
    """验收脚本 custom entry 工厂；拒绝缓存，固定 CPU。"""
    if use_cache or cache:
        raise ValueError("独立验收禁止启用 QAM/逐窗缓存")
    if str(device).lower() != "cpu":
        raise ValueError("独立验收固定 CPU 推理")
    if model_dir is None:
        if model_path and os.path.isdir(model_path):
            model_dir = model_path
        elif model_path:
            model_dir = os.path.dirname(os.path.abspath(model_path))
        else:
            raise ValueError("build_entry 需要 model_dir 或 model_path")
    return Digital80CandidateEntry(
        os.path.abspath(model_dir), model_path=model_path,
        frontend=frontend, device=device,
        expected_checkpoint_sha256=expected_checkpoint_sha256,
        expected_qam_gate_sha256=expected_qam_gate_sha256,
        expected_config_sha256=expected_config_sha256,
        require_manifest=require_manifest)


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=("digital80 候选 CPU 推理适配入口；只加载与校验，"
                     "不生成/评分任何正式窗"))
    ap.add_argument("--model-dir", default=os.path.join(
        PROJECT_ROOT, "models", "digital80_remediation_multirate"))
    ap.add_argument("--model-path", default=None,
                    help="可选 checkpoint 路径；必须与配置一致")
    ap.add_argument("--frontend", choices=["raw", "adaptive"],
                    default="raw")
    ap.add_argument("--device", choices=["cpu"], default="cpu")
    ap.add_argument("--expected-checkpoint-sha256", default=None)
    ap.add_argument("--expected-qam-gate-sha256", default=None)
    ap.add_argument("--expected-config-sha256", default=None)
    ap.add_argument("--require-manifest", action="store_true")
    ap.add_argument("--check", action="store_true",
                    help="加载并输出 describe()；不生成 IQ")
    ap.add_argument("--out", default=None,
                    help="可选 describe() JSON 输出路径")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    try:
        entry = Digital80CandidateEntry(
            os.path.abspath(args.model_dir),
            model_path=args.model_path,
            frontend=args.frontend, device=args.device,
            expected_checkpoint_sha256=args.expected_checkpoint_sha256,
            expected_qam_gate_sha256=args.expected_qam_gate_sha256,
            expected_config_sha256=args.expected_config_sha256,
            require_manifest=args.require_manifest)
    except Exception as exc:
        print(f"[candidate-entry] 失败: {type(exc).__name__}: {exc}",
              file=sys.stderr)
        return 2
    desc = entry.describe()
    if args.out:
        _write_json(os.path.abspath(args.out), desc)
    print(json.dumps(desc, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())