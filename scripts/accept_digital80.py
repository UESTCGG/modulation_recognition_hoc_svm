# -*- coding: utf-8 -*-
"""digital80 数字分支独立终验入口（只验收，不训练、不改核心文件）。

协议
----
本脚本只负责独立验收，不训练、不调参、不修改 ``src/digital80``、正式
13 类树、分发包或任何模型。它只写 ``results/digital80_acceptance``
（或 ``--output-dir`` 指定的目录）。

正式口径（由基准冻结配置读取并核对）
------------------------------------
- 固定 13 类树，从完整树 root 开始；只把 11 个数字真类计入主分母。
- 终验速率 F1_r018 / F2_r007，各 11 类、12/18/24 dB、每格 4 条独立
  录波、每条原网格 8 个非重叠 1024 点窗；合计 2112 数字窗，每速率
  1056 窗。AM-DSB-WC/FM 每格 2 条录波，共 192 控制窗另计。
- 上游 root 误分到 analog、家族误分、叶误分、拒识/异常均计错，且
  不剔除任何窗。
- 总体准确率必须严格 >80%；2112 窗时最低 correct=1690。
- SNR 口径：``snr_db`` 是每复样点 SNR（原始预登记）；Es/N0 仅作审计
  换算 ``Es/N0 = sample_SNR - 10log10(rho)``，不参与加噪。

输入契约
--------
- 生成器：``src.digital80.generator.generate_recording``，split='final'
  只在 formal 阶段显式传 ``allow_final=True``；precheck/freeze 一律
  ``allow_final=False`` 或 split='dev'，不生成终验 IQ。
- Q15/分帧：``quantize_q15(x, Q15_SCALE)`` 得到 int16，主网格用
  ``build_mode_frames(..., mode_name='grid')``，每个录波恰好 8 个
  1024 点非重叠窗，尾部 0 点丢弃。
- 推理入口：默认
  ``src.classification.radioml2018.load_radioml2018_classifier``；
  送入模型的帧是 ``int16.astype(float32) / 32768.0``，形状
  ``(n, 2, 1024)``。``predict``/``predict_detailed`` 只接收 IQ 帧批，
  不接收标签、SNR、录波 ID、路径或生成参数。
- 可选 ``--entry custom``：候选确实需要独立适配时，由
  ``--entry-module/--entry-factory`` 提供对象；该对象仍必须实现
  ``predict_detailed(X)`` 且只接收 IQ 帧。标准入口仍是默认。
- 固定 ``--device cpu``、``--frontend raw``、禁止缓存；预检会比较
  单窗与 batch 的 ``predict_detailed`` 结果必须一致。

阶段
----
1. ``precheck``（默认，安全）
   - 校验基准冻结配置/终验注册表（未冻结时明确列为 pending）；
   - 校验生成器签名、split 隔离、种子、Q15、8 窗网格；
   - 校验标准 loader、13 类树映射、predict 签名、模型/源码哈希；
   - 无泄漏检查（终验 IQ 未生成、dev/final 条件/速率/种子不重叠、
     训练 split 互斥、候选训练未使用终验速率）；
   - 用现有模型在 dev 条件独立额外种子上跑小样本（仅诊断，不进
     正式分母），并附训练域速率 sanity anchor。
2. ``freeze``（协调者确认候选后）
   - 重新校验上述全部对象，冻结候选模型、基准配置、终验注册表、
     推理入口、源码闭包与候选元数据哈希；
   - 写 ``freeze_manifest.json``；只有显式 ``--confirm-freeze`` 才
     置 ``confirmed=true``，formal 才接受。
3. ``formal``（协调者另行明确启动）
   - 必须同时给出 ``--allow-final``、已确认 freeze manifest，且
     基准配置/终验注册表冻结校验通过；
   - 只生成 F1_r018/F2_r007 终验 IQ，逐窗调用整树入口；
   - 写逐窗 CSV、汇总 JSON、可复现 int16 向量 NPZ（不随零售包发）；
   - ``formal_run.lock`` + ``first_final_record.json`` 保护首次终验
     记录；重跑必须显式 ``--allow-rerun`` 并写入独立子目录。

用法
----
    python scripts/accept_digital80.py --stage precheck
    python scripts/accept_digital80.py --stage freeze --confirm-freeze
    python scripts/accept_digital80.py --stage formal --allow-final \
        --freeze-manifest results/digital80_acceptance/freeze_manifest.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import importlib.util
import inspect
import json
import math
import os
import platform
import shlex
import sys
import time
from collections import Counter, OrderedDict
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.digital80 import config as C  # noqa: E402
from src.digital80 import metrics as M  # noqa: E402
from src.digital80.framing import (  # noqa: E402
    build_mode_frames, quantize_q15,
)
from src.digital80.generator import (  # noqa: E402
    derive_seed, generate_recording,
)
from src.digital80.io import (  # noqa: E402
    canonical_json_sha256, now_iso, sha256_bytes, sha256_file,
    write_csv, write_json,
)

# ============================================================
# 默认路径与契约常量
# ============================================================

DEFAULT_OUTPUT_DIR = os.path.join(
    PROJECT_ROOT, "results", "digital80_acceptance")
DEFAULT_MODEL_PATH = os.path.join(
    PROJECT_ROOT, "models", "hierarchical_2018_13class_qam_hybrid",
    "hierarchical_2018_model.joblib")
DEFAULT_BENCH_CONFIG = os.path.join(
    PROJECT_ROOT, "results", "digital80", "config", "benchmark_config.json")
DEFAULT_FINAL_REGISTRY = os.path.join(
    PROJECT_ROOT, "results", "digital80", "config", "final_registry.json")
DEFAULT_PRECHECK = os.path.join(DEFAULT_OUTPUT_DIR, "precheck.json")
DEFAULT_FREEZE = os.path.join(
    DEFAULT_OUTPUT_DIR, "freeze_manifest.json")
DEFAULT_SPLIT_MANIFEST = os.path.join(
    PROJECT_ROOT, "results", "qam85_iq", "manifest", "split_all13.npz")
DEFAULT_CANDIDATE_RESULTS = os.path.join(
    PROJECT_ROOT, "results", "digital80_remediation")

SCHEMA_PRECHECK = "digital80.acceptance.precheck.v1"
SCHEMA_FREEZE = "digital80.acceptance.freeze_manifest.v1"
SCHEMA_FORMAL = "digital80.acceptance.formal_summary.v1"
SCHEMA_CONTRACT = "digital80.acceptance.contract.v1"
SCHEMA_PREFLIGHT = "digital80.acceptance.preflight_dev.v1"

STRICT_ACCURACY = 0.80
EXPECTED_DIGITAL_WINDOWS = 2112
EXPECTED_CONTROL_WINDOWS = 192
EXPECTED_WINDOWS_PER_RATE = 1056
EXPECTED_DIGITAL_RECORDINGS = 264
EXPECTED_CONTROL_RECORDINGS = 24

FORBIDDEN_PREDICT_ARGS = {
    "label", "labels", "y", "y_true", "target", "snr", "dataset",
    "source", "path", "file", "filename", "row_id", "row_ids",
    "recording_id", "recording_index", "condition", "condition_id",
    "truth", "class_name", "metadata", "meta",
}

FINAL_DATA_EXTENSIONS = {
    ".npz", ".npy", ".csv", ".bin", ".h5", ".hdf5", ".pt", ".pth",
    ".joblib", ".pkl", ".pickle",
}

MODEL_AUX_NAMES = (
    "qam_iq.pt", "gate_config.json", "qam_hybrid_node.json",
    "freeze.json", "qam_training_summary.json",
)

CANDIDATE_PROVENANCE_FILES = (
    "acceptance_reference.json",
    "model_manifest.json",
    "runtime_manifest.json",
    "dataset/train_manifest.json",
    "dataset/val_manifest.json",
)

PREFLIGHT_CONDITIONS = list(C.DEV_CONDITIONS)
PREFLIGHT_SNR_DB = 18.0
PREFLIGHT_RECORDING_INDEX_BASE = 900000
ANCHOR_RHO = 0.10340
ANCHOR_FS_HZ = 6_400_000.0
ANCHOR_SNR_DB = 24.0

# formal 阶段才允许 allow_final=True；由 stage_formal 在全部守卫通过后打开。
_FORMAL_CONTEXT: Dict[str, bool] = {"allowed": False}


# ============================================================
# 基础工具
# ============================================================

def _jsonable(obj):
    """把 numpy / Counter / set / Fraction 转成严格 JSON 可序列化类型。"""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, Counter):
        return {str(k): int(v) for k, v in obj.items()}
    if isinstance(obj, set):
        return sorted(str(v) for v in obj)
    if isinstance(obj, Fraction):
        return f"{obj.numerator}/{obj.denominator}"
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _write_json(path: str, obj) -> None:
    write_json(path, _jsonable(obj))


def _load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _read_sha_file(path: str) -> Optional[str]:
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        text = f.read().strip()
    return text.split()[0] if text else None


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def _canonical_sha(obj) -> str:
    return canonical_json_sha256(_jsonable(obj))


def _deep_equal(a, b) -> bool:
    return _canonical_sha(a) == _canonical_sha(b)


def _resolve_path(path: str) -> str:
    if not path:
        return ""
    if os.path.isabs(path):
        return os.path.abspath(path)
    return os.path.abspath(os.path.join(PROJECT_ROOT, path))


def _now_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _command_line() -> str:
    argv = [os.path.basename(sys.executable)] + sys.argv
    try:
        return shlex.join(argv)
    except AttributeError:  # pragma: no cover - Python < 3.8
        return " ".join(argv)


def _environment() -> Dict:
    pkgs = {}
    for name in ("numpy", "scipy", "sklearn", "joblib", "torch"):
        try:
            mod = importlib.import_module(name)
            pkgs[name] = str(getattr(mod, "__version__", "unknown"))
        except Exception as exc:
            pkgs[name] = f"unavailable: {type(exc).__name__}"
    return {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "cwd": os.getcwd(),
        "packages": pkgs,
    }


def _strict_min_correct(n: int) -> int:
    """严格 >80% 的最少 correct 数；n=2112 时为 1690。"""
    return int(math.floor(STRICT_ACCURACY * int(n))) + 1


def _ensure_not_core_output(path: str) -> None:
    """禁止把验收输出写进基准核心目录 results/digital80。"""
    core = os.path.abspath(
        os.path.join(PROJECT_ROOT, "results", "digital80"))
    out = os.path.abspath(path)
    if out == core or out.startswith(core + os.sep):
        raise RuntimeError(
            "验收输出不得写入基准核心目录 results/digital80；"
            f"实际为 {out}")


def _source_hashes() -> Dict[str, str]:
    """冻结推理路径与数据生成路径的源码闭包哈希（相对路径）。"""
    out: Dict[str, str] = {}
    roots = [
        os.path.join(PROJECT_ROOT, "src"),
        os.path.join(PROJECT_ROOT, "deployment"),
    ]
    for root in roots:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(
                d for d in dirnames if d != "__pycache__")
            for name in sorted(filenames):
                if not name.endswith((".py", ".c", ".h")):
                    continue
                path = os.path.join(dirpath, name)
                rel = os.path.relpath(path, PROJECT_ROOT).replace(os.sep, "/")
                out[rel] = sha256_file(path)
    for pattern_root in (
            os.path.join(PROJECT_ROOT, "scripts"),):
        for name in sorted(os.listdir(pattern_root)):
            if not name.endswith(".py"):
                continue
            if not (name.startswith("digital80")
                    or name.startswith("train_digital80")
                    or name == "accept_digital80.py"):
                continue
            path = os.path.join(pattern_root, name)
            rel = os.path.relpath(path, PROJECT_ROOT).replace(os.sep, "/")
            out[rel] = sha256_file(path)
    for rel in ("requirements.txt",):
        path = os.path.join(PROJECT_ROOT, rel)
        if os.path.isfile(path):
            out[rel] = sha256_file(path)
    return OrderedDict(sorted(out.items()))


def _core_source_hashes(
    source_hashes: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """推理/生成核心闭包：src、deployment、本脚本、requirements。"""
    all_hashes = source_hashes if source_hashes is not None else (
        _source_hashes())
    out = {}
    for rel, sha in all_hashes.items():
        if (rel.startswith("src/") or rel.startswith("deployment/")
                or rel == "scripts/accept_digital80.py"
                or rel == "requirements.txt"):
            out[rel] = sha
    return OrderedDict(sorted(out.items()))


_STANDARD_WARM_MODULES = (
    "src.classification.qam_hybrid_node",
    "src.classification.qam_hybrid_85",
    "src.classification.qam_iq_85",
    "src.classification.qam_amplitude",
    "src.preprocessing.qam_frame_85",
    "src.preprocessing.qam_timing_85",
    "src.preprocessing.qam_capture",
    "src.preprocessing.symbol_sync",
    "src.preprocessing.qam_synthetic_85",
)

# 并行整改候选文件不属于标准 13 类树的推理闭包；除非 custom entry
# 实际导入，否则不进入冻结哈希。
_CANDIDATE_MODULE_FILES = {
    "src/classification/digital80_multirate.py",
    "src/classification/digital80_adaptive.py",
}


def _warm_standard_inference_imports(errors: List[str]) -> Dict:
    """显式导入标准树的 QAM 混合/预处理依赖，保证闭包确定。"""
    loaded = {}
    for name in _STANDARD_WARM_MODULES:
        try:
            importlib.import_module(name)
            loaded[name] = "loaded"
        except Exception as exc:
            loaded[name] = f"{type(exc).__name__}: {exc}"
            errors.append(
                f"标准推理依赖导入失败 {name}: {exc}")
    return loaded


def _runtime_source_hashes(
    *, include_candidate_modules: bool = False,
) -> Dict[str, str]:
    """只哈希真实推理/生成依赖：已导入的 src 模块 + 生成核心 + 本脚本。

    这样并行编辑的 benchmark/训练脚本不会污染 precheck 稳定性；候选
    自定义模块只有在被导入且显式允许时才进入闭包。
    """
    files = set()
    for name, mod in list(sys.modules.items()):
        path = getattr(mod, "__file__", None)
        if not path:
            continue
        path = os.path.abspath(path)
        if not path.startswith(PROJECT_ROOT + os.sep):
            continue
        rel = os.path.relpath(path, PROJECT_ROOT).replace(os.sep, "/")
        if rel.startswith(("src/", "scripts/")):
            if not include_candidate_modules and rel in _CANDIDATE_MODULE_FILES:
                continue
            if rel.endswith(".py") and os.path.isfile(path):
                files.add(rel)
    # 生成器核心显式纳入，避免因懒加载而漏掉。
    for name in os.listdir(os.path.join(PROJECT_ROOT, "src", "digital80")):
        if name.endswith(".py"):
            files.add(f"src/digital80/{name}")
    for rel in ("scripts/accept_digital80.py", "requirements.txt"):
        if os.path.isfile(os.path.join(PROJECT_ROOT, rel)):
            files.add(rel)
    for rel in (
            "deployment/infer_npy.py",
            "deployment/include/radioml2018_api.h",
            "deployment/native/radioml2018_api.c"):
        if os.path.isfile(os.path.join(PROJECT_ROOT, rel)):
            files.add(rel)
    return OrderedDict(
        (rel, sha256_file(os.path.join(PROJECT_ROOT, rel)))
        for rel in sorted(files)
        if os.path.isfile(os.path.join(PROJECT_ROOT, rel)))


def _model_artifact_hashes(model_path: str) -> Dict[str, Dict]:
    model_path = os.path.abspath(model_path)
    model_dir = os.path.dirname(model_path)
    files: Dict[str, Dict] = {}
    if os.path.isdir(model_dir):
        for name in sorted(os.listdir(model_dir)):
            path = os.path.join(model_dir, name)
            if not os.path.isfile(path):
                continue
            files[name] = {
                "path": os.path.abspath(path),
                "size_bytes": int(os.path.getsize(path)),
                "sha256": sha256_file(path),
            }
    return files


def _candidate_metadata_paths(model_path: str, candidate_results: str,
                              extra: Sequence[str]) -> List[str]:
    paths: List[str] = []
    model_dir = os.path.dirname(os.path.abspath(model_path))
    for name in MODEL_AUX_NAMES:
        path = os.path.join(model_dir, name)
        if os.path.isfile(path):
            paths.append(path)
    # 开发评估持续写入状态和评分文件，冻结只绑定训练及推理来源。
    for name in CANDIDATE_PROVENANCE_FILES:
        path = os.path.join(candidate_results, name)
        if os.path.isfile(path):
            paths.append(path)
    for item in extra:
        path = _resolve_path(item)
        if os.path.isfile(path):
            paths.append(path)
        elif os.path.isdir(path):
            for dirpath, dirnames, filenames in os.walk(path):
                dirnames[:] = sorted(
                    d for d in dirnames if d != "__pycache__")
                for name in sorted(filenames):
                    if name.endswith((".json", ".csv", ".txt")):
                        paths.append(os.path.join(dirpath, name))
    out = []
    seen = set()
    for path in paths:
        ap = os.path.abspath(path)
        if ap in seen:
            continue
        seen.add(ap)
        out.append(ap)
    return out


# ============================================================
# 预登记计划与冻结配置核对
# ============================================================

def _expected_plan(split: str) -> Tuple[List[Dict], List[Dict]]:
    """按 config 常量重建预登记的 digital/control 录波计划。"""
    conds = (C.DEV_CONDITIONS if split == "dev" else C.FINAL_CONDITIONS)
    digital: List[Dict] = []
    controls: List[Dict] = []
    for cond in conds:
        for cls in C.DIGITAL_CLASSES:
            for snr in C.SNR_LEVELS_DB:
                for idx in range(C.DIGITAL_RECORDINGS_PER_CELL):
                    digital.append({
                        "recording_id":
                            f"{split}_{cond}_{cls}_{snr:g}_{idx}",
                        "condition_id": cond,
                        "class_name": cls,
                        "snr_db": float(snr),
                        "recording_index": int(idx),
                    })
        for cls in C.CONTROL_CLASSES:
            for snr in C.SNR_LEVELS_DB:
                for idx in range(C.CONTROL_RECORDINGS_PER_CELL):
                    controls.append({
                        "recording_id":
                            f"{split}_{cond}_{cls}_{snr:g}_{idx}",
                        "condition_id": cond,
                        "class_name": cls,
                        "snr_db": float(snr),
                        "recording_index": int(idx),
                    })
    return digital, controls


def _plan_counts(entries: Sequence[Dict]) -> Dict:
    by_cond: Counter = Counter()
    by_class: Counter = Counter()
    by_snr: Counter = Counter()
    by_class_cond: Counter = Counter()
    by_class_snr: Counter = Counter()
    by_class_cond_snr: Counter = Counter()
    for e in entries:
        cond = str(e["condition_id"])
        cls = str(e["class_name"])
        snr = float(e["snr_db"])
        by_cond[cond] += 1
        by_class[cls] += 1
        by_snr[f"{snr:g}"] += 1
        by_class_cond[(cls, cond)] += 1
        by_class_snr[(cls, f"{snr:g}")] += 1
        by_class_cond_snr[(cls, cond, f"{snr:g}")] += 1
    return {
        "n_recordings": int(len(entries)),
        "n_windows": int(len(entries) * C.N_WINDOWS_PER_RECORDING),
        "by_condition": {k: int(v) for k, v in by_cond.items()},
        "by_class": {k: int(v) for k, v in by_class.items()},
        "by_snr": {k: int(v) for k, v in by_snr.items()},
        "by_class_condition": {
            f"{cls}|{cond}": int(v)
            for (cls, cond), v in by_class_cond.items()},
        "by_class_snr": {
            f"{cls}|{snr}": int(v)
            for (cls, snr), v in by_class_snr.items()},
        "by_class_condition_snr": {
            f"{cls}|{cond}|{snr}": int(v)
            for (cls, cond, snr), v in by_class_cond_snr.items()},
    }


def _expected_counts() -> Dict:
    dev_digital, dev_controls = _expected_plan("dev")
    fin_digital, fin_controls = _expected_plan("final")
    return {
        "dev_digital_recordings": len(dev_digital),
        "dev_control_recordings": len(dev_controls),
        "dev_digital_windows":
            len(dev_digital) * C.N_WINDOWS_PER_RECORDING,
        "dev_control_windows":
            len(dev_controls) * C.N_WINDOWS_PER_RECORDING,
        "final_digital_recordings": len(fin_digital),
        "final_control_recordings": len(fin_controls),
        "final_digital_windows":
            len(fin_digital) * C.N_WINDOWS_PER_RECORDING,
        "final_control_windows":
            len(fin_controls) * C.N_WINDOWS_PER_RECORDING,
        "final_digital_windows_per_rate": (
            len(fin_digital) // len(C.FINAL_CONDITIONS)
            * C.N_WINDOWS_PER_RECORDING),
        "final_digital_windows_per_class": (
            len(C.FINAL_CONDITIONS) * len(C.SNR_LEVELS_DB)
            * C.DIGITAL_RECORDINGS_PER_CELL
            * C.N_WINDOWS_PER_RECORDING),
        "final_digital_windows_per_snr": (
            len(C.FINAL_CONDITIONS) * len(C.DIGITAL_CLASSES)
            * C.DIGITAL_RECORDINGS_PER_CELL
            * C.N_WINDOWS_PER_RECORDING),
        "strict_accuracy_gt": STRICT_ACCURACY,
        "final_minimum_correct":
            _strict_min_correct(
                len(fin_digital) * C.N_WINDOWS_PER_RECORDING),
    }


def _validate_plan_entries(
    entries: Sequence[Dict],
    expected_entries: Sequence[Dict],
    label: str,
    errors: List[str],
) -> Dict:
    if len(entries) != len(expected_entries):
        errors.append(
            f"{label} 计划数 {len(entries)} != 预期 {len(expected_entries)}")
    expected = {e["recording_id"]: e for e in expected_entries}
    seen = set()
    missing_keys = set()
    for e in entries:
        for key in ("recording_id", "condition_id", "class_name",
                    "snr_db", "recording_index"):
            if key not in e:
                missing_keys.add(key)
        rid = str(e.get("recording_id", ""))
        if rid in seen:
            errors.append(f"{label} 录波 ID 重复: {rid}")
        seen.add(rid)
        exp = expected.get(rid)
        if exp is None:
            errors.append(f"{label} 出现未登记录波: {rid}")
            continue
        for key in ("condition_id", "class_name"):
            if str(e.get(key)) != str(exp[key]):
                errors.append(
                    f"{label} {rid} 的 {key}={e.get(key)!r} "
                    f"!= 预期 {exp[key]!r}")
        if abs(float(e.get("snr_db", float("nan")))
               - float(exp["snr_db"])) > 1e-9:
            errors.append(f"{label} {rid} 的 snr_db 不一致")
        if int(e.get("recording_index", -1)) != int(exp["recording_index"]):
            errors.append(f"{label} {rid} 的 recording_index 不一致")
    if missing_keys:
        errors.append(f"{label} 计划缺少字段: {sorted(missing_keys)}")
    missing = set(expected) - seen
    if missing:
        errors.append(
            f"{label} 计划缺少 {len(missing)} 条录波，示例 "
            f"{sorted(missing)[:3]}")
    return {
        "n_entries": int(len(entries)),
        "n_expected": int(len(expected_entries)),
        "ids_match": bool(seen == set(expected)),
        "counts": _plan_counts(entries),
        "expected_counts": _plan_counts(expected_entries),
    }


def _check_asset(
    name: str,
    path: str,
    expected_sha: Optional[str],
    errors: List[str],
    warnings: List[str],
) -> Dict:
    path = _resolve_path(path) if path else ""
    out = {
        "name": name,
        "path": path,
        "exists": bool(path and os.path.isfile(path)),
        "expected_sha256": expected_sha,
        "actual_sha256": None,
        "matches": None,
    }
    if not out["exists"]:
        errors.append(f"资产缺失: {name} {path}")
        out["matches"] = False
        return out
    actual = sha256_file(path)
    out["actual_sha256"] = actual
    out["size_bytes"] = int(os.path.getsize(path))
    if expected_sha:
        out["matches"] = bool(actual == expected_sha)
        if not out["matches"]:
            errors.append(
                f"资产 SHA 不一致: {name} {actual} != {expected_sha}")
    else:
        warnings.append(f"资产 {name} 没有预登记 SHA，仅记录实际值")
        out["matches"] = None
    return out


def _check_rate_condition(
    cond_id: str, cond: Dict, expected_split: str,
    errors: List[str],
) -> None:
    try:
        fs = float(cond["fs_hz"])
        rs = float(cond["rs_hz"])
        rho = float(cond["rho"])
    except Exception:
        errors.append(f"{cond_id} 缺少 fs_hz/rs_hz/rho")
        return
    if str(cond.get("split")) != expected_split:
        errors.append(
            f"{cond_id} split={cond.get('split')!r} != {expected_split!r}")
    if fs <= 0.0 or rs <= 0.0 or rho <= 0.0:
        errors.append(f"{cond_id} 时钟参数非正")
        return
    if abs(rs / fs - rho) > 1e-12:
        errors.append(
            f"{cond_id} rho={rho} != rs/fs={rs / fs}")
    expected = {
        "F1_r018": (4_800_000.0, 864_000.0, 0.18),
        "F2_r007": (4_000_000.0, 280_000.0, 0.07),
        "D1_r016": (6_400_000.0, 1_024_000.0, 0.16),
        "D2_r020": (8_000_000.0, 1_600_000.0, 0.20),
        "D3_r024": (9_600_000.0, 2_304_000.0, 0.24),
        "D4_r028": (5_600_000.0, 1_568_000.0, 0.28),
        "D5_r032": (7_680_000.0, 2_457_600.0, 0.32),
    }.get(cond_id)
    if expected is None:
        errors.append(f"未知速率条件 {cond_id}")
        return
    if (abs(fs - expected[0]) > 1e-6
            or abs(rs - expected[1]) > 1e-6
            or abs(rho - expected[2]) > 1e-12):
        errors.append(
            f"{cond_id} 与预登记常量不一致: "
            f"fs={fs}, rs={rs}, rho={rho}")


def check_benchmark_config(
    path: str, selected_model_path: Optional[str] = None,
) -> Tuple[Dict, Optional[Dict]]:
    """读取并核对 benchmark_config.json；未冻结时返回 pending。"""
    path = os.path.abspath(path)
    out: Dict = {
        "path": path,
        "present": bool(os.path.isfile(path)),
        "schema": None,
        "pending": False,
        "pending_reason": "",
        "errors": [],
        "warnings": [],
        "sha256": None,
        "canonical_sha256": None,
        "sha256_file_path": os.path.splitext(path)[0] + ".sha256",
        "sha256_file_value": None,
        "sha256_file_matches": None,
        "assets": {},
        "key_config": {},
        "passed": False,
    }
    if not out["present"]:
        out["pending"] = True
        out["pending_reason"] = (
            "基准冻结配置尚未生成；等待 benchmark worker 完成 "
            "scripts/digital80_build_config.py 并冻结配置。")
        return out, None
    try:
        cfg = _load_json(path)
    except Exception as exc:
        out["errors"].append(f"无法读取配置: {type(exc).__name__}: {exc}")
        return out, None

    out["sha256"] = sha256_file(path)
    out["canonical_sha256"] = _canonical_sha(cfg)
    sha_value = _read_sha_file(out["sha256_file_path"])
    out["sha256_file_value"] = sha_value
    if sha_value is None:
        out["errors"].append(
            f"配置 SHA 旁证文件缺失: {out['sha256_file_path']}")
    else:
        out["sha256_file_matches"] = bool(
            sha_value == out["canonical_sha256"])
        if not out["sha256_file_matches"]:
            out["errors"].append(
                "配置 canonical SHA 与 .sha256 不一致: "
                f"{out['canonical_sha256']} != {sha_value}")

    schema = str(cfg.get("schema", ""))
    out["schema"] = schema
    if schema != "digital80.benchmark_config.v1":
        out["errors"].append(f"未知配置 schema: {schema!r}")

    # ---- 类别与索引 ----
    classes = cfg.get("classes") or {}
    checks = [
        ("classes.digital_classes", classes.get("digital_classes"),
         C.DIGITAL_CLASSES),
        ("classes.control_classes", classes.get("control_classes"),
         C.CONTROL_CLASSES),
        ("classes.model_classes", classes.get("model_classes"),
         C.MODEL_CLASSES),
    ]
    for label, actual, expected in checks:
        if list(actual or []) != list(expected):
            out["errors"].append(
                f"{label} 不一致: {actual!r} != {expected!r}")
    for cls in C.DIGITAL_CLASSES:
        if classes.get("digital_model_indices", {}).get(cls) != (
                C.DIGITAL_MODEL_INDICES[cls]):
            out["errors"].append(
                f"digital_model_indices[{cls}] 不一致")
    for cls in C.CONTROL_CLASSES:
        if classes.get("control_model_indices", {}).get(cls) != (
                C.CONTROL_MODEL_INDICES[cls]):
            out["errors"].append(
                f"control_model_indices[{cls}] 不一致")
    if classes.get("family_of_class") != C.FAMILY_OF_CLASS:
        out["errors"].append("classes.family_of_class 与常量不一致")
    if classes.get("leaf_child_index") != C.LEAF_CHILD_INDEX:
        out["errors"].append("classes.leaf_child_index 与常量不一致")

    # ---- 速率条件 ----
    rate_conditions = cfg.get("rate_conditions") or {}
    for cond_id in C.RATE_CONDITIONS:
        if cond_id not in rate_conditions:
            out["errors"].append(f"rate_conditions 缺少 {cond_id}")
            continue
        _check_rate_condition(
            cond_id, rate_conditions[cond_id],
            str(C.RATE_CONDITIONS[cond_id]["split"]), out["errors"])
    if list(cfg.get("dev_conditions") or []) != list(C.DEV_CONDITIONS):
        out["errors"].append("dev_conditions 与预登记不一致")
    if list(cfg.get("final_conditions") or []) != list(C.FINAL_CONDITIONS):
        out["errors"].append("final_conditions 与预登记不一致")
    if set(cfg.get("final_conditions") or []) & set(
            cfg.get("dev_conditions") or []):
        out["errors"].append("dev/final 条件 ID 有交集")
    dev_rhos = {
        float(rate_conditions[c]["rho"])
        for c in (cfg.get("dev_conditions") or [])
        if c in rate_conditions}
    fin_rhos = {
        float(rate_conditions[c]["rho"])
        for c in (cfg.get("final_conditions") or [])
        if c in rate_conditions}
    if dev_rhos & fin_rhos:
        out["errors"].append("dev/final 归一化速率有交集")
    if fin_rhos != {0.18, 0.07}:
        out["errors"].append(f"final 速率集合异常: {sorted(fin_rhos)}")

    # ---- 录波/ SNR / 生成参数 ----
    rec = cfg.get("recordings") or {}
    expected_rec = {
        "digital_recordings_per_cell":
            C.DIGITAL_RECORDINGS_PER_CELL,
        "control_recordings_per_cell":
            C.CONTROL_RECORDINGS_PER_CELL,
        "n_samples_per_recording": C.N_SAMPLES_PER_RECORDING,
        "n_grid_windows_per_recording": C.N_WINDOWS_PER_RECORDING,
        "frame_len": C.FRAME_LEN,
        "q15_scale": C.Q15_SCALE,
        "final_digital_recordings_registered":
            EXPECTED_DIGITAL_RECORDINGS,
        "final_control_recordings_registered":
            EXPECTED_CONTROL_RECORDINGS,
        "final_digital_grid_windows_registered":
            EXPECTED_DIGITAL_WINDOWS,
    }
    for key, expected in expected_rec.items():
        if key not in rec:
            out["errors"].append(f"recordings 缺少 {key}")
        elif isinstance(expected, float):
            if abs(float(rec[key]) - expected) > 1e-12:
                out["errors"].append(
                    f"recordings.{key}={rec[key]!r} != {expected!r}")
        elif int(rec[key]) != int(expected):
            out["errors"].append(
                f"recordings.{key}={rec[key]!r} != {expected!r}")
    if list(cfg.get("snr_levels_db") or []) != list(C.SNR_LEVELS_DB):
        out["errors"].append("snr_levels_db 与预登记不一致")
    if cfg.get("snr_kind") != C.SNR_KIND:
        out["errors"].append(
            f"snr_kind={cfg.get('snr_kind')!r} != {C.SNR_KIND!r}")
    snr_audit_cfg = cfg.get("snr_conversion_audit_only")
    if isinstance(snr_audit_cfg, dict):
        audit_path = _resolve_path(snr_audit_cfg.get("path", ""))
        audit_expected = snr_audit_cfg.get("sha256")
        if audit_path and os.path.isfile(audit_path):
            audit_actual = sha256_file(audit_path)
            if audit_expected and audit_actual != audit_expected:
                out["errors"].append(
                    "snr_conversion_check.json SHA 不一致")
            try:
                audit_doc = _load_json(audit_path)
                if audit_doc.get("all_passed") is not True:
                    out["errors"].append(
                        "snr_conversion_check.json all_passed 不是 true")
            except Exception as exc:
                out["errors"].append(
                    f"无法读取 snr_conversion_check.json: {exc}")
        else:
            out["warnings"].append(
                "snr_conversion_audit_only 指向的审计文件不存在")
    elif snr_audit_cfg is None:
        out["warnings"].append(
            "配置未记录 snr_conversion_audit_only")
    if cfg.get("impairments") != C.IMPAIRMENTS:
        out["errors"].append("impairments 与预登记不一致")
    if not _deep_equal(cfg.get("generator") or {}, C.GENERATOR):
        out["errors"].append("generator 参数与冻结常量不一致")
    if cfg.get("main_mode") != C.MAIN_MODE:
        out["errors"].append("main_mode 不是 grid")
    modes = cfg.get("modes") or {}
    grid = modes.get("grid") or {}
    if grid.get("kind") != "grid":
        out["errors"].append("modes.grid.kind 不是 grid")
    if bool(grid.get("uses_oracle_rs", True)):
        out["errors"].append("modes.grid.uses_oracle_rs 必须为 False")
    if abs(float(grid.get("resample_multiplier", -1.0)) - 1.0) > 1e-12:
        out["errors"].append("modes.grid.resample_multiplier 必须为 1.0")

    # ---- 种子 ----
    seeds = cfg.get("seeds") or {}
    if int(seeds.get("global_seed", -1)) != C.GLOBAL_SEED:
        out["errors"].append("seeds.global_seed 不一致")
    if seeds.get("dev_seed_namespace") != C.DEV_SEED_NAMESPACE:
        out["errors"].append("seeds.dev_seed_namespace 不一致")
    if seeds.get("final_seed_namespace") != C.FINAL_SEED_NAMESPACE:
        out["errors"].append("seeds.final_seed_namespace 不一致")
    if C.DEV_SEED_NAMESPACE == C.FINAL_SEED_NAMESPACE:
        out["errors"].append("dev/final 种子命名空间相同")

    # ---- 评分口径 ----
    scoring = cfg.get("scoring") or {}
    main_metric = str(scoring.get("main_metric", "")).lower()
    if "root" not in main_metric or "digital" not in main_metric:
        out["errors"].append("scoring.main_metric 未明确 root/digital 口径")
    denominator = str(scoring.get("main_denominator", "")).lower()
    if "every" not in denominator and "all" not in denominator:
        out["errors"].append("scoring.main_denominator 未明确全窗分母")
    rejection = str(scoring.get("rejection_policy", "")).lower()
    if "incorrect" not in rejection:
        out["errors"].append("scoring.rejection_policy 未明确计错")
    controls_policy = str(scoring.get("controls", "")).lower()
    if "separately" not in controls_policy and "separate" not in controls_policy:
        out["errors"].append("scoring.controls 未明确单独计分")

    # ---- 冻结阶段隔离标志 ----
    protocol = cfg.get("protocol") or {}
    for key, expected in (
            ("dev_only_this_phase", True),
            ("final_iq_generated", False),
            ("final_windows_scored", 0),
            ("train_only_rate_evidence", True),
            ("test_rows_read", False),
            ("sealed_holdout_used", False),
            ("real_captures_used", False),
            ("model_or_tree_modified", False),
            ("model_training_performed", False),
            ("packaging_performed", False)):
        if key in protocol and protocol[key] != expected:
            out["errors"].append(
                f"protocol.{key}={protocol[key]!r} != {expected!r}")
        elif key not in protocol:
            out["warnings"].append(f"protocol 未记录 {key}")

    # ---- 资产哈希 ----
    assets = cfg.get("assets") or {}
    asset_specs = [
        ("model", assets.get("model_path"), assets.get("model_sha256")),
        ("checkpoint", assets.get("checkpoint_path"),
         assets.get("checkpoint_sha256")),
        ("gate_config", assets.get("gate_config_path"),
         assets.get("gate_config_sha256")),
        ("node_config", assets.get("node_config_path"),
         assets.get("node_config_sha256")),
        ("split_manifest", assets.get("split_manifest_path"),
         assets.get("split_manifest_sha256")),
    ]
    for name, asset_path, expected_sha in asset_specs:
        if not asset_path:
            out["errors"].append(f"assets.{name}_path 缺失")
            continue
        out["assets"][name] = _check_asset(
            name, asset_path, expected_sha, out["errors"], out["warnings"])
    split_path = assets.get("split_manifest_path")
    if split_path and os.path.isfile(_resolve_path(split_path)):
        try:
            d = np.load(_resolve_path(split_path), allow_pickle=False)
            train_ids = np.asarray(d["train_row_ids"], dtype="<i8")
            actual = sha256_bytes(train_ids.tobytes())
            out["assets"]["train_row_ids"] = {
                "sha256": actual,
                "expected_sha256": assets.get("train_row_ids_sha256"),
                "matches": bool(
                    actual == assets.get("train_row_ids_sha256")),
            }
            if not out["assets"]["train_row_ids"]["matches"]:
                out["errors"].append("train_row_ids SHA 不一致")
        except Exception as exc:
            out["errors"].append(
                f"无法读取 split manifest 的 train_row_ids: {exc}")
    if selected_model_path:
        selected_sha = sha256_file(selected_model_path)
        cfg_model_sha = assets.get("model_sha256")
        out["selected_model_sha256"] = selected_sha
        out["selected_model_matches_config_asset"] = bool(
            cfg_model_sha == selected_sha)
        if cfg_model_sha != selected_sha:
            out["warnings"].append(
                "当前选择模型与 benchmark_config.assets.model_sha256 不同；"
                "冻结时需显式确认这是候选模型。")

    out["key_config"] = {
        "schema": schema,
        "phase": cfg.get("phase"),
        "rate_conditions": rate_conditions,
        "dev_conditions": cfg.get("dev_conditions"),
        "final_conditions": cfg.get("final_conditions"),
        "snr_levels_db": cfg.get("snr_levels_db"),
        "recordings": rec,
        "main_mode": cfg.get("main_mode"),
        "modes": modes,
        "seeds": seeds,
        "scoring": scoring,
        "generator": cfg.get("generator"),
        "protocol": protocol,
        "assets": assets,
    }
    out["passed"] = bool(not out["errors"])
    return out, cfg


def check_final_registry(
    path: str, cfg: Optional[Dict], cfg_check: Optional[Dict],
) -> Tuple[Dict, Optional[Dict]]:
    """读取并核对 final_registry.json（只登记，不生成终验 IQ）。"""
    path = os.path.abspath(path)
    out: Dict = {
        "path": path,
        "present": bool(os.path.isfile(path)),
        "schema": None,
        "pending": False,
        "pending_reason": "",
        "errors": [],
        "warnings": [],
        "sha256": None,
        "canonical_sha256": None,
        "sha256_file_path": os.path.splitext(path)[0] + ".sha256",
        "sha256_file_value": None,
        "sha256_file_matches": None,
        "counts": {},
        "expected_counts": _expected_counts(),
        "plan_summary": {},
        "passed": False,
    }
    if not out["present"]:
        out["pending"] = True
        out["pending_reason"] = (
            "终验注册表尚未生成；等待 benchmark worker 在冻结配置后"
            "写出 final_registry.json。")
        return out, None
    try:
        reg = _load_json(path)
    except Exception as exc:
        out["errors"].append(f"无法读取终验注册表: {exc}")
        return out, None

    out["sha256"] = sha256_file(path)
    out["canonical_sha256"] = _canonical_sha(reg)
    sha_value = _read_sha_file(out["sha256_file_path"])
    out["sha256_file_value"] = sha_value
    if sha_value is None:
        out["errors"].append(
            f"终验注册表 SHA 旁证缺失: {out['sha256_file_path']}")
    else:
        out["sha256_file_matches"] = bool(
            sha_value == out["canonical_sha256"])
        if not out["sha256_file_matches"]:
            out["errors"].append(
                "终验注册表 canonical SHA 与 .sha256 不一致")

    schema = str(reg.get("schema", ""))
    out["schema"] = schema
    if schema != "digital80.final_registry.v1":
        out["errors"].append(f"未知终验注册表 schema: {schema!r}")
    if reg.get("status") != "registered_only_no_iq_generated":
        out["errors"].append(
            f"终验注册表 status={reg.get('status')!r}，"
            "必须为 registered_only_no_iq_generated")
    if cfg_check is not None:
        if reg.get("config_canonical_sha256") != cfg_check.get(
                "canonical_sha256"):
            out["errors"].append(
                "终验注册表绑定的配置 canonical SHA 与当前配置不一致")
    if cfg is not None:
        rate_conditions = cfg.get("rate_conditions") or {}
        if list(reg.get("conditions") or []) != list(
                cfg.get("final_conditions") or []):
            out["errors"].append("终验注册表 conditions 与配置不一致")
        for cond in cfg.get("final_conditions") or []:
            c_def = (reg.get("condition_defs") or {}).get(cond) or {}
            c_cfg = rate_conditions.get(cond) or {}
            for key in ("fs_hz", "rs_hz", "rho"):
                if key not in c_def or key not in c_cfg:
                    out["errors"].append(
                        f"终验条件 {cond} 缺少 {key}")
                elif abs(float(c_def[key]) - float(c_cfg[key])) > 1e-12:
                    out["errors"].append(
                        f"终验条件 {cond}.{key} 与配置不一致")
    if reg.get("seed_namespace") != C.FINAL_SEED_NAMESPACE:
        out["errors"].append("终验注册表 seed_namespace 不是 final 命名空间")

    plan = reg.get("recording_plan") or {}
    entries_digital = list(plan.get("digital") or [])
    entries_controls = list(plan.get("controls") or [])
    expected_digital, expected_controls = _expected_plan("final")
    out["plan_summary"]["digital"] = _validate_plan_entries(
        entries_digital, expected_digital, "final digital", out["errors"])
    out["plan_summary"]["controls"] = _validate_plan_entries(
        entries_controls, expected_controls, "final controls", out["errors"])

    declared = {
        "n_digital_recordings": plan.get("n_digital_recordings"),
        "n_control_recordings": plan.get("n_control_recordings"),
        "n_digital_grid_windows": plan.get("n_digital_grid_windows"),
        "n_control_grid_windows": plan.get("n_control_grid_windows"),
    }
    expected_declared = {
        "n_digital_recordings": EXPECTED_DIGITAL_RECORDINGS,
        "n_control_recordings": EXPECTED_CONTROL_RECORDINGS,
        "n_digital_grid_windows": EXPECTED_DIGITAL_WINDOWS,
        "n_control_grid_windows": EXPECTED_CONTROL_WINDOWS,
    }
    for key, expected in expected_declared.items():
        if declared[key] is None or int(declared[key]) != expected:
            out["errors"].append(
                f"终验注册表 {key}={declared[key]!r} != {expected}")
    out["counts"] = {
        **declared,
        "entries_digital": len(entries_digital),
        "entries_controls": len(entries_controls),
        "computed_digital_windows":
            len(entries_digital) * C.N_WINDOWS_PER_RECORDING,
        "computed_control_windows":
            len(entries_controls) * C.N_WINDOWS_PER_RECORDING,
    }

    isolation = reg.get("isolation") or {}
    for key, expected in (
            ("final_conditions_disjoint_from_dev", True),
            ("final_rates_disjoint_from_dev", True),
            ("seed_namespace_disjoint_from_dev", True),
            ("final_iq_generated", False),
            ("final_windows_scored", 0),
            ("scoring_script_rejects_final_split", True)):
        if isolation.get(key) != expected:
            out["errors"].append(
                f"isolation.{key}={isolation.get(key)!r} != {expected!r}")

    # 终验计划不得混入任何 dev 条件。
    dev_ids = set(C.DEV_CONDITIONS)
    leaked = sorted({
        str(e.get("condition_id"))
        for e in entries_digital + entries_controls
        if str(e.get("condition_id")) in dev_ids})
    if leaked:
        out["errors"].append(f"终验计划混入 dev 条件: {leaked}")

    out["passed"] = bool(not out["errors"])
    return out, reg


# ============================================================
# 生成器 / Q15 / 分帧 / 种子契约
# ============================================================

def _generate_checked(
    *,
    split: str,
    condition_id: str,
    condition: Dict,
    class_name: str,
    snr_db: float,
    recording_index: int,
    allow_final: bool = False,
    generator: Optional[Dict] = None,
) -> Dict:
    """统一生成入口；allow_final=True 只允许在 formal 上下文内。"""
    if allow_final and not _FORMAL_CONTEXT.get("allowed", False):
        raise RuntimeError(
            "allow_final=True 只允许在 formal 阶段、且全部守卫通过后使用；"
            "precheck/freeze 不得生成终验 IQ。")
    return generate_recording(
        split=split, condition_id=condition_id, condition=condition,
        class_name=class_name, snr_db=snr_db,
        recording_index=recording_index, generator=generator,
        allow_final=allow_final)


def _assert_frames_from_int16(
    frames: np.ndarray, int16: np.ndarray, label: str,
    errors: List[str],
) -> Dict:
    """校验 float32 帧与 int16/32768 逐位一致。"""
    frames = np.asarray(frames)
    int16 = np.asarray(int16)
    n = int(frames.shape[0])
    expected_shape = (n, 2, C.FRAME_LEN)
    out = {
        "label": label,
        "frames_shape": list(frames.shape),
        "frames_dtype": str(frames.dtype),
        "int16_shape": list(int16.shape),
        "int16_dtype": str(int16.dtype),
        "shape_ok": bool(frames.shape == expected_shape),
        "dtype_ok": bool(str(frames.dtype) == "float32"
                         and str(int16.dtype) == "int16"),
        "roundtrip_exact": False,
        "int16_in_range": False,
        "max_abs_int16": None,
    }
    if not out["shape_ok"]:
        errors.append(f"{label} 帧形状 {frames.shape} != {expected_shape}")
        return out
    q_i16 = np.rint(
        frames.astype(np.float64) * C.Q15_FULL_SCALE).astype(np.int16)
    out["int16_in_range"] = bool(
        int16.min() >= -32768 and int16.max() <= 32767)
    out["roundtrip_exact"] = bool(np.array_equal(q_i16, int16))
    out["max_abs_int16"] = int(max(
        abs(int(int16.min())), abs(int(int16.max()))))
    if not out["roundtrip_exact"]:
        errors.append(f"{label} 帧与 int16/32768 不能逐位往返")
    if not out["int16_in_range"]:
        errors.append(f"{label} int16 越界")
    # 再用 int16/32768 重建 float32，要求与推理帧逐位一致。
    rebuilt = (int16.astype(np.float32) / np.float32(C.Q15_FULL_SCALE))
    out["rebuilt_float32_exact"] = bool(
        np.array_equal(rebuilt, frames.astype(np.float32)))
    if not out["rebuilt_float32_exact"]:
        errors.append(f"{label} int16 重建帧与推理帧不一致")
    return out


def check_generator_contract(
    *,
    representative_classes: Sequence[str] = (
        "QPSK", "8ASK", "GMSK", "OQPSK"),
) -> Dict:
    """校验生成器签名、split 隔离、种子、Q15 与 8 窗网格。"""
    out: Dict = {
        "snr_kind": C.SNR_KIND,
        "signature": str(inspect.signature(generate_recording)),
        "params": list(inspect.signature(generate_recording).parameters),
        "allow_final_present": False,
        "allow_final_default_false": False,
        "final_split_rejected_without_allow": False,
        "invalid_split_rejected": False,
        "seed_checks": {},
        "seed_namespace_disjoint": None,
        "seed_set_disjoint": None,
        "waveform_checks": [],
        "frame_grid_checks": [],
        "errors": [],
        "warnings": [],
        "passed": False,
    }
    sig = inspect.signature(generate_recording)
    params = sig.parameters
    out["allow_final_present"] = "allow_final" in params
    if not out["allow_final_present"]:
        out["errors"].append(
            "generate_recording 缺少 allow_final 参数；终验隔离无法执行")
        return out
    default = params["allow_final"].default
    out["allow_final_default_false"] = bool(default is False)
    if default is not False:
        out["errors"].append(
            f"allow_final 默认值不是 False: {default!r}")

    cond_id = "D1_r016"
    cond = dict(C.RATE_CONDITIONS[cond_id])
    cond["split"] = "dev"
    extra_idx = PREFLIGHT_RECORDING_INDEX_BASE

    # final 未显式 allow 必须拒绝；该调用在生成前抛错，不产生 IQ。
    try:
        _generate_checked(
            split="final", condition_id="F1_r018",
            condition=dict(C.RATE_CONDITIONS["F1_r018"]),
            class_name="QPSK", snr_db=12.0, recording_index=0,
            allow_final=False)
    except Exception as exc:
        out["final_split_rejected_without_allow"] = True
        out["final_split_rejection"] = (
            f"{type(exc).__name__}: {exc}")
    else:
        out["errors"].append(
            "generate_recording(split='final', allow_final=False) 未拒绝")

    try:
        _generate_checked(
            split="bogus", condition_id=cond_id, condition=cond,
            class_name="QPSK", snr_db=18.0, recording_index=extra_idx)
    except Exception as exc:
        out["invalid_split_rejected"] = True
        out["invalid_split_rejection"] = (
            f"{type(exc).__name__}: {exc}")
    else:
        out["errors"].append("未知 split 未被拒绝")

    # ---- 种子确定性与命名空间 ----
    seed_args = ("D1_r016", "QPSK", 18.0, extra_idx)
    s_dev_a = derive_seed("dev", *seed_args, "symbols")
    s_dev_b = derive_seed("dev", *seed_args, "symbols")
    s_fin = derive_seed("final", *seed_args, "symbols")
    s_other_idx = derive_seed("dev", "D1_r016", "QPSK", 18.0,
                              extra_idx + 1, "symbols")
    s_other_purpose = derive_seed("dev", *seed_args, "impairments")
    out["seed_checks"] = {
        "dev_repeat_equal": bool(s_dev_a == s_dev_b),
        "final_differs_from_dev": bool(s_fin != s_dev_a),
        "index_changes_seed": bool(s_other_idx != s_dev_a),
        "purpose_changes_seed": bool(s_other_purpose != s_dev_a),
        "sample_dev_seed": int(s_dev_a),
        "sample_final_seed": int(s_fin),
    }
    if not all([
            out["seed_checks"]["dev_repeat_equal"],
            out["seed_checks"]["final_differs_from_dev"],
            out["seed_checks"]["index_changes_seed"],
            out["seed_checks"]["purpose_changes_seed"]]):
        out["errors"].append("种子派生检查失败")
    out["seed_namespace_disjoint"] = bool(
        C.DEV_SEED_NAMESPACE != C.FINAL_SEED_NAMESPACE)
    if not out["seed_namespace_disjoint"]:
        out["errors"].append("dev/final 种子命名空间相同")

    dev_plan, _ = _expected_plan("dev")
    fin_plan, _ = _expected_plan("final")
    dev_seeds = set()
    fin_seeds = set()
    for e in dev_plan:
        for purpose in ("symbols", "impairments"):
            dev_seeds.add(derive_seed(
                "dev", e["condition_id"], e["class_name"],
                float(e["snr_db"]), int(e["recording_index"]), purpose))
    for e in fin_plan:
        for purpose in ("symbols", "impairments"):
            fin_seeds.add(derive_seed(
                "final", e["condition_id"], e["class_name"],
                float(e["snr_db"]), int(e["recording_index"]), purpose))
    out["seed_set_disjoint"] = bool(dev_seeds.isdisjoint(fin_seeds))
    out["seed_sets"] = {
        "dev_count": len(dev_seeds), "final_count": len(fin_seeds),
        "intersection": len(dev_seeds & fin_seeds),
    }
    if not out["seed_set_disjoint"]:
        out["errors"].append("dev/final 派生种子集合有交集")

    # ---- 波形 / Q15 / 分帧 ----
    for cls in representative_classes:
        rec = _generate_checked(
            split="dev", condition_id=cond_id, condition=cond,
            class_name=cls, snr_db=24.0, recording_index=extra_idx + 1)
        x = np.asarray(rec["x"])
        quant = quantize_q15(x, C.Q15_SCALE)
        frames = build_mode_frames(
            quant["y"], mode_name="grid", mode_cfg=C.MODES["grid"],
            rho=float(cond["rho"]), source_quant_stats=quant["stats"])
        framed = frames
        f = np.asarray(framed["frames"])
        n_win = int(framed["meta"]["n_windows"])
        check = {
            "class_name": cls,
            "n_samples": int(x.size),
            "finite": bool(np.all(np.isfinite(x))),
            "n_windows": n_win,
            "tail_samples": int(framed["meta"]["tail_samples"]),
            "source_len_samples": int(
                framed["meta"]["source_len_samples"]),
            "resample_multiplier": float(
                framed["windows"][0]["resample_multiplier"]
                if framed["windows"] else -1.0),
            "q15_clip_total": int(quant["stats"]["clip_total"]),
            "q15_quant_snr_db": float(quant["stats"]["quant_snr_db"]),
            "window_hashes_unique": bool(
                len({w["window_sha256"]
                     for w in framed["windows"]}) == n_win),
            "window_ranges_ok": bool(all(
                int(w["window_index"]) == k
                and int(w["mode_start_sample"]) == k * C.FRAME_LEN
                and int(w["mode_end_sample"]) == (k + 1) * C.FRAME_LEN
                and abs(float(w["orig_start_sample"]) - k * C.FRAME_LEN)
                < 1e-9
                and abs(float(w["orig_end_sample"])
                        - (k + 1) * C.FRAME_LEN) < 1e-9
                for k, w in enumerate(framed["windows"]))),
        }
        check["shape_ok"] = bool(f.shape == (
            C.N_WINDOWS_PER_RECORDING, 2, C.FRAME_LEN))
        int16_grid = np.asarray(quant["int16"]).reshape(
            2, C.N_WINDOWS_PER_RECORDING, C.FRAME_LEN).transpose(1, 0, 2)
        check["int16_roundtrip"] = _assert_frames_from_int16(
            f, int16_grid, f"grid/{cls}", out["errors"])
        out["waveform_checks"].append(check)
        out["frame_grid_checks"].append(check["int16_roundtrip"])
        if x.size != C.N_SAMPLES_PER_RECORDING:
            out["errors"].append(f"{cls} 录波长度 {x.size} 异常")
        if not check["finite"]:
            out["errors"].append(f"{cls} 波形含 NaN/Inf")
        if n_win != C.N_WINDOWS_PER_RECORDING:
            out["errors"].append(
                f"{cls} 窗数 {n_win} != {C.N_WINDOWS_PER_RECORDING}")
        if check["tail_samples"] != 0:
            out["errors"].append(
                f"{cls} 原网格尾窗 {check['tail_samples']} 点未为 0")
        if abs(check["resample_multiplier"] - 1.0) > 1e-12:
            out["errors"].append(f"{cls} grid 倍率不是 1.0")
        if not check["shape_ok"]:
            out["errors"].append(f"{cls} frames 形状异常")
        if not check["window_ranges_ok"]:
            out["errors"].append(f"{cls} 窗范围不是连续非重叠 1024 点")
        if not check["window_hashes_unique"]:
            out["errors"].append(f"{cls} 窗哈希重复")
        if check["q15_clip_total"] != 0:
            out["errors"].append(
                f"{cls} Q15 削波 {check['q15_clip_total']}")
        if check["q15_quant_snr_db"] < 60.0:
            out["warnings"].append(
                f"{cls} Q15 量化 SNR 偏低: "
                f"{check['q15_quant_snr_db']:.2f} dB")

    # 复现：同种子二次生成逐位一致。
    rec_a = _generate_checked(
        split="dev", condition_id=cond_id, condition=cond,
        class_name="QPSK", snr_db=18.0, recording_index=extra_idx + 2)
    rec_b = _generate_checked(
        split="dev", condition_id=cond_id, condition=cond,
        class_name="QPSK", snr_db=18.0, recording_index=extra_idx + 2)
    ha = sha256_bytes(np.asarray(rec_a["x"]).tobytes())
    hb = sha256_bytes(np.asarray(rec_b["x"]).tobytes())
    out["repro"] = {
        "waveform_sha256_a": ha, "waveform_sha256_b": hb,
        "identical": bool(ha == hb),
    }
    if ha != hb:
        out["errors"].append("同种子二次生成不一致")

    out["passed"] = bool(not out["errors"])
    return out


# ============================================================
# 无泄漏检查
# ============================================================

def _allowed_config_paths() -> set:
    return {
        os.path.abspath(DEFAULT_BENCH_CONFIG),
        os.path.abspath(os.path.splitext(DEFAULT_BENCH_CONFIG)[0]
                        + ".sha256"),
        os.path.abspath(DEFAULT_FINAL_REGISTRY),
        os.path.abspath(os.path.splitext(DEFAULT_FINAL_REGISTRY)[0]
                        + ".sha256"),
    }


def _scan_final_artifacts(root: str) -> Dict:
    """扫描 results/digital80 中是否已有终验 IQ / 评分数据。"""
    root = os.path.abspath(root)
    allowed = _allowed_config_paths()
    errors: List[str] = []
    warnings: List[str] = []
    matches: List[Dict] = []
    data_hits: List[str] = []
    if not os.path.isdir(root):
        return {
            "root": root, "exists": False, "matches": [],
            "data_hits": [], "errors": [], "warnings": [],
            "passed": True,
        }
    tokens = ("F1_r018", "F2_r007", "final", "F1_", "F2_")
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if d != "__pycache__")
        for name in sorted(filenames):
            path = os.path.abspath(os.path.join(dirpath, name))
            if path in allowed:
                continue
            lower = path.lower()
            if not any(t.lower() in lower for t in tokens):
                continue
            ext = os.path.splitext(name)[1].lower()
            item = {
                "path": path,
                "extension": ext,
                "size_bytes": int(os.path.getsize(path)),
                "is_data_like": bool(ext in FINAL_DATA_EXTENSIONS),
            }
            matches.append(item)
            if item["is_data_like"]:
                data_hits.append(path)
                errors.append(
                    f"发现疑似终验数据工件（正式入口前不得存在）: {path}")
            else:
                warnings.append(
                    f"文件名含 final/F1/F2，需人工确认不是终验数据: {path}")
    return {
        "root": root,
        "exists": True,
        "matches": matches,
        "data_hits": data_hits,
        "errors": errors,
        "warnings": warnings,
        "passed": bool(not data_hits),
    }


def _split_manifest_check(
    path: str,
    model_freeze: Optional[Dict],
    cfg_check: Optional[Dict],
) -> Dict:
    """只读 split 元数据，检查互斥/计数；不读取 test IQ。"""
    path = os.path.abspath(path)
    out: Dict = {
        "path": path,
        "present": bool(os.path.isfile(path)),
        "errors": [],
        "warnings": [],
        "test_iq_read": False,
        "passed": False,
    }
    if not out["present"]:
        out["warnings"].append(f"训练 split manifest 缺失: {path}")
        out["pending"] = True
        return out
    try:
        d = np.load(path, allow_pickle=False)
        required = ("train_row_ids", "val_row_ids", "test_row_ids",
                    "train_y13", "val_y13", "test_y13",
                    "train_snr", "val_snr", "test_snr",
                    "modulation_types")
        missing = [k for k in required if k not in d.files]
        if missing:
            out["errors"].append(f"split manifest 缺字段: {missing}")
            return out
        train_ids = np.asarray(d["train_row_ids"], dtype=np.int64)
        val_ids = np.asarray(d["val_row_ids"], dtype=np.int64)
        test_ids = np.asarray(d["test_row_ids"], dtype=np.int64)
        train_y = np.asarray(d["train_y13"], dtype=np.int64)
        val_y = np.asarray(d["val_y13"], dtype=np.int64)
        test_y = np.asarray(d["test_y13"], dtype=np.int64)
        classes = [str(v) for v in np.asarray(d["modulation_types"]).tolist()]
        out["classes"] = classes
        out["counts"] = {
            "train": int(len(train_ids)), "val": int(len(val_ids)),
            "test": int(len(test_ids)),
        }
        out["per_class_counts"] = {
            "train": dict(zip(classes, np.bincount(
                train_y, minlength=len(classes)).astype(int).tolist())),
            "val": dict(zip(classes, np.bincount(
                val_y, minlength=len(classes)).astype(int).tolist())),
            "test": dict(zip(classes, np.bincount(
                test_y, minlength=len(classes)).astype(int).tolist())),
        }
        out["snr_values"] = {
            "train": sorted(float(v) for v in np.unique(d["train_snr"])),
            "val": sorted(float(v) for v in np.unique(d["val_snr"])),
            "test": sorted(float(v) for v in np.unique(d["test_snr"])),
        }
        out["train_row_ids_sha256"] = sha256_bytes(
            train_ids.astype("<i8").tobytes())
        out["val_row_ids_sha256"] = sha256_bytes(
            val_ids.astype("<i8").tobytes())
        out["test_row_ids_sha256"] = sha256_bytes(
            test_ids.astype("<i8").tobytes())
        sets = {
            "train": set(train_ids.tolist()),
            "val": set(val_ids.tolist()),
            "test": set(test_ids.tolist()),
        }
        pairs = {}
        ok = True
        for a, b in (("train", "val"), ("train", "test"),
                     ("val", "test")):
            inter = len(sets[a] & sets[b])
            pairs[f"{a}__vs__{b}"] = {
                "intersection": int(inter),
                "disjoint": bool(inter == 0),
            }
            ok = ok and inter == 0
        out["disjoint"] = {"ok": bool(ok), "pairs": pairs}
        if not ok:
            out["errors"].append("split manifest 的 train/val/test 不互斥")
        if classes != C.MODEL_CLASSES:
            out["errors"].append(
                "split manifest modulation_types 与 13 类顺序不一致")
        expected_counts = {"train": 20020, "val": 2860, "test": 5720}
        for split_name, expected in expected_counts.items():
            if out["counts"][split_name] != expected:
                out["warnings"].append(
                    f"{split_name} 行数 {out['counts'][split_name]} "
                    f"!= 预期 {expected}")
        expected_class = {"train": 1540, "val": 220, "test": 440}
        for split_name, expected in expected_class.items():
            counts = list(out["per_class_counts"][split_name].values())
            if not all(v == expected for v in counts):
                out["errors"].append(
                    f"{split_name} 各类计数不是各 {expected}: {counts}")
        # 与冻结配置/模型清单交叉核对。
        cfg_assets = (cfg_check or {}).get("assets", {})
        expected_train_sha = (cfg_assets.get("train_row_ids") or {}).get(
            "expected_sha256")
        if expected_train_sha and (
                out["train_row_ids_sha256"] != expected_train_sha):
            out["errors"].append(
                "split manifest train_row_ids SHA 与基准配置不一致")
        if model_freeze:
            man = model_freeze.get("manifest") or {}
            expected_test = man.get("test_row_ids_sha256")
            if expected_test and (
                    out["test_row_ids_sha256"] != expected_test):
                out["errors"].append(
                    "split manifest test_row_ids SHA 与模型冻结清单不一致")
            expected_npz = man.get("split_all13_sha256")
            actual_npz = sha256_file(path)
            out["sha256"] = actual_npz
            if expected_npz and actual_npz != expected_npz:
                out["errors"].append(
                    "split_all13.npz SHA 与模型冻结清单不一致")
        out["passed"] = bool(not out["errors"])
    except Exception as exc:
        out["errors"].append(
            f"split manifest 检查失败: {type(exc).__name__}: {exc}")
    return out


def _scan_candidate_tokens(paths: Sequence[str]) -> Dict:
    """扫描候选元数据/源码中的终验泄漏 token。"""
    errors: List[str] = []
    warnings: List[str] = []
    hits: List[Dict] = []
    tokens = (
        "allow_final=True", "allow_final = True",
        'split="final"', "split='final'",
        "F1_r018", "F2_r007",
    )
    for path in paths:
        if not os.path.isfile(path):
            continue
        ext = os.path.splitext(path)[1].lower()
        if ext not in (".json", ".csv", ".txt", ".py", ".md"):
            continue
        if os.path.getsize(path) > 5 * 1024 * 1024:
            warnings.append(f"候选元数据过大，未扫描: {path}")
            continue
        try:
            text = open(path, "r", encoding="utf-8",
                        errors="replace").read()
        except Exception as exc:
            warnings.append(f"候选元数据读取失败 {path}: {exc}")
            continue
        found = [t for t in tokens if t in text]
        if found:
            hits.append({"path": path, "tokens": found})
            errors.append(
                f"候选工件出现终验泄漏 token {found}: {path}")
    return {
        "paths_scanned": int(len(paths)),
        "hits": hits,
        "errors": errors,
        "warnings": warnings,
        "passed": bool(not errors),
    }


def _candidate_rate_check() -> Dict:
    """核对候选训练模块未使用 F1/F2 精确速率。"""
    out: Dict = {
        "module": "src.classification.digital80_multirate",
        "present": False,
        "train_rates": None,
        "val_rates": None,
        "final_rate_collisions": [],
        "errors": [],
        "warnings": [],
        "passed": True,
    }
    try:
        mod = importlib.import_module(
            "src.classification.digital80_multirate")
        out["present"] = True
        train_rates = [float(v) for v in getattr(mod, "TRAIN_RATES", [])]
        val_rates = [float(v) for v in getattr(mod, "VAL_RATES", [])]
        out["train_rates"] = train_rates
        out["val_rates"] = val_rates
        final_rhos = sorted({
            float(C.RATE_CONDITIONS[c]["rho"]) for c in C.FINAL_CONDITIONS})
        for label, values in (("train", train_rates),
                              ("val", val_rates)):
            for rho in final_rhos:
                if any(abs(v - rho) <= 1e-12 for v in values):
                    out["final_rate_collisions"].append(
                        f"{label} contains {rho}")
        if out["final_rate_collisions"]:
            out["errors"].append(
                "候选训练/验证速率包含终验精确速率: "
                + ", ".join(out["final_rate_collisions"]))
            out["passed"] = False
        out["train_recording_index_base"] = getattr(
            mod, "TRAIN_REC_INDEX_BASE", None)
        out["val_recording_index_base"] = getattr(
            mod, "VAL_REC_INDEX_BASE", None)
    except Exception as exc:
        out["warnings"].append(
            f"候选多速率模块不可用/仍在实现: {type(exc).__name__}: {exc}")
    return out


def check_leakage(
    *,
    benchmark_check: Dict,
    registry_check: Dict,
    model_freeze: Optional[Dict],
    split_manifest_path: str,
    cfg_check: Optional[Dict],
    candidate_paths: Sequence[str],
) -> Dict:
    out: Dict = {
        "final_artifacts": _scan_final_artifacts(
            os.path.join(PROJECT_ROOT, "results", "digital80")),
        "final_registry_isolation": {},
        "dev_final_constants": {},
        "training_split": _split_manifest_check(
            split_manifest_path, model_freeze, cfg_check),
        "candidate_tokens": _scan_candidate_tokens(candidate_paths),
        "candidate_rates": _candidate_rate_check(),
        "errors": [],
        "warnings": [],
        "passed": False,
    }
    # 常量层面的隔离，即使配置尚未冻结也能检查。
    final_ids = set(C.FINAL_CONDITIONS)
    dev_ids = set(C.DEV_CONDITIONS)
    final_rhos = {float(C.RATE_CONDITIONS[c]["rho"])
                  for c in C.FINAL_CONDITIONS}
    dev_rhos = {float(C.RATE_CONDITIONS[c]["rho"])
                for c in C.DEV_CONDITIONS}
    out["dev_final_constants"] = {
        "final_conditions": sorted(final_ids),
        "dev_conditions": sorted(dev_ids),
        "conditions_disjoint": bool(final_ids.isdisjoint(dev_ids)),
        "final_rhos": sorted(final_rhos),
        "dev_rhos": sorted(dev_rhos),
        "rates_disjoint": bool(final_rhos.isdisjoint(dev_rhos)),
        "seed_namespace_disjoint": bool(
            C.DEV_SEED_NAMESPACE != C.FINAL_SEED_NAMESPACE),
    }
    for key in ("conditions_disjoint", "rates_disjoint",
                "seed_namespace_disjoint"):
        if not out["dev_final_constants"][key]:
            out["errors"].append(f"dev/final 常量隔离失败: {key}")
    if registry_check.get("passed"):
        out["final_registry_isolation"] = {
            "conditions": registry_check.get("counts"),
            "plan_summary": registry_check.get("plan_summary"),
        }
    for key in ("final_artifacts", "training_split",
                "candidate_tokens", "candidate_rates"):
        sub = out[key]
        out["errors"].extend(sub.get("errors", []))
        out["warnings"].extend(sub.get("warnings", []))
    out["passed"] = bool(not out["errors"])
    return out


# ============================================================
# 模型 / 推理入口契约
# ============================================================

def _signature_params(fn) -> List[str]:
    return list(inspect.signature(fn).parameters)


def _check_predict_signatures(clf, errors: List[str]) -> Dict:
    out: Dict = {}
    for name in ("predict", "predict_detailed"):
        fn = getattr(clf, name, None)
        if fn is None:
            errors.append(f"模型缺少 {name} 方法")
            out[name] = {"present": False}
            continue
        try:
            params = _signature_params(fn)
        except Exception as exc:
            errors.append(f"无法读取 {name} 签名: {exc}")
            out[name] = {"present": True, "signature_error": str(exc)}
            continue
        forbidden = sorted(set(params) & FORBIDDEN_PREDICT_ARGS)
        out[name] = {
            "present": True,
            "signature": str(inspect.signature(fn)),
            "params": params,
            "forbidden_params": forbidden,
            "only_x": bool(params == ["X"]),
        }
        if forbidden:
            errors.append(
                f"{name} 接受禁止的非 IQ 参数: {forbidden}")
        if params != ["X"]:
            errors.append(
                f"{name} 签名不是只接收 X: {params}")
    return out


def _check_tree_contract(clf, errors: List[str]) -> Dict:
    tree = getattr(clf, "tree_config", {}) or {}
    mods = list(getattr(clf, "modulation_types", []) or [])
    leaf_to_mod = dict(getattr(clf, "leaf_to_mod_idx", {}) or {})
    out: Dict = {
        "modulation_types": mods,
        "modulation_types_match": bool(mods == C.MODEL_CLASSES),
        "root_children": list((tree.get("root") or {}).get("children") or []),
        "digital_children": list(
            (tree.get("digital") or {}).get("children") or []),
        "family_children": {},
        "leaf_to_mod_idx": {str(k): int(v) for k, v in leaf_to_mod.items()},
        "digital_leaf_map_ok": False,
        "control_leaf_map_ok": False,
        "root_children_ok": False,
        "digital_children_ok": False,
        "family_children_ok": False,
    }
    if not out["modulation_types_match"]:
        errors.append(
            f"模型类别顺序不是固定 13 类: {mods}")
    out["root_children_ok"] = bool(
        out["root_children"] == ["analog", "digital"])
    if not out["root_children_ok"]:
        errors.append(
            f"root children != ['analog','digital']: "
            f"{out['root_children']}")
    out["digital_children_ok"] = bool(
        out["digital_children"] == C.DIGITAL_CHILDREN)
    if not out["digital_children_ok"]:
        errors.append(
            f"digital children 与预登记不一致: {out['digital_children']}")
    for family in C.DIGITAL_CHILDREN:
        node = tree.get(family) or {}
        children = list(node.get("children") or [])
        out["family_children"][family] = children
        expected = C.FAMILY_LEAF_CHILDREN.get(family)
        if expected is None:
            expected = ["apsk16", "apsk32", "apsk64", "apsk128"]
        if children != expected:
            errors.append(
                f"{family} children={children} != {expected}")
            out["family_children_ok"] = False
    out["family_children_ok"] = bool(
        not any(
            out["family_children"].get(f)
            != (C.FAMILY_LEAF_CHILDREN.get(f)
                or ["apsk16", "apsk32", "apsk64", "apsk128"])
            for f in C.DIGITAL_CHILDREN))
    digital_ok = True
    for cls in C.DIGITAL_CLASSES:
        family = C.FAMILY_OF_CLASS[cls]
        leaf = C.FAMILY_LEAF_CHILDREN[family][C.LEAF_CHILD_INDEX[cls]]
        expected_idx = C.DIGITAL_MODEL_INDICES[cls]
        actual = leaf_to_mod.get(leaf)
        if actual != expected_idx:
            digital_ok = False
            errors.append(
                f"叶子 {leaf} -> mod_idx={actual} != {expected_idx}")
    out["digital_leaf_map_ok"] = digital_ok
    control_ok = True
    control_leaf = {"AM-DSB-WC": "am_dsb_wc", "FM": "fm_leaf"}
    for cls in C.CONTROL_CLASSES:
        leaf = control_leaf[cls]
        expected_idx = C.CONTROL_MODEL_INDICES[cls]
        actual = leaf_to_mod.get(leaf)
        if actual != expected_idx:
            control_ok = False
            errors.append(
                f"控制叶子 {leaf} -> mod_idx={actual} != {expected_idx}")
    out["control_leaf_map_ok"] = control_ok
    out["node_types"] = {
        name: str((tree.get(name) or {}).get("type", "leaf"))
        for name in ("root", "digital", "digital_ask", "digital_psk",
                     "digital_apsk", "digital_qam",
                     "digital_gmsk_oqpsk")
    }
    return out


def _smoke_frames() -> Tuple[np.ndarray, List[Dict]]:
    """取 dev QPSK/16QAM 各一条录波，构造 16 帧入口冒烟样本。"""
    cond_id = "D1_r016"
    cond = dict(C.RATE_CONDITIONS[cond_id])
    cond["split"] = "dev"
    frames = []
    meta = []
    for offset, cls in enumerate(("QPSK", "16QAM")):
        rec = _generate_checked(
            split="dev", condition_id=cond_id, condition=cond,
            class_name=cls, snr_db=18.0,
            recording_index=PREFLIGHT_RECORDING_INDEX_BASE + 10 + offset)
        quant = quantize_q15(rec["x"], C.Q15_SCALE)
        framed = build_mode_frames(
            quant["y"], mode_name="grid", mode_cfg=C.MODES["grid"],
            rho=float(cond["rho"]),
            source_quant_stats=quant["stats"])
        frames.append(framed["frames"])
        meta.append({
            "class_name": cls,
            "truth_index": C.MODEL_CLASSES.index(cls),
            "recording_id": f"smoke_{cond_id}_{cls}_18_0",
            "n_windows": int(framed["frames"].shape[0]),
        })
    return np.concatenate(frames, axis=0), meta


def _predict_and_compare(
    clf, frames: np.ndarray, errors: List[str],
) -> Dict:
    """只把 IQ 帧送入 predict/predict_detailed，核对两者一致。"""
    out: Dict = {
        "n_frames": int(len(frames)),
        "predict_ok": False,
        "predict_detailed_ok": False,
        "predict_equals_detailed": False,
        "final_pred_range_ok": False,
        "trace_keys": [],
    }
    try:
        y_plain = np.asarray(clf.predict(frames), dtype=np.int64)
        out["predict_ok"] = True
    except Exception as exc:
        errors.append(f"predict 冒烟失败: {type(exc).__name__}: {exc}")
        return out
    try:
        trace = clf.predict_detailed(frames)
        out["predict_detailed_ok"] = True
    except Exception as exc:
        errors.append(
            f"predict_detailed 冒烟失败: {type(exc).__name__}: {exc}")
        return out
    y_det = np.asarray(trace.get("final_pred", []), dtype=np.int64)
    out["trace_keys"] = sorted(str(k) for k in trace)
    out["final_pred_shape"] = list(y_det.shape)
    out["final_pred_range_ok"] = bool(
        y_det.size == len(frames)
        and np.all(y_det >= -1)
        and np.all(y_det < len(C.MODEL_CLASSES)))
    out["predict_equals_detailed"] = bool(
        y_plain.shape == y_det.shape and np.array_equal(y_plain, y_det))
    if not out["predict_equals_detailed"]:
        errors.append(
            "predict 与 predict_detailed 的 final_pred 不一致；"
            "分发包路径与验收路径不等价")
    if not out["final_pred_range_ok"]:
        errors.append("predict_detailed 返回非法类别索引")
    # 单窗 vs batch：固定 CPU/raw 前端时二者必须一致。
    n_single = min(8, len(frames))
    single_pred = []
    for i in range(n_single):
        try:
            tr = clf.predict_detailed(frames[i:i + 1])
            single_pred.append(int(tr["final_pred"][0]))
        except Exception as exc:
            errors.append(
                f"单窗预测失败[{i}]: {type(exc).__name__}: {exc}")
            single_pred.append(-2)
    out["single_vs_batch"] = {
        "n_checked": int(n_single),
        "single_pred": single_pred,
        "batch_pred": [int(v) for v in y_det[:n_single]],
        "match": bool(single_pred == [int(v) for v in y_det[:n_single]]),
    }
    if not out["single_vs_batch"]["match"]:
        errors.append(
            "单窗与 batch 的 predict_detailed 结果不一致")
    return out


def _check_candidate_model_manifest(
    model_dir: str,
    artifact_hashes: Dict[str, Dict],
    model_sha256: Optional[str],
    errors: List[str],
    warnings: List[str],
) -> Dict:
    """校验候选 model_manifest.json（若存在）的 checkpoint/门控/文件哈希。"""
    path = os.path.join(model_dir, "model_manifest.json")
    out: Dict = {
        "path": path,
        "present": bool(os.path.isfile(path)),
        "sha256": None,
        "checkpoint_sha256": None,
        "candidate_config_sha256": None,
        "qam_gate_config_sha256": None,
        "files_checked": 0,
        "passed": False,
    }
    if not out["present"]:
        warnings.append(
            "候选目录没有 model_manifest.json；"
            "建议先运行 scripts/freeze_digital80_candidate.py")
        out["passed"] = True
        return out
    try:
        manifest = _load_json(path)
        out["sha256"] = sha256_file(path)
        out["checkpoint_sha256"] = manifest.get("checkpoint_sha256")
        out["candidate_config_sha256"] = manifest.get(
            "candidate_config_sha256")
        out["qam_gate_config_sha256"] = manifest.get(
            "qam_gate_config_sha256")
        if manifest.get("checkpoint_sha256") and (
                str(manifest["checkpoint_sha256"]).lower()
                != str(model_sha256).lower()):
            errors.append(
                "候选 model_manifest checkpoint SHA 与模型不一致")
        cfg_actual = (artifact_hashes.get(
            "digital80_candidate_config.json") or {}).get("sha256")
        if manifest.get("candidate_config_sha256") and (
                cfg_actual != manifest["candidate_config_sha256"]):
            errors.append(
                "候选 model_manifest config SHA 不一致")
        gate_actual = (artifact_hashes.get(
            "qam_gate_config.json") or {}).get("sha256")
        if manifest.get("qam_gate_config_sha256") and (
                gate_actual != manifest["qam_gate_config_sha256"]):
            errors.append(
                "候选 model_manifest QAM 门控 SHA 不一致")
        for item in manifest.get("files") or []:
            name = str(item.get("name"))
            expected = str(item.get("sha256"))
            actual = (artifact_hashes.get(name) or {}).get("sha256")
            if actual != expected:
                errors.append(
                    f"候选 model_manifest 文件哈希不一致: {name}")
            out["files_checked"] += 1
        out["passed"] = bool(not any(
            e.startswith("候选 model_manifest") for e in errors))
    except Exception as exc:
        errors.append(
            f"候选 model_manifest 读取失败: {type(exc).__name__}: {exc}")
    return out


def _load_custom_entry(args) -> Tuple[object, Dict]:
    module_path = _resolve_path(args.entry_module)
    if not module_path or not os.path.isfile(module_path):
        raise FileNotFoundError(
            f"--entry custom 需要存在的 --entry-module: {module_path}")
    spec = importlib.util.spec_from_file_location(
        "digital80_accept_entry_plugin", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    factory_name = args.entry_factory or "build_entry"
    factory = getattr(module, factory_name, None)
    if factory is None:
        raise AttributeError(
            f"插件 {module_path} 缺少工厂 {factory_name}")
    model_path = os.path.abspath(args.model_path)
    params = inspect.signature(factory).parameters
    kwargs: Dict = {}
    if "device" in params:
        kwargs["device"] = str(args.device)
    if "frontend" in params:
        kwargs["frontend"] = str(args.frontend)
    if "use_cache" in params:
        kwargs["use_cache"] = False
    if "cache" in params:
        kwargs["cache"] = False
    kwargs["_acceptance_no_cache"] = True if "_acceptance_no_cache" in params else None
    kwargs = {k: v for k, v in kwargs.items() if v is not None}
    clf = factory(model_path, os.path.dirname(model_path), **kwargs)
    return clf, {
        "kind": "custom",
        "plugin_path": module_path,
        "plugin_sha256": sha256_file(module_path),
        "factory": factory_name,
        "factory_kwargs": kwargs,
        "device": str(args.device),
        "frontend": str(args.frontend),
        "cache_enabled": False,
    }


def load_and_check_model(args) -> Tuple[Optional[object], Dict]:
    """按标准 loader 或显式 custom 插件加载候选并核对契约。"""
    model_path = os.path.abspath(args.model_path)
    out: Dict = {
        "entry_kind": str(args.entry),
        "device": str(args.device),
        "frontend": str(args.frontend),
        "cache_enabled": False,
        "model_path": model_path,
        "model_dir": os.path.dirname(model_path),
        "model_exists": bool(os.path.isfile(model_path)),
        "model_sha256": None,
        "model_size_bytes": None,
        "model_artifact_hashes": {},
        "loader": None,
        "loader_sha256": None,
        "predict_signatures": {},
        "tree_contract": {},
        "smoke": {},
        "model_freeze": {},
        "errors": [],
        "warnings": [],
        "loaded": False,
        "passed": False,
    }
    if not out["model_exists"]:
        out["errors"].append(f"模型文件缺失: {model_path}")
        return None, out
    out["model_sha256"] = sha256_file(model_path)
    out["model_size_bytes"] = int(os.path.getsize(model_path))
    out["model_artifact_hashes"] = _model_artifact_hashes(model_path)

    try:
        if str(args.entry) == "custom":
            clf, entry_meta = _load_custom_entry(args)
            out["loader"] = entry_meta
        else:
            from src.classification.radioml2018 import (
                load_radioml2018_classifier,
            )
            loader_path = os.path.join(
                PROJECT_ROOT, "src", "classification",
                "radioml2018.py")
            out["loader"] = {
                "module": "src.classification.radioml2018",
                "factory": "load_radioml2018_classifier",
                "path": loader_path,
                "sha256": sha256_file(loader_path),
                "signature": str(inspect.signature(
                    load_radioml2018_classifier)),
            }
            out["loader_sha256"] = out["loader"]["sha256"]
            clf = load_radioml2018_classifier(model_path)
    except Exception as exc:
        out["errors"].append(
            f"模型加载失败（{args.entry}）: "
            f"{type(exc).__name__}: {exc}")
        return None, out
    out["loaded"] = True
    if str(args.entry) == "standard":
        out["warm_imports"] = _warm_standard_inference_imports(
            out["errors"])

    if not hasattr(clf, "predict_detailed"):
        out["errors"].append("加载对象缺少 predict_detailed")
        return clf, out
    mods = list(getattr(clf, "modulation_types", []) or [])
    out["modulation_types"] = mods
    out["predict_signatures"] = _check_predict_signatures(
        clf, out["errors"])
    if str(args.entry) == "custom":
        out["tree_contract"] = {
            "checked": False,
            "reason": "custom entry；仅校验 predict/predict_detailed 契约",
        }
        if mods != C.MODEL_CLASSES:
            out["errors"].append(
                "custom entry modulation_types 不是固定 13 类顺序: "
                f"{mods}")
    else:
        out["tree_contract"] = _check_tree_contract(clf, out["errors"])

    # 模型冻结清单（如果存在）。
    freeze_path = os.path.join(
        os.path.dirname(model_path), "freeze.json")
    if os.path.isfile(freeze_path):
        try:
            freeze = _load_json(freeze_path)
            out["model_freeze"] = {
                "path": freeze_path,
                "sha256": sha256_file(freeze_path),
                "status": freeze.get("status"),
                "created_at": freeze.get("created_at"),
                "formal_test_started": freeze.get("formal_test_started"),
                "protocol": freeze.get("protocol"),
                "model_sha256": (freeze.get("model") or {}).get(
                    "sha256"),
                "qam_checkpoint_sha256": (freeze.get("qam") or {}).get(
                    "checkpoint_sha256"),
                "gate_config_sha256": (freeze.get("qam") or {}).get(
                    "gate_config_sha256"),
                "node_config_sha256": (freeze.get("qam") or {}).get(
                    "node_config_sha256"),
                "manifest": freeze.get("manifest"),
            }
            model_sha = (freeze.get("model") or {}).get("sha256")
            if model_sha and model_sha != out["model_sha256"]:
                out["errors"].append(
                    "模型 SHA 与 freeze.json 不一致")
            if freeze.get("formal_test_started"):
                out["errors"].append(
                    "模型 freeze.json 显示 formal_test_started=true；"
                    "拒绝在未确认状态下继续")
            for name, key in (("qam_iq.pt", "qam_checkpoint_sha256"),
                              ("gate_config.json", "gate_config_sha256"),
                              ("qam_hybrid_node.json",
                               "node_config_sha256")):
                expected = out["model_freeze"].get(key)
                actual = (out["model_artifact_hashes"].get(name) or {}).get(
                    "sha256")
                if expected and actual != expected:
                    out["errors"].append(
                        f"{name} SHA 与 freeze.json 不一致")
        except Exception as exc:
            out["errors"].append(
                f"读取模型 freeze.json 失败: {exc}")
    else:
        out["warnings"].append(
            f"模型目录没有 freeze.json: {os.path.dirname(model_path)}")
    if str(args.entry) == "custom":
        out["candidate_model_manifest"] = _check_candidate_model_manifest(
            os.path.dirname(model_path),
            out["model_artifact_hashes"],
            out["model_sha256"],
            out["errors"], out["warnings"])

    # 冒烟：只把 16 个 IQ 帧送入 predict/predict_detailed。
    try:
        smoke_frames, smoke_meta = _smoke_frames()
        out["smoke"] = _predict_and_compare(
            clf, smoke_frames, out["errors"])
        out["smoke"]["meta"] = smoke_meta
    except Exception as exc:
        out["errors"].append(
            f"冒烟帧构造/推理失败: {type(exc).__name__}: {exc}")

    out["passed"] = bool(
        out["loaded"] and not out["errors"]
        and out["smoke"].get("predict_equals_detailed", False))
    return clf, out


# ============================================================
# 预测与逐窗计分
# ============================================================

DIGITAL_WINDOW_FIELDS = [
    "stage", "split", "preflight", "diagnostic_only", "is_control",
    "condition_id", "fs_hz", "rs_hz", "rho", "snr_db",
    "sample_snr_db_target", "sample_snr_db_measured",
    "class_name", "class_index", "truth_index", "recording_id",
    "recording_index", "seed_symbols", "seed_impairments",
    "window_index", "window_sha256", "int16_sha256",
    "orig_start_sample", "orig_end_sample",
    "mode_start_sample", "mode_end_sample", "resample_multiplier",
    "q15_scale", "q15_full_scale", "clip_total", "quant_snr_db",
    "peak_abs_iq_scaled", "steady_state", "n_pre_symbols",
    "pred_index", "pred_name", "correct", "root_child",
    "root_is_digital", "digital_child", "family_expected",
    "family_expected_name", "family_pred", "family_pred_name",
    "family_correct", "leaf_expected", "leaf_expected_name",
    "leaf_pred", "leaf_pred_name", "leaf_correct",
    "first_error_layer", "hybrid_branch", "hybrid_reason",
    "hybrid_final_name", "hybrid_iq_name", "hybrid_amplitude_pred",
    "false_trigger", "analog_correct", "rejected",
    "anomaly", "error",
]

CONTROL_WINDOW_FIELDS = [
    "stage", "split", "preflight", "diagnostic_only", "is_control",
    "condition_id", "fs_hz", "rs_hz", "rho", "snr_db",
    "sample_snr_db_target", "sample_snr_db_measured",
    "class_name", "class_index", "truth_name", "truth_index",
    "recording_id", "recording_index", "seed_symbols",
    "seed_impairments", "window_index", "window_sha256",
    "int16_sha256", "orig_start_sample", "orig_end_sample",
    "mode_start_sample", "mode_end_sample", "resample_multiplier",
    "q15_scale", "q15_full_scale", "clip_total", "quant_snr_db",
    "peak_abs_iq_scaled", "steady_state", "n_pre_symbols",
    "pred_index", "pred_name", "root_child", "false_trigger",
    "analog_correct", "rejected", "anomaly", "error",
]


def _safe_predict_detailed(
    clf,
    X: np.ndarray,
    *,
    batch_size: int,
    stage: str,
) -> Tuple[List[Optional[Tuple[Dict, int]]], List[str]]:
    """按批调用 predict_detailed；整批失败时逐帧回退。

    只把 IQ 帧传入模型；标签/SNR/ID 只在返回后用于计分。
    """
    n = int(len(X))
    results: List[Optional[Tuple[Dict, int]]] = [None] * n
    errors: List[str] = [""] * n
    batch_size = max(1, int(batch_size))
    for start in range(0, n, batch_size):
        chunk = np.asarray(X[start:start + batch_size], dtype=np.float32)
        try:
            trace = clf.predict_detailed(chunk)
            pred = np.asarray(trace.get("final_pred", []), dtype=np.int64)
            if pred.shape != (len(chunk),):
                raise RuntimeError(
                    f"final_pred 形状 {pred.shape} != ({len(chunk)},)")
            for k in range(len(chunk)):
                results[start + k] = (trace, k)
        except Exception as exc_batch:
            batch_error = f"{type(exc_batch).__name__}: {exc_batch}"
            for k in range(len(chunk)):
                try:
                    trace = clf.predict_detailed(chunk[k:k + 1])
                    pred = np.asarray(
                        trace.get("final_pred", []), dtype=np.int64)
                    if pred.shape != (1,):
                        raise RuntimeError(
                            f"单帧 final_pred 形状 {pred.shape} != (1,)")
                    results[start + k] = (trace, 0)
                except Exception as exc:
                    results[start + k] = None
                    errors[start + k] = (
                        f"batch={batch_error}; frame={type(exc).__name__}: "
                        f"{exc}")
    return results, errors


def _common_window_meta(
    *,
    stage: str,
    split: str,
    preflight: bool,
    is_control: bool,
    task: Dict,
    window: Dict,
    rec_meta: Dict,
    framed_meta: Dict,
    int16_window: np.ndarray,
) -> Dict:
    cond = task["condition"]
    return {
        "stage": stage,
        "split": split,
        "preflight": bool(preflight),
        "diagnostic_only": bool(preflight),
        "is_control": bool(is_control),
        "condition_id": str(task["condition_id"]),
        "fs_hz": float(cond["fs_hz"]),
        "rs_hz": float(cond["rs_hz"]),
        "rho": float(cond["rho"]),
        "snr_db": float(task["snr_db"]),
        "sample_snr_db_target": float(
            rec_meta.get("sample_snr_db_target", float("nan"))),
        "sample_snr_db_measured": float(
            rec_meta.get("snr_measured_db", float("nan"))),
        "class_name": str(task["class_name"]),
        "class_index": int(task["class_index"]),
        "truth_index": int(task["class_index"]),
        "recording_id": str(task["recording_id"]),
        "recording_index": int(task["recording_index"]),
        "seed_symbols": int(rec_meta.get("seed_symbols", -1)),
        "seed_impairments": int(rec_meta.get("seed_impairments", -1)),
        "window_index": int(window["window_index"]),
        "window_sha256": str(window["window_sha256"]),
        "int16_sha256": sha256_bytes(
            np.asarray(int16_window, dtype=np.int16).tobytes()),
        "orig_start_sample": float(window["orig_start_sample"]),
        "orig_end_sample": float(window["orig_end_sample"]),
        "mode_start_sample": int(window["mode_start_sample"]),
        "mode_end_sample": int(window["mode_end_sample"]),
        "resample_multiplier": float(window["resample_multiplier"]),
        "q15_scale": float(C.Q15_SCALE),
        "q15_full_scale": float(C.Q15_FULL_SCALE),
        "clip_total": int(framed_meta.get("clip_total", 0)),
        "quant_snr_db": float(framed_meta.get("quant_snr_db", float("nan"))),
        "peak_abs_iq_scaled": float(
            framed_meta.get("peak_abs_iq_scaled", float("nan"))),
        "steady_state": bool(rec_meta.get("steady_state", False)),
        "n_pre_symbols": int(rec_meta.get("n_pre_symbols", 0)),
    }


def _digital_row(
    *,
    stage: str,
    split: str,
    preflight: bool,
    task: Dict,
    window: Dict,
    rec_meta: Dict,
    framed_meta: Dict,
    int16_window: np.ndarray,
    trace: Optional[Dict],
    trace_idx: int,
    predicate_error: str,
) -> Dict:
    row = _common_window_meta(
        stage=stage, split=split, preflight=preflight,
        is_control=False, task=task, window=window,
        rec_meta=rec_meta, framed_meta=framed_meta,
        int16_window=int16_window)
    trace_obj = trace if trace else {}
    pred_index = -1
    if trace and "final_pred" in trace:
        try:
            pred_index = int(trace["final_pred"][trace_idx])
        except Exception:
            pred_index = -1
    attr = M.attribute_digital_window(
        trace_obj, trace_idx, task["class_name"],
        int(task["class_index"]), pred_index)
    row.update(attr)
    row["anomaly"] = bool(
        predicate_error or trace is None or pred_index < 0)
    row["error"] = str(predicate_error or "")
    if row["anomaly"] and not row["error"]:
        row["error"] = "empty_trace_or_rejection"
    return row


def _control_row(
    *,
    stage: str,
    split: str,
    preflight: bool,
    task: Dict,
    window: Dict,
    rec_meta: Dict,
    framed_meta: Dict,
    int16_window: np.ndarray,
    trace: Optional[Dict],
    trace_idx: int,
    predicate_error: str,
) -> Dict:
    row = _common_window_meta(
        stage=stage, split=split, preflight=preflight,
        is_control=True, task=task, window=window,
        rec_meta=rec_meta, framed_meta=framed_meta,
        int16_window=int16_window)
    trace_obj = trace if trace else {}
    pred_index = -1
    if trace and "final_pred" in trace:
        try:
            pred_index = int(trace["final_pred"][trace_idx])
        except Exception:
            pred_index = -1
    attr = M.attribute_control_window(
        trace_obj, trace_idx, task["class_name"],
        int(task["class_index"]), pred_index)
    row.update(attr)
    row["truth_name"] = str(task["class_name"])
    row["anomaly"] = bool(
        predicate_error or trace is None or pred_index < 0)
    row["error"] = str(predicate_error or "")
    if row["anomaly"] and not row["error"]:
        row["error"] = "empty_trace_or_rejection"
    return row


def _acc_block(rows: Sequence[Dict]) -> Dict:
    n = len(rows)
    correct = sum(1 for r in rows if r.get("correct"))
    lo, hi = M.wilson_ci(correct, n)
    return {
        "n": int(n),
        "correct": int(correct),
        "accuracy": float(correct / n) if n else 0.0,
        "wilson95_low": float(lo),
        "wilson95_high": float(hi),
    }


def _group_counts(rows: Sequence[Dict], key_fn) -> "OrderedDict":
    out: "OrderedDict" = OrderedDict()
    for r in rows:
        out.setdefault(key_fn(r), []).append(r)
    return out


def _rho_for_condition(
    cond: str, rho_map: Optional[Dict[str, float]] = None,
) -> float:
    if cond in C.RATE_CONDITIONS:
        return float(C.RATE_CONDITIONS[cond]["rho"])
    if rho_map and cond in rho_map:
        return float(rho_map[cond])
    return float("nan")


def summarize_digital_rows(
    rows: Sequence[Dict],
    *,
    conditions: Sequence[str],
    include_rate_snr: bool = True,
    rho_map: Optional[Dict[str, float]] = None,
) -> Dict:
    """从逐窗行重算数字主指标与分层统计。"""
    n = len(rows)
    correct = sum(1 for r in rows if r.get("correct"))
    lo, hi = M.wilson_ci(correct, n)
    root_digital = sum(1 for r in rows if r.get("root_is_digital"))
    cond_correct = sum(
        1 for r in rows if r.get("root_is_digital") and r.get("correct"))
    cond_lo, cond_hi = M.wilson_ci(cond_correct, root_digital)
    rejected = sum(1 for r in rows if int(r.get("pred_index", -1)) < 0)
    anomalies = sum(1 for r in rows if r.get("anomaly"))
    invalid_pred = sum(
        1 for r in rows
        if not (0 <= int(r.get("pred_index", -1)) < len(C.MODEL_CLASSES)))
    per_class = OrderedDict()
    for cls in C.DIGITAL_CLASSES:
        block = _acc_block(
            [r for r in rows if r.get("class_name") == cls])
        block["class_name"] = cls
        per_class[cls] = block
    per_condition = OrderedDict()
    for cond in conditions:
        sub = [r for r in rows if r.get("condition_id") == cond]
        if not sub:
            continue
        block = _acc_block(sub)
        block["condition_id"] = cond
        block["rho"] = _rho_for_condition(cond, rho_map)
        per_condition[cond] = block
    per_snr = OrderedDict()
    for snr in sorted({float(r["snr_db"]) for r in rows}):
        block = _acc_block(
            [r for r in rows if abs(float(r["snr_db"]) - snr) < 1e-9])
        block["snr_db"] = float(snr)
        per_snr[f"{snr:g}"] = block
    per_class_condition = []
    per_class_condition_snr = []
    for cond in conditions:
        for cls in C.DIGITAL_CLASSES:
            sub = [r for r in rows
                   if r.get("condition_id") == cond
                   and r.get("class_name") == cls]
            if not sub:
                continue
            block = _acc_block(sub)
            block.update({
                "condition_id": cond,
                "rho": _rho_for_condition(cond, rho_map),
                "class_name": cls,
            })
            per_class_condition.append(block)
            if include_rate_snr:
                for snr in sorted({float(r["snr_db"]) for r in sub}):
                    sub2 = [r for r in sub
                            if abs(float(r["snr_db"]) - snr) < 1e-9]
                    block2 = _acc_block(sub2)
                    block2.update({
                        "condition_id": cond,
                        "rho": _rho_for_condition(cond, rho_map),
                        "class_name": cls,
                        "snr_db": float(snr),
                    })
                    per_class_condition_snr.append(block2)
    col_names = list(C.MODEL_CLASSES) + ["REJECT"]
    conf = np.zeros(
        (len(C.DIGITAL_CLASSES), len(col_names)), dtype=np.int64)
    for r in rows:
        try:
            ri = C.DIGITAL_CLASSES.index(str(r["class_name"]))
        except ValueError:
            continue
        pi = int(r.get("pred_index", -1))
        ci = pi if 0 <= pi < len(C.MODEL_CLASSES) else len(C.MODEL_CLASSES)
        conf[ri, ci] += 1
    family_conf = np.zeros(
        (len(C.DIGITAL_CHILDREN), len(C.DIGITAL_CHILDREN)),
        dtype=np.int64)
    family_valid = 0
    for r in rows:
        fi = C.FAMILY_CHILD_INDEX[C.FAMILY_OF_CLASS[str(r["class_name"])]]
        pi = int(r.get("family_pred", -1))
        if 0 <= pi < len(C.DIGITAL_CHILDREN):
            family_conf[fi, pi] += 1
            family_valid += 1
    first_error = Counter(
        str(r.get("first_error_layer", "other")) for r in rows)
    root_errors = [r for r in rows
                   if r.get("first_error_layer") == "root"]
    digital_errors = [r for r in rows
                      if r.get("first_error_layer") == "digital"]
    leaf_errors = [r for r in rows
                   if r.get("first_error_layer") == "leaf"]
    leaf_confusion_by_family: Dict[str, Counter] = {}
    for r in rows:
        if not (r.get("root_is_digital") and r.get("family_correct")):
            continue
        fam = str(r.get("family_expected_name", ""))
        leaf_confusion_by_family.setdefault(fam, Counter())[
            (str(r["class_name"]), str(r.get("leaf_pred_name", "")))] += 1
    macro_recalls = [
        per_class[cls]["accuracy"] for cls in C.DIGITAL_CLASSES
        if per_class[cls]["n"] > 0]
    return {
        "denominator": int(n),
        "correct": int(correct),
        "accuracy": float(correct / n) if n else 0.0,
        "wilson95_low": float(lo),
        "wilson95_high": float(hi),
        "macro_recall": float(np.mean(macro_recalls))
        if macro_recalls else 0.0,
        "root_routed_digital": int(root_digital),
        "root_routed_digital_rate": (
            float(root_digital / n) if n else 0.0),
        "conditional_accuracy_given_digital": (
            float(cond_correct / root_digital) if root_digital else 0.0),
        "conditional_wilson95_low": float(cond_lo),
        "conditional_wilson95_high": float(cond_hi),
        "rejected": int(rejected),
        "invalid_prediction": int(invalid_pred),
        "anomaly_count": int(anomalies),
        "first_error_layer_counts": dict(first_error),
        "root_error_by_truth": dict(Counter(
            str(r["class_name"]) for r in root_errors)),
        "digital_error_by_truth": dict(Counter(
            str(r["class_name"]) for r in digital_errors)),
        "leaf_error_by_truth": dict(Counter(
            str(r["class_name"]) for r in leaf_errors)),
        "digital_family_confusion": dict(Counter(
            (str(r["family_expected_name"]),
             str(r["family_pred_name"]))
            for r in digital_errors)),
        "leaf_confusion_by_family": {
            fam: {f"{a}->{b}": int(v) for (a, b), v in cnt.items()}
            for fam, cnt in leaf_confusion_by_family.items()},
        "per_class": per_class,
        "per_condition": per_condition,
        "per_snr": per_snr,
        "per_class_condition": per_class_condition,
        "per_class_condition_snr": per_class_condition_snr,
        "family_prediction_valid": int(family_valid),
        "confusion_row_truth_11_col_pred_13_plus_reject": {
            "row_names": list(C.DIGITAL_CLASSES),
            "col_names": col_names,
            "matrix": conf.tolist(),
        },
        "confusion_family_5x5": {
            "row_names": list(C.DIGITAL_CHILDREN),
            "col_names": list(C.DIGITAL_CHILDREN),
            "matrix": family_conf.tolist(),
        },
        "anomaly_examples": [
            {"recording_id": r.get("recording_id"),
             "window_index": r.get("window_index"),
             "error": r.get("error")}
            for r in rows if r.get("anomaly")][:10],
    }


def summarize_control_rows(
    rows: Sequence[Dict], *, conditions: Sequence[str],
) -> Dict:
    n = len(rows)
    false_trigger = sum(1 for r in rows if r.get("false_trigger"))
    rejected = sum(1 for r in rows if r.get("rejected"))
    analog_correct = sum(1 for r in rows if r.get("analog_correct"))
    anomalies = sum(1 for r in rows if r.get("anomaly"))
    lo, hi = M.wilson_ci(false_trigger, n)
    per_class = {}
    for cls in C.CONTROL_CLASSES:
        sub = [r for r in rows if r.get("class_name") == cls]
        ft = sum(1 for r in sub if r.get("false_trigger"))
        per_class[cls] = {
            "n": int(len(sub)),
            "false_trigger": int(ft),
            "false_trigger_rate": float(ft / len(sub)) if sub else 0.0,
            "analog_correct": int(sum(
                1 for r in sub if r.get("analog_correct"))),
            "rejected": int(sum(
                1 for r in sub if r.get("rejected"))),
            "anomaly": int(sum(
                1 for r in sub if r.get("anomaly"))),
            "pred_distribution": dict(Counter(
                str(r.get("pred_name")) for r in sub)),
        }
    per_condition = {}
    for cond in conditions:
        sub = [r for r in rows if r.get("condition_id") == cond]
        if not sub:
            continue
        ft = sum(1 for r in sub if r.get("false_trigger"))
        per_condition[cond] = {
            "n": int(len(sub)),
            "false_trigger": int(ft),
            "false_trigger_rate": float(ft / len(sub)),
            "analog_correct": int(sum(
                1 for r in sub if r.get("analog_correct"))),
            "rejected": int(sum(
                1 for r in sub if r.get("rejected"))),
        }
    per_snr = {}
    for snr in sorted({float(r["snr_db"]) for r in rows}):
        sub = [r for r in rows
               if abs(float(r["snr_db"]) - snr) < 1e-9]
        ft = sum(1 for r in sub if r.get("false_trigger"))
        per_snr[f"{snr:g}"] = {
            "n": int(len(sub)),
            "false_trigger": int(ft),
            "false_trigger_rate": float(ft / len(sub)) if sub else 0.0,
            "analog_correct": int(sum(
                1 for r in sub if r.get("analog_correct"))),
        }
    return {
        "denominator": int(n),
        "false_trigger": int(false_trigger),
        "false_trigger_rate": float(false_trigger / n) if n else 0.0,
        "false_trigger_wilson95_low": float(lo),
        "false_trigger_wilson95_high": float(hi),
        "analog_correct": int(analog_correct),
        "analog_correct_rate": (
            float(analog_correct / n) if n else 0.0),
        "rejected": int(rejected),
        "anomaly_count": int(anomalies),
        "per_class": per_class,
        "per_condition": per_condition,
        "per_snr": per_snr,
        "pred_distribution": dict(Counter(
            str(r.get("pred_name")) for r in rows)),
        "note": (
            "控制窗不进数字分母；false_trigger = 预测为任一数字叶。"),
    }


def _counts_audit_digital(
    rows: Sequence[Dict], conditions: Sequence[str],
) -> Dict:
    n = len(rows)
    expected = _expected_counts()
    by_cond = Counter(str(r["condition_id"]) for r in rows)
    by_class = Counter(str(r["class_name"]) for r in rows)
    by_snr = Counter(f"{float(r['snr_db']):g}" for r in rows)
    by_class_cond = Counter(
        (str(r["class_name"]), str(r["condition_id"])) for r in rows)
    by_class_snr = Counter(
        (str(r["class_name"]), f"{float(r['snr_db']):g}") for r in rows)
    keys = Counter(
        (str(r["recording_id"]), int(r["window_index"])) for r in rows)
    duplicate_keys = [k for k, v in keys.items() if v > 1]
    expected_per_rate = EXPECTED_WINDOWS_PER_RATE
    expected_per_class = int(
        expected["final_digital_windows_per_class"])
    expected_per_snr = int(expected["final_digital_windows_per_snr"])
    expected_per_class_rate = int(
        len(C.SNR_LEVELS_DB) * C.DIGITAL_RECORDINGS_PER_CELL
        * C.N_WINDOWS_PER_RECORDING)
    expected_per_class_snr = int(
        len(C.FINAL_CONDITIONS) * C.DIGITAL_RECORDINGS_PER_CELL
        * C.N_WINDOWS_PER_RECORDING)
    checks = {
        "n_digital_windows": int(n),
        "expected_digital_windows": EXPECTED_DIGITAL_WINDOWS,
        "n_ok": bool(n == EXPECTED_DIGITAL_WINDOWS),
        "per_rate": {
            c: {"n": int(by_cond.get(c, 0)),
                "expected": expected_per_rate,
                "ok": bool(by_cond.get(c, 0) == expected_per_rate)}
            for c in C.FINAL_CONDITIONS},
        "per_class": {
            cls: {"n": int(by_class.get(cls, 0)),
                  "expected": expected_per_class,
                  "ok": bool(by_class.get(cls, 0) == expected_per_class)}
            for cls in C.DIGITAL_CLASSES},
        "per_snr": {
            s: {"n": int(by_snr.get(s, 0)),
                "expected": expected_per_snr,
                "ok": bool(by_snr.get(s, 0) == expected_per_snr)}
            for s in [f"{float(v):g}" for v in C.SNR_LEVELS_DB]},
        "per_class_rate_all_ok": bool(all(
            by_class_cond.get((cls, c), 0) == expected_per_class_rate
            for cls in C.DIGITAL_CLASSES for c in C.FINAL_CONDITIONS)),
        "per_class_snr_all_ok": bool(all(
            by_class_snr.get((cls, f"{float(s):g}"), 0)
            == expected_per_class_snr
            for cls in C.DIGITAL_CLASSES for s in C.SNR_LEVELS_DB)),
        "duplicate_window_keys": [list(k) for k in duplicate_keys[:10]],
        "duplicate_window_key_count": int(len(duplicate_keys)),
        "window_index_range_ok": bool(all(
            0 <= int(r["window_index"]) < C.N_WINDOWS_PER_RECORDING
            for r in rows)),
        "all_conditions_in_registry": bool(
            set(by_cond).issubset(set(conditions))),
    }
    checks["passed"] = bool(
        checks["n_ok"]
        and all(v["ok"] for v in checks["per_rate"].values())
        and all(v["ok"] for v in checks["per_class"].values())
        and all(v["ok"] for v in checks["per_snr"].values())
        and checks["per_class_rate_all_ok"]
        and checks["per_class_snr_all_ok"]
        and not duplicate_keys
        and checks["window_index_range_ok"])
    return checks


def _counts_audit_controls(rows: Sequence[Dict]) -> Dict:
    n = len(rows)
    by_class = Counter(str(r["class_name"]) for r in rows)
    by_cond = Counter(str(r["condition_id"]) for r in rows)
    by_snr = Counter(f"{float(r['snr_db']):g}" for r in rows)
    expected_per_class = int(
        len(C.FINAL_CONDITIONS) * len(C.SNR_LEVELS_DB)
        * C.CONTROL_RECORDINGS_PER_CELL * C.N_WINDOWS_PER_RECORDING)
    expected_per_rate = int(
        len(C.CONTROL_CLASSES) * len(C.SNR_LEVELS_DB)
        * C.CONTROL_RECORDINGS_PER_CELL * C.N_WINDOWS_PER_RECORDING)
    expected_per_snr = int(
        len(C.FINAL_CONDITIONS) * len(C.CONTROL_CLASSES)
        * C.CONTROL_RECORDINGS_PER_CELL * C.N_WINDOWS_PER_RECORDING)
    checks = {
        "n_control_windows": int(n),
        "expected_control_windows": EXPECTED_CONTROL_WINDOWS,
        "n_ok": bool(n == EXPECTED_CONTROL_WINDOWS),
        "per_class": {
            cls: {"n": int(by_class.get(cls, 0)),
                  "expected": expected_per_class,
                  "ok": bool(by_class.get(cls, 0) == expected_per_class)}
            for cls in C.CONTROL_CLASSES},
        "per_rate": {
            c: {"n": int(by_cond.get(c, 0)),
                "expected": expected_per_rate,
                "ok": bool(by_cond.get(c, 0) == expected_per_rate)}
            for c in C.FINAL_CONDITIONS},
        "per_snr": {
            s: {"n": int(by_snr.get(s, 0)),
                "expected": expected_per_snr,
                "ok": bool(by_snr.get(s, 0) == expected_per_snr)}
            for s in [f"{float(v):g}" for v in C.SNR_LEVELS_DB]},
    }
    checks["passed"] = bool(
        checks["n_ok"]
        and all(v["ok"] for v in checks["per_class"].values())
        and all(v["ok"] for v in checks["per_rate"].values())
        and all(v["ok"] for v in checks["per_snr"].values()))
    return checks


# ============================================================
# 数据收集 / 预测 / 逐窗输出
# ============================================================

def _make_task(
    *,
    split: str,
    condition_id: str,
    condition: Dict,
    class_name: str,
    class_index: int,
    snr_db: float,
    recording_index: int,
    recording_id: str,
    is_control: bool,
) -> Dict:
    return {
        "split": split,
        "condition_id": condition_id,
        "condition": dict(condition),
        "class_name": class_name,
        "class_index": int(class_index),
        "snr_db": float(snr_db),
        "recording_index": int(recording_index),
        "recording_id": recording_id,
        "is_control": bool(is_control),
    }


def _preflight_tasks(
    conditions: Sequence[str],
    *,
    snr_db: float,
    recordings_per_cell: int,
    index_base: int,
    include_controls: bool = True,
) -> Tuple[List[Dict], List[Dict]]:
    digital: List[Dict] = []
    controls: List[Dict] = []
    for cond_id in conditions:
        if cond_id not in C.RATE_CONDITIONS:
            raise ValueError(f"未知 dev 条件: {cond_id}")
        cond = dict(C.RATE_CONDITIONS[cond_id])
        if cond.get("split") != "dev":
            raise RuntimeError(
                f"preflight 只允许 dev 条件，{cond_id} 不是 dev")
        cond["split"] = "dev"
        for cls in C.DIGITAL_CLASSES:
            for k in range(int(recordings_per_cell)):
                idx = int(index_base) + k
                digital.append(_make_task(
                    split="dev", condition_id=cond_id, condition=cond,
                    class_name=cls,
                    class_index=C.MODEL_CLASSES.index(cls),
                    snr_db=float(snr_db), recording_index=idx,
                    recording_id=f"preflight_{cond_id}_{cls}_{snr_db:g}_{idx}",
                    is_control=False))
        if include_controls:
            for cls in C.CONTROL_CLASSES:
                for k in range(int(recordings_per_cell)):
                    idx = int(index_base) + k
                    controls.append(_make_task(
                        split="dev", condition_id=cond_id,
                        condition=cond, class_name=cls,
                        class_index=C.MODEL_CLASSES.index(cls),
                        snr_db=float(snr_db), recording_index=idx,
                        recording_id=(
                            f"preflight_{cond_id}_{cls}_{snr_db:g}_{idx}"),
                        is_control=True))
    return digital, controls


def _anchor_tasks(*, recordings: int = 1) -> List[Dict]:
    cond = {
        "fs_hz": ANCHOR_FS_HZ,
        "rs_hz": ANCHOR_FS_HZ * ANCHOR_RHO,
        "rho": ANCHOR_RHO,
        "split": "dev",
        "label": "training-domain sanity anchor (diagnostic only)",
    }
    tasks = []
    for cls in C.DIGITAL_CLASSES:
        for k in range(int(recordings)):
            idx = PREFLIGHT_RECORDING_INDEX_BASE + 100 + k
            tasks.append(_make_task(
                split="dev", condition_id="PRE_ANCHOR_r01034",
                condition=cond, class_name=cls,
                class_index=C.MODEL_CLASSES.index(cls),
                snr_db=ANCHOR_SNR_DB, recording_index=idx,
                recording_id=f"anchor_{cls}_{idx}", is_control=False))
    return tasks


def _final_tasks(registry: Dict) -> Tuple[List[Dict], List[Dict]]:
    """严格按终验注册表的 recording_plan 构造任务。"""
    plan = registry.get("recording_plan") or {}
    digital_entries = list(plan.get("digital") or [])
    control_entries = list(plan.get("controls") or [])
    if len(digital_entries) != EXPECTED_DIGITAL_RECORDINGS:
        raise RuntimeError(
            f"终验数字录波数 {len(digital_entries)} != "
            f"{EXPECTED_DIGITAL_RECORDINGS}")
    if len(control_entries) != EXPECTED_CONTROL_RECORDINGS:
        raise RuntimeError(
            f"终验控制录波数 {len(control_entries)} != "
            f"{EXPECTED_CONTROL_RECORDINGS}")

    def make(entry: Dict, is_control: bool) -> Dict:
        cond_id = str(entry["condition_id"])
        if cond_id not in C.FINAL_CONDITIONS:
            raise RuntimeError(f"终验计划含未知条件 {cond_id}")
        cond = dict(C.RATE_CONDITIONS[cond_id])
        if cond.get("split") != "final":
            raise RuntimeError(f"{cond_id} 不是 final 条件")
        cls = str(entry["class_name"])
        if is_control:
            if cls not in C.CONTROL_CLASSES:
                raise RuntimeError(f"终验控制类别异常: {cls}")
        elif cls not in C.DIGITAL_CLASSES:
            raise RuntimeError(f"终验数字类别异常: {cls}")
        return _make_task(
            split="final", condition_id=cond_id, condition=cond,
            class_name=cls, class_index=C.MODEL_CLASSES.index(cls),
            snr_db=float(entry["snr_db"]),
            recording_index=int(entry["recording_index"]),
            recording_id=str(entry["recording_id"]),
            is_control=is_control)

    return ([make(e, False) for e in digital_entries],
            [make(e, True) for e in control_entries])


def _collect_task_frames(
    tasks: Sequence[Dict],
    *,
    stage: str,
    allow_final: bool,
) -> List[Dict]:
    """生成/量化/分帧；每任务固定 8 窗，失败时记录错误。"""
    collected: List[Dict] = []
    for task in tasks:
        entry: Dict = {
            "task": task,
            "ok": False,
            "error": "",
            "frames": None,
            "windows": [],
            "rec_meta": {},
            "framed_meta": {},
            "int16_grid": None,
        }
        try:
            rec = _generate_checked(
                split=task["split"],
                condition_id=task["condition_id"],
                condition=task["condition"],
                class_name=task["class_name"],
                snr_db=task["snr_db"],
                recording_index=task["recording_index"],
                allow_final=allow_final)
            quant = quantize_q15(rec["x"], C.Q15_SCALE)
            framed = build_mode_frames(
                quant["y"], mode_name="grid",
                mode_cfg=C.MODES["grid"],
                rho=float(task["condition"]["rho"]),
                source_quant_stats=quant["stats"])
            frames = np.asarray(framed["frames"], dtype=np.float32)
            if frames.shape != (
                    C.N_WINDOWS_PER_RECORDING, 2, C.FRAME_LEN):
                raise RuntimeError(
                    f"帧形状异常: {frames.shape}")
            if int(framed["meta"]["n_windows"]) != (
                    C.N_WINDOWS_PER_RECORDING):
                raise RuntimeError(
                    f"窗数异常: {framed['meta']['n_windows']}")
            if int(framed["meta"]["tail_samples"]) != 0:
                raise RuntimeError(
                    f"原网格尾窗异常: {framed['meta']['tail_samples']}")
            int16_grid = np.asarray(quant["int16"]).reshape(
                2, C.N_WINDOWS_PER_RECORDING,
                C.FRAME_LEN).transpose(1, 0, 2).astype(np.int16)
            rebuilt = (
                int16_grid.astype(np.float32)
                / np.float32(C.Q15_FULL_SCALE))
            if not np.array_equal(rebuilt, frames):
                raise RuntimeError(
                    "int16/32768 不能逐位重建推理帧")
            entry.update({
                "ok": True,
                "frames": frames,
                "windows": list(framed["windows"]),
                "rec_meta": dict(rec["meta"]),
                "framed_meta": dict(framed["meta"]),
                "int16_grid": int16_grid,
            })
        except Exception as exc:
            entry["error"] = (
                f"{type(exc).__name__}: {exc}")
        collected.append(entry)
    return collected


def _predict_collected(
    clf,
    collected: Sequence[Dict],
    *,
    stage: str,
    batch_size: int,
) -> Tuple[List[Dict], List[Dict], np.ndarray]:
    """把成功任务的帧拼接后按批预测；返回数字/控制行与 int16 矩阵。"""
    X_parts: List[np.ndarray] = []
    mapping: List[Tuple[int, int]] = []
    for ti, entry in enumerate(collected):
        if entry["ok"]:
            frames = entry["frames"]
            for k in range(frames.shape[0]):
                X_parts.append(frames[k:k + 1])
                mapping.append((ti, k))
    if X_parts:
        X_all = np.concatenate(X_parts, axis=0).astype(np.float32)
        results, pred_errors = _safe_predict_detailed(
            clf, X_all, batch_size=batch_size, stage=stage)
    else:
        X_all = np.empty((0, 2, C.FRAME_LEN), dtype=np.float32)
        results, pred_errors = [], []

    digital_rows: List[Dict] = []
    control_rows: List[Dict] = []
    int16_rows: List[np.ndarray] = []
    result_pos = 0
    for entry in collected:
        task = entry["task"]
        if not entry["ok"]:
            for k in range(C.N_WINDOWS_PER_RECORDING):
                win = {
                    "window_index": k,
                    "window_sha256": "",
                    "orig_start_sample": float(k * C.FRAME_LEN),
                    "orig_end_sample": float((k + 1) * C.FRAME_LEN),
                    "mode_start_sample": int(k * C.FRAME_LEN),
                    "mode_end_sample": int((k + 1) * C.FRAME_LEN),
                    "resample_multiplier": 1.0,
                }
                fake_i16 = np.zeros((2, C.FRAME_LEN), dtype=np.int16)
                if task["is_control"]:
                    row = _control_row(
                        stage=stage, split=task["split"],
                        preflight=bool(stage != "formal"), task=task,
                        window=win, rec_meta={}, framed_meta={},
                        int16_window=fake_i16, trace=None, trace_idx=0,
                        predicate_error=entry["error"])
                    control_rows.append(row)
                else:
                    row = _digital_row(
                        stage=stage, split=task["split"],
                        preflight=bool(stage != "formal"), task=task,
                        window=win, rec_meta={}, framed_meta={},
                        int16_window=fake_i16, trace=None, trace_idx=0,
                        predicate_error=entry["error"])
                    digital_rows.append(row)
            continue
        for k in range(C.N_WINDOWS_PER_RECORDING):
            trace, tidx = results[result_pos]
            pred_error = pred_errors[result_pos]
            result_pos += 1
            win = entry["windows"][k]
            i16 = entry["int16_grid"][k]
            if task["is_control"]:
                row = _control_row(
                    stage=stage, split=task["split"],
                    preflight=bool(stage != "formal"), task=task,
                    window=win, rec_meta=entry["rec_meta"],
                    framed_meta=entry["framed_meta"],
                    int16_window=i16, trace=trace, trace_idx=tidx,
                    predicate_error=pred_error)
                control_rows.append(row)
            else:
                row = _digital_row(
                    stage=stage, split=task["split"],
                    preflight=bool(stage != "formal"), task=task,
                    window=win, rec_meta=entry["rec_meta"],
                    framed_meta=entry["framed_meta"],
                    int16_window=i16, trace=trace, trace_idx=tidx,
                    predicate_error=pred_error)
                digital_rows.append(row)
            int16_rows.append(i16)
    return digital_rows, control_rows, X_all


def _write_npz_atomic(path: str, **arrays) -> str:
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)
    return path


def _make_vectors_npz(
    path: str,
    rows: Sequence[Dict],
    collected: Sequence[Dict],
    *,
    is_control: bool,
) -> Dict:
    """保存正式 int16 输入与预测向量；只用于包复现，不随零售包发。"""
    # 行顺序与 collected 的窗顺序一致；直接按行记录 int16。
    by_key: Dict[Tuple[str, int], np.ndarray] = {}
    for entry in collected:
        if not entry["ok"]:
            continue
        task = entry["task"]
        for k in range(entry["int16_grid"].shape[0]):
            by_key[(str(task["recording_id"]), int(k))] = (
                entry["int16_grid"][k])
    n = len(rows)
    iq = np.zeros((n, 2, C.FRAME_LEN), dtype=np.int16)
    valid = np.zeros(n, dtype=bool)
    for i, row in enumerate(rows):
        key = (str(row["recording_id"]), int(row["window_index"]))
        item = by_key.get(key)
        if item is not None:
            iq[i] = item
            valid[i] = True
    arrays = {
        "iq_int16": iq,
        "valid": valid,
        "y_true": np.asarray(
            [int(r["truth_index"]) for r in rows], dtype=np.int32),
        "pred": np.asarray(
            [int(r["pred_index"]) for r in rows], dtype=np.int32),
        "pred_name": np.asarray(
            [str(r["pred_name"]) for r in rows], dtype="<U9"),
        "correct": np.asarray(
            [bool(r["correct"]) for r in rows], dtype=bool),
        "condition_id": np.asarray(
            [str(r["condition_id"]) for r in rows], dtype="<U16"),
        "class_name": np.asarray(
            [str(r["class_name"]) for r in rows], dtype="<U16"),
        "snr_db": np.asarray(
            [float(r["snr_db"]) for r in rows], dtype=np.float32),
        "recording_id": np.asarray(
            [str(r["recording_id"]) for r in rows], dtype="<U64"),
        "recording_index": np.asarray(
            [int(r["recording_index"]) for r in rows], dtype=np.int32),
        "window_index": np.asarray(
            [int(r["window_index"]) for r in rows], dtype=np.int32),
        "orig_start_sample": np.asarray(
            [int(round(float(r["orig_start_sample"]))) for r in rows],
            dtype=np.int32),
        "orig_end_sample": np.asarray(
            [int(round(float(r["orig_end_sample"]))) for r in rows],
            dtype=np.int32),
        "window_sha256": np.asarray(
            [str(r["window_sha256"]) for r in rows], dtype="<U64"),
        "int16_sha256": np.asarray(
            [str(r["int16_sha256"]) for r in rows], dtype="<U64"),
        "anomaly": np.asarray(
            [bool(r["anomaly"]) for r in rows], dtype=bool),
        "is_control": np.asarray(
            [bool(is_control)] * n, dtype=bool),
        "q15_full_scale": np.asarray(C.Q15_FULL_SCALE, dtype=np.float64),
    }
    if is_control:
        arrays["truth_name"] = np.asarray(
            [str(r["truth_name"]) for r in rows], dtype="<U16")
        arrays["false_trigger"] = np.asarray(
            [bool(r["false_trigger"]) for r in rows], dtype=bool)
        arrays["analog_correct"] = np.asarray(
            [bool(r["analog_correct"]) for r in rows], dtype=bool)
    _write_npz_atomic(path, **arrays)
    return {
        "path": path,
        "sha256": sha256_file(path),
        "n": int(n),
        "n_valid_int16": int(valid.sum()),
        "n_missing_int16": int(n - valid.sum()),
        "is_control": bool(is_control),
        "note": (
            "iq_int16 为正式入口 int16 输入；float32 帧 = "
            "iq_int16 / 32768；pred 为期望预测。该向量不随零售包发布。"),
    }


def _read_csv_rows(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _csv_bool(value: str) -> bool:
    return str(value).strip().lower() in ("1", "true", "yes")


def _recompute_from_artifacts(
    *,
    summary: Dict,
    csv_path: str,
    npz_path: Optional[str],
    class_names: Sequence[str],
    conditions: Sequence[str],
    is_control: bool,
) -> Dict:
    """从落盘预测重算准确率，与 summary 交叉核对。"""
    out: Dict = {"errors": [], "warnings": [], "passed": False}
    rows = _read_csv_rows(csv_path)
    csv_n = len(rows)
    csv_correct = sum(1 for r in rows if _csv_bool(r.get("correct", "")))
    out["csv"] = {
        "path": csv_path,
        "sha256": sha256_file(csv_path),
        "n": int(csv_n),
        "correct": int(csv_correct),
        "accuracy": float(csv_correct / csv_n) if csv_n else 0.0,
    }
    summary_n = int(summary.get("denominator", -1))
    summary_correct = int(summary.get("correct", -1)) if not is_control \
        else int(summary.get("false_trigger", -1))
    if is_control:
        out["summary_metric"] = {
            "n": summary_n, "false_trigger": summary_correct,
            "false_trigger_rate": summary.get("false_trigger_rate"),
        }
    else:
        out["summary_metric"] = {
            "n": summary_n, "correct": summary_correct,
            "accuracy": summary.get("accuracy"),
        }
    if csv_n != summary_n:
        out["errors"].append(
            f"CSV 行数 {csv_n} != summary 分母 {summary_n}")
    if is_control:
        if csv_correct != summary_correct:
            out["errors"].append(
                f"CSV false_trigger {csv_correct} != summary "
                f"{summary_correct}")
    else:
        if csv_correct != summary_correct:
            out["errors"].append(
                f"CSV correct {csv_correct} != summary {summary_correct}")
    # 按类别/速率/SNR 重算，和 summary 的 per_* 对比。
    def group_acc(key_fn):
        d = {}
        for r in rows:
            key = key_fn(r)
            d.setdefault(key, [0, 0])
            d[key][0] += 1
            if is_control:
                d[key][1] += int(_csv_bool(r.get("false_trigger", "")))
            else:
                d[key][1] += int(_csv_bool(r.get("correct", "")))
        return d
    csv_by_class = group_acc(lambda r: r["class_name"])
    csv_by_cond = group_acc(lambda r: r["condition_id"])
    csv_by_snr = group_acc(lambda r: f"{float(r['snr_db']):g}")
    mismatch = []
    if not is_control:
        for cls in class_names:
            if cls not in summary.get("per_class", {}):
                continue
            s = summary["per_class"][cls]
            c = csv_by_class.get(cls, [0, 0])
            if s["n"] != c[0] or s["correct"] != c[1]:
                mismatch.append(f"class {cls}")
        for cond in conditions:
            if cond not in summary.get("per_condition", {}):
                continue
            s = summary["per_condition"][cond]
            c = csv_by_cond.get(cond, [0, 0])
            if s["n"] != c[0] or s["correct"] != c[1]:
                mismatch.append(f"condition {cond}")
        for snr in summary.get("per_snr", {}):
            s = summary["per_snr"][snr]
            c = csv_by_snr.get(snr, [0, 0])
            if s["n"] != c[0] or s["correct"] != c[1]:
                mismatch.append(f"snr {snr}")
    else:
        for cls in class_names:
            if cls not in summary.get("per_class", {}):
                continue
            s = summary["per_class"][cls]
            c = csv_by_class.get(cls, [0, 0])
            if s["n"] != c[0] or s["false_trigger"] != c[1]:
                mismatch.append(f"control class {cls}")
        for cond in conditions:
            if cond not in summary.get("per_condition", {}):
                continue
            s = summary["per_condition"][cond]
            c = csv_by_cond.get(cond, [0, 0])
            if s["n"] != c[0] or s["false_trigger"] != c[1]:
                mismatch.append(f"control condition {cond}")
        for snr in summary.get("per_snr", {}):
            s = summary["per_snr"][snr]
            c = csv_by_snr.get(snr, [0, 0])
            if s["n"] != c[0] or s["false_trigger"] != c[1]:
                mismatch.append(f"control snr {snr}")
    out["per_group_mismatches"] = mismatch
    if mismatch:
        out["errors"].append(
            f"CSV 重算与 summary 分层计数不一致: {mismatch[:10]}")
    # NPZ 重算（正式阶段）。
    if npz_path and os.path.isfile(npz_path):
        d = np.load(npz_path, allow_pickle=False)
        y = np.asarray(d["y_true"], dtype=np.int64)
        pred = np.asarray(d["pred"], dtype=np.int64)
        valid = np.asarray(d["valid"], dtype=bool)
        cond = [str(v) for v in np.asarray(d["condition_id"]).tolist()]
        cls = [str(v) for v in np.asarray(d["class_name"]).tolist()]
        snr = np.asarray(d["snr_db"], dtype=np.float64)
        npz_n = int(len(y))
        npz_correct = int(np.sum(pred == y)) if not is_control else int(
            np.sum(np.asarray(d["false_trigger"], dtype=bool)))
        out["npz"] = {
            "path": npz_path,
            "sha256": sha256_file(npz_path),
            "n": npz_n,
            "correct_metric": npz_correct,
            "n_valid_int16": int(valid.sum()),
            "condition_ids": sorted(set(cond)),
            "class_names": sorted(set(cls)),
            "snr_values": sorted({float(v) for v in snr}),
        }
        if npz_n != summary_n:
            out["errors"].append(
                f"NPZ 行数 {npz_n} != summary 分母 {summary_n}")
        if npz_correct != summary_correct:
            out["errors"].append(
                f"NPZ 重算 {npz_correct} != summary {summary_correct}")
        if not is_control:
            npz_by_class = Counter(cls)
            npz_correct_by_class = Counter(
                c for c, p, t in zip(cls, pred, y) if p == t)
            for name in class_names:
                if name not in summary.get("per_class", {}):
                    continue
                s = summary["per_class"][name]
                if (npz_by_class.get(name, 0) != s["n"]
                        or npz_correct_by_class.get(name, 0)
                        != s["correct"]):
                    out["errors"].append(
                        f"NPZ 类别 {name} 重算与 summary 不一致")
                    break
        # 用 NPZ int16/32768 重建帧并核对 window_sha256。
        iq = np.asarray(d["iq_int16"])
        win_sha = [str(v) for v in np.asarray(d["window_sha256"]).tolist()]
        hash_bad = 0
        for i in range(npz_n):
            if not valid[i]:
                continue
            rebuilt = (
                iq[i].astype(np.float32)
                / np.float32(C.Q15_FULL_SCALE))
            h = sha256_bytes(rebuilt.tobytes(order="C"))
            if h != win_sha[i]:
                hash_bad += 1
        out["int16_rebuild_window_hash_mismatch"] = int(hash_bad)
        if hash_bad:
            out["errors"].append(
                f"NPZ int16 重建帧与 window_sha256 不一致: {hash_bad} 窗")
    out["passed"] = bool(not out["errors"])
    return out


# ============================================================
# Dev preflight（只用 dev 条件 + 独立额外种子）
# ============================================================

def _parse_csv_list(text: str) -> List[str]:
    return [item.strip() for item in str(text).split(",") if item.strip()]


def _validate_dev_conditions(conditions: Sequence[str]) -> None:
    for cond in conditions:
        if cond not in C.RATE_CONDITIONS:
            raise ValueError(f"未知 dev 条件: {cond}")
        if C.RATE_CONDITIONS[cond].get("split") != "dev":
            raise ValueError(f"{cond} 不是 dev 条件；preflight 禁止 final")


def _rows_to_csv(path: str, rows: Sequence[Dict],
                 fields: Sequence[str]) -> str:
    write_csv(path, rows, fields)
    return path


def _snr_audit(rows: Sequence[Dict]) -> Dict:
    """按条件汇总标称复样点 SNR、实测值与 Es/N0 审计换算。"""
    out: Dict = {}
    by_cond: Dict[str, List[Dict]] = {}
    for r in rows:
        by_cond.setdefault(str(r["condition_id"]), []).append(r)
    for cond, sub in by_cond.items():
        nominal = sorted({float(r["snr_db"]) for r in sub})
        targets = [float(r.get("sample_snr_db_target", float("nan")))
                   for r in sub]
        measured = [float(r.get("sample_snr_db_measured", float("nan")))
                    for r in sub]
        finite_t = [v for v in targets if math.isfinite(v)]
        finite_m = [v for v in measured if math.isfinite(v)]
        rho = _rho_for_condition(cond)
        esn0_shift = (
            -10.0 * math.log10(rho)
            if rho > 0 and math.isfinite(rho) else float("nan"))
        out[cond] = {
            "rho": rho,
            "nominal_sample_snr_db": nominal,
            "esn0_equivalent_shift_db": esn0_shift,
            "esn0_equivalent_target_mean_db": (
                float(np.mean(finite_t) + esn0_shift)
                if finite_t and math.isfinite(esn0_shift) else None),
            "sample_snr_target_mean_db": (
                float(np.mean(finite_t)) if finite_t else None),
            "sample_snr_measured_mean_db": (
                float(np.mean(finite_m)) if finite_m else None),
            "sample_snr_measured_min_db": (
                float(np.min(finite_m)) if finite_m else None),
            "sample_snr_measured_max_db": (
                float(np.max(finite_m)) if finite_m else None),
            "measured_minus_target_mean_db": (
                float(np.mean(np.asarray(finite_m) - np.asarray(finite_t)))
                if len(finite_m) == len(finite_t) and finite_m else None),
        }
    return out


def _run_task_set(
    clf,
    tasks: Sequence[Dict],
    *,
    stage: str,
    batch_size: int,
    allow_final: bool = False,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    collected = _collect_task_frames(
        tasks, stage=stage, allow_final=allow_final)
    digital_rows, control_rows, _ = _predict_collected(
        clf, collected, stage=stage, batch_size=batch_size)
    return collected, digital_rows, control_rows


def run_dev_preflight(
    clf,
    args,
    *,
    out_dir: str,
) -> Dict:
    """dev 条件独立额外种子小样本；仅诊断，不进正式分母。"""
    conditions = _parse_csv_list(args.preflight_conditions)
    _validate_dev_conditions(conditions)
    snr_db = float(args.preflight_snr)
    n_rec = int(args.preflight_recordings_per_cell)
    index_base = int(args.preflight_recording_index_base)
    digital_tasks, control_tasks = _preflight_tasks(
        conditions, snr_db=snr_db, recordings_per_cell=n_rec,
        index_base=index_base, include_controls=True)
    all_tasks = digital_tasks + control_tasks
    t0 = time.perf_counter()
    collected, digital_rows, control_rows = _run_task_set(
        clf, all_tasks, stage="preflight",
        batch_size=int(args.max_batch))
    elapsed = time.perf_counter() - t0

    digital_path = os.path.join(out_dir, "preflight_dev_per_window.csv")
    control_path = os.path.join(
        out_dir, "preflight_controls_per_window.csv")
    _rows_to_csv(digital_path, digital_rows, DIGITAL_WINDOW_FIELDS)
    _rows_to_csv(control_path, control_rows, CONTROL_WINDOW_FIELDS)

    digital_summary = summarize_digital_rows(
        digital_rows, conditions=conditions, include_rate_snr=True)
    control_summary = summarize_control_rows(
        control_rows, conditions=conditions)

    # 训练域速率 sanity anchor（仅诊断）。
    anchor_info: Optional[Dict] = None
    if not args.skip_anchor:
        anchor_tasks = _anchor_tasks(
            recordings=int(args.anchor_recordings))
        anchor_collected, anchor_rows, _ = _run_task_set(
            clf, anchor_tasks, stage="preflight",
            batch_size=int(args.max_batch))
        anchor_path = os.path.join(
            out_dir, "preflight_anchor_per_window.csv")
        _rows_to_csv(anchor_path, anchor_rows, DIGITAL_WINDOW_FIELDS)
        anchor_summary = summarize_digital_rows(
            anchor_rows, conditions=("PRE_ANCHOR_r01034",),
            include_rate_snr=False,
            rho_map={"PRE_ANCHOR_r01034": ANCHOR_RHO})
        anchor_info = {
            "diagnostic_only": True,
            "not_in_benchmark_denominator": True,
            "condition_id": "PRE_ANCHOR_r01034",
            "rho": ANCHOR_RHO,
            "fs_hz": ANCHOR_FS_HZ,
            "snr_db": ANCHOR_SNR_DB,
            "n_recordings": len(anchor_tasks),
            "n_windows": len(anchor_rows),
            "csv_path": anchor_path,
            "csv_sha256": sha256_file(anchor_path),
            "summary": anchor_summary,
        }

    expected_digital = len(digital_tasks) * C.N_WINDOWS_PER_RECORDING
    expected_controls = len(control_tasks) * C.N_WINDOWS_PER_RECORDING
    anomalies = (
        int(digital_summary.get("anomaly_count", 0))
        + int(control_summary.get("anomaly_count", 0)))
    checks = {
        "conditions": conditions,
        "snr_db": snr_db,
        "recordings_per_cell": n_rec,
        "recording_index_base": index_base,
        "extra_seed_note": (
            "录波 index 使用 900000 基址，独立于预登记 dev 0..3 与候选"
            "训练 1000/5000 基址；种子由 split/condition/class/snr/"
            "index/purpose 派生。"),
        "n_digital_tasks": len(digital_tasks),
        "n_control_tasks": len(control_tasks),
        "n_digital_windows": len(digital_rows),
        "expected_digital_windows": int(expected_digital),
        "n_control_windows": len(control_rows),
        "expected_control_windows": int(expected_controls),
        "digital_windows_ok": bool(len(digital_rows) == expected_digital),
        "control_windows_ok": bool(len(control_rows) == expected_controls),
        "anomalies": int(anomalies),
        "anomalies_zero": bool(anomalies == 0),
        "all_preflight_conditions_dev": True,
        "final_iq_generated": False,
        "final_windows_scored": 0,
    }
    checks["passed"] = bool(
        checks["digital_windows_ok"]
        and checks["control_windows_ok"]
        and checks["anomalies_zero"])
    return {
        "schema": SCHEMA_PREFLIGHT,
        "created_at": now_iso(),
        "diagnostic_only": True,
        "not_used_for_formal_pass_fail": True,
        "final_iq_generated": False,
        "snr_kind": C.SNR_KIND,
        "snr_note": (
            "snr_db is complex-sample SNR; Es/N0-equivalent = "
            "sample_SNR - 10log10(rho) is audit-only"),
        "snr_audit": _snr_audit(digital_rows + control_rows),
        "elapsed_sec": round(elapsed, 3),
        "digital": digital_summary,
        "controls": control_summary,
        "anchor": anchor_info,
        "csv": {
            "digital": {
                "path": digital_path,
                "sha256": sha256_file(digital_path),
            },
            "controls": {
                "path": control_path,
                "sha256": sha256_file(control_path),
            },
        },
        "checks": checks,
    }


# ============================================================
# 契约与 freeze candidate
# ============================================================

def _q(path: str) -> str:
    """Windows/bash 都可用的路径引用（双引号）。"""
    return '"' + str(path).replace('"', '\\"') + '"'


def build_contract(
    args,
    *,
    cfg_check: Optional[Dict],
    reg_check: Optional[Dict],
    model_info: Optional[Dict],
) -> Dict:
    expected = _expected_counts()
    out_dir = os.path.abspath(args.output_dir)
    model_path = os.path.abspath(args.model_path)
    entry_args = ""
    if str(args.entry) == "custom":
        entry_args = (
            f" --entry custom --entry-module "
            f"{_q(os.path.abspath(args.entry_module))} --entry-factory "
            f"{_q(str(args.entry_factory))}")
    asset_mismatch_args = ""
    if not (cfg_check or {}).get(
            "selected_model_matches_config_asset", True):
        asset_mismatch_args = (
            " --allow-benchmark-asset-mismatch "
            "--asset-mismatch-reason \"<coordinator reason>\"")
    precheck_cmd = (
        f"python scripts/accept_digital80.py --stage precheck "
        f"--output-dir {_q(out_dir)} "
        f"--model-path {_q(model_path)} "
        f"--device {_q(str(args.device))} "
        f"--frontend {_q(str(args.frontend))}" + entry_args)
    freeze_cmd = (
        f"python scripts/accept_digital80.py --stage freeze "
        f"--output-dir {_q(out_dir)} "
        f"--model-path {_q(model_path)} "
        f"--device {_q(str(args.device))} "
        f"--frontend {_q(str(args.frontend))} "
        f"--benchmark-config {_q(os.path.abspath(args.benchmark_config))} "
        f"--final-registry {_q(os.path.abspath(args.final_registry))}"
        + entry_args + asset_mismatch_args
        + " --confirm-freeze --confirmed-by coordinator")
    formal_cmd = (
        f"python scripts/accept_digital80.py --stage formal "
        f"--output-dir {_q(out_dir)} "
        f"--model-path {_q(model_path)} "
        f"--freeze-manifest {_q(os.path.abspath(args.freeze_manifest))} "
        f"--device {_q(str(args.device))} "
        f"--frontend {_q(str(args.frontend))}"
        + entry_args + " --allow-final")
    custom_precheck_cmd = (
        f"python scripts/accept_digital80.py --stage precheck "
        f"--output-dir {_q(out_dir)} "
        f"--model-path {_q(model_path)} "
        f"--entry custom --entry-module "
        f"{_q('<candidate_adapter.py>')} --entry-factory build_entry "
        f"--device cpu --frontend {_q(str(args.frontend))}")
    pending = []
    if not (cfg_check or {}).get("present"):
        pending.append(os.path.abspath(args.benchmark_config))
    if not (reg_check or {}).get("present"):
        pending.append(os.path.abspath(args.final_registry))
    if model_info is not None and not model_info.get("model_exists"):
        pending.append(model_path)
    return {
        "schema": SCHEMA_CONTRACT,
        "created_at": now_iso(),
        "objective": (
            "固定 13 类树、从 root 开始、11 个 digital 真类逐窗计分；"
            "F1_r018/F2_r007 共 2112 数字窗；AM/FM 192 控制窗另计；"
            "总体严格 >80%（2112 时最低 1690）。"),
        "official_entry": {
            "loader": (
                "src.classification.radioml2018."
                "load_radioml2018_classifier"),
            "entry_kind": str(args.entry),
            "device": str(args.device),
            "frontend": str(args.frontend),
            "cache_enabled": False,
            "model_path": model_path,
            "predict_call": "classifier.predict_detailed(frames)",
            "predict_input_shape": [None, 2, C.FRAME_LEN],
            "predict_input_dtype": "float32",
            "frame_source": (
                "quantize_q15(x, Q15_SCALE)->int16; "
                "frames = int16.astype(float32) / 32768.0"),
            "q15_scale": float(C.Q15_SCALE),
            "q15_full_scale": float(C.Q15_FULL_SCALE),
            "forbidden_predict_inputs": sorted(FORBIDDEN_PREDICT_ARGS),
            "labels_and_metadata_used_only_after_prediction": True,
            "nominal_snr_kind": C.SNR_KIND,
            "esn0_audit_conversion": (
                "Es/N0_dB = sample_SNR_dB - 10*log10(rho); audit only; "
                "per-window sample_snr_db_target/measured are recorded"),
        },
        "scoring": {
            "tree": "root -> digital -> family -> leaf",
            "true_classes": list(C.DIGITAL_CLASSES),
            "control_classes": list(C.CONTROL_CLASSES),
            "final_conditions": list(C.FINAL_CONDITIONS),
            "snr_levels_db": list(C.SNR_LEVELS_DB),
            "snr_kind": C.SNR_KIND,
            "recordings_per_cell": C.DIGITAL_RECORDINGS_PER_CELL,
            "control_recordings_per_cell":
                C.CONTROL_RECORDINGS_PER_CELL,
            "windows_per_recording": C.N_WINDOWS_PER_RECORDING,
            "digital_windows": EXPECTED_DIGITAL_WINDOWS,
            "digital_windows_per_rate": EXPECTED_WINDOWS_PER_RATE,
            "control_windows": EXPECTED_CONTROL_WINDOWS,
            "strict_accuracy_gt": STRICT_ACCURACY,
            "minimum_correct_at_2112": _strict_min_correct(
                EXPECTED_DIGITAL_WINDOWS),
            "all_windows_scored": True,
            "upstream_misroute_or_rejection_counts_wrong": True,
            "controls_never_enter_digital_denominator": True,
        },
        "expected_counts": expected,
        "commands": {
            "precheck": precheck_cmd,
            "freeze": freeze_cmd,
            "formal": formal_cmd,
            "candidate_custom_precheck_template": custom_precheck_cmd,
        },
        "custom_entry_interface": {
            "reference_adapter": (
                "scripts/digital80_candidate_entry.py:build_entry"),
            "same_directory_artifacts": [
                "checkpoint (per digital80_candidate_config.json)",
                "digital80_candidate_config.json",
                "qam_gate_config.json",
                "model_manifest.json (recommended, from candidate freeze)",
            ],
            "adapter_check_command": (
                "python scripts/digital80_candidate_entry.py "
                "--model-dir models/digital80_remediation_multirate "
                "--device cpu --frontend raw --check --require-manifest"),
            "factory": (
                "build_entry(model_path, model_dir, *, device='cpu', "
                "frontend='raw', use_cache=False) -> object"),
            "factory_optional_kwargs": [
                "device", "frontend", "use_cache", "cache"],
            "required_methods": [
                "predict_detailed(X)",
                "modulation_types",
            ],
            "recommended_methods": ["predict(X)"],
            "predict_detailed_input": {
                "shape": [None, 2, C.FRAME_LEN],
                "dtype": "float32",
                "source": (
                    "int16 Q15 frame / 32768; raw IQ only; no labels/"
                    "SNR/IDs/paths"),
            },
            "predict_detailed_output_required_keys": ["final_pred"],
            "predict_detailed_output_optional_keys": [
                "node_visited", "node_child_pred", "hybrid"],
            "no_cache": True,
            "cpu_only_by_default": True,
            "single_vs_batch_equivalence_required": True,
            "frontend_values": ["raw", "adaptive"],
        },
        "paths": {
            "output_dir": out_dir,
            "benchmark_config": os.path.abspath(args.benchmark_config),
            "final_registry": os.path.abspath(args.final_registry),
            "freeze_manifest": os.path.abspath(args.freeze_manifest),
            "model_path": model_path,
            "candidate_results": os.path.abspath(
                args.candidate_results),
        },
        "pending_paths": pending,
        "isolation": {
            "old_rml_test_used": False,
            "sealed_holdout_used": False,
            "real_captures_used": False,
            "packaging_performed": False,
            "model_training_performed": False,
            "core_files_modified": False,
            "final_iq_generated_outside_formal": False,
        },
    }


def build_freeze_candidate(
    args,
    *,
    source_hashes: Dict[str, str],
    model_info: Optional[Dict],
    cfg_check: Optional[Dict],
    reg_check: Optional[Dict],
    leakage: Dict,
    generator_check: Dict,
    preflight: Dict,
    candidate_metadata: Dict[str, Dict],
) -> Dict:
    pending = []
    if not (cfg_check or {}).get("present"):
        pending.append({
            "path": os.path.abspath(args.benchmark_config),
            "reason": "基准冻结配置尚未生成",
        })
    elif not (cfg_check or {}).get("passed"):
        pending.append({
            "path": os.path.abspath(args.benchmark_config),
            "reason": "基准配置校验未通过",
        })
    if not (reg_check or {}).get("present"):
        pending.append({
            "path": os.path.abspath(args.final_registry),
            "reason": "终验注册表尚未生成",
        })
    elif not (reg_check or {}).get("passed"):
        pending.append({
            "path": os.path.abspath(args.final_registry),
            "reason": "终验注册表校验未通过",
        })
    if model_info is None or not model_info.get("loaded"):
        pending.append({
            "path": os.path.abspath(args.model_path),
            "reason": "候选模型尚未加载成功",
        })
    if not leakage.get("passed"):
        pending.append({
            "path": "leakage_checks",
            "reason": "无泄漏检查未通过",
        })
    ready = bool(
        (cfg_check or {}).get("passed")
        and (reg_check or {}).get("passed")
        and (model_info or {}).get("passed")
        and leakage.get("passed")
        and generator_check.get("passed")
        and preflight.get("checks", {}).get("passed"))
    return {
        "schema": "digital80.acceptance.freeze_candidate.v1",
        "created_at": now_iso(),
        "confirmed": False,
        "confirmed_by": None,
        "ready_for_freeze": ready,
        "purpose": (
            "digital80 数字分支独立终验的冻结候选；协调者审阅并"
            "确认后由 --stage freeze --confirm-freeze 冻结。"),
        "selected_model": {
            "path": os.path.abspath(args.model_path),
            "sha256": (model_info or {}).get("model_sha256"),
            "entry_kind": str(args.entry),
            "device": str(args.device),
            "frontend": str(args.frontend),
            "cache_enabled": False,
            "loader": (model_info or {}).get("loader"),
            "modulation_types": (model_info or {}).get(
                "modulation_types"),
            "tree_contract": (model_info or {}).get(
                "tree_contract"),
            "predict_signatures": (model_info or {}).get(
                "predict_signatures"),
            "candidate_model_manifest": (model_info or {}).get(
                "candidate_model_manifest"),
            "model_freeze": (model_info or {}).get("model_freeze"),
        },
        "benchmark_config": {
            "path": os.path.abspath(args.benchmark_config),
            "sha256": (cfg_check or {}).get("sha256"),
            "canonical_sha256": (cfg_check or {}).get(
                "canonical_sha256"),
            "sha256_file_matches": (cfg_check or {}).get(
                "sha256_file_matches"),
            "passed": (cfg_check or {}).get("passed", False),
            "key_config": (cfg_check or {}).get("key_config"),
        },
        "final_registry": {
            "path": os.path.abspath(args.final_registry),
            "sha256": (reg_check or {}).get("sha256"),
            "canonical_sha256": (reg_check or {}).get(
                "canonical_sha256"),
            "sha256_file_matches": (reg_check or {}).get(
                "sha256_file_matches"),
            "passed": (reg_check or {}).get("passed", False),
            "counts": (reg_check or {}).get("counts"),
            "plan_summary": (reg_check or {}).get("plan_summary"),
        },
        "source_hashes": source_hashes,
        "candidate_metadata": candidate_metadata,
        "leakage_checks": leakage,
        "generator_contract": generator_check,
        "dev_preflight": {
            "diagnostic_only": True,
            "checks": preflight.get("checks"),
            "digital_accuracy": preflight.get(
                "digital", {}).get("accuracy"),
            "anomaly_count": preflight.get(
                "digital", {}).get("anomaly_count"),
        },
        "expected_counts": _expected_counts(),
        "pending": pending,
        "note": (
            "本文件 confirmed=false。协调者确认候选后运行 freeze 阶段；"
            "freeze 会重新校验全部哈希并写 confirmed=true 的 "
            "freeze_manifest.json。"),
    }


# ============================================================
# 阶段：precheck
# ============================================================

def _empty_preflight(reason: str) -> Dict:
    return {
        "schema": SCHEMA_PREFLIGHT,
        "created_at": now_iso(),
        "diagnostic_only": True,
        "not_used_for_formal_pass_fail": True,
        "final_iq_generated": False,
        "skipped": True,
        "skip_reason": reason,
        "digital": {"denominator": 0, "correct": 0, "accuracy": 0.0,
                    "anomaly_count": 0},
        "controls": {"denominator": 0, "false_trigger": 0,
                     "false_trigger_rate": 0.0, "anomaly_count": 0},
        "anchor": None,
        "checks": {"passed": False, "anomalies": 0,
                   "anomalies_zero": False},
    }


def stage_precheck(args) -> Dict:
    out_dir = os.path.abspath(args.output_dir)
    _ensure_not_core_output(out_dir)
    _ensure_dir(out_dir)
    t0 = time.perf_counter()
    print("[precheck] 收集哈希与冻结配置 ...")
    cfg_check, cfg = check_benchmark_config(
        args.benchmark_config, os.path.abspath(args.model_path))
    reg_check, registry = check_final_registry(
        args.final_registry, cfg, cfg_check)
    generator_check = check_generator_contract()

    print("[precheck] 加载现有模型并校验推理入口 ...")
    clf, model_info = load_and_check_model(args)
    # 只冻结真实推理/生成依赖；在模型加载完成后取闭包。
    source_before = _runtime_source_hashes(
        include_candidate_modules=(str(args.entry) == "custom"))
    candidate_paths = _candidate_metadata_paths(
        args.model_path, args.candidate_results, args.candidate_metadata)
    candidate_metadata = {
        path: {
            "sha256": sha256_file(path),
            "size_bytes": int(os.path.getsize(path)),
        }
        for path in candidate_paths if os.path.isfile(path)}
    leakage = check_leakage(
        benchmark_check=cfg_check,
        registry_check=reg_check,
        model_freeze=(model_info or {}).get("model_freeze"),
        split_manifest_path=args.split_manifest
        or _resolve_from_model_info(model_info),
        cfg_check=cfg_check,
        candidate_paths=candidate_paths)

    if clf is not None:
        print("[precheck] dev 条件独立额外种子小样本 ...")
        preflight = run_dev_preflight(clf, args, out_dir=out_dir)
    else:
        preflight = _empty_preflight(
            "模型未加载成功，跳过 dev preflight")

    source_after = _runtime_source_hashes(
        include_candidate_modules=(str(args.entry) == "custom"))
    common = set(source_before) & set(source_after)
    source_changed = sorted(
        k for k in common if source_before[k] != source_after[k])
    source_removed = sorted(set(source_before) - set(source_after))
    source_added = sorted(set(source_after) - set(source_before))
    source_stable = bool(not source_changed and not source_removed)
    source_final = dict(source_after)
    model_after = (sha256_file(os.path.abspath(args.model_path))
                   if os.path.isfile(args.model_path) else None)
    model_stable = bool(
        model_after == (model_info or {}).get("model_sha256"))

    contract = build_contract(
        args, cfg_check=cfg_check, reg_check=reg_check,
        model_info=model_info)
    candidate = build_freeze_candidate(
        args, source_hashes=source_final, model_info=model_info,
        cfg_check=cfg_check, reg_check=reg_check, leakage=leakage,
        generator_check=generator_check, preflight=preflight,
        candidate_metadata=candidate_metadata)
    if not (source_stable and model_stable):
        candidate["ready_for_freeze"] = False
        candidate.setdefault("pending", []).append({
            "path": "source_or_model_stability",
            "reason": (
                "precheck 运行期间推理/生成依赖或模型发生变化；"
                "需在签名稳定后重跑 precheck"),
        })

    errors: List[str] = []
    warnings: List[str] = []
    errors.extend(cfg_check.get("errors") or [])
    errors.extend(reg_check.get("errors") or [])
    errors.extend(generator_check.get("errors") or [])
    errors.extend((model_info or {}).get("errors") or [])
    errors.extend(leakage.get("errors") or [])
    warnings.extend(cfg_check.get("warnings") or [])
    warnings.extend(reg_check.get("warnings") or [])
    warnings.extend(generator_check.get("warnings") or [])
    warnings.extend((model_info or {}).get("warnings") or [])
    warnings.extend(leakage.get("warnings") or [])
    if not source_stable:
        errors.append("precheck 运行期间源码哈希发生变化（并发编辑）")
    if not model_stable:
        errors.append("precheck 运行期间模型哈希发生变化")

    core_passed = bool(
        generator_check.get("passed")
        and (model_info or {}).get("passed")
        and leakage.get("passed")
        and preflight.get("checks", {}).get("passed")
        and source_stable and model_stable)
    config_ok = bool(
        cfg_check.get("passed") or cfg_check.get("pending"))
    registry_ok = bool(
        reg_check.get("passed") or reg_check.get("pending"))
    # 配置/注册表存在但校验失败时直接判失败；缺失只算 pending。
    if cfg_check.get("present") and not cfg_check.get("passed"):
        config_ok = False
    if reg_check.get("present") and not reg_check.get("passed"):
        registry_ok = False
    passed = bool(core_passed and config_ok and registry_ok)

    pending_items = list(candidate.get("pending") or [])
    if preflight.get("diagnostic_only") and preflight.get("checks", {}).get(
            "anomalies_zero"):
        pass
    precheck = {
        "schema": SCHEMA_PRECHECK,
        "stage": "precheck",
        "created_at": now_iso(),
        "output_dir": out_dir,
        "command": _command_line(),
        "environment": _environment(),
        "paths": contract["paths"],
        "contract_path": os.path.join(out_dir, "contract.json"),
        "freeze_candidate_path": os.path.join(
            out_dir, "freeze_candidate.json"),
        "benchmark_config_check": cfg_check,
        "final_registry_check": reg_check,
        "generator_contract": generator_check,
        "model_check": model_info,
        "leakage_checks": leakage,
        "dev_preflight": preflight,
        "expected_counts": _expected_counts(),
        "source_hashes": source_final,
        "source_hashes_core": source_final,
        "source_hashes_core_sha256": _canonical_sha(source_final),
        "source_hashes_sha256": _canonical_sha(source_final),
        "source_changed_during_precheck": source_changed,
        "source_removed_during_precheck": source_removed,
        "source_added_during_precheck": source_added,
        "source_hash_stable_during_precheck": source_stable,
        "model_hash_stable_during_precheck": model_stable,
        "hashes": {
            "script_sha256": sha256_file(os.path.abspath(__file__)),
            "model_sha256": (model_info or {}).get("model_sha256"),
            "benchmark_config_sha256": cfg_check.get("sha256"),
            "benchmark_config_canonical_sha256": cfg_check.get(
                "canonical_sha256"),
            "final_registry_sha256": reg_check.get("sha256"),
            "final_registry_canonical_sha256": reg_check.get(
                "canonical_sha256"),
            "source_hashes_sha256": _canonical_sha(source_final),
            "source_hashes_core_sha256": _canonical_sha(source_final),
        },
        "pending_items": pending_items,
        "pending_paths": contract["pending_paths"],
        "errors": errors,
        "warnings": warnings,
        "core_passed": core_passed,
        "config_ok": config_ok,
        "registry_ok": registry_ok,
        "ready_for_freeze": bool(candidate.get("ready_for_freeze")),
        "passed": passed,
        "isolation": {
            "stage": "precheck",
            "final_iq_generated": False,
            "final_conditions_scored": False,
            "preflight_conditions": _parse_csv_list(
                args.preflight_conditions),
            "preflight_conditions_all_dev": True,
            "old_rml_test_used": False,
            "sealed_holdout_used": False,
            "real_captures_used": False,
            "model_training_performed": False,
            "packaging_performed": False,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "next_step": (
            "若 pending_paths 为空且 ready_for_freeze=true，协调者审阅 "
            "freeze_candidate.json 后运行 freeze --confirm-freeze；"
            "formal 必须另行明确启动 --allow-final。"),
    }
    precheck_path = os.path.join(out_dir, "precheck.json")
    _write_json(precheck_path, precheck)
    _write_json(os.path.join(out_dir, "freeze_candidate.json"), candidate)
    _write_json(os.path.join(out_dir, "contract.json"), contract)

    print(f"[precheck] passed={passed} core={core_passed} "
          f"ready_for_freeze={precheck['ready_for_freeze']}")
    print(f"[precheck] digital preflight "
          f"{preflight.get('digital', {}).get('correct', 0)}/"
          f"{preflight.get('digital', {}).get('denominator', 0)}"
          f" (diagnostic only)")
    print(f"[precheck] anomalies="
          f"{preflight.get('checks', {}).get('anomalies')}")
    print(f"[precheck] wrote {precheck_path}")
    if pending_items:
        print("[precheck] pending:")
        for item in pending_items:
            print(f"  - {item.get('path')}: {item.get('reason')}")
    return precheck


def _resolve_from_model_info(model_info: Optional[Dict]) -> str:
    freeze = (model_info or {}).get("model_freeze") or {}
    manifest = freeze.get("manifest") or {}
    path = manifest.get("split_all13_path")
    if path:
        return _resolve_path(path)
    return DEFAULT_SPLIT_MANIFEST


# ============================================================
# 阶段：freeze
# ============================================================

def _freeze_selected_artifacts(
    args,
    *,
    cfg_check: Dict,
    reg_check: Dict,
    model_info: Dict,
    candidate_metadata: Dict[str, Dict],
    split_manifest: str,
) -> Dict:
    model_path = os.path.abspath(args.model_path)
    return {
        "model": {
            "path": model_path,
            "sha256": model_info.get("model_sha256"),
            "size_bytes": model_info.get("model_size_bytes"),
            "artifact_hashes": model_info.get("model_artifact_hashes"),
            "entry_kind": str(args.entry),
            "device": str(args.device),
            "frontend": str(args.frontend),
            "cache_enabled": False,
            "loader": model_info.get("loader"),
            "modulation_types": model_info.get("modulation_types"),
            "tree_contract": model_info.get("tree_contract"),
            "predict_signatures": model_info.get(
                "predict_signatures"),
            "candidate_model_manifest": model_info.get(
                "candidate_model_manifest"),
        },
        "benchmark_config": {
            "path": os.path.abspath(args.benchmark_config),
            "sha256": cfg_check.get("sha256"),
            "canonical_sha256": cfg_check.get("canonical_sha256"),
            "sha256_file_matches": cfg_check.get(
                "sha256_file_matches"),
        },
        "final_registry": {
            "path": os.path.abspath(args.final_registry),
            "sha256": reg_check.get("sha256"),
            "canonical_sha256": reg_check.get("canonical_sha256"),
            "sha256_file_matches": reg_check.get(
                "sha256_file_matches"),
        },
        "split_manifest": {
            "path": os.path.abspath(split_manifest),
            "sha256": (sha256_file(split_manifest)
                       if os.path.isfile(split_manifest) else None),
        },
        "candidate_metadata": candidate_metadata,
        "script": {
            "path": os.path.abspath(__file__),
            "sha256": sha256_file(os.path.abspath(__file__)),
        },
    }


def build_freeze_manifest(
    args,
    *,
    precheck: Dict,
    source_hashes: Dict[str, str],
    cfg_check: Dict,
    reg_check: Dict,
    model_info: Dict,
    generator_check: Dict,
    leakage: Dict,
    candidate_metadata: Dict[str, Dict],
    split_manifest: str,
    confirmed: bool,
) -> Dict:
    selected = _freeze_selected_artifacts(
        args, cfg_check=cfg_check, reg_check=reg_check,
        model_info=model_info, candidate_metadata=candidate_metadata,
        split_manifest=split_manifest)
    cfg_asset_match = cfg_check.get(
        "selected_model_matches_config_asset")
    confirmation = {
        "require_config_model_match": not bool(
            args.allow_benchmark_asset_mismatch),
        "config_model_asset_match": cfg_asset_match,
        "allowed_mismatch": bool(args.allow_benchmark_asset_mismatch),
        "mismatch_reason": str(args.asset_mismatch_reason or ""),
    }
    return {
        "schema": SCHEMA_FREEZE,
        "created_at": now_iso(),
        "confirmed": bool(confirmed),
        "confirmed_by": (str(args.confirmed_by) if confirmed else None),
        "confirmed_at": (now_iso() if confirmed else None),
        "objective": (
            "冻结 digital80 独立终验的候选模型、基准配置、终验注册表、"
            "推理入口、源码闭包与数据身份；formal 只按本清单执行。"),
        "precheck": {
            "path": os.path.abspath(args.precheck),
            "sha256": (sha256_file(os.path.abspath(args.precheck))
                       if os.path.isfile(args.precheck) else None),
            "passed": bool(precheck.get("passed")),
            "core_passed": bool(precheck.get("core_passed")),
            "ready_for_freeze": bool(precheck.get("ready_for_freeze")),
        },
        "selected_artifacts": selected,
        "source_hashes": source_hashes,
        "source_hashes_sha256": _canonical_sha(source_hashes),
        "benchmark": {
            "config_path": os.path.abspath(args.benchmark_config),
            "config_sha256": cfg_check.get("sha256"),
            "config_canonical_sha256": cfg_check.get(
                "canonical_sha256"),
            "config_sha256_file_matches": cfg_check.get(
                "sha256_file_matches"),
            "registry_path": os.path.abspath(args.final_registry),
            "registry_sha256": reg_check.get("sha256"),
            "registry_canonical_sha256": reg_check.get(
                "canonical_sha256"),
            "registry_sha256_file_matches": reg_check.get(
                "sha256_file_matches"),
            "final_conditions": list(C.FINAL_CONDITIONS),
            "dev_conditions": list(C.DEV_CONDITIONS),
            "snr_levels_db": list(C.SNR_LEVELS_DB),
            "generator": C.GENERATOR,
            "seeds": {
                "global_seed": C.GLOBAL_SEED,
                "dev_seed_namespace": C.DEV_SEED_NAMESPACE,
                "final_seed_namespace": C.FINAL_SEED_NAMESPACE,
            },
            "counts": reg_check.get("counts"),
            "key_config": cfg_check.get("key_config"),
        },
        "candidate": {
            "metadata_paths": candidate_metadata,
            "generator_contract_passed": bool(
                generator_check.get("passed")),
            "leakage_checks_passed": bool(leakage.get("passed")),
            "dev_preflight": {
                "diagnostic_only": True,
                "checks": precheck.get("dev_preflight", {}).get(
                    "checks"),
                "digital_accuracy": precheck.get(
                    "dev_preflight", {}).get("digital", {}).get(
                        "accuracy"),
            },
        },
        "confirmation": confirmation,
        "input_contract": {
            "predict_call": "classifier.predict_detailed(frames)",
            "frames_shape": [None, 2, C.FRAME_LEN],
            "frames_dtype": "float32",
            "frame_source": (
                "quantize_q15(x, Q15_SCALE)->int16; "
                "frames = int16.astype(float32) / 32768.0"),
            "q15_scale": float(C.Q15_SCALE),
            "q15_full_scale": float(C.Q15_FULL_SCALE),
            "forbidden_predict_inputs": sorted(FORBIDDEN_PREDICT_ARGS),
            "loader": (
                "src.classification.radioml2018."
                "load_radioml2018_classifier"),
            "entry_kind": str(args.entry),
            "device": str(args.device),
            "frontend": str(args.frontend),
            "cache_enabled": False,
            "nominal_snr_kind": C.SNR_KIND,
            "esn0_audit_conversion":
                "Es/N0_dB = sample_SNR_dB - 10*log10(rho); audit only",
        },
        "scoring_contract": {
            "true_classes": list(C.DIGITAL_CLASSES),
            "control_classes": list(C.CONTROL_CLASSES),
            "final_conditions": list(C.FINAL_CONDITIONS),
            "digital_windows": EXPECTED_DIGITAL_WINDOWS,
            "digital_windows_per_rate": EXPECTED_WINDOWS_PER_RATE,
            "control_windows": EXPECTED_CONTROL_WINDOWS,
            "strict_accuracy_gt": STRICT_ACCURACY,
            "minimum_correct_at_2112": _strict_min_correct(
                EXPECTED_DIGITAL_WINDOWS),
            "all_windows_scored": True,
            "upstream_misroute_or_rejection_counts_wrong": True,
        },
        "expected_counts": _expected_counts(),
        "custom_entry_interface": {
            "reference_adapter": (
                "scripts/digital80_candidate_entry.py:build_entry"),
            "same_directory_artifacts": [
                "checkpoint (per digital80_candidate_config.json)",
                "digital80_candidate_config.json",
                "qam_gate_config.json",
                "model_manifest.json (recommended, from candidate freeze)",
            ],
            "adapter_check_command": (
                "python scripts/digital80_candidate_entry.py "
                "--model-dir models/digital80_remediation_multirate "
                "--device cpu --frontend raw --check --require-manifest"),
            "factory": (
                "build_entry(model_path, model_dir, *, device='cpu', "
                "frontend='raw', use_cache=False) -> object"),
            "required_methods": ["predict_detailed(X)",
                                 "modulation_types"],
            "recommended_methods": ["predict(X)"],
            "predict_detailed_output_required_keys": ["final_pred"],
            "no_cache": True,
            "single_vs_batch_equivalence_required": True,
        },
        "environment": _environment(),
        "note": (
            "formal 必须校验本清单全部哈希且 confirmed=true；"
            "首次 formal 记录由 lock/first_final_record 保护。"),
    }


def _verify_precheck_against_current(
    precheck: Dict,
    *,
    source_hashes: Dict[str, str],
    model_sha256: Optional[str],
) -> None:
    old_sources = (precheck.get("source_hashes_core")
                   or precheck.get("source_hashes") or {})
    if old_sources != source_hashes:
        changed = sorted(
            set(old_sources) ^ set(source_hashes)
            | {k for k in set(old_sources) & set(source_hashes)
               if old_sources[k] != source_hashes[k]})
        raise RuntimeError(
            "源码在 precheck 之后发生变化，拒绝冻结；请重新运行 "
            f"precheck。变化文件示例: {changed[:10]}")
    old_model = (precheck.get("hashes") or {}).get("model_sha256")
    if old_model != model_sha256:
        raise RuntimeError(
            "模型在 precheck 之后发生变化，拒绝冻结；请用当前模型"
            "重新运行 precheck。")


def stage_freeze(args) -> Dict:
    out_dir = os.path.abspath(args.output_dir)
    _ensure_not_core_output(out_dir)
    _ensure_dir(out_dir)
    precheck_path = os.path.abspath(args.precheck)
    if not os.path.isfile(precheck_path):
        raise RuntimeError(
            f"freeze 需要先运行 precheck；缺失 {precheck_path}")
    precheck = _load_json(precheck_path)
    if precheck.get("schema") != SCHEMA_PRECHECK:
        raise RuntimeError("precheck.json schema 不匹配")

    print("[freeze] 重新校验基准配置/终验注册表 ...")
    cfg_check, cfg = check_benchmark_config(
        args.benchmark_config, os.path.abspath(args.model_path))
    reg_check, registry = check_final_registry(
        args.final_registry, cfg, cfg_check)
    if not cfg_check.get("passed"):
        raise RuntimeError(
            "基准配置未通过冻结校验：\n- "
            + "\n- ".join(cfg_check.get("errors") or []))
    if not reg_check.get("passed"):
        raise RuntimeError(
            "终验注册表未通过冻结校验：\n- "
            + "\n- ".join(reg_check.get("errors") or []))
    generator_check = check_generator_contract()
    if not generator_check.get("passed"):
        raise RuntimeError(
            "生成器契约校验未通过：\n- "
            + "\n- ".join(generator_check.get("errors") or []))
    clf, model_info = load_and_check_model(args)
    if clf is None or not model_info.get("passed"):
        raise RuntimeError(
            "候选模型加载/契约校验未通过：\n- "
            + "\n- ".join(model_info.get("errors") or []))
    source_hashes = _runtime_source_hashes(
        include_candidate_modules=(str(args.entry) == "custom"))
    model_sha = (sha256_file(os.path.abspath(args.model_path))
                 if os.path.isfile(args.model_path) else None)
    _verify_precheck_against_current(
        precheck, source_hashes=source_hashes,
        model_sha256=model_sha)
    candidate_paths = _candidate_metadata_paths(
        args.model_path, args.candidate_results, args.candidate_metadata)
    candidate_metadata = {
        path: {
            "sha256": sha256_file(path),
            "size_bytes": int(os.path.getsize(path)),
        }
        for path in candidate_paths if os.path.isfile(path)}
    split_manifest = args.split_manifest or _resolve_from_model_info(
        model_info)
    leakage = check_leakage(
        benchmark_check=cfg_check,
        registry_check=reg_check,
        model_freeze=model_info.get("model_freeze"),
        split_manifest_path=split_manifest,
        cfg_check=cfg_check,
        candidate_paths=candidate_paths)
    if not leakage.get("passed"):
        raise RuntimeError(
            "无泄漏检查未通过：\n- "
            + "\n- ".join(leakage.get("errors") or []))

    cfg_asset_match = cfg_check.get(
        "selected_model_matches_config_asset")
    if not cfg_asset_match:
        if not args.allow_benchmark_asset_mismatch:
            raise RuntimeError(
                "当前模型 SHA 与 benchmark_config.assets.model_sha256 "
                "不一致。若这是协调者确认的候选，请显式加 "
                "--allow-benchmark-asset-mismatch 并给出 "
                "--asset-mismatch-reason。")
        if not str(args.asset_mismatch_reason or "").strip():
            raise RuntimeError(
                "--allow-benchmark-asset-mismatch 需要同时给出 "
                "--asset-mismatch-reason")

    # 冻结时终验 IQ 必须尚未生成。
    final_scan = leakage.get("final_artifacts") or {}
    if final_scan.get("data_hits"):
        raise RuntimeError(
            "发现终验数据工件，拒绝冻结：\n- "
            + "\n- ".join(final_scan["data_hits"]))

    confirmed = bool(args.confirm_freeze)
    manifest = build_freeze_manifest(
        args, precheck=precheck, source_hashes=source_hashes,
        cfg_check=cfg_check, reg_check=reg_check,
        model_info=model_info, generator_check=generator_check,
        leakage=leakage, candidate_metadata=candidate_metadata,
        split_manifest=split_manifest, confirmed=confirmed)
    freeze_path = os.path.abspath(args.freeze_manifest)
    _ensure_not_core_output(os.path.dirname(freeze_path))
    _write_json(freeze_path, manifest)
    sha_path = freeze_path + ".sha256"
    manifest_canonical = _canonical_sha(manifest)
    with open(sha_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(manifest_canonical + "\n")
    print(f"[freeze] confirmed={confirmed} "
          f"model_sha256={manifest['selected_artifacts']['model']['sha256']}")
    print(f"[freeze] manifest={freeze_path}")
    print(f"[freeze] manifest_sha256={manifest_canonical}")
    if not confirmed:
        print("[freeze] 未确认；协调者确认后重新运行并加 "
              "--confirm-freeze。")
    return manifest


# ============================================================
# 阶段：formal（必须显式 --allow-final）
# ============================================================

def _artifact_hashes(paths: Iterable[str]) -> Dict[str, Dict]:
    out = {}
    for path in paths:
        path = os.path.abspath(path)
        if not os.path.isfile(path):
            continue
        out[os.path.basename(path)] = {
            "path": path,
            "size_bytes": int(os.path.getsize(path)),
            "sha256": sha256_file(path),
        }
    return out


def verify_freeze_manifest(
    args,
    *,
    freeze_path: str,
    cfg_check: Dict,
    reg_check: Dict,
    model_info: Dict,
    source_hashes: Dict[str, str],
    split_manifest: str,
    candidate_metadata: Dict[str, Dict],
) -> Dict:
    freeze_path = os.path.abspath(freeze_path)
    if not os.path.isfile(freeze_path):
        raise RuntimeError(f"freeze manifest 缺失: {freeze_path}")
    freeze = _load_json(freeze_path)
    errors: List[str] = []
    if freeze.get("schema") != SCHEMA_FREEZE:
        errors.append("freeze manifest schema 不匹配")
    if not freeze.get("confirmed"):
        errors.append("freeze manifest 未确认")
    sha_path = freeze_path + ".sha256"
    sha_value = _read_sha_file(sha_path)
    canonical = _canonical_sha(freeze)
    if sha_value is None:
        errors.append(f"freeze manifest SHA 旁证缺失: {sha_path}")
    elif sha_value != canonical:
        errors.append(
            f"freeze manifest canonical SHA 不一致: "
            f"{canonical} != {sha_value}")
    if freeze.get("source_hashes") != source_hashes:
        changed = sorted(
            set((freeze.get("source_hashes") or {}).keys())
            ^ set(source_hashes.keys())
            | {k for k in set(source_hashes)
               & set((freeze.get("source_hashes") or {}).keys())
               if source_hashes[k]
               != (freeze.get("source_hashes") or {})[k]})
        errors.append(
            f"源码哈希与冻结清单不一致: {changed[:10]}")
    selected = freeze.get("selected_artifacts") or {}
    model = selected.get("model") or {}
    if model.get("sha256") != model_info.get("model_sha256"):
        errors.append("模型 SHA 与冻结清单不一致")
    current_artifacts = model_info.get("model_artifact_hashes") or {}
    frozen_artifacts = model.get("artifact_hashes") or {}
    if set(current_artifacts) != set(frozen_artifacts):
        errors.append(
            "模型目录文件集合与冻结清单不一致: "
            f"{sorted(set(current_artifacts) ^ set(frozen_artifacts))}")
    for name, item in frozen_artifacts.items():
        cur = current_artifacts.get(name) or {}
        if cur.get("sha256") != item.get("sha256"):
            errors.append(f"模型目录工件 {name} SHA 与冻结清单不一致")
    cfg = selected.get("benchmark_config") or {}
    if cfg.get("sha256") != cfg_check.get("sha256"):
        errors.append("benchmark_config SHA 与冻结清单不一致")
    if cfg.get("canonical_sha256") != cfg_check.get("canonical_sha256"):
        errors.append("benchmark_config canonical SHA 与冻结清单不一致")
    reg = selected.get("final_registry") or {}
    if reg.get("sha256") != reg_check.get("sha256"):
        errors.append("final_registry SHA 与冻结清单不一致")
    if reg.get("canonical_sha256") != reg_check.get("canonical_sha256"):
        errors.append("final_registry canonical SHA 与冻结清单不一致")
    sm = selected.get("split_manifest") or {}
    if sm.get("sha256") != (
            sha256_file(split_manifest)
            if os.path.isfile(split_manifest) else None):
        errors.append("split manifest SHA 与冻结清单不一致")
    frozen_script = (selected.get("script") or {}).get("sha256")
    if frozen_script != sha256_file(os.path.abspath(__file__)):
        errors.append("验收脚本自身 SHA 与冻结清单不一致")
    frozen_meta = selected.get("candidate_metadata") or {}
    if set(frozen_meta) != set(candidate_metadata):
        errors.append("候选元数据文件集合与冻结清单不一致")
    else:
        for path, item in frozen_meta.items():
            if (candidate_metadata.get(path) or {}).get("sha256") != (
                    item.get("sha256")):
                errors.append(f"候选元数据 SHA 不一致: {path}")
    if freeze.get("expected_counts") != _expected_counts():
        errors.append("冻结清单 expected_counts 与当前常量不一致")
    confirmation = freeze.get("confirmation") or {}
    if confirmation.get("require_config_model_match") and not cfg_check.get(
            "selected_model_matches_config_asset"):
        errors.append(
            "冻结清单要求模型与 benchmark_config assets 匹配，但当前"
            "模型 SHA 不一致")
    if (selected.get("model") or {}).get("entry_kind") != str(args.entry):
        errors.append("freeze 清单的 entry_kind 与当前 --entry 不一致")
    if (model.get("device"), model.get("frontend")) != (
            str(args.device), str(args.frontend)):
        errors.append("推理设备或前端与冻结清单不一致")
    if str(args.entry) == "custom":
        frozen_loader = ((selected.get("model") or {}).get("loader") or {})
        current_loader = (model_info.get("loader") or {})
        if frozen_loader.get("plugin_sha256") != current_loader.get(
                "plugin_sha256"):
            errors.append("custom entry 插件 SHA 与冻结清单不一致")
    if errors:
        raise RuntimeError(
            "freeze 清单校验失败：\n- " + "\n- ".join(errors))
    return {
        "path": freeze_path,
        "sha256": sha256_file(freeze_path),
        "canonical_sha256": canonical,
        "confirmed": True,
        "source_hashes_match": True,
        "model_sha256": model.get("sha256"),
        "config_canonical_sha256": cfg.get("canonical_sha256"),
        "registry_canonical_sha256": reg.get("canonical_sha256"),
        "expected_counts": freeze.get("expected_counts"),
    }


def _resolve_formal_run_dir(args) -> Tuple[str, str, bool]:
    root = os.path.abspath(args.output_dir)
    _ensure_not_core_output(root)
    _ensure_dir(root)
    lock = os.path.join(root, "formal_run.lock")
    summary = os.path.join(root, "formal_summary.json")
    first = os.path.join(root, "first_final_record.json")
    prior = any(os.path.exists(p) for p in (lock, summary, first))
    if prior and not args.allow_rerun:
        raise RuntimeError(
            "检测到首次 formal 记录或锁；正式终验只能跑一次。"
            "如需协调者授权的重跑，请显式加 --allow-rerun，"
            "并写入独立子目录。")
    if prior:
        if args.rerun_dir:
            run_dir = os.path.abspath(args.rerun_dir)
        else:
            run_dir = os.path.join(root, "rerun_" + _now_run_id())
        if run_dir == root:
            raise RuntimeError(
                "--allow-rerun 不允许覆盖首次记录目录；请给 --rerun-dir")
        if os.path.isdir(run_dir) and os.listdir(run_dir):
            raise RuntimeError(
                f"重跑目录非空，拒绝覆盖: {run_dir}")
        _ensure_dir(run_dir)
        return root, run_dir, True
    return root, root, False


def _vector_repro_check(
    clf,
    npz_path: str,
    *,
    max_samples: int = 16,
) -> Dict:
    out: Dict = {
        "path": npz_path,
        "n_checked": 0,
        "n_match": 0,
        "predict_equals_detailed": None,
        "errors": [],
        "passed": False,
    }
    if not os.path.isfile(npz_path):
        out["errors"].append(f"向量 NPZ 缺失: {npz_path}")
        return out
    d = np.load(npz_path, allow_pickle=False)
    iq = np.asarray(d["iq_int16"])
    pred = np.asarray(d["pred"], dtype=np.int64)
    valid = np.asarray(d["valid"], dtype=bool)
    idx = np.where(valid)[0]
    if idx.size == 0:
        out["errors"].append("向量 NPZ 没有有效 int16 输入")
        return out
    if idx.size > max_samples:
        pick = np.linspace(0, idx.size - 1, max_samples).round().astype(int)
        idx = idx[np.unique(pick)]
    frames = (
        iq[idx].astype(np.float32) / np.float32(C.Q15_FULL_SCALE))
    try:
        trace = clf.predict_detailed(frames)
        det = np.asarray(trace["final_pred"], dtype=np.int64)
    except Exception as exc:
        out["errors"].append(
            f"向量重放 predict_detailed 失败: {type(exc).__name__}: {exc}")
        return out
    out["n_checked"] = int(len(idx))
    out["n_match"] = int(np.sum(det == pred[idx]))
    if out["n_match"] != out["n_checked"]:
        out["errors"].append(
            f"NPZ int16 重放预测不一致: {out['n_match']}/{out['n_checked']}")
    # 单窗 vs batch 重放一致性。
    n_single = min(8, len(idx))
    single_pred = []
    for j in range(n_single):
        try:
            tr = clf.predict_detailed(frames[j:j + 1])
            single_pred.append(int(tr["final_pred"][0]))
        except Exception as exc:
            out["errors"].append(
                f"向量单窗重放失败[{j}]: {type(exc).__name__}: {exc}")
            single_pred.append(-2)
    out["single_vs_batch"] = {
        "n_checked": int(n_single),
        "match": bool(single_pred == [int(v) for v in det[:n_single]]),
        "single_pred": single_pred,
        "batch_pred": [int(v) for v in det[:n_single]],
    }
    if not out["single_vs_batch"]["match"]:
        out["errors"].append("向量重放单窗与 batch 不一致")
    try:
        plain = np.asarray(clf.predict(frames), dtype=np.int64)
        out["predict_equals_detailed"] = bool(
            plain.shape == det.shape and np.array_equal(plain, det))
        if not out["predict_equals_detailed"]:
            out["errors"].append(
                "向量重放 predict 与 predict_detailed 不一致")
    except Exception as exc:
        out["errors"].append(
            f"向量重放 predict 失败: {type(exc).__name__}: {exc}")
    out["passed"] = bool(not out["errors"])
    return out


def _write_first_final_record(
    root: str, *, run_dir: str, freeze: Dict, artifacts: Dict,
    summary_sha256: str,
) -> str:
    path = os.path.join(root, "first_final_record.json")
    if os.path.exists(path):
        raise RuntimeError(
            f"首次终验记录已存在，拒绝覆盖: {path}")
    payload = {
        "schema": "digital80.acceptance.first_final_record.v1",
        "created_at": now_iso(),
        "run_dir": os.path.abspath(run_dir),
        "freeze_manifest": freeze.get("path"),
        "freeze_manifest_sha256": freeze.get("sha256"),
        "freeze_canonical_sha256": freeze.get("canonical_sha256"),
        "model_sha256": (freeze.get("model_sha256")),
        "summary_sha256": summary_sha256,
        "artifacts": artifacts,
        "note": (
            "首次正式终验记录；后续重跑必须写入独立 rerun 子目录，"
            "不得覆盖本记录。"),
    }
    _write_json(path, payload)
    with open(path + ".sha256", "w", encoding="utf-8",
              newline="\n") as f:
        f.write(_canonical_sha(payload) + "\n")
    return path


def stage_formal(args) -> Dict:
    if not args.allow_final:
        raise RuntimeError(
            "formal 会生成/评分终验 IQ，必须显式加 --allow-final；"
            "协调者未明确启动时禁止运行。")
    out_root = os.path.abspath(args.output_dir)
    _ensure_not_core_output(out_root)
    freeze_path = os.path.abspath(args.freeze_manifest)
    if not os.path.isfile(freeze_path):
        raise RuntimeError(
            f"freeze manifest 缺失: {freeze_path}")

    print("[formal] 校验 freeze manifest 与冻结配置 ...")
    cfg_check, cfg = check_benchmark_config(
        args.benchmark_config, os.path.abspath(args.model_path))
    reg_check, registry = check_final_registry(
        args.final_registry, cfg, cfg_check)
    if not cfg_check.get("passed"):
        raise RuntimeError(
            "基准配置未通过：\n- "
            + "\n- ".join(cfg_check.get("errors") or []))
    if not reg_check.get("passed"):
        raise RuntimeError(
            "终验注册表未通过：\n- "
            + "\n- ".join(reg_check.get("errors") or []))
    clf, model_info = load_and_check_model(args)
    if clf is None or not model_info.get("passed"):
        raise RuntimeError(
            "候选模型加载/契约校验未通过：\n- "
            + "\n- ".join(model_info.get("errors") or []))
    source_hashes = _runtime_source_hashes(
        include_candidate_modules=(str(args.entry) == "custom"))
    candidate_paths = _candidate_metadata_paths(
        args.model_path, args.candidate_results, args.candidate_metadata)
    candidate_metadata = {
        path: {
            "sha256": sha256_file(path),
            "size_bytes": int(os.path.getsize(path)),
        }
        for path in candidate_paths if os.path.isfile(path)}
    split_manifest = args.split_manifest or _resolve_from_model_info(
        model_info)
    freeze = verify_freeze_manifest(
        args, freeze_path=freeze_path, cfg_check=cfg_check,
        reg_check=reg_check, model_info=model_info,
        source_hashes=source_hashes,
        split_manifest=split_manifest,
        candidate_metadata=candidate_metadata)
    leakage = check_leakage(
        benchmark_check=cfg_check,
        registry_check=reg_check,
        model_freeze=model_info.get("model_freeze"),
        split_manifest_path=split_manifest,
        cfg_check=cfg_check,
        candidate_paths=candidate_paths)
    if not leakage.get("passed"):
        raise RuntimeError(
            "无泄漏检查未通过：\n- "
            + "\n- ".join(leakage.get("errors") or []))
    final_scan = leakage.get("final_artifacts") or {}
    if final_scan.get("data_hits"):
        raise RuntimeError(
            "正式入口前发现已有终验数据工件，拒绝运行：\n- "
            + "\n- ".join(final_scan["data_hits"]))

    root, run_dir, is_rerun = _resolve_formal_run_dir(args)
    lock_path = os.path.join(root, "formal_run.lock")
    t_start = time.perf_counter()
    if not is_rerun:
        _write_json(lock_path, {
            "schema": "digital80.acceptance.formal_lock.v1",
            "created_at": now_iso(),
            "command": _command_line(),
            "freeze_manifest": freeze_path,
            "freeze_manifest_sha256": freeze["sha256"],
            "model_sha256": model_info.get("model_sha256"),
            "allow_final": True,
            "note": "首次 formal 开始；完成前不得无 --allow-rerun 重跑。",
        })
    run_meta = {
        "schema": "digital80.acceptance.formal_run_meta.v1",
        "created_at": now_iso(),
        "run_dir": run_dir,
        "is_rerun": bool(is_rerun),
        "command": _command_line(),
        "freeze_manifest": freeze_path,
        "freeze_manifest_sha256": freeze["sha256"],
        "model_sha256": model_info.get("model_sha256"),
        "allow_final": True,
        "environment": _environment(),
    }
    _write_json(os.path.join(run_dir, "run_meta.json"), run_meta)

    digital_tasks, control_tasks = _final_tasks(registry)
    all_tasks = digital_tasks + control_tasks
    print(f"[formal] 生成 F1/F2 终验 IQ：{len(digital_tasks)} 数字录波 + "
          f"{len(control_tasks)} 控制录波 ...")
    _FORMAL_CONTEXT["allowed"] = True
    try:
        collected = _collect_task_frames(
            all_tasks, stage="formal", allow_final=True)
        digital_rows, control_rows, _ = _predict_collected(
            clf, collected, stage="formal",
            batch_size=int(args.max_batch))
    finally:
        _FORMAL_CONTEXT["allowed"] = False

    digital_csv = os.path.join(
        run_dir, "per_window_digital.csv")
    control_csv = os.path.join(
        run_dir, "per_window_controls.csv")
    _rows_to_csv(digital_csv, digital_rows, DIGITAL_WINDOW_FIELDS)
    _rows_to_csv(control_csv, control_rows, CONTROL_WINDOW_FIELDS)
    digital_npz = os.path.join(
        run_dir, "acceptance_vectors_digital.npz")
    control_npz = os.path.join(
        run_dir, "acceptance_vectors_controls.npz")
    vectors_digital = _make_vectors_npz(
        digital_npz, digital_rows, collected, is_control=False)
    vectors_controls = _make_vectors_npz(
        control_npz, control_rows, collected, is_control=True)

    digital_summary = summarize_digital_rows(
        digital_rows, conditions=list(C.FINAL_CONDITIONS),
        include_rate_snr=True)
    control_summary = summarize_control_rows(
        control_rows, conditions=list(C.FINAL_CONDITIONS))
    digital_audit = _counts_audit_digital(
        digital_rows, list(C.FINAL_CONDITIONS))
    control_audit = _counts_audit_controls(control_rows)

    n_digital = int(digital_summary["denominator"])
    correct = int(digital_summary["correct"])
    minimum = _strict_min_correct(EXPECTED_DIGITAL_WINDOWS)
    accuracy_passed = bool(
        n_digital == EXPECTED_DIGITAL_WINDOWS
        and correct >= minimum
        and (correct / n_digital if n_digital else 0.0)
        > STRICT_ACCURACY)
    thresholds = {
        "denominator": n_digital,
        "expected_denominator": EXPECTED_DIGITAL_WINDOWS,
        "correct": correct,
        "accuracy": digital_summary["accuracy"],
        "strict_accuracy_gt": STRICT_ACCURACY,
        "minimum_correct_at_2112": minimum,
        "accuracy_passed": accuracy_passed,
    }

    print("[formal] 从落盘预测重算并核验 ...")
    recompute_digital = _recompute_from_artifacts(
        summary=digital_summary, csv_path=digital_csv,
        npz_path=digital_npz, class_names=C.DIGITAL_CLASSES,
        conditions=list(C.FINAL_CONDITIONS), is_control=False)
    recompute_controls = _recompute_from_artifacts(
        summary=control_summary, csv_path=control_csv,
        npz_path=control_npz, class_names=C.CONTROL_CLASSES,
        conditions=list(C.FINAL_CONDITIONS), is_control=True)
    vector_digital = _vector_repro_check(
        clf, digital_npz, max_samples=int(args.vector_samples))
    vector_controls = _vector_repro_check(
        clf, control_npz, max_samples=int(args.vector_samples))

    integrity_errors: List[str] = []
    integrity_errors.extend(recompute_digital.get("errors") or [])
    integrity_errors.extend(recompute_controls.get("errors") or [])
    integrity_errors.extend(vector_digital.get("errors") or [])
    integrity_errors.extend(vector_controls.get("errors") or [])
    if not digital_audit.get("passed"):
        integrity_errors.append("数字分母/分层计数审计未通过")
    if not control_audit.get("passed"):
        integrity_errors.append("控制分母/分层计数审计未通过")
    integrity_passed = bool(not integrity_errors)
    passed = bool(integrity_passed and accuracy_passed)

    summary = {
        "schema": SCHEMA_FORMAL,
        "stage": "formal",
        "created_at": now_iso(),
        "output_root": root,
        "run_dir": run_dir,
        "is_rerun": bool(is_rerun),
        "command": _command_line(),
        "environment": _environment(),
        "freeze_manifest": freeze,
        "model": {
            "path": model_info.get("model_path"),
            "sha256": model_info.get("model_sha256"),
            "entry_kind": str(args.entry),
            "device": str(args.device),
            "frontend": str(args.frontend),
            "cache_enabled": False,
            "loader": model_info.get("loader"),
            "modulation_types": model_info.get("modulation_types"),
            "tree_contract": model_info.get("tree_contract"),
            "predict_signatures": model_info.get(
                "predict_signatures"),
            "candidate_model_manifest": model_info.get(
                "candidate_model_manifest"),
        },
        "benchmark_config": {
            "path": os.path.abspath(args.benchmark_config),
            "sha256": cfg_check.get("sha256"),
            "canonical_sha256": cfg_check.get("canonical_sha256"),
            "rate_conditions": (
                cfg.get("rate_conditions") if cfg else None),
            "final_conditions": list(C.FINAL_CONDITIONS),
            "snr_levels_db": list(C.SNR_LEVELS_DB),
            "recordings": (cfg or {}).get("recordings"),
        },
        "final_registry": {
            "path": os.path.abspath(args.final_registry),
            "sha256": reg_check.get("sha256"),
            "canonical_sha256": reg_check.get("canonical_sha256"),
            "counts": reg_check.get("counts"),
        },
        "input_contract": {
            "predict_call": "classifier.predict_detailed(frames)",
            "frames_shape": [None, 2, C.FRAME_LEN],
            "frames_dtype": "float32",
            "frame_source": (
                "quantize_q15(x, Q15_SCALE)->int16; "
                "frames = int16.astype(float32) / 32768.0"),
            "q15_scale": float(C.Q15_SCALE),
            "q15_full_scale": float(C.Q15_FULL_SCALE),
            "forbidden_predict_inputs": sorted(FORBIDDEN_PREDICT_ARGS),
            "device": str(args.device),
            "frontend": str(args.frontend),
            "cache_enabled": False,
            "nominal_snr_kind": C.SNR_KIND,
            "esn0_audit_conversion":
                "Es/N0_dB = sample_SNR_dB - 10*log10(rho); audit only",
        },
        "snr_audit": _snr_audit(digital_rows + control_rows),
        "digital": digital_summary,
        "controls": control_summary,
        "counts_audit": {
            "digital": digital_audit,
            "controls": control_audit,
        },
        "thresholds": thresholds,
        "recompute": {
            "digital": recompute_digital,
            "controls": recompute_controls,
        },
        "vector_repro": {
            "digital": vector_digital,
            "controls": vector_controls,
        },
        "package_vectors": {
            "digital": vectors_digital,
            "controls": vectors_controls,
            "default_int16_scale": 1.0 / C.Q15_FULL_SCALE,
            "note": (
                "int16 输入与期望预测用于分发包复现；该 NPZ 不随"
                "零售包发布。"),
        },
        "integrity_errors": integrity_errors,
        "integrity_passed": integrity_passed,
        "accuracy_passed": accuracy_passed,
        "passed": passed,
        "isolation": {
            "final_conditions_only": True,
            "dev_conditions_scored": False,
            "old_rml_test_used": False,
            "sealed_holdout_used": False,
            "real_captures_used": False,
            "model_training_performed": False,
            "packaging_performed": False,
            "preflight_scored_into_formal": False,
        },
        "elapsed_sec": round(time.perf_counter() - t_start, 3),
        "artifacts": _artifact_hashes([
            digital_csv, control_csv, digital_npz, control_npz,
        ]),
    }
    summary_path = os.path.join(run_dir, "formal_summary.json")
    _write_json(summary_path, summary)
    summary_canonical = _canonical_sha(summary)
    with open(summary_path + ".sha256", "w", encoding="utf-8",
              newline="\n") as f:
        f.write(summary_canonical + "\n")
    if not is_rerun:
        _write_first_final_record(
            root, run_dir=run_dir, freeze=freeze,
            artifacts=summary["artifacts"],
            summary_sha256=summary_canonical)
    print(f"[formal] digital {correct}/{n_digital} = "
          f"{digital_summary['accuracy']:.6f}; "
          f"minimum={minimum}; passed={passed}")
    print(f"[formal] controls false_trigger="
          f"{control_summary['false_trigger']}/{control_summary['denominator']}")
    print(f"[formal] summary={summary_path}")
    return summary


# ============================================================
# CLI
# ============================================================

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "digital80 数字分支独立终验入口（只验收；不训练/不改核心"
            "文件/不打包）。"))
    parser.add_argument(
        "--stage", choices=["precheck", "freeze", "formal"],
        default="precheck",
        help="precheck=安全预检；freeze=确认候选后冻结；formal=终验")
    parser.add_argument(
        "--output-dir", default=DEFAULT_OUTPUT_DIR,
        help="验收输出目录（默认 results/digital80_acceptance）")
    parser.add_argument(
        "--benchmark-config", default=DEFAULT_BENCH_CONFIG,
        help="基准冻结配置路径")
    parser.add_argument(
        "--final-registry", default=DEFAULT_FINAL_REGISTRY,
        help="终验注册表路径")
    parser.add_argument(
        "--model-path", default=DEFAULT_MODEL_PATH,
        help="候选模型 joblib 或 custom entry 输入")
    parser.add_argument(
        "--entry", choices=["standard", "custom"], default="standard",
        help="standard=load_radioml2018_classifier（默认）")
    parser.add_argument(
        "--entry-module", default="",
        help="custom entry 插件 .py 路径")
    parser.add_argument(
        "--entry-factory", default="build_entry",
        help="custom entry 工厂函数名；可接受 device/frontend/"
             "use_cache 关键字时自动传入")
    parser.add_argument(
        "--device", choices=["cpu", "cuda"], default="cpu",
        help="固定推理设备；默认 cpu，并隐藏 CUDA 设备")
    parser.add_argument(
        "--frontend", choices=["raw", "adaptive"], default="raw",
        help="构造时锁定的前端：raw=Q15 原始 IQ 帧；adaptive=候选"
             "自适应速率前端（仅 custom）")
    parser.add_argument(
        "--preflight-snr", type=float, default=PREFLIGHT_SNR_DB,
        help="preflight 标称复样点 SNR dB（每复样点）；逐窗记录 "
             "target/measured 值，Es/N0 仅作审计换算")
    parser.add_argument(
        "--precheck", default=None,
        help="freeze 读取的 precheck.json；默认在输出目录")
    parser.add_argument(
        "--freeze-manifest", default=None,
        help="freeze 写出/formal 读取的冻结清单；默认在输出目录")
    parser.add_argument(
        "--split-manifest", default=None,
        help="训练 split manifest；默认从模型 freeze.json 解析")
    parser.add_argument(
        "--candidate-results", default=DEFAULT_CANDIDATE_RESULTS,
        help="候选训练结果目录（锁定训练及推理来源清单）")
    parser.add_argument(
        "--candidate-metadata", action="append", default=[],
        help="额外候选元数据文件/目录，可重复")
    parser.add_argument(
        "--preflight-conditions", default=",".join(C.DEV_CONDITIONS),
        help="dev preflight 条件，逗号分隔；禁止 final 条件")
    parser.add_argument(
        "--preflight-recordings-per-cell", type=int, default=1,
        help="dev preflight 每格录波数")
    parser.add_argument(
        "--preflight-recording-index-base", type=int,
        default=PREFLIGHT_RECORDING_INDEX_BASE,
        help="dev preflight 独立额外种子 index 基址")
    parser.add_argument(
        "--skip-anchor", action="store_true",
        help="跳过训练域速率 sanity anchor")
    parser.add_argument(
        "--anchor-recordings", type=int, default=1,
        help="anchor 每类录波数")
    parser.add_argument(
        "--max-batch", type=int, default=64,
        help="predict_detailed 批次大小")
    parser.add_argument(
        "--vector-samples", type=int, default=16,
        help="formal 从 NPZ 重放核验的样本数")
    parser.add_argument(
        "--confirm-freeze", action="store_true",
        help="freeze 阶段显式确认；否则写 confirmed=false")
    parser.add_argument(
        "--confirmed-by", default="coordinator",
        help="冻结确认人/角色")
    parser.add_argument(
        "--allow-benchmark-asset-mismatch", action="store_true",
        help="允许候选模型 SHA 与 benchmark_config assets 不同")
    parser.add_argument(
        "--asset-mismatch-reason", default="",
        help="资产不一致的书面原因（配合上一开关）")
    parser.add_argument(
        "--allow-final", action="store_true",
        help="formal 显式授权；未给出时 formal 直接拒绝")
    parser.add_argument(
        "--allow-rerun", action="store_true",
        help="协调者授权的 formal 重跑；写入独立子目录")
    parser.add_argument(
        "--rerun-dir", default=None,
        help="重跑输出子目录；默认 <output>/rerun_<UTC>")
    return parser.parse_args(argv)


def _resolve_cli_paths(args: argparse.Namespace) -> None:
    args.output_dir = os.path.abspath(args.output_dir)
    args.benchmark_config = os.path.abspath(args.benchmark_config)
    args.final_registry = os.path.abspath(args.final_registry)
    args.model_path = os.path.abspath(args.model_path)
    if args.entry == "custom" and os.path.isdir(args.model_path):
        cfg_path = os.path.join(
            args.model_path, "digital80_candidate_config.json")
        if not os.path.isfile(cfg_path):
            raise RuntimeError(
                f"custom entry 目录缺少候选配置: {cfg_path}")
        cfg = _load_json(cfg_path)
        args.model_path = os.path.abspath(os.path.join(
            args.model_path, str(cfg.get("checkpoint_path", ""))))
    args.precheck = os.path.abspath(
        args.precheck or os.path.join(args.output_dir, "precheck.json"))
    args.freeze_manifest = os.path.abspath(
        args.freeze_manifest
        or os.path.join(args.output_dir, "freeze_manifest.json"))
    args.candidate_results = os.path.abspath(args.candidate_results)
    if args.split_manifest:
        args.split_manifest = os.path.abspath(args.split_manifest)
    if args.rerun_dir:
        args.rerun_dir = os.path.abspath(args.rerun_dir)
    if args.entry == "custom" and not args.entry_module:
        raise RuntimeError("--entry custom 需要 --entry-module")
    if args.entry == "standard" and args.frontend != "raw":
        raise RuntimeError(
            "standard 入口只接受 raw Q15 IQ 帧；adaptive 前端只能用于 "
            "--entry custom")
    if args.max_batch <= 0:
        raise RuntimeError("--max-batch 必须为正")
    if args.preflight_recordings_per_cell <= 0:
        raise RuntimeError("--preflight-recordings-per-cell 必须为正")
    if args.vector_samples <= 0:
        raise RuntimeError("--vector-samples 必须为正")


def _configure_runtime(args: argparse.Namespace) -> None:
    """固定 CPU/无缓存；禁止候选在预检中启用缓存。"""
    os.environ["DIGITAL80_ACCEPT_NO_CACHE"] = "1"
    if str(args.device) == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS"):
            os.environ.setdefault(var, "1")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        _resolve_cli_paths(args)
        _configure_runtime(args)
        print("=" * 78)
        print("  digital80 数字分支独立终验入口")
        print("=" * 78)
        print(f"  stage={args.stage}")
        print(f"  output_dir={args.output_dir}")
        print(f"  model_path={args.model_path}")
        print(f"  benchmark_config={args.benchmark_config}")
        print(f"  final_registry={args.final_registry}")
        if args.stage == "precheck":
            result = stage_precheck(args)
            return 0 if result.get("passed") else 1
        if args.stage == "freeze":
            stage_freeze(args)
            return 0
        result = stage_formal(args)
        return 0 if result.get("passed") else 1
    except (RuntimeError, FileNotFoundError, ValueError) as exc:
        print(f"[{args.stage}] 拒绝/失败: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
