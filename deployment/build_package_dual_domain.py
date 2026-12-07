# -*- coding: utf-8 -*-
"""构建 13 类双域混合树 Windows x64 发布包。

包名 ``radioml2018-13class-dual-domain-hybrid``，ZIP 为
``dist/radioml2018-13class-dual-domain-hybrid-windows-x64.zip``。

与既有构建脚本相互独立（不修改旧脚本、不复用旧 worker exe）：
- 使用配置了 PyTorch CPU 版的环境，PyInstaller 输出写入独立目录
  ``build/radioml2018_dual_domain_hybrid``；
- 只写本包目录、本包 ZIP 与 ``results/digital_dual_domain/package``；
- 旧包 ``dist/radioml2018-13class-digital80-hybrid`` 与
  ``dist/radioml2018-13class-snr10-30`` 及其 ZIP 全程按原字节保留，
  构建前后逐一核对哈希；
- 本包的 DLL 与头文件复用已验收 native 工件的原字节副本。

构建前核对唯一冻结依据：
``results/digital_dual_domain/formal/formal_summary.json``（SHA256 已
钉死）、其引用的 ``freeze_manifest.json`` 与预登记
``acceptance_protocol.json``：
- passed=true、五项门槛复算（RML≥0.80、多速率>0.80）；
- CPU、raw、cache=False、13 类类别顺序；
- checkpoint / 候选配置 / QAM 门控 / model_manifest 磁盘 SHA256；
- 冻结源码闭包逐文件 SHA256；
- 指定验收向量目录时，核对冻结向量的 SHA256。向量由分支归档单独保存。

本脚本不生成训练数据、不重跑正式验收、不修改模型或门控。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
BUILD_ROOT = ROOT / "build" / "radioml2018_dual_domain_hybrid"
WORKER_NAME = "radioml2018_infer"
PACKAGE_NAME = "radioml2018-13class-dual-domain-hybrid"
DIST_ROOT = ROOT / "dist"
PACKAGE_DIR = DIST_ROOT / PACKAGE_NAME
ARCHIVE_BASE = DIST_ROOT / f"{PACKAGE_NAME}-windows-x64"
ARCHIVE_PATH = ARCHIVE_BASE.with_suffix(".zip")

FORMAL_DIR = ROOT / "results" / "digital_dual_domain" / "formal"
SUMMARY_PATH = FORMAL_DIR / "formal_summary.json"
FREEZE_PATH = FORMAL_DIR / "freeze_manifest.json"
PROTOCOL_PATH = ROOT / "results" / "digital_dual_domain" / "acceptance_protocol.json"
MODEL_DIR = ROOT / "models" / "digital_dual_domain"
ENTRY = ROOT / "deployment" / "infer_dual_domain.py"
HEADER_SRC = ROOT / "deployment" / "include" / "radioml2018_api.h"
README_SRC = ROOT / "deployment" / "PACKAGE_README_DUAL_DOMAIN.txt"
API_DOC_SRC = ROOT / "docs" / "RADIOML2018_API_DUAL_DOMAIN.md"
RESULT_DIR = ROOT / "results" / "digital_dual_domain" / "package"

# 参照旧包（保留、不修改）：native 工件按原字节复用。
DLL_SRC = ROOT / "deployment" / "native" / "windows-x64" / "radioml2018_api.dll"
GUARD_PACKAGES = [
    DIST_ROOT / "radioml2018-13class-digital80-hybrid",
    DIST_ROOT / "radioml2018-13class-snr10-30",
]

# 冻结锚点：results/digital_dual_domain/formal。
EXPECTED_SUMMARY_SHA256 = (
    "3f02e898e4f88f8117c86cac256aa96eea8b39262776479111980baa97b606b5"
)
EXPECTED_FREEZE_MANIFEST_SHA256 = (
    "637a12f32ba62fc9da29060ea0bc25f0ce1581635a5013ef0e895f88e9d61144"
)
EXPECTED_PROTOCOL_SHA256 = (
    "9ba906709483df8dc741075b8977496243b3a0b85c6d51ebcb2f88c037292e4f"
)
EXPECTED_CHECKPOINT_SHA256 = (
    "fd8885d4c6f4ef6e708c45144222d74c6a78a9ebc1baa060ff6295267944077f"
)
EXPECTED_CONFIG_SHA256 = (
    "7f4a43f0368744f2e46632505cfe771bdbf6cefa37ff7c02dd70533128ece023"
)
EXPECTED_QAM_GATE_SHA256 = (
    "859b9bd067475fd4f00f5ebd291831e278dc42b13f044e2dedd78da70e48ecd7"
)
EXPECTED_MANIFEST_SHA256 = (
    "8ae4d393741c411d13185a1e644fe45995eb6a6dce1208654a3bd2b7b8848d3c"
)
EXPECTED_ENTRY_SCRIPT_SHA256 = (
    "344140c8aa529a0632e4b92836219616af59c8d442654416043f102a8a511bee"
)
EXPECTED_HEADER_SHA256 = (
    "836fff1ce7dedc33f833e994c8bcbc35299cb2212e9d99973b458bec699392d4"
)
EXPECTED_DLL_SHA256 = (
    "4753dea45225640cff6f1b2847b1e968a546df187d0568ddec427dfe506d8611"
)
EXPECTED_CLASS_ORDER = [
    "4ASK", "8ASK", "BPSK", "QPSK", "8PSK",
    "16QAM", "32QAM", "64QAM", "128QAM",
    "AM-DSB-WC", "FM", "GMSK", "OQPSK",
]

# PyInstaller 显式收集的运行时模块（与已验收运行时闭包一致）。
# QAM 幅度分支是延迟导入，静态分析不会从 digital80_candidate
# 直接看到这些模块；raw 前端不会导入 digital80_adaptive，故不收集。
HIDDEN_IMPORTS = [
    "digital80_candidate_entry",
    "src.classification.digital80_candidate",
    "src.classification.digital80_multirate",
    "src.classification.qam_hybrid_85",
    "src.classification.qam_amplitude",
    "src.classification.qam_iq_85",
    "src.preprocessing.qam_capture",
    "src.preprocessing.qam_frame_85",
    "src.preprocessing.qam_timing_85",
    "src.preprocessing.qam_synthetic_85",
    "src.preprocessing.symbol_rate_estimator",
    "src.preprocessing.symbol_sync",
    "scipy.special",
    "src.data_loading.dataset",
    "src.digital80.config",
    "src.digital80.framing",
    "src.digital80.generator",
    "src.digital80.io",
    "src.digital80.metrics",
    "sklearn.model_selection",
    "sklearn.metrics",
    "h5py",
]

# 训练/可视化/GPU 依赖不进入发布 worker；datasets 与 pyarrow 在
# src/data_loading/dataset.py 和 qam_hybrid_85 中都是可选导入，
# 缺失时对应 try/except 会正常降级。
EXCLUDE_MODULES = [
    "datasets", "pyarrow", "pandas", "matplotlib", "seaborn",
    "torchvision", "torchaudio", "tensorflow", "keras",
    "transformers", "onnxruntime", "lightning", "pytorch_lightning",
    "hydra", "xgboost", "lightgbm", "catboost", "jax", "jaxlib",
    "cupy", "dask", "ray", "IPython", "jupyter", "notebook",
    "PyQt5", "PyQt6", "PySide6",
]

MODEL_FILES = [
    "digital80_candidate_config.json",
    "qam_gate_config.json",
    "model_manifest.json",
    "digital_dual_domain_final.pt",
]


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(
        timespec="seconds")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, obj: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def verify_formal_freeze(vectors_dir: Path | None = None) -> Dict:
    """核对正式摘要、冻结清单、预登记与磁盘工件；失败即抛异常。"""
    fails: List[str] = []
    for p in (SUMMARY_PATH, FREEZE_PATH, PROTOCOL_PATH):
        if not p.is_file():
            raise FileNotFoundError(f"冻结依据缺失: {p}")

    summary_sha = sha256_file(SUMMARY_PATH)
    freeze_sha = sha256_file(FREEZE_PATH)
    protocol_sha = sha256_file(PROTOCOL_PATH)
    entry_sha = sha256_file(ROOT / "scripts" / "digital80_candidate_entry.py")
    if summary_sha != EXPECTED_SUMMARY_SHA256:
        raise RuntimeError(f"formal_summary SHA256 与钉死值不一致: {summary_sha}")
    if freeze_sha != EXPECTED_FREEZE_MANIFEST_SHA256:
        raise RuntimeError(f"freeze_manifest SHA256 与钉死值不一致: {freeze_sha}")
    if protocol_sha != EXPECTED_PROTOCOL_SHA256:
        raise RuntimeError(f"预登记 SHA256 与钉死值不一致: {protocol_sha}")
    if entry_sha != EXPECTED_ENTRY_SCRIPT_SHA256:
        raise RuntimeError(f"验收入口脚本 SHA256 与冻结不一致: {entry_sha}")

    summary = load_json(SUMMARY_PATH)
    freeze = load_json(FREEZE_PATH)
    protocol = load_json(PROTOCOL_PATH)

    if summary.get("schema") != "digital_dual_domain.acceptance.v1":
        fails.append("formal schema")
    if summary.get("smoke") is not False:
        fails.append("smoke flag")
    if summary.get("passed") is not True:
        fails.append("passed flag")
    if summary.get("freeze_manifest", {}).get("sha256") != freeze_sha:
        fails.append("summary 登记的 freeze_manifest 哈希")

    gates = summary.get("gates") or {}
    expected_gate_names = {"rml_val_float", "rml_val_q15", "rml_test_q15",
                           "mr_fresh_digital", "mr_original_digital"}
    if set(gates) != expected_gate_names or not all(gates.values()):
        fails.append("gates")
    th = protocol["threshold"]
    rep = summary["reports"]
    for name in ("rml_val_float", "rml_val_q15", "rml_test_q15"):
        ok = float(rep[name]["accuracy"]) >= float(th["rml_min_accuracy"])
        if gates.get(name) is not bool(ok):
            fails.append(f"{name} 门槛复算不符")
    for name in ("mr_fresh_digital", "mr_original_digital"):
        ok = float(rep[name]["accuracy"]) > float(th["multirate_strictly_above"])
        if gates.get(name) is not bool(ok):
            fails.append(f"{name} 门槛复算不符")
    if fails:
        raise RuntimeError("冻结门槛核对失败: " + "; ".join(fails))

    if freeze.get("protocol") != protocol:
        raise RuntimeError("冻结清单 protocol 块与预登记不一致")
    model = summary["model"]
    if freeze.get("selected_artifacts", {}).get("model") != model:
        raise RuntimeError("摘要与冻结清单的模型块不一致")
    if (str(model.get("frontend")).lower() != "raw"
            or str(model.get("device")).lower() != "cpu"
            or model.get("cache_enabled") is not False):
        raise RuntimeError("冻结模型不是 CPU/raw/cache=False")
    if list(model.get("classes") or []) != EXPECTED_CLASS_ORDER:
        raise RuntimeError("冻结类别顺序与 13 类基准不一致")

    # 工件磁盘哈希。
    artifact_actual = {}
    for name, info in model["artifact_hashes"].items():
        path = MODEL_DIR / name
        actual = sha256_file(path) if path.is_file() else None
        artifact_actual[name] = actual
        if actual != info["sha256"]:
            raise RuntimeError(f"工件 {name} SHA256 不一致: {actual}")
    pinned = {
        "digital_dual_domain_final.pt": EXPECTED_CHECKPOINT_SHA256,
        "digital80_candidate_config.json": EXPECTED_CONFIG_SHA256,
        "qam_gate_config.json": EXPECTED_QAM_GATE_SHA256,
        "model_manifest.json": EXPECTED_MANIFEST_SHA256,
    }
    for name, exp in pinned.items():
        if artifact_actual.get(name) != exp:
            raise RuntimeError(f"工件 {name} 与钉死冻结值不一致")

    # 冻结源码闭包。
    source_actual: Dict[str, str] = {}
    for rel, expected in freeze["source_hashes"].items():
        path = ROOT / rel.replace("\\", "/")
        if not path.is_file():
            raise FileNotFoundError(f"冻结源码缺失: {rel}")
        actual = sha256_file(path)
        source_actual[rel] = actual
        if actual != expected:
            raise RuntimeError(
                f"冻结源码 SHA256 不一致: {rel} {actual} != {expected}")

    # 正式向量（不入包，仅登记核对）。
    vector_actual: Dict[str, Dict] = {}
    for name, info in summary["package_vectors"].items():
        if vectors_dir is not None:
            path = vectors_dir / Path(info["path"]).name
            if sha256_file(path) != info["sha256"]:
                raise RuntimeError(f"正式向量 {name} SHA256 不一致")
        vector_actual[name] = {**info, "verified_for_build": vectors_dir is not None}

    return {
        "formal_summary_path": str(SUMMARY_PATH),
        "formal_summary_sha256": summary_sha,
        "freeze_manifest_path": str(FREEZE_PATH),
        "freeze_manifest_sha256": freeze_sha,
        "acceptance_protocol_path": str(PROTOCOL_PATH),
        "acceptance_protocol_sha256": protocol_sha,
        "entry_script_sha256": entry_sha,
        "source_files_checked": len(source_actual),
        "source_hashes": source_actual,
        "model_artifact_sha256": artifact_actual,
        "package_vectors": vector_actual,
        "gates": gates,
        "threshold_recompute": "PASS",
        "class_order": EXPECTED_CLASS_ORDER,
    }


def verify_build_environment() -> Dict:
    """确认使用 Windows x64 和 PyTorch CPU 版。"""
    if os.name != "nt" or sys.maxsize <= 2**32:
        raise RuntimeError("本构建脚本需要 Windows x64 Python")
    import torch
    import numpy
    import scipy
    import sklearn
    import PyInstaller
    if "+cpu" not in torch.__version__:
        raise RuntimeError(f"构建环境 torch 不是 CPU 版本: {torch.__version__}")
    return {
        "python": sys.version,
        "executable": sys.executable,
        "venv": str(Path(sys.prefix).resolve()),
        "torch": torch.__version__,
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "pyinstaller": PyInstaller.__version__,
    }


def remove_path(path: Path) -> None:
    if not path.exists():
        return

    def onerror(func, target, exc_info):
        error = exc_info[1]
        if not isinstance(error, PermissionError):
            raise error
        os.chmod(target, 0o700)
        func(target)

    shutil.rmtree(path, onerror=onerror)


def build_worker() -> Path:
    """用 PyInstaller 构建 CPU worker（onedir，独立输出路径）。"""
    from PyInstaller.__main__ import run as run_pyinstaller

    worker_dist = BUILD_ROOT / "worker-dist"
    work_dir = BUILD_ROOT / "pyinstaller"
    remove_path(worker_dist)
    remove_path(work_dir)
    worker_dist.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    args = [
        "--clean", "--noconfirm", "--onedir",
        "--name", WORKER_NAME,
        "--distpath", str(worker_dist),
        "--workpath", str(work_dir),
        "--specpath", str(work_dir),
        "--paths", str(ROOT),
        "--paths", str(ROOT / "scripts"),
        "--console",
    ]
    for module in HIDDEN_IMPORTS:
        args.extend(("--hidden-import", module))
    for module in EXCLUDE_MODULES:
        args.extend(("--exclude-module", module))
    args.append(str(ENTRY))
    run_pyinstaller(args)

    worker = worker_dist / WORKER_NAME / f"{WORKER_NAME}.exe"
    if not worker.is_file():
        raise FileNotFoundError(f"PyInstaller 未生成 worker: {worker}")
    return worker


def copy_model_files(package_dir: Path) -> Dict[str, str]:
    """按原字节复制冻结模型与配置到 models/digital_dual_domain。"""
    model_out = package_dir / "models" / "digital_dual_domain"
    model_out.mkdir(parents=True, exist_ok=True)
    hashes: Dict[str, str] = {}
    for name in MODEL_FILES:
        src = MODEL_DIR / name
        if not src.is_file():
            raise FileNotFoundError(f"模型文件缺失: {src}")
        dst = model_out / name
        shutil.copy2(src, dst)
        hashes[name] = sha256_file(dst)
    pinned = {
        "digital_dual_domain_final.pt": EXPECTED_CHECKPOINT_SHA256,
        "digital80_candidate_config.json": EXPECTED_CONFIG_SHA256,
        "qam_gate_config.json": EXPECTED_QAM_GATE_SHA256,
        "model_manifest.json": EXPECTED_MANIFEST_SHA256,
    }
    for name, exp in pinned.items():
        if hashes[name] != exp:
            raise RuntimeError(f"复制后的 {name} SHA256 与冻结值不一致")
    return hashes


def copy_docs_and_native(package_dir: Path) -> Dict[str, str]:
    """复制原字节头文件、已验收 native DLL 和发布说明/API 文档。"""
    include_dir = package_dir / "include"
    include_dir.mkdir(parents=True, exist_ok=True)
    header_dst = include_dir / "radioml2018_api.h"
    shutil.copy2(HEADER_SRC, header_dst)
    header_sha = sha256_file(header_dst)
    if header_sha != EXPECTED_HEADER_SHA256:
        raise RuntimeError("头文件 SHA256 与冻结值不一致")

    if sha256_file(DLL_SRC) != EXPECTED_DLL_SHA256:
        raise RuntimeError("来源 DLL SHA256 与基线不一致，拒绝复制")
    dll_dst = package_dir / "radioml2018_api.dll"
    shutil.copy2(DLL_SRC, dll_dst)
    dll_sha = sha256_file(dll_dst)
    if dll_sha != EXPECTED_DLL_SHA256:
        raise RuntimeError("复制后的 DLL SHA256 不一致")

    readme_dst = package_dir / "PACKAGE_README.txt"
    shutil.copy2(README_SRC, readme_dst)
    api_doc_dst = package_dir / "RADIOML2018_API.md"
    shutil.copy2(API_DOC_SRC, api_doc_dst)
    return {
        "header_sha256": header_sha,
        "dll_sha256": dll_sha,
        "readme_sha256": sha256_file(readme_dst),
        "api_doc_sha256": sha256_file(api_doc_dst),
    }


def install_manifest(package_dir: Path) -> Dict:
    """逐文件列出包内容（相对路径、大小、SHA256），作为装包清单。"""
    files = []
    for path in sorted(package_dir.rglob("*")):
        if path.is_file():
            files.append({
                "path": str(path.relative_to(package_dir)).replace("\\", "/"),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            })
    total = sum(item["size_bytes"] for item in files)
    return {"file_count": len(files), "total_bytes": total, "files": files}


def snapshot_guarded() -> Dict:
    """旧包与旧 ZIP 的基线哈希快照（只核对，不写入）。"""
    snap: Dict[str, Dict] = {}
    for pkg in GUARD_PACKAGES:
        if not pkg.is_dir():
            snap[str(pkg)] = {"exists": False}
            continue
        entries = {}
        for name in ("radioml2018_api.dll", "include/radioml2018_api.h",
                     "worker/radioml2018_infer.exe", "PACKAGE_README.txt"):
            p = pkg / name
            entries[name] = sha256_file(p) if p.is_file() else None
        zip_path = DIST_ROOT / f"{pkg.name}-windows-x64.zip"
        entries["__zip__"] = (str(zip_path),
                              sha256_file(zip_path) if zip_path.is_file() else None)
        snap[str(pkg)] = {"exists": True, "files": entries}
    return snap


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="构建 13 类双域混合树 Windows x64 发布包")
    parser.add_argument(
        "--force", action="store_true",
        help="允许重建本包目录和 ZIP（不会触碰旧包）")
    parser.add_argument(
        "--reuse-worker", action="store_true",
        help="复用现有 PyInstaller worker-dist，跳过重新打包")
    parser.add_argument(
        "--vectors-dir", type=Path,
        help="核对单独归档的正式验收向量目录")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if (PACKAGE_DIR.exists() or ARCHIVE_PATH.exists()) and not args.force:
        raise RuntimeError("目标包已存在，使用 --force 重建")

    guard_before = snapshot_guarded()

    freeze = verify_formal_freeze(args.vectors_dir)
    write_json(RESULT_DIR / "freeze_verification.json", freeze)
    env = verify_build_environment()
    if sha256_file(DLL_SRC) != EXPECTED_DLL_SHA256:
        raise RuntimeError("原生 DLL SHA256 与冻结基线不一致")

    worker_exe = (BUILD_ROOT / "worker-dist" / WORKER_NAME
                  / f"{WORKER_NAME}.exe")
    if not args.reuse_worker or not worker_exe.is_file():
        worker_exe = build_worker()
    worker_dir = worker_exe.parent

    package_dir = PACKAGE_DIR
    remove_path(package_dir)
    package_dir.mkdir(parents=True, exist_ok=False)
    shutil.copytree(worker_dir, package_dir / "worker")
    model_hashes = copy_model_files(package_dir)
    doc_hashes = copy_docs_and_native(package_dir)

    worker_pkg_exe = package_dir / "worker" / f"{WORKER_NAME}.exe"
    worker_sha = sha256_file(worker_pkg_exe)
    manifest = install_manifest(package_dir)
    write_json(RESULT_DIR / "install_manifest.json", manifest)

    archive_path = Path(shutil.make_archive(
        str(ARCHIVE_BASE), "zip", root_dir=DIST_ROOT, base_dir=PACKAGE_NAME))
    archive_sha = sha256_file(archive_path)

    guard_after = snapshot_guarded()
    if guard_before != guard_after:
        raise RuntimeError("构建过程中旧包哈希发生变化，停止")

    record = {
        "schema": "dual_domain.package.build_record.v1",
        "created_at": now_iso(),
        "package_name": PACKAGE_NAME,
        "package_dir": str(package_dir),
        "archive_path": str(archive_path),
        "archive_sha256": archive_sha,
        "archive_size_bytes": archive_path.stat().st_size,
        "package_stats": {"file_count": manifest["file_count"],
                          "total_bytes": manifest["total_bytes"]},
        "worker_exe_sha256": worker_sha,
        "worker_exe_size_bytes": worker_pkg_exe.stat().st_size,
        "dll_sha256": doc_hashes["dll_sha256"],
        "header_sha256": doc_hashes["header_sha256"],
        "readme_sha256": doc_hashes["readme_sha256"],
        "api_doc_sha256": doc_hashes["api_doc_sha256"],
        "model_sha256": model_hashes,
        "build_environment": env,
        "freeze_verification": freeze,
        "old_packages_before": guard_before,
        "old_packages_after": guard_after,
        "commands": {
            "build": (
                f"{sys.executable} {Path(__file__).resolve()} --force"),
            "smoke": (
                "见 results/digital_dual_domain/package/smoke_record.json"
                "（独立解压目录执行 NPY/默认Q15/scaled Q15 冒烟）"),
        },
        "notes": (
            "PyInstaller 使用 CPU 环境和冻结的 DLL。"
            "冻结权重与配置随包复制。"),
    }
    write_json(RESULT_DIR / "build_record.json", record)
    write_json(RESULT_DIR / "package_sha256.json", {
        "zip": {"path": str(archive_path), "sha256": archive_sha,
                "size_bytes": archive_path.stat().st_size},
        "worker": {"path": str(worker_pkg_exe), "sha256": worker_sha,
                   "size_bytes": worker_pkg_exe.stat().st_size},
        "dll": {"path": str(package_dir / "radioml2018_api.dll"),
                "sha256": doc_hashes["dll_sha256"]},
        "header": {"path": str(package_dir / "include" / "radioml2018_api.h"),
                   "sha256": doc_hashes["header_sha256"]},
        "checkpoint": {
            "path": str(package_dir / "models" / "digital_dual_domain"
                        / "digital_dual_domain_final.pt"),
            "sha256": model_hashes["digital_dual_domain_final.pt"]},
        "sidecar": {
            name: {"path": str(package_dir / "models" / "digital_dual_domain"
                               / name), "sha256": digest}
            for name, digest in model_hashes.items()
            if name.endswith(".json")},
        "readme": {"sha256": doc_hashes["readme_sha256"]},
        "api_doc": {"sha256": doc_hashes["api_doc_sha256"]},
    })

    print(json.dumps({
        "package_dir": str(package_dir),
        "archive_path": str(archive_path),
        "archive_sha256": archive_sha,
        "archive_size_bytes": archive_path.stat().st_size,
        "worker_exe_sha256": worker_sha,
        "dll_sha256": doc_hashes["dll_sha256"],
        "checkpoint_sha256": model_hashes["digital_dual_domain_final.pt"],
        "package_files": manifest["file_count"],
        "build_record": str(RESULT_DIR / "build_record.json"),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"构建失败: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
