#!/usr/bin/env python3
"""在独立解压目录经原生 DLL 复核同一发布包的双域冻结结果。"""

import argparse
import csv
import ctypes
import json
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deployment.build_package_dual_domain import EXPECTED_DLL_SHA256, EXPECTED_HEADER_SHA256
from scripts.replay_native_package import (
    bind_api,
    check_abi,
    extract_verified_layout,
    replay,
    sha256_file,
)
from scripts.accept_digital80_package import write_json

RML_FLOAT = "rml_val_float"
REPLAY_SETS = (
    "rml_test_q15",
    "mr_fresh_digital",
    "mr_original_digital",
    "rml_val_q15",
    RML_FLOAT,
    "mr_fresh_controls",
    "mr_original_controls",
)


def verify_packaged_files(root, freeze):
    model = freeze["selected_artifacts"]["model"]
    checkpoint = Path(model["path"]).name
    models = list(root.rglob(checkpoint))
    if len(models) != 1:
        raise ValueError(f"包内应有唯一冻结 checkpoint，实际为 {models}")

    artifact_hashes = {}
    for name, item in model["artifact_hashes"].items():
        digest = sha256_file(models[0].with_name(name))
        if digest != item["sha256"]:
            raise ValueError(f"包内 {name} 与冻结验收不一致")
        artifact_hashes[name] = digest

    # 复用旧包的公开 ABI，核对 DLL 和头文件均为验收过的原字节。
    dll_sha = sha256_file(root / "radioml2018_api.dll")
    header_sha = sha256_file(root / "include/radioml2018_api.h")
    if dll_sha != EXPECTED_DLL_SHA256 or header_sha != EXPECTED_HEADER_SHA256:
        raise ValueError("包内 DLL 或头文件与原生接口基准不一致")
    return {
        "artifact_sha256": artifact_hashes,
        "dll_sha256": dll_sha,
        "header_sha256": header_sha,
        "worker_sha256": sha256_file(root / "worker/radioml2018_infer.exe"),
    }


def replay_float(dll, report, classes, scratch, data_path):
    from scripts.accept_digital_dual_domain import rml_dataset

    csv_path = Path(report["csv"]["path"])
    if sha256_file(csv_path) != report["csv"]["sha256"]:
        raise ValueError("RadioML Float32 冻结逐帧记录哈希不匹配")
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        saved = list(csv.DictReader(stream))
    frames, truth, rows = rml_dataset("val", classes, data_path, smoke=False)
    names = np.asarray(classes)[truth]
    if ([int(row["row_id"]) for row in saved] != [row["row_id"] for row in rows]
            or [row["class_name"] for row in saved] != names.tolist()):
        raise ValueError("RadioML Float32 复放行号或真值不匹配")

    path = scratch / "radioml_val_float.npy"
    np.save(path, frames, allow_pickle=False)
    response = ctypes.create_string_buffer(1 << 20)
    started = time.perf_counter()
    code = dll.radioml2018_predict_npy(str(path).encode("utf-8"), response, len(response))
    if code:
        message = (dll.radioml2018_last_error() or b"").decode("utf-8", "replace")
        raise RuntimeError(f"Float32 NPY 接口返回 {code}，{message}")

    predicted = np.asarray(json.loads(response.value)["modulations"])
    if predicted.shape != names.shape:
        raise ValueError("Float32 NPY 返回帧数错误")
    expected = np.asarray([row["pred_name"] for row in saved])
    return {
        "n": len(predicted),
        "correct": int(np.sum(predicted == names)),
        "matching_frozen_predictions": int(np.sum(predicted == expected)),
        "mismatch_row_indices": np.flatnonzero(predicted != expected).tolist(),
        "return_code": code,
        "elapsed_sec": round(time.perf_counter() - started, 3),
    }


def replay_job(split, dll_path, scratch, formal, data_path):
    # DLL 在子进程中加载，复放结束后可释放临时解压目录。
    os.chdir(scratch)
    windows = Path(os.environ["SystemRoot"])
    os.environ["PATH"] = os.pathsep.join(map(str, (windows / "System32", windows)))
    for name in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
        os.environ.pop(name, None)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    dll = bind_api(dll_path)
    if split == RML_FLOAT:
        return replay_float(dll, formal["reports"][split], formal["model"]["classes"], scratch, data_path)
    if split == "api_smoke":
        return check_abi(dll, formal["package_vectors"]["mr_fresh_digital"], scratch)
    return replay(dll, formal["package_vectors"][split])


def main():
    from scripts.accept_digital_dual_domain import RML_DATA, read_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", required=True, type=Path)
    parser.add_argument("--formal", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--vectors-dir", type=Path, help="正式 Q15 向量的归档目录")
    parser.add_argument("--data-path", type=Path, default=RML_DATA)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    archive, output, data_path = (path.resolve() for path in (args.zip, args.output, args.data_path))
    if output.exists() or args.workers < 1:
        parser.error("输出需为新文件，进程数需为正数")
    formal_dir = args.formal.resolve().parent
    vectors_dir = args.vectors_dir.resolve() if args.vectors_dir else formal_dir
    formal = read_json(args.formal)
    if formal["smoke"] or not formal["passed"]:
        raise ValueError("复放需要已通过的正式双域结果")
    freeze_info = formal["freeze_manifest"]
    freeze_path = formal_dir / Path(freeze_info["path"]).name
    if sha256_file(freeze_path) != freeze_info["sha256"]:
        raise ValueError("冻结清单 SHA256 不匹配")
    freeze = read_json(freeze_path)
    if formal["model"] != freeze["selected_artifacts"]["model"]:
        raise ValueError("正式报告与冻结模型不一致")
    private_files = {Path(info["path"]).name for info in formal["package_vectors"].values()}
    private_files.update(Path(report["csv"]["path"]).name for report in formal["reports"].values())
    for info in formal["package_vectors"].values():
        info["path"] = str(vectors_dir / Path(info["path"]).name)
    for report in formal["reports"].values():
        report["csv"]["path"] = str(formal_dir / Path(report["csv"]["path"]).name)
    archive_sha = sha256_file(archive)

    replays = {}
    with tempfile.TemporaryDirectory(prefix="dual_domain_dll_") as directory:
        scratch = Path(directory)
        root = extract_verified_layout(archive, scratch, private_files)
        digests = verify_packaged_files(root, freeze)
        dll_path = root / "radioml2018_api.dll"
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            tasks = {pool.submit(replay_job, split, dll_path, scratch, formal, data_path): split
                     for split in (*REPLAY_SETS, "api_smoke")}
            for task in as_completed(tasks):
                split = tasks[task]
                replays[split] = task.result()
                if split != "api_smoke":
                    result = replays[split]
                    print(f"{split} {result['correct']}/{result['n']}，"
                          f"一致 {result['matching_frozen_predictions']}/{result['n']}", flush=True)

    if sha256_file(archive) != archive_sha:
        raise ValueError("复放期间 ZIP 有变化")
    parity = {}
    for split in REPLAY_SETS:
        expected, actual = formal["reports"][split], replays[split]
        parity[split] = (actual["n"] == expected["n"] == actual["matching_frozen_predictions"]
                         and actual["correct"] == expected["correct"])
    passed = all(parity.values())
    write_json(output, {
        "passed": passed,
        "zip": str(archive),
        "zip_sha256": archive_sha,
        "freeze_manifest_sha256": freeze_info["sha256"],
        "checkpoint_sha256": formal["model"]["sha256"],
        **digests,
        "prediction_parity": parity,
        "replays": replays,
    })
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
