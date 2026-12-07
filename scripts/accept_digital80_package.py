# -*- coding: utf-8 -*-
"""用发布包 DLL 重放 digital80 正式验收向量。

用途
----
不加载 Python 模型、不调用项目源码，只通过解压包内的
``radioml2018_api.dll`` 调用 ``radioml2018_predict_i16``，逐窗核对
正式摘要登记的 2,112 个数字窗与 192 个 AM/FM 对照窗。

验证内容
--------
- 默认 Q15 比例（int16 / 32768）与 1024 点窗；
- 每批 DLL 返回码、预测类别序列、与正式 pred_name 的一致数、
  相对正式真值的准确率；
- 原接口冒烟：``radioml2018_predict_npy``、
  ``radioml2018_predict_i16_scaled``、``radioml2018_convert_i16_to_float``；
- 包内 DLL、worker、配置、清单和 checkpoint 的 SHA256。

输出
----
``summary.json``、``per_window_digital.csv``、``per_window_controls.csv``、
``smoke.json``。脚本不生成训练数据，不访问正式验收脚本的内部状态。
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import hashlib
import json
import os
import platform
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# 发布包固定 CPU；在任何 DLL 调用前清除 CUDA 可见设备，worker 会继承。
os.environ["CUDA_VISIBLE_DEVICES"] = ""

FRAME_LEN = 1024
DEFAULT_SCALE = 1.0 / 32768.0
EXPECTED_CLASS_ORDER = [
    "4ASK", "8ASK", "BPSK", "QPSK", "8PSK",
    "16QAM", "32QAM", "64QAM", "128QAM",
    "AM-DSB-WC", "FM", "GMSK", "OQPSK",
]
DIGITAL_CLASSES = set(EXPECTED_CLASS_ORDER[:9] + ["GMSK", "OQPSK"])
CONTROL_CLASSES = {"AM-DSB-WC", "FM"}


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, obj: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def write_csv(path: Path, rows: Sequence[Dict], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames,
                                extrasaction="ignore", restval="")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


class Api:
    """radioml2018_api.dll 的 ctypes 封装。"""

    def __init__(self, dll_path: Path):
        self.dll_path = dll_path
        self.lib = ctypes.CDLL(str(dll_path))
        c_int16_p = ctypes.POINTER(ctypes.c_int16)
        c_float_p = ctypes.POINTER(ctypes.c_float)
        self.lib.radioml2018_predict_npy.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
        self.lib.radioml2018_predict_npy.restype = ctypes.c_int
        self.lib.radioml2018_predict_i16.argtypes = [
            c_int16_p, c_int16_p, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_char_p, ctypes.c_size_t]
        self.lib.radioml2018_predict_i16.restype = ctypes.c_int
        self.lib.radioml2018_predict_i16_scaled.argtypes = [
            c_int16_p, c_int16_p, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_float, ctypes.c_char_p, ctypes.c_size_t]
        self.lib.radioml2018_predict_i16_scaled.restype = ctypes.c_int
        self.lib.radioml2018_convert_i16_to_float.argtypes = [
            c_int16_p, c_float_p, ctypes.c_size_t, ctypes.c_float]
        self.lib.radioml2018_convert_i16_to_float.restype = ctypes.c_int
        self.lib.radioml2018_last_error.argtypes = []
        self.lib.radioml2018_last_error.restype = ctypes.c_char_p
        self.lib.radioml2018_api_version.argtypes = []
        self.lib.radioml2018_api_version.restype = ctypes.c_char_p

    def last_error(self) -> str:
        value = self.lib.radioml2018_last_error()
        return value.decode("utf-8", "replace") if value else ""

    def api_version(self) -> str:
        value = self.lib.radioml2018_api_version()
        return value.decode("ascii", "replace") if value else ""

    def predict_i16(self, frames: np.ndarray, capacity: int = 4 * 1024 * 1024
                    ) -> Tuple[int, List[str], str, float]:
        """调用默认 Q15 接口；返回（返回码、类别名、错误、耗时秒）。"""
        frames = np.ascontiguousarray(frames, dtype=np.int16)
        n, _, samples = frames.shape
        i_values = np.ascontiguousarray(frames[:, 0, :].reshape(-1))
        q_values = np.ascontiguousarray(frames[:, 1, :].reshape(-1))
        output = ctypes.create_string_buffer(capacity)
        start = time.perf_counter()
        rc = self.lib.radioml2018_predict_i16(
            i_values.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            q_values.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            ctypes.c_size_t(n), ctypes.c_size_t(samples),
            output, ctypes.c_size_t(capacity))
        elapsed = time.perf_counter() - start
        if rc != 0:
            return rc, [], self.last_error(), elapsed
        payload = json.loads(output.value.decode("utf-8"))
        return rc, list(payload["modulations"]), "", elapsed

    def predict_i16_scaled(self, frames: np.ndarray, scale: float,
                           capacity: int = 4 * 1024 * 1024
                           ) -> Tuple[int, List[str], str, float]:
        frames = np.ascontiguousarray(frames, dtype=np.int16)
        n, _, samples = frames.shape
        i_values = np.ascontiguousarray(frames[:, 0, :].reshape(-1))
        q_values = np.ascontiguousarray(frames[:, 1, :].reshape(-1))
        output = ctypes.create_string_buffer(capacity)
        start = time.perf_counter()
        rc = self.lib.radioml2018_predict_i16_scaled(
            i_values.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            q_values.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            ctypes.c_size_t(n), ctypes.c_size_t(samples),
            ctypes.c_float(float(scale)), output, ctypes.c_size_t(capacity))
        elapsed = time.perf_counter() - start
        if rc != 0:
            return rc, [], self.last_error(), elapsed
        payload = json.loads(output.value.decode("utf-8"))
        return rc, list(payload["modulations"]), "", elapsed

    def predict_npy(self, npy_path: Path, capacity: int = 4 * 1024 * 1024
                    ) -> Tuple[int, List[str], str, float]:
        output = ctypes.create_string_buffer(capacity)
        start = time.perf_counter()
        rc = self.lib.radioml2018_predict_npy(
            str(npy_path).encode("utf-8"), output,
            ctypes.c_size_t(capacity))
        elapsed = time.perf_counter() - start
        if rc != 0:
            return rc, [], self.last_error(), elapsed
        payload = json.loads(output.value.decode("utf-8"))
        return rc, list(payload["modulations"]), "", elapsed

    def convert_i16_to_float(self, values: np.ndarray,
                             scale: float) -> Tuple[int, np.ndarray]:
        values = np.ascontiguousarray(values, dtype=np.int16)
        output = np.zeros(values.shape, dtype=np.float32)
        rc = self.lib.radioml2018_convert_i16_to_float(
            values.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            output.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_size_t(values.size), ctypes.c_float(float(scale)))
        return rc, output


def read_vectors(path: Path) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key] for key in z.files}


def batch_metrics(names: List[str], truth: List[str]) -> Dict[str, Dict]:
    by_class: Dict[str, Dict] = {}
    for pred, true in zip(names, truth):
        rec = by_class.setdefault(true, {"n": 0, "correct": 0})
        rec["n"] += 1
        rec["correct"] += int(pred == true)
    for rec in by_class.values():
        rec["accuracy"] = rec["correct"] / rec["n"] if rec["n"] else 0.0
    return by_class


def replay_split(
    api: Api,
    vectors: Dict[str, np.ndarray],
    split: str,
    batch_size: int,
    out_csv: Path,
    limit: Optional[int] = None,
) -> Dict:
    """分批调用 DLL，逐窗比较正式预测与真值。"""
    iq = np.asarray(vectors["iq_int16"], dtype=np.int16)
    expected = [str(v) for v in vectors["pred_name"]]
    truth = [str(v) for v in vectors["class_name"]]
    n_total = len(iq)
    if limit is not None:
        iq = iq[:limit]
        expected = expected[:limit]
        truth = truth[:limit]
        n_total = len(iq)

    predicted: List[str] = []
    rows: List[Dict] = []
    batch_records: List[Dict] = []
    offset = 0
    batch_id = 0
    while offset < n_total:
        end = min(n_total, offset + batch_size)
        chunk = iq[offset:end]
        rc, names, error, elapsed = api.predict_i16(chunk)
        if rc != 0:
            raise RuntimeError(
                f"{split} 第 {batch_id} 批 DLL 返回码 {rc}: {error}")
        if len(names) != end - offset:
            raise RuntimeError(
                f"{split} 第 {batch_id} 批预测数 {len(names)} "
                f"与输入数 {end - offset} 不一致")
        batch_records.append({
            "batch_id": batch_id,
            "start": offset,
            "end": end,
            "n": end - offset,
            "return_code": rc,
            "elapsed_s": round(elapsed, 3),
            "json_bytes": len(json.dumps({"modulations": names},
                                         ensure_ascii=False).encode("utf-8")),
        })
        for local, name in enumerate(names):
            idx = offset + local
            exp = expected[idx]
            true = truth[idx]
            rows.append({
                "split": split,
                "index": idx,
                "class_name": true,
                "snr_db": float(vectors["snr_db"][idx]),
                "condition_id": str(vectors["condition_id"][idx]),
                "recording_id": str(vectors["recording_id"][idx]),
                "window_index": int(vectors["window_index"][idx]),
                "expected_pred": exp,
                "predicted": name,
                "match_expected_pred": int(name == exp),
                "correct": int(name == true),
            })
        predicted.extend(names)
        offset = end
        batch_id += 1

    correct = sum(int(p == t) for p, t in zip(predicted, truth))
    sequence_match = sum(int(p == e) for p, e in zip(predicted, expected))
    # 正式包的目标是复现冻结预测序列；数字类本身并非 100% 准确。
    # 这里以正式向量的 pred_name 与 correct 字段作为期望值。
    formal_correct = sum(int(e == t) for e, t in zip(expected, truth))
    write_csv(out_csv, rows, [
        "split", "index", "class_name", "snr_db", "condition_id",
        "recording_id", "window_index", "expected_pred", "predicted",
        "match_expected_pred", "correct",
    ])
    result = {
        "n": n_total,
        "correct": correct,
        "accuracy": correct / n_total if n_total else 0.0,
        "formal_correct": formal_correct,
        "formal_accuracy": (formal_correct / n_total
                            if n_total else 0.0),
        "accuracy_matches_formal": correct == formal_correct,
        "sequence_match": sequence_match,
        "sequence_match_accuracy": (sequence_match / n_total
                                    if n_total else 0.0),
        "batch_size": batch_size,
        "batches": batch_records,
        "by_class": batch_metrics(predicted, truth),
    }
    if split == "controls":
        false_trigger = sum(int(p not in CONTROL_CLASSES) for p in predicted)
        result["false_trigger"] = false_trigger
        result["analog_correct"] = correct
    return result


def smoke_test(api: Api, vectors: Dict[str, np.ndarray],
               out_path: Path) -> Dict:
    """对原接口做小样本冒烟：predict_npy / scaled / Q15 转换。"""
    frames = np.asarray(vectors["iq_int16"][:2], dtype=np.int16)
    expected = [str(v) for v in vectors["pred_name"][:2]]
    truth = [str(v) for v in vectors["class_name"][:2]]

    rc_default, names_default, err_default, elapsed_default = \
        api.predict_i16(frames)
    if rc_default != 0:
        raise RuntimeError(f"默认接口冒烟失败: {rc_default} {err_default}")

    # 真正的逐窗路径：每次只传 1 帧，覆盖 ASK/QAM/PSK/GMSK 代表窗。
    single_indices = [0]
    for target in ("16QAM", "128QAM", "GMSK"):
        hits = np.flatnonzero(vectors["pred_name"] == target)
        if hits.size:
            single_indices.append(int(hits[0]))
    single_window = []
    for idx in single_indices:
        rc_single, names_single, err_single, elapsed_single = \
            api.predict_i16(vectors["iq_int16"][idx:idx + 1])
        if rc_single != 0:
            raise RuntimeError(
                f"单窗 {idx} 冒烟失败: {rc_single} {err_single}")
        single_window.append({
            "index": idx,
            "return_code": rc_single,
            "expected": str(vectors["pred_name"][idx]),
            "truth": str(vectors["class_name"][idx]),
            "predicted": names_single[0] if names_single else "",
            "match_expected": int(
                names_single == [str(vectors["pred_name"][idx])]),
            "correct": int(names_single == [str(vectors["class_name"][idx])]),
            "elapsed_s": round(elapsed_single, 3),
        })

    rc_scaled, names_scaled, err_scaled, elapsed_scaled = \
        api.predict_i16_scaled(frames, DEFAULT_SCALE)
    if rc_scaled != 0:
        raise RuntimeError(f"scaled 接口冒烟失败: {rc_scaled} {err_scaled}")

    with tempfile.NamedTemporaryFile(suffix=".npy", delete=False) as handle:
        npy_path = Path(handle.name)
    try:
        float_frames = frames.astype(np.float32) * np.float32(DEFAULT_SCALE)
        np.save(npy_path, float_frames)
        rc_npy, names_npy, err_npy, elapsed_npy = api.predict_npy(npy_path)
        if rc_npy != 0:
            raise RuntimeError(f"predict_npy 冒烟失败: {rc_npy} {err_npy}")
    finally:
        npy_path.unlink(missing_ok=True)

    q15_values = np.asarray(
        [-32768, -12345, -1, 0, 1, 12345, 32767, 16384], dtype=np.int16)
    rc_convert, converted = api.convert_i16_to_float(
        q15_values, DEFAULT_SCALE)
    expected_convert = (q15_values.astype(np.float32)
                        * np.float32(DEFAULT_SCALE))
    convert_exact = bool(np.array_equal(converted, expected_convert))
    convert_max_abs = float(np.max(np.abs(
        converted.astype(np.float64) - expected_convert.astype(np.float64))))

    # 参数校验：空指针应返回 1，且 last_error 非空。
    invalid_rc = api.lib.radioml2018_predict_i16(
        None, None, ctypes.c_size_t(0), ctypes.c_size_t(0),
        ctypes.create_string_buffer(16), ctypes.c_size_t(16))
    invalid_error = api.last_error()

    result = {
        "api_version": api.api_version(),
        "default": {
            "return_code": rc_default,
            "predicted": names_default,
            "expected": expected,
            "match": int(names_default == expected),
            "correct": int(names_default == truth),
            "elapsed_s": round(elapsed_default, 3),
        },
        "scaled": {
            "return_code": rc_scaled,
            "input_scale": DEFAULT_SCALE,
            "predicted": names_scaled,
            "match_default": int(names_scaled == names_default),
            "match_expected": int(names_scaled == expected),
            "elapsed_s": round(elapsed_scaled, 3),
        },
        "predict_npy": {
            "return_code": rc_npy,
            "predicted": names_npy,
            "match_default": int(names_npy == names_default),
            "match_expected": int(names_npy == expected),
            "elapsed_s": round(elapsed_npy, 3),
        },
        "q15_conversion": {
            "return_code": rc_convert,
            "exact_float32_match": convert_exact,
            "max_abs_error": convert_max_abs,
            "input": q15_values.tolist(),
            "output": [float(v) for v in converted],
            "expected": [float(v) for v in expected_convert],
        },
        "invalid_argument": {
            "return_code": invalid_rc,
            "last_error_nonempty": bool(invalid_error),
            "last_error": invalid_error,
        },
        "single_window": single_window,
    }
    result["passed"] = bool(
        names_default == expected
        and names_scaled == names_default
        and names_npy == names_default
        and convert_exact
        and invalid_rc == 1
        and bool(invalid_error)
        and all(item["match_expected"] for item in single_window))
    write_json(out_path, result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="用 digital80 发布包 DLL 重放正式验收向量")
    parser.add_argument("--package-dir", required=True, type=Path,
                        help="解压后的发布包根目录")
    parser.add_argument("--vectors", required=True, type=Path,
                        help="正式数字验收向量 NPZ")
    parser.add_argument("--controls", required=True, type=Path,
                        help="正式 AM/FM 对照向量 NPZ")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=512,
                        help="每批 DLL 调用的窗数（默认 512）")
    parser.add_argument("--limit", type=int, default=None,
                        help="只重放前 N 个数字窗，用于快速排查")
    parser.add_argument("--skip-smoke", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    package_dir = args.package_dir.resolve()
    dll_path = package_dir / "radioml2018_api.dll"
    worker_path = package_dir / "worker" / "radioml2018_infer.exe"
    model_dir = (package_dir / "models"
                 / "digital80_remediation_multirate")
    for path in (dll_path, worker_path,
                 model_dir / "digital80_multirate_final.pt",
                 model_dir / "digital80_candidate_config.json",
                 model_dir / "qam_gate_config.json",
                 model_dir / "model_manifest.json"):
        if not path.is_file():
            raise FileNotFoundError(f"发布包缺少文件: {path}")

    api = Api(dll_path)
    digital = read_vectors(args.vectors)
    controls = read_vectors(args.controls)
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    started = now_iso()
    digital_result = replay_split(
        api, digital, "digital", args.batch_size,
        out_dir / "per_window_digital.csv", limit=args.limit)
    control_result = replay_split(
        api, controls, "controls", args.batch_size,
        out_dir / "per_window_controls.csv", limit=args.limit)
    smoke = (None if args.skip_smoke
             else smoke_test(api, digital, out_dir / "smoke.json"))

    summary = {
        "schema": "digital80.package_replay.v1",
        "created_at": started,
        "finished_at": now_iso(),
        "package_dir": str(package_dir),
        "cwd": os.getcwd(),
        "environment": {
            "python": sys.version,
            "executable": sys.executable,
            "platform": platform.platform(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "path_head": os.environ.get("PATH", "").split(os.pathsep)[:3],
        },
        "hashes": {
            "dll": sha256_file(dll_path),
            "worker_exe": sha256_file(worker_path),
            "header": sha256_file(
                package_dir / "include" / "radioml2018_api.h"),
            "digital80_candidate_config.json": sha256_file(
                model_dir / "digital80_candidate_config.json"),
            "qam_gate_config.json": sha256_file(
                model_dir / "qam_gate_config.json"),
            "model_manifest.json": sha256_file(
                model_dir / "model_manifest.json"),
            "checkpoint": sha256_file(
                model_dir / "digital80_multirate_final.pt"),
        },
        "vectors": {
            "digital": {
                "path": str(args.vectors.resolve()),
                "sha256": sha256_file(args.vectors.resolve()),
                "n": int(len(digital["iq_int16"])),
            },
            "controls": {
                "path": str(args.controls.resolve()),
                "sha256": sha256_file(args.controls.resolve()),
                "n": int(len(controls["iq_int16"])),
            },
        },
        "class_order": EXPECTED_CLASS_ORDER,
        "digital": digital_result,
        "controls": control_result,
        "smoke": smoke,
    }
    summary["passed"] = bool(
        digital_result["sequence_match"] == digital_result["n"]
        and digital_result["correct"] == digital_result["formal_correct"]
        and control_result["sequence_match"] == control_result["n"]
        and control_result["correct"] == control_result["formal_correct"]
        and (smoke is None or smoke["passed"]))
    summary["allow_partial"] = args.limit is not None
    write_json(out_dir / "summary.json", summary)
    print(json.dumps({
        "passed": summary["passed"],
        "allow_partial": summary["allow_partial"],
        "digital": {
            "n": digital_result["n"],
            "correct": digital_result["correct"],
            "accuracy": digital_result["accuracy"],
            "formal_correct": digital_result["formal_correct"],
            "formal_accuracy": digital_result["formal_accuracy"],
            "accuracy_matches_formal": digital_result[
                "accuracy_matches_formal"],
            "sequence_match": digital_result["sequence_match"],
            "batch_return_codes": [b["return_code"]
                                   for b in digital_result["batches"]],
        },
        "controls": {
            "n": control_result["n"],
            "correct": control_result["correct"],
            "accuracy": control_result["accuracy"],
            "formal_correct": control_result["formal_correct"],
            "formal_accuracy": control_result["formal_accuracy"],
            "accuracy_matches_formal": control_result[
                "accuracy_matches_formal"],
            "sequence_match": control_result["sequence_match"],
            "false_trigger": control_result["false_trigger"],
            "batch_return_codes": [b["return_code"]
                                   for b in control_result["batches"]],
        },
        "smoke_passed": (None if smoke is None else smoke["passed"]),
        "summary": str(out_dir / "summary.json"),
    }, ensure_ascii=False, indent=2))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"重放失败: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise