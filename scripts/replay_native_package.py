"""从独立解压目录调用原生 DLL，逐窗对照已冻结的验收向量。"""

import ctypes
import hashlib
import json
import time
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np


def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def extract_verified_layout(archive, destination, private_artifacts):
    with zipfile.ZipFile(archive) as zipped:
        names = [PurePosixPath(item.filename) for item in zipped.infolist()]
        if any(path.is_absolute() or not path.parts or ".." in path.parts
               or any(":" in part or "\\" in part for part in path.parts)
               for path in names):
            raise ValueError("ZIP 包含不安全的解压路径")
        roots = {path.parts[0] for path in names}
        if len(roots) != 1:
            raise ValueError(f"ZIP 根目录数量异常：{roots}")
        if any(path.name in private_artifacts for path in names):
            raise ValueError("ZIP 误包含独立验收的 IQ 向量或逐窗评分")
        zipped.extractall(destination)

    root = destination / roots.pop()
    required = ("radioml2018_api.dll", "worker/radioml2018_infer.exe",
                "include/radioml2018_api.h", "PACKAGE_README.txt", "RADIOML2018_API.md")
    for member in required:
        if not (root / member).is_file():
            raise FileNotFoundError(root / member)
    return root


def bind_api(dll_path):
    dll = ctypes.CDLL(str(dll_path))
    i16_ptr = ctypes.POINTER(ctypes.c_int16)
    dll.radioml2018_predict_i16.argtypes = (
        i16_ptr, i16_ptr, ctypes.c_size_t, ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_char), ctypes.c_size_t,
    )
    dll.radioml2018_predict_i16.restype = ctypes.c_int
    dll.radioml2018_predict_i16_scaled.argtypes = (
        i16_ptr, i16_ptr, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_float,
        ctypes.POINTER(ctypes.c_char), ctypes.c_size_t,
    )
    dll.radioml2018_predict_i16_scaled.restype = ctypes.c_int
    dll.radioml2018_predict_npy.argtypes = (
        ctypes.c_char_p, ctypes.POINTER(ctypes.c_char), ctypes.c_size_t,
    )
    dll.radioml2018_predict_npy.restype = ctypes.c_int
    dll.radioml2018_convert_i16_to_float.argtypes = (
        i16_ptr, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_float,
    )
    dll.radioml2018_convert_i16_to_float.restype = ctypes.c_int
    dll.radioml2018_last_error.argtypes = ()
    dll.radioml2018_last_error.restype = ctypes.c_char_p
    dll.radioml2018_api_version.argtypes = ()
    dll.radioml2018_api_version.restype = ctypes.c_char_p
    return dll


def check_abi(dll, vector_info, scratch):
    i16_ptr = ctypes.POINTER(ctypes.c_int16)
    scale = 1 / 32768
    packed = np.array([-32768, -1, 0, 1, 32767], dtype=np.int16)
    converted = np.empty_like(packed, dtype=np.float32)
    code = dll.radioml2018_convert_i16_to_float(
        packed.ctypes.data_as(i16_ptr),
        converted.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        len(packed), scale,
    )
    if code or not np.array_equal(converted, packed.astype(np.float32) * scale):
        raise RuntimeError("DLL Q15 边界转换与公开接口不符")

    # 各取一个 QAM 和非 QAM 帧，比较三个公开预测入口。
    with np.load(vector_info["path"], allow_pickle=False) as record:
        class_names = record["class_name"].tolist()
        rows = [class_names.index("16QAM"), class_names.index("BPSK")]
        iq = record["iq_int16"][rows]
        expected = record["pred_name"][rows].tolist()
    input_path = scratch / "abi_smoke.npy"
    iq_f32 = iq.astype(np.float32) * scale
    np.save(input_path, iq_f32, allow_pickle=False)
    i_samples = np.ascontiguousarray(iq[:, 0])
    q_samples = np.ascontiguousarray(iq[:, 1])
    args = (i_samples.ctypes.data_as(i16_ptr), q_samples.ctypes.data_as(i16_ptr), 2, 1024)
    response = ctypes.create_string_buffer(4096)
    codes = {}
    for name, invoke, invoke_args in (
        ("int16", dll.radioml2018_predict_i16, args),
        ("int16_scaled", dll.radioml2018_predict_i16_scaled, (*args, scale)),
        ("npy", dll.radioml2018_predict_npy, (str(input_path).encode("utf-8"),)),
    ):
        code = invoke(*invoke_args, response, len(response))
        codes[name] = int(code)
        if code:
            message = (dll.radioml2018_last_error() or b"").decode("utf-8", "replace")
            raise RuntimeError(f"DLL {name} 返回 {code}：{message}")
        if json.loads(response.value)["modulations"] != expected:
            raise RuntimeError(f"DLL {name} 的冒烟预测与冻结标签不一致")
    return {
        "version": dll.radioml2018_api_version().decode("ascii"),
        "return_codes": codes,
        "labels": expected,
        "q15_boundary_conversion_ok": True,
    }


def replay(dll, vector_info):
    path = Path(vector_info["path"])
    if sha256_file(path) != vector_info["sha256"]:
        raise ValueError(f"验收向量 SHA256 不匹配：{path}")
    with np.load(path, allow_pickle=False) as record:
        iq = record["iq_int16"]
        expected = record["pred_name"]
        truth = record["class_name"]
        if not record["valid"].all() or float(record["q15_full_scale"]) != 32768.0:
            raise ValueError(f"向量含缺失输入或缩放不一致：{path}")

    n = int(vector_info["n"])
    if iq.shape != (n, 2, 1024) or iq.dtype != np.dtype("int16"):
        raise ValueError(f"向量的形状或类型不正确：{iq.shape}, {iq.dtype}")
    i_samples = np.ascontiguousarray(iq[:, 0, :])
    q_samples = np.ascontiguousarray(iq[:, 1, :])
    i16_ptr = ctypes.POINTER(ctypes.c_int16)
    response = ctypes.create_string_buffer(1 << 20)
    started = time.perf_counter()
    code = dll.radioml2018_predict_i16(i_samples.ctypes.data_as(i16_ptr),
                                       q_samples.ctypes.data_as(i16_ptr),
                                       n, 1024, response, len(response))
    elapsed_sec = time.perf_counter() - started
    if code:
        message = (dll.radioml2018_last_error() or b"").decode("utf-8", "replace")
        raise RuntimeError(f"radioml2018_predict_i16 返回 {code}：{message}")
    predicted = np.asarray(json.loads(response.value)["modulations"])
    if predicted.shape != (n,):
        raise ValueError(f"DLL 返回帧数不匹配：{predicted.shape}，预期 {n}")
    result = {"n": n, "correct": int(np.sum(predicted == truth)),
            "matching_frozen_predictions": int(np.sum(predicted == expected)),
            "mismatch_row_indices": np.flatnonzero(predicted != expected).tolist(),
            "return_code": code, "vector_sha256": vector_info["sha256"],
            "elapsed_sec": round(elapsed_sec, 3)}
    if vector_info["is_control"]:
        result["false_digital"] = int(np.sum(~np.isin(predicted, ["AM-DSB-WC", "FM"])))
    return result
