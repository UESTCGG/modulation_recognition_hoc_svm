# -*- coding: utf-8 -*-
"""13 类双域混合树发布包的独立 CPU 推理 worker。

本文件是 ``radioml2018-13class-dual-domain-hybrid`` 发布包新增的
worker 入口，不修改任何冻结的验收源码（唯一复用的冻结入口是
``scripts/digital80_candidate_entry.py::build_entry``，按原字节调用）。
DLL 以 ``--input <npy>`` 启动本程序；NPY 由 DLL 按 Q15 比例
``int16 * input_scale``（默认 ``1/32768``）写成
``float32 (batch, 2, 1024)``。

冻结依据
--------
- ``results/digital_dual_domain/formal/formal_summary.json``（SHA256
  3f02e898e4f88f8117c86cac256aa96eea8b39262776479111980baa97b606b5）；
- 其引用的 ``freeze_manifest.json``（SHA256 637a12f3…e9d61144）；
- 预登记 ``results/digital_dual_domain/acceptance_protocol.json``。
下述哈希取自正式冻结工件清单，作为发布包自校验的外部锚点，
避免只信任包内清单的自声明。

运行时约束
----------
- 设备固定 CPU：启动即清空 ``CUDA_VISIBLE_DEVICES``；
- 前端固定 ``raw``：只使用当前 1024 点 IQ 窗本身，唯一输入是 IQ；
- ``build_entry`` 以 ``cache=False`` 构造，禁用逐窗哈希缓存；
- 不读取采样率、符号率、SNR、源域 ID、标签或录波上下文；
- 模型目录从包内相对位置解析：``<包根>/models/digital_dual_domain``，
  不依赖当前工作目录；
- 校验冻结 checkpoint、候选配置、QAM 门控与 model_manifest 的 SHA256。

输出
----
成功时向标准输出打印一行紧凑 JSON。旧接口（未提供采样率）保持原有
负载不变：

    {"modulations":["QPSK","16QAM"]}

新接口通过 ``--sample-rate-khz`` 传入实际复 IQ 采样率（kHz），在
同一负载中增加逐帧 ``symbol_rate`` 数组；元素为“数字 空格 单位”的
字符串，模拟调制或估计不可靠时为 ``null``：

    {"modulations":["QPSK","16QAM"],"symbol_rate":["720 ksample/s",null]}

失败时向标准错误输出诊断并返回非零退出码。DLL 把 worker 的非零
退出视为推理失败（返回码 2）。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np

# 冻结哈希：来自 results/digital_dual_domain/formal/formal_summary.json
# 的 model.artifact_hashes（与 freeze_manifest.json 一致）。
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
EXPECTED_CLASS_ORDER = [
    "4ASK", "8ASK", "BPSK", "QPSK", "8PSK",
    "16QAM", "32QAM", "64QAM", "128QAM",
    "AM-DSB-WC", "FM", "GMSK", "OQPSK",
]
MODEL_DIR_NAME = Path("models") / "digital_dual_domain"
FRAME_LEN = 1024


def sha256_file(path: Path) -> str:
    """计算文件 SHA256，按 1 MiB 分块读取。"""
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def package_root() -> Path:
    """返回发布包根目录。

    PyInstaller onedir 下 ``sys.executable`` 位于 ``worker/``，其父目录
    的父目录就是包根；源码方式运行时使用仓库根目录。路径只依赖
    可执行文件位置，不依赖当前工作目录。
    """
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent.parent
    return Path(__file__).resolve().parents[1]


def default_model_dir() -> Path:
    return package_root() / MODEL_DIR_NAME


def load_iq(path: str) -> np.ndarray:
    """读取并校验 DLL 写出的 Q15 NPY 输入。"""
    iq = np.load(path, allow_pickle=False)
    if iq.ndim == 2 and iq.shape[0] == 2:
        iq = iq[np.newaxis, ...]
    elif iq.ndim != 3 or iq.shape[1] != 2:
        raise ValueError(
            "IQ 数据形状必须是 (2, samples) 或 (batch, 2, samples)，"
            f"实际为 {iq.shape}")
    if iq.shape[0] == 0 or iq.shape[2] == 0:
        raise ValueError("IQ 数据不能为空")
    if iq.shape[2] != FRAME_LEN:
        raise ValueError(
            f"本发布包只接受 {FRAME_LEN} 点窗，实际 {iq.shape[2]}")
    iq = np.asarray(iq, dtype=np.float32)
    if not np.isfinite(iq).all():
        raise ValueError("IQ 数据包含 NaN 或无穷值")
    return np.ascontiguousarray(iq)


def _load_build_entry():
    """导入冻结的验收适配入口工厂（原字节脚本）。

    源码运行时把仓库 ``scripts`` 目录加入搜索路径；冻结运行时由
    PyInstaller 以 hidden import 形式包含同名模块。
    """
    script_dir = Path(__file__).resolve().parents[1] / "scripts"
    if script_dir.is_dir() and str(script_dir) not in sys.path:
        sys.path.insert(0, str(script_dir))
    from digital80_candidate_entry import build_entry
    return build_entry


def build_classifier(model_dir: Optional[Path] = None):
    """按冻结参数构造 CPU 推理入口：CPU、raw、cache=False。"""
    model_dir = Path(model_dir) if model_dir else default_model_dir()
    model_dir = model_dir.resolve()
    manifest_path = model_dir / "model_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"模型冻结清单缺失: {manifest_path}")

    # 先校验清单自身，再让 build_entry 交叉校验清单内列出的文件。
    actual_manifest = sha256_file(manifest_path)
    if actual_manifest != EXPECTED_MANIFEST_SHA256:
        raise RuntimeError(
            "model_manifest.json SHA256 不一致: "
            f"{actual_manifest} != {EXPECTED_MANIFEST_SHA256}")

    build_entry = _load_build_entry()
    entry = build_entry(
        model_dir=str(model_dir),
        device="cpu",
        frontend="raw",
        use_cache=False,
        cache=False,
        expected_checkpoint_sha256=EXPECTED_CHECKPOINT_SHA256,
        expected_qam_gate_sha256=EXPECTED_QAM_GATE_SHA256,
        expected_config_sha256=EXPECTED_CONFIG_SHA256,
        require_manifest=True,
    )
    if list(entry.modulation_types) != EXPECTED_CLASS_ORDER:
        raise RuntimeError(
            "模型类别顺序与冻结 13 类不一致: "
            f"{entry.modulation_types}")
    if str(getattr(entry, "frontend", "")) != "raw":
        raise RuntimeError("发布包前端必须是 raw")
    if bool(getattr(entry, "cache_enabled", True)):
        raise RuntimeError("发布包必须关闭逐窗缓存")
    desc = entry.describe()
    # 唯一输入为 IQ：predict 只接受 X，禁止任何源域/元数据参数。
    if desc["predict_params"] != ["X"] or (
            desc["predict_detailed_params"] != ["X"]):
        raise RuntimeError("发布包推理接口只接受 IQ 输入 X")
    return entry


def estimate_symbol_rates(frames: np.ndarray,
                          modulations: List[str],
                          sample_rate_khz: float) -> List[Optional[str]]:
    """逐帧盲估符号率并按实际采样率格式化。

    预测类别只用于选择估计器和判定模拟调制；数值来自同帧 IQ。
    单帧异常降级为 ``null``，不影响其余帧和分类结果。
    """
    # 延迟导入：旧接口路径不依赖符号率扩展模块。
    from src.preprocessing.symbol_rate_estimator import (
        estimate_symbol_rate,
        format_symbol_rate,
    )

    rates: List[Optional[str]] = []
    for index, modulation in enumerate(modulations):
        try:
            estimate = estimate_symbol_rate(frames[index], modulation)
            rates.append(format_symbol_rate(estimate.get("rho"),
                                            sample_rate_khz))
        except Exception as exc:  # 诊断信息留在 worker stderr
            print(f"符号率估计失败（帧 {index}）: "
                  f"{type(exc).__name__}: {exc}", file=sys.stderr)
            rates.append(None)
    return rates


def infer_npy(path: str, model_dir: Optional[Path] = None,
              sample_rate_khz: Optional[float] = None) -> dict:
    """执行 NPY 推理并返回公共 JSON 负载。

    ``sample_rate_khz`` 为 None 时保持旧接口负载（只有 modulations）；
    提供时增加与帧一一对应的 ``symbol_rate`` 数组。
    """
    frames = load_iq(path)
    entry = build_classifier(model_dir)
    indices = np.asarray(entry.predict(frames), dtype=np.int64)
    class_names = list(entry.modulation_types)
    if len(indices) != len(frames):
        raise RuntimeError("分类器返回的预测数量与输入样本数量不一致")
    if np.any(indices < 0) or np.any(indices >= len(class_names)):
        raise RuntimeError(f"分类器返回了无效类别索引: {indices.tolist()}")
    modulations = [class_names[int(index)] for index in indices]
    result = {"modulations": modulations}
    if sample_rate_khz is not None:
        result["symbol_rate"] = estimate_symbol_rates(
            frames, modulations, float(sample_rate_khz))
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="RadioML 2018 双域混合树 13 类 CPU 推理 worker")
    parser.add_argument("--input", required=False, default=None,
                        help="Q15 NPY 输入文件")
    parser.add_argument(
        "--model-dir", default=None,
        help="仅调试用；默认从包内相对位置解析模型目录")
    parser.add_argument(
        "--sample-rate-khz", type=float, default=None,
        help=("实际输入复 IQ 采样率（kHz，float）。提供时输出逐帧 "
              "symbol_rate；必须为有限正数"))
    parser.add_argument(
        "--check", action="store_true",
        help="只加载并输出模型描述，不执行推理")
    args = parser.parse_args(argv)
    if not args.check and not args.input:
        parser.error("需要 --input，或使用 --check")
    if args.sample_rate_khz is not None and (
            not math.isfinite(args.sample_rate_khz)
            or args.sample_rate_khz <= 0.0):
        parser.error("--sample-rate-khz 必须是有限正数（kHz）")

    # 发布包固定 CPU；在任何 torch 导入之前清空 CUDA 可见设备。
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        if args.check:
            entry = build_classifier(
                Path(args.model_dir) if args.model_dir else None)
            print(json.dumps(entry.describe(), ensure_ascii=False,
                             indent=2))
            return 0
        result = infer_npy(
            args.input,
            Path(args.model_dir) if args.model_dir else None,
            sample_rate_khz=args.sample_rate_khz)
    except Exception as exc:  # 诊断信息交给 DLL 转发到调用进程 stderr
        import traceback
        print(f"推理失败: {type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return 1

    print(json.dumps(result, ensure_ascii=False, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
