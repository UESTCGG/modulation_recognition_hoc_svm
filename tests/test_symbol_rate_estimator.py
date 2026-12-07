# -*- coding: utf-8 -*-
"""发布包单帧盲符号率估计与单位格式回归测试。

测试波形由仓库内生成器按已知 rho 合成；rho 只用于断言误差，
不进入估计器。估计器只读取当前帧 IQ 和用于选择估计器的类别名。
"""

import math

import numpy as np
import pytest

from src.digital80 import config as C
from src.digital80 import generator as G
from src.preprocessing.symbol_rate_estimator import (
    estimate_symbol_rate,
    format_symbol_rate,
    _format_rate_hz,
)


def _frame(cls, rho, snr_db=24.0, window=0):
    condition = {
        "fs_hz": 4_000_000.0,
        "rs_hz": 4_000_000.0 * float(rho),
        "rho": float(rho),
    }
    recording = G.generate_recording(
        split="dev",
        condition_id="TEST_r%04d" % int(round(rho * 10000)),
        condition=condition,
        class_name=cls,
        snr_db=float(snr_db),
        recording_index=0,
    )
    x = recording["x"][window * C.FRAME_LEN:
                       (window + 1) * C.FRAME_LEN]
    return np.stack([x.real, x.imag], axis=0).astype(np.float32)


def test_unit_format_boundaries():
    assert _format_rate_hz(0.5) == "0.5 sample/s"
    assert _format_rate_hz(999.0) == "999 sample/s"
    assert _format_rate_hz(1000.0) == "1 ksample/s"
    assert _format_rate_hz(250_000.0) == "250 ksample/s"
    assert _format_rate_hz(999_000.0) == "999 ksample/s"
    assert _format_rate_hz(1_000_000.0) == "1 Msample/s"
    assert _format_rate_hz(1_000_000_000.0) == "1 Gsample/s"
    assert _format_rate_hz(1_000_000_000_000.0) == "1000 Gsample/s"
    # 四舍五入跨 1000 时提升一级单位
    assert _format_rate_hz(999_999.9999999) == "1 Msample/s"
    # 极端小值用科学计数法，不能输出 "0 sample/s"
    assert _format_rate_hz(1.0e-7) == "1e-7 sample/s"


def test_symbol_rate_formula_and_examples():
    # rho * fs_khz * 1000：250 ksample/s 是用户给出的精确拼写示例
    assert format_symbol_rate(0.0625, 4000.0) == "250 ksample/s"
    assert format_symbol_rate(0.18, 4000.0) == "720 ksample/s"
    assert format_symbol_rate(0.32, 4000.0) == "1.28 Msample/s"
    assert format_symbol_rate(0.0005, 1.0) == "0.5 sample/s"


def test_invalid_sample_rate_returns_null():
    for value in (0.0, -1.0, float("nan"), float("inf")):
        assert format_symbol_rate(0.18, value) is None
    assert format_symbol_rate(None, 4000.0) is None
    assert format_symbol_rate(float("nan"), 4000.0) is None


def test_analog_classes_are_always_null():
    frame = _frame("QPSK", 0.18)
    for cls in ("AM-DSB-WC", "FM"):
        result = estimate_symbol_rate(frame, cls)
        assert result["rho"] is None
        assert result["reason"] == "analog"
        assert format_symbol_rate(result["rho"], 4000.0) is None


def test_known_qpsk_symbol_rate():
    rho = 0.18
    result = estimate_symbol_rate(_frame("QPSK", rho), "QPSK")
    assert result["rho"] is not None
    assert abs(result["rho"] / rho - 1.0) < 0.12


def test_known_gmsk_symbol_rate():
    rho = 0.18
    result = estimate_symbol_rate(_frame("GMSK", rho), "GMSK")
    assert result["rho"] is not None
    assert abs(result["rho"] / rho - 1.0) < 0.15


def test_input_validation_degrades_to_null():
    """非法帧不抛到 worker，单帧降级为 null。"""
    for frame in (
            np.zeros((3, 1024), dtype=np.float32),
            np.zeros((2, 64), dtype=np.float32)):
        result = estimate_symbol_rate(frame, "QPSK")
        assert result["rho"] is None
        assert result["reason"].startswith("error:")
    bad = np.zeros((2, 1024), dtype=np.float32)
    bad[0, 0] = math.nan
    result = estimate_symbol_rate(bad, "QPSK")
    assert result["rho"] is None
    assert result["reason"].startswith("error:")


def test_estimator_does_not_use_true_rho():
    """同一帧换类别不改变数值来源；模拟类别必须为 null。"""
    frame = _frame("QPSK", 0.18)
    result = estimate_symbol_rate(frame, "QPSK")
    assert result["quality"]["r2"] > 0.5
    analog = estimate_symbol_rate(frame, "FM")
    assert analog["rho"] is None