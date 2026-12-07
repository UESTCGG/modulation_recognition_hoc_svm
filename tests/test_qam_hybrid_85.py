# -*- coding: utf-8 -*-
"""QAM 四阶混合门控的单元测试。

覆盖：
- 逐帧 RMS 归一化的增益不变性；
- 门控阈值逻辑（低质量/低 margin 回退 IQ）；
- 独立推理接口的形状、四候选概率、输入签名；
- 合成 RRC 帧生成的可重复性；
- frame_rms 只作审计、不进入门控；
- 幅度独立帧接口在 clean 合成帧上的成功判决。
"""

import importlib.util
import inspect
import os
import sys

import numpy as np
import pytest
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.classification.qam_hybrid_85 import (
    DEFAULT_GATE_CONFIG,
    QAMHybrid85,
    compute_cheap_quality,
    gate_decision,
    normalize_iq_frames,
    run_amplitude_branch,
)
from src.classification.qam_iq_85 import QAMResNet1D, sha256_file


def _load_benchmark():
    path = os.path.join(PROJECT_ROOT, "scripts",
                        "benchmark_qam_hybrid_85.py")
    spec = importlib.util.spec_from_file_location("bq_hybrid_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BQ = _load_benchmark()


@pytest.fixture(scope="module")
def hybrid(tmp_path_factory):
    # 使用临时权重验证加载和推理，测试无需历史训练产物。
    checkpoint = tmp_path_factory.mktemp("qam_hybrid") / "iq.pt"
    model_kwargs = {
        "in_ch": 2,
        "n_classes": 4,
        "stem_channels": 6,
        "widths": (8,),
        "blocks_per_stage": (1,),
        "dilations": (1,),
        "dropout": 0.0,
        "head_dim": 8,
    }
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        model = QAMResNet1D(**model_kwargs)
    torch.save({
        "model_kwargs": model_kwargs,
        "model_state": model.state_dict(),
        "train_config": {"use_amp_channel": False},
        "norm_stats": {"mean": [0.0, 0.0], "std": [0.7, 0.7]},
    }, checkpoint)
    return QAMHybrid85(device="cpu", gate_config={
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
    })


def _clean_frame(order=16, seed=123456):
    return BQ.generate_synthetic_frame(
        order, 0.25, 0.35, 25.0, seed, 0.0005)


def test_recipe_generator_deterministic():
    a = _clean_frame(16, 9876)
    b = _clean_frame(16, 9876)
    assert np.array_equal(a, b)
    assert np.iscomplexobj(a) and a.shape == (1024,)


def test_normalize_iq_gain_invariance():
    rng = np.random.RandomState(0)
    iq = rng.randn(3, 2, 1024).astype(np.float32)
    stats = {"mean": np.array([0.001, 0.001], np.float32),
             "std": np.array([0.708, 0.709], np.float32)}
    norm, info = normalize_iq_frames(iq, stats)
    target = info["target_two_channel_rms"]
    assert np.allclose(info["input_rms_after"], target, rtol=1e-6)
    norm2, info2 = normalize_iq_frames(iq * 7.0, stats)
    assert np.allclose(norm, norm2, atol=1e-6)
    assert np.allclose(info2["input_rms_before"],
                       info["input_rms_before"] * 7.0, rtol=1e-6)


def test_gate_decision_thresholds():
    cfg = dict(DEFAULT_GATE_CONFIG)
    cfg["thresholds"] = dict(DEFAULT_GATE_CONFIG["thresholds"])
    good_q = {
        "n_est_min": 100, "timing_conc_first": 0.08,
        "phase_lock_r4_first": 0.08,
    }
    good_amp = type("A", (), {
        "success": True, "n_symbols_min": 120,
        "margin_per_symbol": 0.6, "sigma_over_gain": 0.04,
        "phase_quality_min": 0.1, "phase_residual_norm": 0.02,
    })()
    decision = gate_decision(good_q, good_amp, cfg)
    assert decision["branch"] == "amplitude"
    bad_q = dict(good_q)
    bad_q["n_est_min"] = 10
    assert gate_decision(bad_q, good_amp, cfg)["branch"] == "iq"
    bad_amp = type("A", (), {
        "success": True, "n_symbols_min": 120,
        "margin_per_symbol": 0.001, "sigma_over_gain": 0.04,
        "phase_quality_min": 0.1, "phase_residual_norm": 0.02,
    })()
    assert gate_decision(good_q, bad_amp, cfg)["branch"] == "iq"


def test_frame_rms_not_in_gate():
    cfg = DEFAULT_GATE_CONFIG
    assert "frame_rms" not in cfg["feature_names"]
    assert "frame_rms" not in cfg["thresholds"]


def test_inference_signature_has_no_metadata():
    sig = inspect.signature(QAMHybrid85.predict_frames)
    assert list(sig.parameters) == ["self", "frames"]


def test_hybrid_predict_shapes_and_gain_equivalence(hybrid):
    frame = _clean_frame(16, 555)
    out = hybrid.predict_frames(frame)
    assert out["iq_probs"].shape == (1, 4)
    assert np.allclose(out["iq_probs"].sum(axis=1), 1.0, atol=1e-6)
    assert out["final_names"][0] in out["class_names"]
    assert out["branch"][0] in ("iq", "amplitude")
    # 任意正增益等价
    out2 = hybrid.predict_frames(frame * 3.0)
    assert out2["final_pred"][0] == out["final_pred"][0]
    assert out2["branch"][0] == out["branch"][0]
    assert np.allclose(out2["iq_probs"], out["iq_probs"], atol=1e-6)


def test_amplitude_clean_frame():
    frame = _clean_frame(16, 24680)
    amp = run_amplitude_branch(
        frame, timing_backend="frame85", starts="reduced6")
    assert amp.success
    assert amp.backend == "frame85"
    assert amp.order in (16, 32, 64, 128)
    assert amp.n_symbols_min >= 32
    assert np.isfinite(amp.margin_per_symbol)


def test_cheap_quality_scale_invariance():
    frame = _clean_frame(64, 13579)
    q1 = compute_cheap_quality(frame)
    q2 = compute_cheap_quality(frame * 5.0)
    for key in ("rs", "timing_conc_first", "phase_lock_r4_first",
                "env_peak_to_median"):
        assert np.isclose(q1[key], q2[key], rtol=1e-6, atol=1e-9)
    # frame_rms 是审计字段，随增益变化
    assert np.isclose(q2["frame_rms"], q1["frame_rms"] * 5.0, rtol=1e-6)
