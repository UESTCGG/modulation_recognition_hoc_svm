"""长录波 QAM 盲定时跟踪与完全独立 1024 点帧接口的回归测试。

测试只使用从零生成的合成 RRC-QAM 和（若存在）只读实采 SHA256
校验；不修改任何采集文件。
"""

import hashlib
import os

import numpy as np
import pytest

from src.classification.qam_amplitude import (
    QAMAmplitudeDecider,
    build_default_candidates,
    square_qam_points,
)
from src.preprocessing.qam_capture import prepare_capture
from src.preprocessing.qam_frame_85 import prepare_frame_85, score_frame_85
from src.preprocessing.qam_synthetic_85 import generate_rrc_qam
from src.preprocessing.qam_timing_85 import (
    estimate_symbol_rate_fft_interp,
    prepare_capture_85,
)


REAL_CAPTURES = {
    "16QAM": {
        "path": r"E:\datasets\Data\16QAM\2026-12-04_iq_0.bin",
        "sha256": (
            "cfcef9e143b2eabd548334feb20baa4461c8acaffe839018586d74bf56a9f35a"),
    },
    "64QAM": {
        "path": r"E:\datasets\Data\64QAM\2026-12-04_iq_0.bin",
        "sha256": (
            "01985f09ae12d39a3d6ec0552ca8e32ed05c553be592048235cc9f33e8a2004e"),
    },
}


def _raw_positions(prep):
    frac = prep["resample_fraction"]
    return (np.asarray(prep["second_positions"], dtype=float)
            * float(frac.denominator) / float(frac.numerator))


def _timing_error(prep, generated, search_radius=12):
    """用已知真实符号时间计算去均值定时 RMS/最大误差。"""
    positions = _raw_positions(prep)
    true_times = generated["symbol_times"]
    n = positions.size
    if "second_symbol_indices" in prep:
        indices = np.asarray(prep["second_symbol_indices"], dtype=int)
        candidates = range(-2, 3)
    else:
        indices = np.arange(n, dtype=int)
        # old 路径没有全局符号序号；用平均周期猜一个中心偏移。
        period = float((true_times[-1] - true_times[0])
                       / max(1, true_times.size - 1))
        half_raw = float(prep["split_sample"])
        guess = int(round(half_raw / period))
        candidates = range(guess - search_radius, guess + search_radius + 1)

    best = None
    for offset in candidates:
        idx = indices + offset
        valid = (idx >= 0) & (idx < true_times.size)
        if int(np.sum(valid)) < 32:
            continue
        errors = positions[valid] - true_times[idx[valid]]
        errors = errors - float(np.median(errors))
        score = float(np.sqrt(np.mean(errors ** 2)))
        if best is None or score < best[0]:
            best = (score, float(np.max(np.abs(errors))), offset)
    if best is None:
        raise AssertionError("无法对齐真实符号时间")
    return best


def _decision_on_blocks(prep, true_order, block_size=128):
    decider = QAMAmplitudeDecider(
        build_default_candidates()).fit(
            prep["first_symbols"],
            gain_starts=(0.9, 1.0, 1.1),
            sigma_starts=(0.03, 0.1, 0.25),
        )
    symbols = np.asarray(prep["second_symbols"], dtype=complex)
    n_blocks = symbols.size // block_size
    correct = 0
    for index in range(n_blocks):
        block = symbols[index * block_size:(index + 1) * block_size]
        if decider.score(block).order == true_order:
            correct += 1
    return correct, n_blocks


# ----------------------------------------------------------------------
# 符号率与相位线
# ----------------------------------------------------------------------

def test_fft_peak_interpolation_recovers_non_grid_rate():
    generated = generate_rrc_qam(
        square_qam_points(16), rs=0.2, n_symbols=2048, snr_db=30.0,
        seed=1)
    half = generated["waveform"].size // 2
    estimate = estimate_symbol_rate_fft_interp(
        generated["waveform"][:half])
    assert estimate.rs_refined == pytest.approx(0.2, abs=1e-5)
    assert estimate.rs_coarse is not None
    assert estimate.peak_prominence > 1.0


def test_phase_line_recovers_constant_clock_drift():
    drift_ppm = 2000.0
    generated = generate_rrc_qam(
        square_qam_points(16), rs=0.2, n_symbols=2048,
        drift_ppm=drift_ppm, snr_db=25.0, seed=2)
    prep = prepare_capture_85(
        generated["waveform"], rs_source="blind",
        timing_model="line_first_half")
    line = prep["phase_line_first_half"]
    assert line["fallback"] is False
    # blind 模式先用包络谱峰细化 Rs，绝对时钟误差进入 rs/rs_effective；
    # 定时线斜率只应剩下很小的残余漂移。
    assert prep["rs"] == pytest.approx(
        0.2 / (1.0 + drift_ppm * 1e-6), abs=2e-4)
    assert line["drift_ppm"] == pytest.approx(0.0, abs=150.0)

    new_rms, _, _ = _timing_error(prep, generated)
    assert new_rms < 0.15

    # 旧常数相位对照：定时误差应明显更大。
    old = prepare_capture(
        generated["waveform"], mode="fixed", reference_rs=0.2)
    old_rms, _, _ = _timing_error(old, generated)
    assert old_rms > 1.0
    assert old_rms > 5.0 * new_rms


def test_piecewise_track_recovers_drift_ramp():
    generated = generate_rrc_qam(
        square_qam_points(16), rs=0.2, n_symbols=2048,
        drift_ramp_ppm=(0.0, 2000.0), snr_db=25.0, seed=3)

    line_prep = prepare_capture_85(
        generated["waveform"], rs_source="blind",
        timing_model="line_first_half")
    track_prep = prepare_capture_85(
        generated["waveform"], rs_source="blind",
        timing_model="piecewise_full")

    line_rms, _, _ = _timing_error(line_prep, generated)
    track_rms, _, _ = _timing_error(track_prep, generated)
    assert track_rms < 0.15
    assert line_rms > 1.0
    assert line_rms > 5.0 * track_rms


def test_first_half_isolation_for_new_timing_paths():
    generated = generate_rrc_qam(
        square_qam_points(16), rs=0.2, n_symbols=2048,
        drift_ppm=1000.0, snr_db=30.0, seed=4)
    waveform = generated["waveform"]
    half = waveform.size // 2
    rng = np.random.RandomState(99)
    mutated = waveform.copy()
    power = float(np.mean(np.abs(mutated[half:]) ** 2))
    mutated[half:] = np.sqrt(power / 2.0) * (
        rng.randn(mutated.size - half)
        + 1j * rng.randn(mutated.size - half))

    for model in ("line_first_half", "line_full", "piecewise_full"):
        base = prepare_capture_85(
            waveform, rs_source="blind", timing_model=model)
        changed = prepare_capture_85(
            mutated, rs_source="blind", timing_model=model)
        assert base["rs"] == pytest.approx(changed["rs"], abs=0.0)
        assert base["phase_line_first_half"] == changed[
            "phase_line_first_half"]
        np.testing.assert_allclose(
            base["first_symbols"], changed["first_symbols"],
            rtol=0.0, atol=0.0)
        # 后半段被替换后符号数可能相差 1，比较公共长度即可。
        common = min(base["second_symbols"].size,
                     changed["second_symbols"].size)
        assert not np.allclose(
            base["second_symbols"][:common],
            changed["second_symbols"][:common])


def test_blind_rate_ignores_reference_argument():
    generated = generate_rrc_qam(
        square_qam_points(64), rs=0.2, n_symbols=2048,
        drift_ppm=-500.0, snr_db=30.0, seed=5)
    # blind 模式不应读取 reference_rs；传入一个错误值也必须得到相同结果。
    base = prepare_capture_85(
        generated["waveform"], rs_source="blind",
        timing_model="line_first_half")
    wrong = prepare_capture_85(
        generated["waveform"], rs_source="blind",
        reference_rs=0.31, timing_model="line_first_half")
    assert base["rs"] == pytest.approx(wrong["rs"], abs=0.0)
    assert base["phase_line_first_half"] == wrong[
        "phase_line_first_half"]


# ----------------------------------------------------------------------
# 完全独立 1024 点帧接口
# ----------------------------------------------------------------------

def test_frame_estimator_is_self_contained_and_label_free():
    generated = generate_rrc_qam(
        square_qam_points(16), rs=0.2, n_symbols=1024,
        drift_ppm=1500.0, timing_offset=2.37, snr_db=28.0, seed=6)
    # 取信号中间的一个 1024 点窗口，模拟完全独立帧。
    start = generated["waveform"].size // 2 - 512
    frame = generated["waveform"][start:start + 1024]
    candidates = build_default_candidates()
    record = score_frame_85(
        frame, candidates,
        {"gain_starts": (0.9, 1.0, 1.1),
         "sigma_starts": (0.03, 0.1, 0.25), "maxiter": 200})

    assert record["uses_recording_context"] is False
    assert record["uses_label_for_estimation"] is False
    assert "true_order" not in record
    assert "correct" not in record
    assert record["n_symbols"] > 100
    assert record["n_fit_symbols"] == record["n_symbols"] // 2
    assert record["predicted_order"] == 16
    # 帧级 Rs 应接近该段局部真实率 0.2/(1+1500ppm)。
    assert record["rs"] == pytest.approx(
        0.2 / (1.0 + 1500e-6), abs=2e-3)
    assert record["rs_info"]["peak_prominence"] > 1.0
    assert record["phase_line"]["n_blocks"] >= 3


def test_frame_estimator_deterministic_and_isolated_from_other_frames():
    generated = generate_rrc_qam(
        square_qam_points(64), rs=0.2, n_symbols=1024,
        drift_ppm=0.0, snr_db=28.0, seed=7)
    start = generated["waveform"].size // 2 - 512
    frame_a = generated["waveform"][start:start + 1024]
    # 另一段数据完全不同的帧；同一帧的估计不应受它影响。
    frame_b = generated["waveform"][:1024]
    candidates = build_default_candidates()
    params = {"gain_starts": (0.9, 1.0, 1.1),
              "sigma_starts": (0.03, 0.1, 0.25), "maxiter": 200}
    first = score_frame_85(frame_a, candidates, params)
    score_frame_85(frame_b, candidates, params)
    second = score_frame_85(frame_a, candidates, params)
    assert first["rs"] == pytest.approx(second["rs"], abs=0.0)
    assert first["predicted_order"] == second["predicted_order"]
    assert first["order_logliks"] == second["order_logliks"]


# ----------------------------------------------------------------------
# 与旧路径的兼容性
# ----------------------------------------------------------------------

def test_old_fixed_and_blind_still_recover_grid_rate_signal():
    # 用与实采一致的 0.25 栅格率验证旧路径仍可用；旧盲 Rs 在非栅格
    # 0.2 上的弱点由合成压力测试和新方法对照覆盖，不在这里当门槛。
    generated = generate_rrc_qam(
        square_qam_points(16), rs=0.25, n_symbols=2048,
        drift_ppm=0.0, snr_db=28.0, seed=8)
    for mode, reference in (("fixed", 0.25), ("blind", None)):
        prep = prepare_capture(
            generated["waveform"], mode=mode,
            reference_rs=reference)
        correct, denominator = _decision_on_blocks(prep, 16)
        assert denominator >= 6
        assert correct == denominator


def test_amplitude_decision_improves_under_obvious_drift():
    generated = generate_rrc_qam(
        square_qam_points(16), rs=0.2, n_symbols=2048,
        drift_ppm=3000.0, snr_db=25.0, seed=9)
    new = prepare_capture_85(
        generated["waveform"], rs_source="blind",
        timing_model="piecewise_full")
    old = prepare_capture(
        generated["waveform"], mode="fixed", reference_rs=0.2)

    new_correct, new_denominator = _decision_on_blocks(new, 16)
    old_correct, old_denominator = _decision_on_blocks(old, 16)
    assert new_denominator == old_denominator
    assert new_correct >= int(0.85 * new_denominator)
    assert new_correct > old_correct


# ----------------------------------------------------------------------
# 实采只读 SHA256（文件存在时）
# ----------------------------------------------------------------------

@pytest.mark.parametrize("class_name", list(REAL_CAPTURES))
def test_real_capture_sha256_matches_pre_registered(class_name):
    spec = REAL_CAPTURES[class_name]
    if not os.path.isfile(spec["path"]):
        pytest.skip(f"实采文件不存在：{spec['path']}")
    digest = hashlib.sha256()
    with open(spec["path"], "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    assert digest.hexdigest() == spec["sha256"]