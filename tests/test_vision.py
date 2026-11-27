from __future__ import annotations

import numpy as np
import pytest

from privacy_shield.config import DEFAULT_MODEL_PATH
from privacy_shield.vision import (
    BlinkDetector,
    FaceObservation,
    MotionGate,
    YuNetFaceAnalyzer,
    compute_eye_patch_openness,
    evaluate_face_geometry,
)


def _yunet_row(
    x: float = 80,
    y: float = 40,
    w: float = 60,
    h: float = 80,
    rx: float = 96,
    ry: float = 68,
    lx: float = 124,
    ly: float = 68,
    nx: float = 110,
    ny: float = 85,
    rmx: float = 99,
    rmy: float = 102,
    lmx: float = 121,
    lmy: float = 102,
    score: float = 0.92,
) -> np.ndarray:
    return np.array(
        [x, y, w, h, rx, ry, lx, ly, nx, ny, rmx, rmy, lmx, lmy, score],
        dtype=np.float32,
    )


def test_evaluate_face_geometry_frontal_vs_profile() -> None:
    frontal = evaluate_face_geometry(_yunet_row(), 240, 180)
    assert frontal is not None
    assert frontal.looking_at_screen is True
    assert frontal.yaw_ratio < 0.05
    assert pytest.approx(frontal.face_width_ratio, rel=1e-3) == 60 / 240

    # Mildly angled onlooker (~25-30 deg) still glancing at screen
    angled = evaluate_face_geometry(_yunet_row(nx=120), 240, 180)
    assert angled is not None
    assert angled.looking_at_screen is True

    # Steep side profile: nose way past left eye
    profile = evaluate_face_geometry(_yunet_row(nx=135), 240, 180)
    assert profile is not None
    assert profile.looking_at_screen is False

    # Upside-down anatomically impossible landmarks
    inverted = evaluate_face_geometry(_yunet_row(ny=45, rmy=30, lmy=30), 240, 180)
    assert inverted is not None
    assert inverted.looking_at_screen is False


def test_evaluate_face_geometry_rejects_low_conf_and_invalid() -> None:
    assert evaluate_face_geometry(_yunet_row(score=0.40), 240, 180, min_confidence=0.65) is None
    assert evaluate_face_geometry(_yunet_row(w=0), 240, 180) is None
    assert evaluate_face_geometry(np.zeros(5, dtype=np.float32), 240, 180) is None


def test_motion_gate_static_vs_moving() -> None:
    gate = MotionGate(threshold=2.0)
    frame1 = np.full((240, 320, 3), 100, dtype=np.uint8)
    _, moved1 = gate.measure(frame1)
    assert moved1 is True  # First frame always triggers

    diff2, moved2 = gate.measure(frame1.copy())
    assert diff2 == 0.0
    assert moved2 is False

    frame_changed = frame1.copy()
    frame_changed[:, :160] = 180
    diff3, moved3 = gate.measure(frame_changed)
    assert diff3 > 10.0
    assert moved3 is True

    gate.reset()
    _, moved_after_reset = gate.measure(frame_changed)
    assert moved_after_reset is True


def test_motion_gate_reference_catches_slow_drift_despite_intermediate_micro_samples() -> None:
    gate = MotionGate(threshold=2.2)
    base = np.full((240, 320, 3), 100, dtype=np.uint8)
    _, _, has_ref = gate.measure_pair(base)
    assert has_ref is True
    gate.commit_reference()

    # Simulate 4 blink micro-samples each drifting by +1.0 (< threshold 2.2 per step),
    # without calling commit_reference()! Cumulative drift reaches 4.0 > 2.2.
    for step in range(1, 5):
        drifted = np.full((240, 320, 3), 100 + step, dtype=np.uint8)
        frame_d, ref_d, has_ref_motion = gate.measure_pair(drifted)
        assert abs(frame_d - 1.0) < 0.05
        assert abs(ref_d - float(step)) < 0.05
        if step >= 3:
            assert has_ref_motion is True

    # Once YuNet runs and commits reference, identical frame has 0 ref drift
    gate.commit_reference()
    same = np.full((240, 320, 3), 104, dtype=np.uint8)
    _, ref_d_after, has_ref_after = gate.measure_pair(same)
    assert ref_d_after == 0.0
    assert has_ref_after is False


def test_eye_patch_openness_distinguishes_open_from_closed() -> None:
    # Synthetic open eye: skin background, bright sclera band, dark central iris
    open_eye = np.full((14, 22), 145, dtype=np.uint8)
    open_eye[4:10, 3:19] = 215  # Sclera
    open_eye[5:9, 8:14] = 30    # Dark iris/pupil
    open_eye[3, 3:19] = 55      # Upper lash line

    # Synthetic closed eyelid: nearly uniform skin tone with subtle crease
    closed_eye = np.full((14, 22), 145, dtype=np.uint8)
    closed_eye[7, 4:18] = 128

    s_open, luma_open = compute_eye_patch_openness(open_eye)
    s_closed, luma_closed = compute_eye_patch_openness(closed_eye)
    assert luma_open > 100
    assert luma_closed > 100
    assert s_open > s_closed * 2.5


def test_blink_detector_waveform_and_edge_cases() -> None:
    bd = BlinkDetector(drop_ratio=0.78, min_blink_s=0.06, max_blink_s=0.75, refractory_s=0.28)
    # Warm baseline around 0.40
    t = 0.0
    for _ in range(5):
        s = bd.update_from_score(0.40, t)
        assert s.blink_detected is False
        t += 0.15

    # Natural blink (~0.20s dip)
    assert bd.update_from_score(0.18, t).blink_detected is False
    t += 0.20
    res = bd.update_from_score(0.39, t)
    assert res.blink_detected is True

    # Immediate second dip inside refractory window must NOT double-count
    t += 0.05
    bd.update_from_score(0.18, t)
    t += 0.10
    assert bd.update_from_score(0.39, t).blink_detected is False

    # Prolonged closure (> max_blink_s) should re-anchor baseline instead of emitting blink
    t += 1.0
    bd.update_from_score(0.18, t)
    t += 1.2
    assert bd.update_from_score(0.18, t).blink_detected is False
    t += 0.2
    assert bd.update_from_score(0.39, t).blink_detected is False


def test_blink_detector_handles_dark_frame_and_motion() -> None:
    bd = BlinkDetector()
    face = evaluate_face_geometry(_yunet_row(), 240, 180)
    assert face is not None

    # Pitch black room -> unreliable
    dark = np.zeros((240, 320, 3), dtype=np.uint8)
    s_dark = bd.update(dark, face, 1.0, motion_delta=0.0)
    assert s_dark.reliable is False
    assert s_dark.blink_detected is False

    # Bright frame with high head motion -> transient motion skip keeps reliable=True
    bright = np.full((240, 320, 3), 150, dtype=np.uint8)
    s_motion = bd.update(bright, face, 1.2, motion_delta=15.0)
    assert s_motion.motion_skipped is True
    assert s_motion.reliable is True
    assert s_motion.blink_detected is False


def test_blink_detector_recovers_from_startup_exposure_spike_and_detects_real_blink() -> None:
    # Actual openness sequence captured from this laptop's Integrated Camera during
    # auto-exposure settle + a real human blink around samples 6-8.
    captured = [
        0.1464, 0.0391, 0.0633, 0.0753, 0.0893, 0.0802,
        0.0519, 0.0569, 0.0652, 0.0792, 0.0874, 0.0783,
    ]
    bd = BlinkDetector(drop_ratio=0.78, min_blink_s=0.06, max_blink_s=0.75, refractory_s=0.28)
    blinks = []
    t = 0.0
    for val in captured:
        res = bd.update_from_score(val, t)
        if res.blink_detected:
            blinks.append(round(t, 2))
        t += 0.12
    assert len(blinks) == 1

    # Also verify rapid recovery after a sudden permanent 50% lighting drop mid-session
    for _ in range(10):
        bd.update_from_score(0.040, t)
        t += 0.12
    # Now a real blink at the new lower level (0.040 -> 0.024 -> 0.039) must be detected!
    assert bd.update_from_score(0.024, t).blink_detected is False
    t += 0.18
    assert bd.update_from_score(0.039, t).blink_detected is True


def test_yunet_analyzer_real_model_loads_and_resizes(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        YuNetFaceAnalyzer(tmp_path / "missing.onnx")

    analyzer = YuNetFaceAnalyzer(DEFAULT_MODEL_PATH, input_size=(240, 180))
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    assert analyzer.detect(blank) == []

    analyzer.set_input_size(200, 150)
    assert analyzer.input_size == (200, 150)
    assert analyzer.detect(blank) == []
