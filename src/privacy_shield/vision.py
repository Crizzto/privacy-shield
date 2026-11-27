"""Ultra-lightweight offline computer vision pipeline (YuNet + Motion Gate + Eye-ROI Blink)."""

from __future__ import annotations

import math
import os
from collections import deque
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

import cv2
import numpy as np

# Restrict OpenCV internal worker pool to 1 thread to prevent CPU spikes on 2-core laptops.
cv2.setNumThreads(1)


@dataclass(frozen=True)
class FaceObservation:
    """Single detected face with geometry and gaze metadata (all in detect-frame coordinates)."""

    x: float
    y: float
    w: float
    h: float
    score: float
    right_eye: tuple[float, float]
    left_eye: tuple[float, float]
    nose: tuple[float, float]
    right_mouth: tuple[float, float]
    left_mouth: tuple[float, float]
    frame_w: int
    frame_h: int
    face_width_ratio: float
    eye_dist_px: float
    yaw_ratio: float
    looking_at_screen: bool
    # Set by OwnerIdentifier: "owner" | "stranger" | "uncertain"; None = identity disabled.
    identity: str | None = None


def evaluate_face_geometry(
    row: np.ndarray,
    frame_w: int,
    frame_h: int,
    *,
    min_confidence: float = 0.65,
    max_yaw_ratio: float = 0.55,
) -> FaceObservation | None:
    """Parse a 15-element YuNet detection row into a FaceObservation with gaze estimation."""
    if len(row) < 15:
        return None
    x, y, w, h = float(row[0]), float(row[1]), float(row[2]), float(row[3])
    score = float(row[14])
    if score < min_confidence or w <= 2.0 or h <= 2.0 or frame_w <= 0 or frame_h <= 0:
        return None

    rx, ry = float(row[4]), float(row[5])
    lx, ly = float(row[6]), float(row[7])
    nx, ny = float(row[8]), float(row[9])
    rmx, rmy = float(row[10]), float(row[11])
    lmx, lmy = float(row[12]), float(row[13])

    eye_dist = math.hypot(lx - rx, ly - ry)
    eye_mid_x = 0.5 * (rx + lx)
    eye_mid_y = 0.5 * (ry + ly)
    mouth_mid_y = 0.5 * (rmy + lmy)

    # Reject anatomically inverted false positives (nose must sit below eye line, mouth below nose).
    upright = (ny >= eye_mid_y - 0.1 * h) and (mouth_mid_y >= ny - 0.05 * h)

    if eye_dist < 1.0:
        yaw_ratio = 9.99
    else:
        yaw_ratio = abs(nx - eye_mid_x) / eye_dist

    # In steep side profile, projected inter-ocular distance shrinks relative to face width.
    frontal_eye_span = (eye_dist / w) >= 0.18
    looking = bool(upright and frontal_eye_span and yaw_ratio <= max_yaw_ratio)

    return FaceObservation(
        x=x,
        y=y,
        w=w,
        h=h,
        score=score,
        right_eye=(rx, ry),
        left_eye=(lx, ly),
        nose=(nx, ny),
        right_mouth=(rmx, rmy),
        left_mouth=(lmx, lmy),
        frame_w=frame_w,
        frame_h=frame_h,
        face_width_ratio=w / float(frame_w),
        eye_dist_px=eye_dist,
        yaw_ratio=yaw_ratio,
        looking_at_screen=looking,
    )


class MotionGate:
    """Ultra-cheap 64x48 grayscale frame differencer (~0.05 ms) to skip redundant DNN runs.

    Tracks both consecutive frame-to-frame motion (for head-motion blur rejection)
    and cumulative scene drift since the last committed YuNet reference frame so
    intermediate blink micro-samples or slow motion never poison YuNet skipping.
    """

    def __init__(self, threshold: float = 2.2) -> None:
        self.threshold = float(threshold)
        self._prev_tiny: np.ndarray | None = None
        self._ref_tiny: np.ndarray | None = None

    def reset(self) -> None:
        self._prev_tiny = None
        self._ref_tiny = None

    def commit_reference(self) -> None:
        """Pin the latest measured frame as the reference for subsequent YuNet skip checks."""
        if self._prev_tiny is not None:
            self._ref_tiny = self._prev_tiny

    @staticmethod
    def _to_tiny(frame_bgr: np.ndarray) -> np.ndarray:
        if frame_bgr.ndim == 3:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame_bgr
        return cv2.resize(gray, (64, 48), interpolation=cv2.INTER_AREA)

    def measure(self, frame_bgr: np.ndarray) -> tuple[float, bool]:
        """Return (frame_to_frame_mean_abs_diff, has_significant_motion)."""
        if frame_bgr is None or frame_bgr.size == 0:
            return (0.0, True)
        tiny = self._to_tiny(frame_bgr)
        if self._prev_tiny is None:
            self._prev_tiny = tiny
            return (255.0, True)
        diff = float(np.mean(cv2.absdiff(tiny, self._prev_tiny)))
        self._prev_tiny = tiny
        return (diff, diff >= self.threshold)

    def measure_pair(self, frame_bgr: np.ndarray) -> tuple[float, float, bool]:
        """Return (frame_delta, ref_delta, has_ref_motion) without overwriting reference."""
        if frame_bgr is None or frame_bgr.size == 0:
            return (0.0, 255.0, True)
        tiny = self._to_tiny(frame_bgr)
        if self._prev_tiny is None:
            frame_delta = 255.0
        else:
            frame_delta = float(np.mean(cv2.absdiff(tiny, self._prev_tiny)))
        self._prev_tiny = tiny

        if self._ref_tiny is None:
            return (frame_delta, 255.0, True)
        ref_delta = float(np.mean(cv2.absdiff(tiny, self._ref_tiny)))
        return (frame_delta, ref_delta, ref_delta >= self.threshold)


class YuNetFaceAnalyzer:
    """Offline single-threaded YuNet face + 5-landmark detector (~3 ms on 240x180 CPU)."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        input_size: tuple[int, int] = (240, 180),
        score_threshold: float = 0.65,
        nms_threshold: float = 0.30,
        top_k: int = 10,
        max_yaw_ratio: float = 0.55,
    ) -> None:
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"YuNet model file not found: {path}")
        self._model_path = str(path)
        self._input_size = (int(input_size[0]), int(input_size[1]))
        self._score_threshold = float(score_threshold)
        self._max_yaw_ratio = float(max_yaw_ratio)
        self._detector = cv2.FaceDetectorYN.create(
            self._model_path,
            "",
            self._input_size,
            self._score_threshold,
            float(nms_threshold),
            int(top_k),
        )

    @property
    def input_size(self) -> tuple[int, int]:
        return self._input_size

    def set_input_size(self, width: int, height: int) -> None:
        target = (int(width), int(height))
        if target != self._input_size:
            self._input_size = target
            self._detector.setInputSize(target)

    def detect(self, frame_bgr: np.ndarray) -> list[FaceObservation]:
        """Run YuNet on a resized copy of frame_bgr; returns faces sorted largest-first."""
        if frame_bgr is None or frame_bgr.size == 0:
            return []
        w, h = self._input_size
        if frame_bgr.shape[1] != w or frame_bgr.shape[0] != h:
            resized = cv2.resize(frame_bgr, (w, h), interpolation=cv2.INTER_AREA)
        else:
            resized = frame_bgr

        _, raw_faces = self._detector.detect(resized)
        if raw_faces is None or len(raw_faces) == 0:
            return []

        results: list[FaceObservation] = []
        for row in raw_faces:
            obs = evaluate_face_geometry(
                row,
                w,
                h,
                min_confidence=self._score_threshold,
                max_yaw_ratio=self._max_yaw_ratio,
            )
            if obs is not None:
                results.append(obs)

        # Sort by apparent face area descending so index 0 is the primary laptop user.
        results.sort(key=lambda f: f.w * f.h, reverse=True)
        return results


@dataclass(frozen=True)
class BlinkSample:
    """Result of one lightweight eye-ROI check."""

    blink_detected: bool
    openness: float
    baseline: float
    reliable: bool
    motion_skipped: bool = False


def compute_eye_patch_openness(patch_gray: np.ndarray) -> tuple[float, float]:
    """Compute (openness_score, mean_luma) from a tiny grayscale eye crop (~0.02 ms).

    An open eye exhibits high vertical edge energy (eyelids + iris/sclera boundary)
    and higher local contrast than a closed uniform skin eyelid.
    """
    if patch_gray is None or patch_gray.size < 16 or patch_gray.shape[0] < 4 or patch_gray.shape[1] < 4:
        return (0.0, 0.0)
    f = patch_gray.astype(np.float32)
    mean_luma = float(np.mean(f))
    if mean_luma < 1.0:
        return (0.0, mean_luma)

    # Vertical gradient energy captures eyelid/iris contrast cleanly.
    vert_grad = float(np.mean(np.abs(np.diff(f, axis=0))))
    local_std = float(np.std(f))
    # Normalize mildly by brightness so lighting drift doesn't break the ratio.
    norm = max(mean_luma, 25.0)
    score = (0.65 * vert_grad + 0.35 * local_std) / norm
    return (score, mean_luma)


class BlinkDetector:
    """Ultra-lightweight eye-ROI blink detector driven by cached YuNet eye landmarks."""

    def __init__(
        self,
        *,
        drop_ratio: float = 0.78,
        min_blink_s: float = 0.06,
        max_blink_s: float = 0.75,
        refractory_s: float = 0.28,
        min_luma: float = 18.0,
        min_eye_dist_px: float = 14.0,
        motion_reject_threshold: float = 12.0,
    ) -> None:
        self.drop_ratio = float(drop_ratio)
        self.min_blink_s = float(min_blink_s)
        self.max_blink_s = float(max_blink_s)
        self.refractory_s = float(refractory_s)
        self.min_luma = float(min_luma)
        self.min_eye_dist_px = float(min_eye_dist_px)
        self.motion_reject_threshold = float(motion_reject_threshold)

        self._baseline: float | None = None
        self._recent_open: deque[float] = deque(maxlen=10)
        self._warmup_count: int = 0
        self._dip_started_at: float | None = None
        self._last_blink_at: float = -10.0

    def reset(self) -> None:
        self._baseline = None
        self._recent_open.clear()
        self._warmup_count = 0
        self._dip_started_at = None

    def update(
        self,
        frame_bgr: np.ndarray,
        primary_face: FaceObservation,
        now_s: float,
        *,
        motion_delta: float = 0.0,
    ) -> BlinkSample:
        """Analyze tiny crops around both eyes and emit True when a blink completes."""
        if frame_bgr is None or frame_bgr.size == 0 or not primary_face.looking_at_screen:
            return BlinkSample(False, 0.0, self._baseline or 0.0, False)

        if motion_delta > self.motion_reject_threshold:
            # Head moved significantly; don't mistake motion blur for a blink,
            # but keep the blink monitor considered active (transient skip).
            self._dip_started_at = None
            return BlinkSample(False, 0.0, self._baseline or 0.0, True, motion_skipped=True)

        fh, fw = frame_bgr.shape[:2]
        sx = fw / float(primary_face.frame_w)
        sy = fh / float(primary_face.frame_h)
        eye_dist = primary_face.eye_dist_px * sx

        if eye_dist < self.min_eye_dist_px:
            return BlinkSample(False, 0.0, self._baseline or 0.0, False)

        half_w = max(5, min(20, int(round(eye_dist * 0.22))))
        half_h = max(4, min(14, int(round(eye_dist * 0.15))))

        scores: list[float] = []
        lumas: list[float] = []
        for ex_d, ey_d in (primary_face.right_eye, primary_face.left_eye):
            cx = int(round(ex_d * sx))
            cy = int(round(ey_d * sy))
            x1 = max(0, cx - half_w)
            x2 = min(fw, cx + half_w)
            y1 = max(0, cy - half_h)
            y2 = min(fh, cy + half_h)
            if (x2 - x1) < 6 or (y2 - y1) < 4:
                continue
            crop = frame_bgr[y1:y2, x1:x2]
            if crop.ndim == 3:
                crop_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            else:
                crop_gray = crop
            s, luma = compute_eye_patch_openness(crop_gray)
            scores.append(s)
            lumas.append(luma)

        if not scores:
            return BlinkSample(False, 0.0, self._baseline or 0.0, False)

        mean_luma = sum(lumas) / len(lumas)
        if mean_luma < self.min_luma:
            return BlinkSample(False, 0.0, self._baseline or 0.0, False)

        openness = sum(scores) / len(scores)
        return self.update_from_score(openness, now_s)

    def _robust_baseline(self) -> float:
        ordered = sorted(self._recent_open)
        # 65th percentile rejects startup outliers while representing typical open-eye contrast.
        idx = min(len(ordered) - 1, int(round(0.65 * (len(ordered) - 1))))
        return float(ordered[idx])

    def update_from_score(self, openness: float, now_s: float) -> BlinkSample:
        """Pure signal-processing step (separated for clean deterministic unit testing)."""
        if self._warmup_count < 3:
            self._warmup_count += 1
            self._recent_open.append(openness)
            if self._warmup_count < 3:
                ordered = sorted(self._recent_open)
                self._baseline = float(ordered[len(ordered) // 2])
            else:
                self._baseline = self._robust_baseline()
            return BlinkSample(False, openness, self._baseline, True)

        assert self._baseline is not None
        low_thresh = self._baseline * self.drop_ratio
        recover_thresh = self._baseline * min(0.96, self.drop_ratio + 0.09)
        blink_detected = False

        if self._dip_started_at is None:
            if openness < low_thresh:
                self._dip_started_at = now_s
            else:
                self._recent_open.append(openness)
                robust = self._robust_baseline()
                self._baseline = 0.75 * robust + 0.25 * openness
        else:
            dip_dur = now_s - self._dip_started_at
            if openness >= recover_thresh:
                if (
                    self.min_blink_s <= dip_dur <= self.max_blink_s
                    and (now_s - self._last_blink_at) >= self.refractory_s
                ):
                    blink_detected = True
                    self._last_blink_at = now_s
                self._dip_started_at = None
                self._recent_open.append(openness)
                robust = self._robust_baseline()
                self._baseline = 0.75 * robust + 0.25 * openness
            elif dip_dur > self.max_blink_s:
                # Prolonged closure or lighting/auto-exposure shift: re-anchor cleanly right away
                # instead of remaining trapped in endless false dips.
                self._dip_started_at = None
                self._recent_open.clear()
                self._recent_open.append(openness)
                self._baseline = openness

        return BlinkSample(blink_detected, openness, self._baseline, True)
