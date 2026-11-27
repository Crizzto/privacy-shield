"""Low-resource webcam reader with DirectShow preference and safe failure backoff.

Privacy guarantee: frames stay strictly in volatile RAM and are NEVER written to disk.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Protocol

import cv2
import numpy as np

log = logging.getLogger(__name__)


class FrameSource(Protocol):
    """Minimal frame source interface so tests can inject synthetic cameras cleanly."""

    def read(self) -> tuple[bool, np.ndarray | None]: ...
    def close(self) -> None: ...
    @property
    def is_open(self) -> bool: ...


class LowPowerCamera:
    """Captures 320x240 native frames with minimal CPU overhead and graceful reconnect."""

    def __init__(
        self,
        camera_index: int = 0,
        width: int = 320,
        height: int = 240,
        fps: int = 15,
    ) -> None:
        self._index = int(camera_index)
        self._width = int(width)
        self._height = int(height)
        self._fps = int(fps)
        self._cap: cv2.VideoCapture | None = None
        self._consecutive_failures = 0
        self._slow_reads = 0
        self._next_retry_at = 0.0

    @property
    def is_open(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    def open(self) -> bool:
        if self.is_open:
            return True
        now = time.monotonic()
        if now < self._next_retry_at:
            return False

        # Prefer CAP_DSHOW on Windows (lower latency & works when MSMF fails on UVC cameras).
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
        for api in backends:
            cap = cv2.VideoCapture(self._index, api)
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
            cap.set(cv2.CAP_PROP_FPS, self._fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            # Warm up 3 frames (~60-90ms) so camera auto-exposure settles before first measurement.
            ok = False
            frame = None
            for _ in range(3):
                ok, frame = cap.read()
                if not ok or frame is None or frame.size == 0:
                    ok = False
                    break
            if ok and frame is not None and frame.size > 0:
                self._cap = cap
                self._consecutive_failures = 0
                self._slow_reads = 0
                log.info(
                    "Camera %d opened via backend=%d at %dx%d",
                    self._index,
                    api,
                    frame.shape[1],
                    frame.shape[0],
                )
                return True
            cap.release()

        self._consecutive_failures += 1
        backoff = min(15.0, 1.5 * (2 ** min(self._consecutive_failures - 1, 4)))
        self._next_retry_at = now + backoff
        log.warning("Camera %d unavailable (retry in %.1fs)", self._index, backoff)
        return False

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self.is_open and not self.open():
            return (False, None)
        assert self._cap is not None
        t0 = time.monotonic()
        ok, frame = self._cap.read()
        read_s = time.monotonic() - t0
        if not ok or frame is None or frame.size == 0:
            self._consecutive_failures += 1
            if self._consecutive_failures >= 5:
                log.warning("Camera read failed 5 times; releasing handle for backoff")
                self.close()
                self._next_retry_at = time.monotonic() + 3.0
            return (False, None)
        # Detect DirectShow 1000ms stalled-stream timeouts (e.g. after another app resets UVC pin).
        if read_s >= 0.85:
            self._slow_reads += 1
            if self._slow_reads >= 2:
                log.warning("Camera stream stalled (%.2fs read); resetting capture handle", read_s)
                self.close()
                self._next_retry_at = time.monotonic() + 1.0
                self._slow_reads = 0
                return (False, None)
        else:
            self._slow_reads = 0
        self._consecutive_failures = 0
        return (True, frame)

    def close(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
