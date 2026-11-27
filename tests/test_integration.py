from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from privacy_shield.config import ShieldConfig
from privacy_shield.daemon import PrivacyShieldDaemon
from privacy_shield.state_machine import GlowReason, PresenceState
from privacy_shield.vision import FaceObservation
from privacy_shield.win32_overlays import OverlayState, Win32OverlayManager
from privacy_shield.win32_system import WindowRect
from privacy_shield.win32_tray import CMD_TEST_GLOW, CMD_TEST_PEEP, CMD_TOGGLE_PAUSE, Win32UIController


class _MockCamera:
    def __init__(self) -> None:
        self.frame = np.full((240, 320, 3), 120, dtype=np.uint8)
        self.open_flag = True
        self.close_calls = 0

    @property
    def is_open(self) -> bool:
        return self.open_flag

    def read(self) -> tuple[bool, np.ndarray | None]:
        self.open_flag = True
        return (True, self.frame.copy())

    def close(self) -> None:
        self.open_flag = False
        self.close_calls += 1


class _MockAnalyzer:
    def __init__(self) -> None:
        self.faces: list[FaceObservation] = []
        self.calls = 0
        self.size = (240, 180)

    def set_input_size(self, w: int, h: int) -> None:
        self.size = (w, h)

    def detect(self, _frame: np.ndarray) -> list[FaceObservation]:
        self.calls += 1
        return list(self.faces)


class _MockSystem:
    def __init__(self) -> None:
        self.locked = False
        self.dimmed = False
        self.dim_level: int | None = None
        self.restore_calls = 0
        self.pause_calls = 0
        self.resume_calls = 0
        self.lock_calls = 0
        self.wake_calls = 0
        self.scan_calls = 0
        self.windows: list[WindowRect] = [
            WindowRect(1, 50, 50, 650, 450, "BBVA - Chrome", "chrome.exe")
        ]

    def is_locked(self) -> bool:
        return self.locked

    def lock(self) -> bool:
        self.lock_calls += 1
        self.locked = True
        return True

    def wake_display(self) -> None:
        self.wake_calls += 1

    def set_dimmed(self, dim: bool, level: int) -> None:
        self.dimmed = dim
        self.dim_level = level if dim else None

    def restore_brightness(self) -> None:
        self.dimmed = False
        self.restore_calls += 1

    def pause_media(self) -> None:
        self.pause_calls += 1

    def resume_media(self) -> None:
        self.resume_calls += 1

    def find_sensitive_windows(self, _keywords: list[str], _fallback: bool) -> list[WindowRect]:
        self.scan_calls += 1
        return list(self.windows)


def _face(ratio: float = 0.22, looking: bool = True) -> FaceObservation:
    w = ratio * 240.0
    return FaceObservation(
        x=60, y=30, w=w, h=w * 1.3, score=0.92,
        right_eye=(80, 55), left_eye=(108, 55), nose=(94, 70),
        right_mouth=(83, 86), left_mouth=(105, 86),
        frame_w=240, frame_h=180, face_width_ratio=ratio,
        eye_dist_px=28.0, yaw_ratio=0.04 if looking else 0.9,
        looking_at_screen=looking,
    )


def test_daemon_motion_gate_anti_peep_presence_and_pause(tmp_path: Path) -> None:
    cfg = ShieldConfig(
        power_mode="balanced",
        anti_peep_trigger_frames=2,
        away_grace_seconds=3.0,
        wake_confirm_frames=2,
        dim_brightness_level=20,
        blink_monitoring_enabled=False,
    )
    cam = _MockCamera()
    ana = _MockAnalyzer()
    sys_ad = _MockSystem()
    daemon = PrivacyShieldDaemon(
        cfg,
        config_path=tmp_path / "config.json",
        camera=cam,
        analyzer=ana,
        system=sys_ad,
        headless=True,
    )

    me = _face(0.22, looking=True)
    ana.faces = [me]

    # Tick 1 (t=10.0): runs YuNet, detects 1 user
    daemon.step_once(10.0)
    assert daemon.stats.yunet_runs == 1
    assert daemon.engine.presence == PresenceState.PRESENT
    assert sys_ad.scan_calls == 0  # Zero wasted EnumWindows scans when no peep!

    # Ticks 2 & 3 on identical static frame -> Motion Gate SKIPS YuNet!
    daemon.step_once(11.0)
    daemon.step_once(12.0)
    assert daemon.stats.yunet_skipped_by_motion == 2
    assert daemon.stats.yunet_runs == 1

    # Now an onlooker walks in -> frame changes -> Motion Gate fires YuNet immediately!
    ana.faces = [me, _face(0.14, looking=True)]
    cam.frame[:, :150] = 200
    daemon.step_once(13.0)  # Peep frame 1 (debounce)
    assert sys_ad.dimmed is False

    cam.frame[:, :150] = 170
    daemon.step_once(14.0)  # Peep frame 2 -> triggers Anti-Mirones!
    assert sys_ad.dimmed is True
    assert sys_ad.dim_level == 20
    assert sys_ad.scan_calls >= 1

    # Pause command releases webcam and restores brightness immediately!
    daemon.handle_command(CMD_TOGGLE_PAUSE)
    assert daemon.paused is True
    assert cam.close_calls == 1
    assert sys_ad.dimmed is False
    assert sys_ad.restore_calls >= 1

    # Resume -> become present -> walk away -> pauses media & locks -> return -> wakes display
    daemon.handle_command(CMD_TOGGLE_PAUSE)
    assert daemon.paused is False
    ana.faces = [me]
    cam.frame[:] = 100
    daemon.step_once(20.0)
    assert daemon.engine.presence == PresenceState.PRESENT

    ana.faces = []
    cam.frame[:] = 40
    daemon.step_once(21.0)  # AWAY_PENDING
    assert daemon.engine.presence == PresenceState.AWAY_PENDING
    cam.frame[:] = 45
    daemon.step_once(25.0)  # >= 3.0s grace -> AWAY!
    assert daemon.engine.presence == PresenceState.AWAY
    assert sys_ad.pause_calls == 1
    assert sys_ad.lock_calls == 1

    # Sit back down (2 confirm frames)
    ana.faces = [me]
    cam.frame[:] = 130
    daemon.step_once(27.0)
    cam.frame[:] = 135
    daemon.step_once(29.0)
    assert daemon.engine.presence == PresenceState.PRESENT
    assert sys_ad.wake_calls == 1

    daemon.cleanup()


def test_win32_overlay_lifecycle_and_zero_gdi_leak() -> None:
    if os.name != "nt":
        return
    import ctypes
    import ctypes.wintypes as wt

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wt.HANDLE
    user32.GetGuiResources.argtypes = [wt.HANDLE, wt.DWORD]
    user32.GetGuiResources.restype = wt.DWORD
    user32.UpdateWindow.argtypes = [wt.HWND]
    user32.InvalidateRect.argtypes = [wt.HWND, ctypes.c_void_p, wt.BOOL]
    hproc = kernel32.GetCurrentProcess()

    def _run_cycle() -> None:
        mgr = Win32OverlayManager()
        mgr.initialize()
        try:
            for i in range(1, 6):
                mgr.apply(
                    OverlayState(
                        blur_rects=(WindowRect(1, 100, 100, 520, 340, "Test Sensitive", "test.exe"),),
                        edge_glow_intensity=i / 5.0,
                        edge_glow_reason=GlowReason.POSTURE,
                        edge_glow_max_alpha=120,
                        edge_glow_border_px=48,
                        alert_pill_text=f"Smoke test {i}",
                    )
                )
                for h in list(mgr._blur_hwnds) + [mgr._pill_hwnd]:
                    user32.InvalidateRect(h, None, False)
                    user32.UpdateWindow(h)
            mgr.apply(OverlayState(soft_lock=True))
            user32.InvalidateRect(mgr._soft_lock_hwnd, None, False)
            user32.UpdateWindow(mgr._soft_lock_hwnd)
            mgr.apply(OverlayState())
        finally:
            mgr.destroy()

    # Cycle 1 initializes one-time OS GDI caches
    _run_cycle()
    gdi_before = user32.GetGuiResources(hproc, 0)
    usr_before = user32.GetGuiResources(hproc, 1)

    # Cycle 2 must leak ZERO GDI and ZERO USER handles
    _run_cycle()
    gdi_after = user32.GetGuiResources(hproc, 0)
    usr_after = user32.GetGuiResources(hproc, 1)

    assert gdi_after == gdi_before, f"GDI leak detected: {gdi_before} -> {gdi_after}"
    assert usr_after == usr_before, f"USER handle leak detected: {usr_before} -> {usr_after}"


def test_daemon_away_static_room_skips_yunet_and_slow_drift_triggers_yunet(tmp_path: Path) -> None:
    cfg = ShieldConfig(
        power_mode="balanced",
        away_grace_seconds=2.0,
        blink_monitoring_enabled=True,
        motion_threshold=2.2,
    )
    cam = _MockCamera()
    ana = _MockAnalyzer()
    sys_ad = _MockSystem()
    daemon = PrivacyShieldDaemon(
        cfg, config_path=tmp_path / "config.json", camera=cam, analyzer=ana, system=sys_ad, headless=True
    )

    # Become present
    me = _face(0.22, looking=True)
    ana.faces = [me]
    daemon.step_once(10.0)
    assert daemon.stats.yunet_runs == 1

    # Simulate blink micro-samples with gradual +1.0 brightness drift per micro-sample
    # (< 2.2 per step, but cumulative drift = 3.0 > 2.2 by the time next face_due fires!)
    cam.frame[:] = 121
    daemon.step_once(10.15)  # micro-sample 1
    cam.frame[:] = 122
    daemon.step_once(10.30)  # micro-sample 2
    cam.frame[:] = 123
    daemon.step_once(10.45)  # micro-sample 3
    cam.frame[:] = 124
    daemon.step_once(10.70)  # face_due -> cumulative drift=4.0 > 2.2 -> MUST run YuNet!
    assert daemon.stats.yunet_runs == 2

    # Walk away -> AWAY state
    ana.faces = []
    cam.frame[:] = 60
    daemon.step_once(12.0)  # AWAY_PENDING
    cam.frame[:] = 63
    daemon.step_once(14.5)  # AWAY
    assert daemon.engine.presence == PresenceState.AWAY
    runs_at_away = daemon.stats.yunet_runs

    # Empty room stays static -> MotionGate skips YuNet even while AWAY!
    daemon.step_once(16.0)
    daemon.step_once(17.5)
    assert daemon.stats.yunet_runs == runs_at_away
    assert daemon.stats.yunet_skipped_by_motion >= 2
    daemon.cleanup()


def test_daemon_demo_works_when_camera_unavailable_and_overlay_exstyles(tmp_path: Path) -> None:
    class _BusyCamera:
        @property
        def is_open(self) -> bool:
            return False
        def read(self):
            return (False, None)
        def close(self) -> None:
            pass

    cfg = ShieldConfig(power_mode="balanced")
    sys_ad = _MockSystem()
    daemon = PrivacyShieldDaemon(
        cfg,
        config_path=tmp_path / "config.json",
        camera=_BusyCamera(),
        analyzer=_MockAnalyzer(),
        system=sys_ad,
        headless=True,
    )
    daemon.handle_command(CMD_TEST_PEEP)
    daemon.step_once(1.0)
    assert daemon.stats.last_actions is not None
    assert daemon.stats.last_actions.peep_active is True
    assert sys_ad.dimmed is True

    daemon.handle_command(CMD_TEST_GLOW)
    daemon.step_once(1.6)
    assert daemon.stats.last_actions.edge_glow_intensity > 0.5
    daemon.cleanup()

    if os.name == "nt":
        import ctypes
        import ctypes.wintypes as wt

        # 1. Early request_quit() before run_message_loop() must exit cleanly without hanging!
        ui = Win32UIController(on_command=lambda _c: None, tray_enabled=False, hotkey_enabled=False)
        ui.request_quit()
        ui.run_message_loop()

        # 2. Blur mask uses non-layered DWM Acrylic + click-through; soft_lock blocks clicks!
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.GetWindowLongW.argtypes = [wt.HWND, ctypes.c_int]
        user32.GetWindowLongW.restype = wt.LONG
        GWL_EXSTYLE = -20
        WS_EX_LAYERED = 0x00080000
        WS_EX_TRANSPARENT = 0x00000020

        mgr = Win32OverlayManager()
        mgr.initialize()
        try:
            mgr.apply(
                OverlayState(
                    blur_rects=(WindowRect(1, 100, 100, 400, 300, "BBVA", "chrome.exe"),),
                    soft_lock=False,
                )
            )
            assert len(mgr._blur_hwnds) == 1
            blur_ex = user32.GetWindowLongW(mgr._blur_hwnds[0], GWL_EXSTYLE)
            assert (blur_ex & WS_EX_LAYERED) == 0, "Acrylic blur window must not use WS_EX_LAYERED"
            assert (blur_ex & WS_EX_TRANSPARENT) != 0, "Blur mask must stay click-through"

            soft_ex = user32.GetWindowLongW(mgr._soft_lock_hwnd, GWL_EXSTYLE)
            assert (soft_ex & WS_EX_LAYERED) == 0
            assert (soft_ex & WS_EX_TRANSPARENT) == 0, "Soft-lock curtain must block mouse clicks"
        finally:
            mgr.destroy()
