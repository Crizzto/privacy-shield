"""Main adaptive low-resource daemon orchestrating vision, state engine, OS actions, and UI."""

from __future__ import annotations

import atexit
import ctypes
import ctypes.wintypes as wt
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from .camera import FrameSource, LowPowerCamera
from .config import DEFAULT_CONFIG_PATH, PowerProfileSpec, ShieldConfig
from .identity import OwnerIdentifier
from .metrics import PowerStatus, ResourceMonitor, enable_efficiency_mode, get_power_status
from .state_machine import GlowReason, PresenceState, PrivacyShieldEngine, ShieldActions
from .vision import BlinkDetector, FaceObservation, MotionGate, YuNetFaceAnalyzer
from .win32_overlays import OverlayState
from .win32_system import SystemAdapter, WindowRect, WindowsSystemAdapter, enable_dpi_awareness
from .win32_tray import (
    CMD_CALIBRATE_POSTURE,
    CMD_ENROLL_FACE,
    CMD_EXIT,
    CMD_OPEN_CONFIG,
    CMD_POWER_AUTO,
    CMD_POWER_BALANCED,
    CMD_POWER_ECO,
    CMD_POWER_ULTRA,
    CMD_TEST_GLOW,
    CMD_TEST_PEEP,
    CMD_TOGGLE_ANTI_PEEP,
    CMD_TOGGLE_PAUSE,
    CMD_TOGGLE_PRESENCE,
    CMD_TOGGLE_WELLNESS,
    TrayStatus,
    Win32UIController,
)

log = logging.getLogger(__name__)


@dataclass
class DaemonStats:
    total_face_ticks: int = 0
    yunet_runs: int = 0
    yunet_skipped_by_motion: int = 0
    blink_micro_samples: int = 0
    blinks_detected: int = 0
    last_actions: ShieldActions | None = None


class PrivacyShieldDaemon:
    """Orchestrates the ultra-lightweight vision worker and Win32 UI thread."""

    def __init__(
        self,
        config: ShieldConfig,
        *,
        config_path: Path = DEFAULT_CONFIG_PATH,
        camera: FrameSource | None = None,
        analyzer: YuNetFaceAnalyzer | None = None,
        system: SystemAdapter | None = None,
        headless: bool = False,
        identifier: OwnerIdentifier | None = None,
    ) -> None:
        self.config = config
        self.config_path = Path(config_path)
        self.headless = headless

        self._camera: FrameSource = camera or LowPowerCamera(
            camera_index=config.camera_index,
            width=config.capture_width,
            height=config.capture_height,
            fps=config.capture_fps,
        )
        self._analyzer: YuNetFaceAnalyzer = analyzer or YuNetFaceAnalyzer(
            model_path=config.model_path,
            input_size=(240, 180),
            score_threshold=config.min_face_confidence,
            max_yaw_ratio=config.max_looking_yaw_ratio,
        )
        self._system: SystemAdapter = system or WindowsSystemAdapter()
        self._identifier: OwnerIdentifier | None = identifier
        # Auto-load SFace only alongside the real YuNet analyzer (injected mocks have no real landmarks).
        # Lazy: SFace (~25 MB RAM) only loads once a face is enrolled; the tray enroll flow loads it later.
        if (
            identifier is None
            and analyzer is None
            and config.identity_enabled
            and Path(config.owner_face_path).is_file()
        ):
            try:
                self._identifier = OwnerIdentifier(
                    config.recognizer_model_path,
                    config.owner_face_path,
                    owner_threshold=config.owner_match_threshold,
                    stranger_threshold=config.stranger_threshold,
                    recheck_s=config.identity_recheck_seconds,
                )
            except Exception as exc:
                log.warning("Owner recognition unavailable: %s", exc)
        if config.identity_enabled and (self._identifier is None or not self._identifier.enrolled):
            log.warning(
                "Reconocimiento facial activo pero SIN rostro registrado: corre --enroll. "
                "Mientras tanto se usa el modo clásico (cualquier 2º rostro = mirón)."
            )
        self._engine = PrivacyShieldEngine(config)
        self._motion_gate = MotionGate(threshold=config.motion_threshold)
        self._blink_detector = BlinkDetector(drop_ratio=config.blink_drop_ratio)

        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._paused = False
        self._pause_cleanup_pending = False
        self._restore_brightness_pending = False
        self._state_lock = threading.Lock()
        self._eco_qos_active = False
        self._monitor = ResourceMonitor(eco_qos_active=False)

        self._power_status = PowerStatus(on_ac=True, battery_pct=None, battery_saver=False)
        self._last_power_poll = -1e9
        self._profile: PowerProfileSpec = config.resolve_power_profile(
            on_ac=True, battery_pct=None, battery_saver=False
        )

        self._last_faces: list[FaceObservation] = []
        self._motion_skips = 0
        self._next_face_due = 0.0
        self._next_blink_due = 0.0
        self._last_window_scan = -1e9
        self._cached_blur_rects: tuple[WindowRect, ...] = ()
        self._status_toast_text: str | None = None
        self._status_toast_until: float = -1e9

        self.stats = DaemonStats()
        self._ui: Win32UIController | None = None
        self._worker_thread: threading.Thread | None = None
        self._cleaned_up = False
        self._enrolling = False

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def engine(self) -> PrivacyShieldEngine:
        return self._engine

    @property
    def active_profile(self) -> PowerProfileSpec:
        return self._profile

    def _refresh_power_profile(self, now_s: float) -> PowerProfileSpec:
        if (now_s - self._last_power_poll) >= 15.0:
            self._power_status = get_power_status()
            self._last_power_poll = now_s
        prof = self.config.resolve_power_profile(
            on_ac=self._power_status.on_ac,
            battery_pct=self._power_status.battery_pct,
            battery_saver=self._power_status.battery_saver,
        )
        if prof != self._profile:
            log.info("Switched power profile: %s -> %s", self._profile.name, prof.name)
            self._profile = prof
        self._analyzer.set_input_size(prof.detect_width, prof.detect_height)
        return prof

    def _enter_pause_locked(self, worker_alive: bool) -> bool:
        """Pause and schedule camera release (caller holds _state_lock). Returns True if the
        caller must run the cleanup synchronously (no worker thread)."""
        self._paused = True
        self._engine.reset()
        self._motion_gate.reset()
        self._blink_detector.reset()
        self._last_faces = []
        self._cached_blur_rects = ()
        if worker_alive:
            self._pause_cleanup_pending = True
            return False
        return True

    def _resume_locked(self) -> None:
        self._paused = False
        self._pause_cleanup_pending = False
        self._next_face_due = 0.0
        self._next_blink_due = 0.0

    def _enroll_command(self) -> list[str]:
        if getattr(sys, "frozen", False):
            cmd = [sys.executable]
        else:
            exe = Path(sys.executable)
            if exe.name.lower() == "pythonw.exe":
                exe = exe.with_name("python.exe")
            cmd = [str(exe), str(Path(__file__).resolve().parents[2] / "privacy_shield.py")]
        return cmd + ["--enroll", "--wait-exit", "--config", str(self.config_path)]

    def _enroll_flow(self, resume_after: bool) -> None:
        """Run the enrollment wizard in its own console while the camera is released."""
        rc = -1
        try:
            flags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
            rc = subprocess.Popen(self._enroll_command(), creationflags=flags).wait()
        except Exception as exc:
            log.warning("Could not launch face enrollment: %s", exc)
        if self._identifier is None and self.config.identity_enabled:
            try:
                self._identifier = OwnerIdentifier(
                    self.config.recognizer_model_path,
                    self.config.owner_face_path,
                    owner_threshold=self.config.owner_match_threshold,
                    stranger_threshold=self.config.stranger_threshold,
                    recheck_s=self.config.identity_recheck_seconds,
                )
            except Exception as exc:
                log.warning("Owner recognition unavailable: %s", exc)
        elif self._identifier is not None:
            self._identifier.reload_gallery()
        ok = rc == 0 and self._identifier is not None and self._identifier.enrolled
        with self._state_lock:
            self._enrolling = False
            self._status_toast_text = (
                "Rostro registrado: solo tú desbloqueas" if ok else "Registro de rostro cancelado"
            )
            self._status_toast_until = time.monotonic() + 4.0
            if resume_after and self._paused:
                self._resume_locked()

    def handle_command(self, cmd_id: int) -> None:
        """Process system tray menu commands or global hotkey without blocking the UI thread."""
        now_s = time.monotonic()
        save_cfg = False
        exiting = False
        sync_cleanup_now = False
        sync_restore_now = False
        worker_alive = self._worker_thread is not None and self._worker_thread.is_alive()

        with self._state_lock:
            if cmd_id == CMD_TOGGLE_PAUSE:
                if not self._paused:
                    sync_cleanup_now = self._enter_pause_locked(worker_alive)
                    log.info("Privacy Shield PAUSED by user (camera released)")
                else:
                    self._resume_locked()
                    log.info("Privacy Shield RESUMED by user")
            elif cmd_id == CMD_ENROLL_FACE:
                if not self._enrolling:
                    self._enrolling = True
                    resume_after = not self._paused
                    if resume_after:
                        sync_cleanup_now = self._enter_pause_locked(worker_alive)
                    threading.Thread(
                        target=self._enroll_flow,
                        args=(resume_after,),
                        name="privacy-shield-enroll",
                        daemon=True,
                    ).start()
            elif cmd_id == CMD_TOGGLE_ANTI_PEEP:
                self.config.anti_peep_enabled = not self.config.anti_peep_enabled
                if not self.config.anti_peep_enabled:
                    self._cached_blur_rects = ()
                    if worker_alive:
                        self._restore_brightness_pending = True
                    else:
                        sync_restore_now = True
                self._next_face_due = 0.0
                save_cfg = True
            elif cmd_id == CMD_TOGGLE_PRESENCE:
                self.config.presence_enabled = not self.config.presence_enabled
                self._next_face_due = 0.0
                save_cfg = True
            elif cmd_id == CMD_TOGGLE_WELLNESS:
                self.config.wellness_enabled = not self.config.wellness_enabled
                self._next_face_due = 0.0
                save_cfg = True
            elif cmd_id == CMD_POWER_AUTO:
                self.config.power_mode = "auto"
                self._next_face_due = 0.0
                save_cfg = True
            elif cmd_id == CMD_POWER_BALANCED:
                self.config.power_mode = "balanced"
                self._next_face_due = 0.0
                save_cfg = True
            elif cmd_id == CMD_POWER_ECO:
                self.config.power_mode = "eco"
                self._next_face_due = 0.0
                save_cfg = True
            elif cmd_id == CMD_POWER_ULTRA:
                self.config.power_mode = "ultra_eco"
                self._next_face_due = 0.0
                save_cfg = True
            elif cmd_id == CMD_CALIBRATE_POSTURE:
                cal = self._engine.calibrate_posture_from_current()
                if cal is not None:
                    self._status_toast_text = f"Postura calibrada (umbral={cal:.2f})"
                    self._status_toast_until = now_s + 3.0
                    save_cfg = True
                else:
                    self._status_toast_text = "No se detecta rostro para calibrar"
                    self._status_toast_until = now_s + 3.0
            elif cmd_id == CMD_TEST_PEEP:
                self._engine.trigger_demo_peep(now_s, duration_s=4.0)
                self._next_face_due = 0.0
            elif cmd_id == CMD_TEST_GLOW:
                self._engine.trigger_demo_glow(now_s, duration_s=4.0)
                self._next_face_due = 0.0
            elif cmd_id == CMD_OPEN_CONFIG:
                try:
                    self.config.save(self.config_path)
                    if os.name == "nt":
                        os.startfile(str(self.config_path))  # type: ignore[attr-defined]
                except Exception as exc:
                    log.warning("Could not open config: %s", exc)
            elif cmd_id == CMD_EXIT:
                exiting = True

        if sync_cleanup_now:
            self._camera.close()
            self._system.restore_brightness()
        elif sync_restore_now:
            self._system.restore_brightness()

        if save_cfg:
            try:
                self.config.save(self.config_path)
            except OSError as exc:
                log.warning("Could not save config: %s", exc)

        if exiting:
            self.stop()
            return

        self._wake_event.set()
        self._push_ui(now_s, self.stats.last_actions)

    def step_once(self, now_s: float) -> float:
        """Execute one adaptive tick and return recommended sleep seconds until next due work.

        Runs exclusively on the vision worker thread (or test caller) and never holds
        _state_lock across blocking camera/DNN/OS I/O so the Win32 UI thread stays instant.
        """
        with self._state_lock:
            paused = self._paused
            do_pause_cleanup = self._pause_cleanup_pending
            self._pause_cleanup_pending = False
            do_restore_brightness = self._restore_brightness_pending
            self._restore_brightness_pending = False

        if do_pause_cleanup:
            self._camera.close()
            self._system.restore_brightness()
        elif do_restore_brightness:
            self._system.restore_brightness()

        if paused:
            self._push_ui(now_s, None)
            return 0.40

        prof = self._refresh_power_profile(now_s)
        locked = self._system.is_locked()

        with self._state_lock:
            can_blink_micro = (
                self.config.wellness_enabled
                and self.config.blink_monitoring_enabled
                and prof.enable_blink_sampling
                and self._engine.presence == PresenceState.PRESENT
                and not locked
                and len(self._last_faces) >= 1
                and self._last_faces[0].looking_at_screen
            )
            face_due = now_s >= self._next_face_due
            blink_due = can_blink_micro and (now_s >= self._next_blink_due)
            next_face_due = self._next_face_due
            next_blink_due = self._next_blink_due
            demo_active = self._engine.has_active_demo(now_s)

        if not face_due and not blink_due:
            next_t = next_face_due
            if can_blink_micro:
                next_t = min(next_t, next_blink_due)
            return max(0.03, min(1.0, next_t - now_s))

        # Blocking camera capture runs WITHOUT holding _state_lock!
        ok, frame = self._camera.read()

        # Re-check pause after potentially blocking camera open/read
        with self._state_lock:
            if self._paused:
                self._pause_cleanup_pending = True
                return 0.05

        if not ok or frame is None:
            # Camera temporarily unavailable (e.g. Zoom/Meet exclusive lock).
            # Still evaluate demo triggers so "Probar anti-mirones/bordes" works reliably!
            if demo_active:
                with self._state_lock:
                    actions = self._engine.update([], now_s, workstation_locked=locked)
                    self.stats.last_actions = actions
                    self._next_face_due = now_s + 0.50
                    self._next_blink_due = now_s + 0.50
                self._apply_system_actions(actions, now_s)
                self._push_ui(now_s, actions)
                return 0.35
            with self._state_lock:
                self._next_face_due = now_s + 1.5
                self._next_blink_due = now_s + 1.5
                last_act = self.stats.last_actions
            self._push_ui(now_s, last_act)
            return 0.50

        motion_delta, ref_delta, has_ref_motion = self._motion_gate.measure_pair(frame)

        # Fast wake-up: only promote a blink micro-sample to an early YuNet run on a major
        # sudden scene burst (e.g., someone stepping right behind you), not normal typing sway.
        fast_wake_thresh = max(14.0, self.config.motion_threshold * 5.0)
        if not face_due and blink_due and motion_delta >= fast_wake_thresh:
            face_due = True

        if face_due:
            with self._state_lock:
                self.stats.total_face_ticks += 1
                last_act = self.stats.last_actions
                static_present = (
                    len(self._last_faces) == 1
                    and self._engine.presence == PresenceState.PRESENT
                    and not locked
                    and (last_act is None or not last_act.peep_active)
                )
                static_away = (
                    len(self._last_faces) == 0
                    and self._engine.presence == PresenceState.AWAY
                )
                can_skip_yunet = (
                    not has_ref_motion
                    and (static_present or static_away)
                    and self._motion_skips < prof.motion_skip_max
                )
                cached_faces = list(self._last_faces)

            if can_skip_yunet:
                with self._state_lock:
                    self._motion_skips += 1
                    self.stats.yunet_skipped_by_motion += 1
                faces = cached_faces
            else:
                # Run YuNet WITHOUT holding _state_lock; pin this frame as the MotionGate reference.
                faces = self._analyzer.detect(frame)
                if self._identifier is not None and self.config.identity_enabled:
                    faces = self._identifier.label(frame, faces, now_s)
                self._motion_gate.commit_reference()
                with self._state_lock:
                    self._motion_skips = 0
                    self.stats.yunet_runs += 1
                    self._last_faces = faces

            blink_detected = False
            blink_reliable = False
            with self._state_lock:
                do_blink = (
                    self.config.wellness_enabled
                    and self.config.blink_monitoring_enabled
                    and prof.enable_blink_sampling
                    and not locked
                    and bool(faces)
                    and faces[0].looking_at_screen
                )
            if do_blink:
                bs = self._blink_detector.update(frame, faces[0], now_s, motion_delta=motion_delta)
                blink_detected = bs.blink_detected
                blink_reliable = bs.reliable

            with self._state_lock:
                if blink_detected:
                    self.stats.blinks_detected += 1
                actions = self._engine.update(
                    faces,
                    now_s,
                    workstation_locked=locked,
                    blink_detected=blink_detected,
                    blink_reliable=blink_reliable,
                )
                self.stats.last_actions = actions

                interval = (
                    prof.away_interval_s
                    if (actions.presence == PresenceState.AWAY or locked)
                    else prof.face_interval_s
                )
                # Slightly faster confirmation during AWAY_PENDING.
                if actions.presence == PresenceState.AWAY_PENDING:
                    interval = min(interval, 0.55)
                self._next_face_due = now_s + interval
                self._next_blink_due = now_s + prof.blink_sample_interval_s

            self._apply_system_actions(actions, now_s)
            self._push_ui(now_s, actions)

        elif blink_due:
            # Ultra-light eye-ROI only check (~0.03 ms, NO YuNet and NO reference overwrite!)
            with self._state_lock:
                self.stats.blink_micro_samples += 1
                primary = self._last_faces[0] if self._last_faces else None
            if primary is not None:
                bs = self._blink_detector.update(frame, primary, now_s, motion_delta=motion_delta)
                with self._state_lock:
                    if bs.blink_detected:
                        self.stats.blinks_detected += 1
                        self._engine.record_blink(now_s, True)
                        if (
                            self.stats.last_actions
                            and self.stats.last_actions.edge_glow_reason
                            in (GlowReason.BLINK, GlowReason.BOTH)
                        ):
                            # Trigger immediate UI update so warm border clears right after blinking.
                            self._next_face_due = now_s
                    else:
                        self._engine.mark_blink_monitor_reliable(now_s, bs.reliable)
                    self._next_blink_due = now_s + prof.blink_sample_interval_s

        with self._state_lock:
            next_due = self._next_face_due
            can_blink_now = (
                self.config.wellness_enabled
                and self.config.blink_monitoring_enabled
                and prof.enable_blink_sampling
                and self._engine.presence == PresenceState.PRESENT
                and not locked
                and len(self._last_faces) >= 1
                and self._last_faces[0].looking_at_screen
            )
            if can_blink_now:
                next_due = min(next_due, self._next_blink_due)
        return max(0.03, min(1.0, next_due - now_s))

    def _apply_system_actions(self, actions: ShieldActions, now_s: float) -> None:
        # 1. Brightness dim / restore (only touches hardware on state change)
        self._system.set_dimmed(actions.dim_brightness, self.config.dim_brightness_level)

        # 2. Sensitive window enumeration (ONLY runs when blur_sensitive is active!)
        if actions.blur_sensitive:
            if (now_s - self._last_window_scan) >= 0.45 or not self._cached_blur_rects:
                found = self._system.find_sensitive_windows(
                    self.config.sensitive_keywords,
                    self.config.blur_foreground_fallback,
                )
                self._cached_blur_rects = tuple(found)
                self._last_window_scan = now_s
        else:
            self._cached_blur_rects = ()

        # 3. Presencia Real one-shot actions
        if actions.event_pause_media:
            self._system.pause_media()
        if actions.event_resume_media:
            self._system.resume_media()
        if actions.event_lock_windows:
            self._system.lock()
        if actions.event_wake_display:
            self._system.wake_display()

    def _push_ui(self, now_s: float, actions: ShieldActions | None) -> None:
        if self._ui is None:
            return
        snap = self._monitor.sample()
        with self._state_lock:
            paused = self._paused
            anti_peep_on = self.config.anti_peep_enabled
            presence_on = self.config.presence_enabled
            wellness_on = self.config.wellness_enabled
            power_mode = self.config.power_mode
            max_alpha = self.config.edge_glow_max_alpha
            border_px = self.config.edge_glow_border_px
            cached_blur = self._cached_blur_rects
            toast = self._status_toast_text if now_s < self._status_toast_until else None
            profile_name = self._profile.name
            demo_active = self._engine.has_active_demo(now_s)

        if paused:
            ov = OverlayState()
            tr = TrayStatus(
                tooltip=f"Privacy Shield: PAUSADO ({snap.rss_mb:.0f} MB)",
                icon_state="paused",
                status_header=f"PAUSADO | RAM {snap.rss_mb:.0f} MB | Cam libre",
                paused=True,
                anti_peep_enabled=anti_peep_on,
                presence_enabled=presence_on,
                wellness_enabled=wellness_on,
                power_mode=power_mode,
            )
            self._ui.post_state(ov, tr)
            return

        pill = toast or (actions.alert_pill_text if actions else None)

        if actions is None:
            ov = OverlayState(alert_pill_text=pill)
            icon_state = "ok"
            state_label = "Iniciando"
        else:
            eff_glow = actions.edge_glow_intensity if (wellness_on or demo_active) else 0.0
            eff_reason = actions.edge_glow_reason if (wellness_on or demo_active) else GlowReason.NONE
            eff_blur = cached_blur if (actions.blur_sensitive and (anti_peep_on or demo_active)) else ()
            ov = OverlayState(
                blur_rects=eff_blur,
                soft_lock=actions.soft_lock_active and presence_on,
                edge_glow_intensity=eff_glow,
                edge_glow_reason=eff_reason,
                edge_glow_max_alpha=max_alpha,
                edge_glow_border_px=border_px,
                alert_pill_text=pill,
            )
            if actions.peep_active and (anti_peep_on or demo_active):
                icon_state = "alert"
                state_label = f"MIRÓN ({actions.faces_total} rostros)"
            elif eff_glow > 0.05 or actions.presence == PresenceState.AWAY_PENDING:
                icon_state = "warn"
                state_label = (
                    "Fatiga/Postura"
                    if eff_glow > 0.05
                    else "Ausencia"
                )
            else:
                icon_state = "ok"
                state_label = (
                    "Ausente"
                    if actions.presence == PresenceState.AWAY
                    else "Protegido"
                )

        tr = TrayStatus(
            tooltip=f"Privacy Shield: {state_label} | CPU {snap.cpu_percent:.1f}% | {snap.rss_mb:.0f} MB",
            icon_state=icon_state,
            status_header=(
                f"{state_label} | CPU {snap.cpu_percent:.1f}% | RAM {snap.rss_mb:.0f} MB "
                f"| Perfil: {profile_name}"
            ),
            paused=False,
            anti_peep_enabled=anti_peep_on,
            presence_enabled=presence_on,
            wellness_enabled=wellness_on,
            power_mode=power_mode,
        )
        self._ui.post_state(ov, tr)

    def _worker_loop(self) -> None:
        log.info("Vision worker started (profile=%s, eco_qos=%s)", self._profile.name, self._eco_qos_active)
        while not self._stop_event.is_set():
            self._wake_event.clear()
            try:
                sleep_s = self.step_once(time.monotonic())
            except Exception:
                log.exception("Unexpected error in vision worker loop")
                sleep_s = 1.0
            if self._stop_event.is_set():
                break
            self._wake_event.wait(sleep_s)

    def stop(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        if self._ui is not None:
            self._ui.request_quit()

    def cleanup(self) -> None:
        if self._cleaned_up:
            return
        self._cleaned_up = True
        self._stop_event.set()
        self._wake_event.set()
        try:
            self._system.restore_brightness()
        except Exception:
            pass
        try:
            self._camera.close()
        except Exception:
            pass

    def run(self, duration_seconds: float | None = None) -> DaemonStats:
        """Run the full daemon (blocks until stopped or duration_seconds elapses)."""
        enable_dpi_awareness()
        if self.config.enable_eco_qos:
            self._eco_qos_active = enable_efficiency_mode()
            self._monitor = ResourceMonitor(eco_qos_active=self._eco_qos_active)

        atexit.register(self.cleanup)

        def _sig_handler(_sig, _frame) -> None:
            self.stop()

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, _sig_handler)
            except Exception:
                pass

        if duration_seconds is not None:
            timer = threading.Timer(duration_seconds, self.stop)
            timer.daemon = True
            timer.start()

        try:
            if self.headless or os.name != "nt":
                self._worker_loop()
            else:
                self._ui = Win32UIController(
                    on_command=self.handle_command,
                    tray_enabled=self.config.tray_enabled,
                    hotkey_enabled=self.config.hotkey_pause_enabled,
                )
                self._worker_thread = threading.Thread(
                    target=self._worker_loop, name="privacy-shield-vision", daemon=True
                )
                self._worker_thread.start()
                self._ui.run_message_loop()
                self._stop_event.set()
                self._worker_thread.join(timeout=3.0)
        finally:
            self.cleanup()

        return self.stats


def acquire_single_instance_mutex(name: str = "Local\\PrivacyShieldDaemonMutex") -> int | None:
    """Prevent launching duplicate webcam daemons; returns handle or None if already running."""
    if os.name != "nt":
        return 1
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, wt.BOOL, wt.LPCWSTR]
    kernel32.CreateMutexW.restype = wt.HANDLE
    h = kernel32.CreateMutexW(None, False, name)
    if not h:
        return None
    if ctypes.get_last_error() == 183:  # ERROR_ALREADY_EXISTS
        kernel32.CloseHandle(h)
        return None
    return int(h)
