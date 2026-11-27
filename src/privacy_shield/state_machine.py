"""Pure deterministic state machine for Anti-Mirones, Presencia Real, and Postura/Fatiga."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from .config import ShieldConfig
from .identity import OWNER, STRANGER, UNCERTAIN
from .vision import FaceObservation


class PresenceState(str, Enum):
    UNKNOWN = "unknown"
    PRESENT = "present"
    AWAY_PENDING = "away_pending"
    AWAY = "away"


class GlowReason(str, Enum):
    NONE = "none"
    POSTURE = "posture"
    BLINK = "blink"
    BOTH = "both"


@dataclass(frozen=True)
class ShieldActions:
    """Declarative outputs produced on every tick for OS & UI layers to apply."""

    presence: PresenceState
    faces_total: int
    faces_looking: int
    primary_face_ratio: float

    # Anti-Mirones continuous states
    peep_active: bool
    blur_sensitive: bool
    dim_brightness: bool
    alert_pill_text: str | None

    # Presencia Real one-shot events (True only on the transition tick)
    event_pause_media: bool = False
    event_resume_media: bool = False
    event_lock_windows: bool = False
    event_wake_display: bool = False
    soft_lock_active: bool = False

    # Postura & Fatiga continuous states
    edge_glow_intensity: float = 0.0  # 0.0 .. 1.0
    edge_glow_reason: GlowReason = GlowReason.NONE
    seconds_since_blink: float = 0.0
    posture_too_close: bool = False


@dataclass
class _InternalState:
    presence: PresenceState = PresenceState.UNKNOWN
    peep_consecutive: int = 0
    peep_active: bool = False
    peep_last_seen_at: float = -1e9

    absent_since: float | None = None
    wake_confirm_count: int = 0
    soft_lock_active: bool = False
    paused_media_awaiting_resume: bool = False
    last_workstation_locked: bool = False

    too_close_since: float | None = None
    good_posture_since: float | None = None
    posture_active: bool = False

    last_blink_at: float | None = None
    blink_reliable_seen: bool = False
    blink_unreliable_since: float | None = None
    blink_active: bool = False

    last_primary_ratio: float = 0.0
    intruder_consecutive: int = 0
    intruder_fired: bool = False
    onlooker_lock_fired: bool = False
    demo_peep_until: float = -1e9
    demo_glow_until: float = -1e9


class PrivacyShieldEngine:
    """Pure clock-injected decision engine; zero OS/camera side effects."""

    def __init__(self, config: ShieldConfig) -> None:
        self.config = config
        self._s = _InternalState()

    @property
    def presence(self) -> PresenceState:
        return self._s.presence

    @property
    def last_primary_face_ratio(self) -> float:
        return self._s.last_primary_ratio

    def reset(self) -> None:
        self._s = _InternalState()

    def trigger_demo_peep(self, now_s: float, duration_s: float = 4.0) -> None:
        self._s.demo_peep_until = now_s + max(0.5, duration_s)

    def trigger_demo_glow(self, now_s: float, duration_s: float = 4.0) -> None:
        self._s.demo_glow_until = now_s + max(0.5, duration_s)

    def has_active_demo(self, now_s: float) -> bool:
        return now_s < self._s.demo_peep_until or now_s < self._s.demo_glow_until

    def calibrate_posture_from_current(self) -> float | None:
        """Set posture_too_close_ratio to 1.28x the last observed comfortable face width."""
        r = self._s.last_primary_ratio
        if r <= 0.05:
            return None
        calibrated = max(0.18, min(0.70, round(r * 1.28, 3)))
        self.config.posture_too_close_ratio = calibrated
        self._s.too_close_since = None
        self._s.posture_active = False
        return calibrated

    def record_blink(self, now_s: float, reliable: bool) -> None:
        """Feed an eye-ROI blink sample (may happen faster than full face detection ticks)."""
        if not reliable:
            return
        self._s.blink_unreliable_since = None
        if not self._s.blink_reliable_seen:
            self._s.blink_reliable_seen = True
            self._s.last_blink_at = now_s
            return
        self._s.last_blink_at = now_s
        self._s.blink_active = False

    def mark_blink_monitor_reliable(self, now_s: float, reliable: bool) -> None:
        """Keep track of whether blink monitoring currently has sufficient light/resolution.

        Brief transient dips (<3s) do not erase the staring timer; sustained poor lighting does.
        """
        if reliable:
            self._s.blink_unreliable_since = None
            if not self._s.blink_reliable_seen:
                self._s.blink_reliable_seen = True
                self._s.last_blink_at = now_s
        else:
            if self._s.blink_unreliable_since is None:
                self._s.blink_unreliable_since = now_s
            elif (now_s - self._s.blink_unreliable_since) >= 3.0:
                self._s.blink_reliable_seen = False
                self._s.blink_active = False
                self._s.last_blink_at = None

    def update(
        self,
        faces: list[FaceObservation],
        now_s: float,
        *,
        workstation_locked: bool = False,
        blink_detected: bool = False,
        blink_reliable: bool = False,
    ) -> ShieldActions:
        """Process one full observation cycle and return desired OS/UI actions."""
        cfg = self.config
        s = self._s

        faces_total = len(faces)
        faces_looking = sum(1 for f in faces if f.looking_at_screen)

        # Identity-aware primary selection: with an enrolled owner, ONLY the owner (or a large
        # face SFace couldn't judge yet) counts as "you". Everyone else is a potential onlooker.
        identity_on = any(f.identity is not None for f in faces)
        if identity_on:
            primary = next((f for f in faces if f.identity == OWNER), None)
            if primary is None:
                primary = next(
                    (
                        f
                        for f in faces
                        if f.identity == UNCERTAIN and f.face_width_ratio >= cfg.wake_min_face_ratio
                    ),
                    None,
                )
            others = [f for f in faces if f is not primary]
            intruders = [
                f
                for f in others
                if f.identity == STRANGER and f.face_width_ratio >= cfg.wake_min_face_ratio
            ]
        else:
            primary = faces[0] if faces else None
            others = faces[1:]
            intruders = []
        # Only a confirmed owner (or legacy mode) may wake/unlock the soft lock.
        primary_can_wake = primary is not None and primary.identity in (None, OWNER)
        primary_ratio = primary.face_width_ratio if primary is not None else 0.0
        if primary is not None:
            s.last_primary_ratio = primary_ratio

        event_pause_media = False
        event_resume_media = False
        event_lock_windows = False
        event_wake_display = False
        pill_text: str | None = None

        # =====================================================================
        # 0. INTRUSO: rostro desconocido frente a la PC y tú no estás => bloqueo inmediato
        # =====================================================================
        intruder_now = bool(
            identity_on
            and cfg.intruder_lock_enabled
            and primary is None
            and intruders
            and not workstation_locked
            and not s.soft_lock_active
        )
        if intruder_now:
            s.intruder_consecutive += 1
        else:
            s.intruder_consecutive = 0
            s.intruder_fired = False
        intruder_fire = (
            intruder_now
            and s.intruder_consecutive >= cfg.intruder_trigger_frames
            and not s.intruder_fired
        )
        if intruder_fire:
            s.intruder_fired = True
            s.presence = PresenceState.AWAY
            s.absent_since = None
            s.wake_confirm_count = 0
            if cfg.pause_media_on_away:
                event_pause_media = True
            if cfg.lock_mode == "soft_lock" and cfg.presence_enabled:
                s.soft_lock_active = True
            else:
                event_lock_windows = True
            pill_text = "Rostro desconocido — bloqueando pantalla"
        elif intruder_now:
            pill_text = "Privacy Shield: rostro desconocido detectado"

        # =====================================================================
        # 1. PRESENCIA REAL
        # =====================================================================
        if intruder_fire:
            pass
        elif not cfg.presence_enabled:
            s.absent_since = None
            s.wake_confirm_count = 0
            s.soft_lock_active = False
            s.presence = PresenceState.PRESENT if primary is not None else PresenceState.UNKNOWN
        else:
            if s.presence == PresenceState.UNKNOWN:
                if primary is not None:
                    s.presence = PresenceState.PRESENT
                    s.absent_since = None
                elif workstation_locked:
                    s.presence = PresenceState.AWAY

            elif s.presence == PresenceState.PRESENT:
                if primary is None:
                    if workstation_locked:
                        # User already locked manually (Win+L); transition cleanly without re-locking.
                        s.presence = PresenceState.AWAY
                        s.absent_since = None
                        s.wake_confirm_count = 0
                    else:
                        s.presence = PresenceState.AWAY_PENDING
                        s.absent_since = now_s
                else:
                    s.absent_since = None
                    if s.paused_media_awaiting_resume and not workstation_locked:
                        event_resume_media = True
                        s.paused_media_awaiting_resume = False

            elif s.presence == PresenceState.AWAY_PENDING:
                if primary is not None:
                    s.presence = PresenceState.PRESENT
                    s.absent_since = None
                elif workstation_locked:
                    s.presence = PresenceState.AWAY
                    s.absent_since = None
                else:
                    assert s.absent_since is not None
                    elapsed = now_s - s.absent_since
                    if elapsed >= cfg.away_grace_seconds:
                        s.presence = PresenceState.AWAY
                        s.absent_since = None
                        s.wake_confirm_count = 0
                        if cfg.pause_media_on_away:
                            event_pause_media = True
                            if cfg.auto_resume_media_on_return:
                                s.paused_media_awaiting_resume = True
                        if cfg.lock_on_away:
                            if cfg.lock_mode == "soft_lock":
                                s.soft_lock_active = True
                            else:
                                event_lock_windows = True
                    elif cfg.away_grace_seconds >= 2.0 and elapsed >= cfg.away_grace_seconds * 0.45:
                        rem = max(1, int(round(cfg.away_grace_seconds - elapsed)))
                        pill_text = f"Ausencia detectada — bloqueando en {rem}s"

            elif s.presence == PresenceState.AWAY:
                if s.last_workstation_locked and not workstation_locked:
                    # User manually unlocked Windows (PIN/Hello) before camera confirm frames elapsed.
                    s.presence = PresenceState.PRESENT
                    s.wake_confirm_count = 0
                    s.soft_lock_active = False
                    if s.paused_media_awaiting_resume:
                        event_resume_media = True
                        s.paused_media_awaiting_resume = False
                elif primary_can_wake and primary_ratio >= cfg.wake_min_face_ratio:
                    s.wake_confirm_count += 1
                    if s.wake_confirm_count >= cfg.wake_confirm_frames:
                        s.presence = PresenceState.PRESENT
                        s.wake_confirm_count = 0
                        s.soft_lock_active = False
                        if cfg.wake_display_on_return:
                            event_wake_display = True
                        if s.paused_media_awaiting_resume and not workstation_locked:
                            event_resume_media = True
                            s.paused_media_awaiting_resume = False
                else:
                    s.wake_confirm_count = 0

        s.last_workstation_locked = workstation_locked

        # =====================================================================
        # 2. ANTI-MIRONES
        # =====================================================================
        demo_peep = now_s < s.demo_peep_until
        if not cfg.anti_peep_enabled or s.presence == PresenceState.AWAY or workstation_locked:
            s.peep_consecutive = 0
            s.peep_active = False
            s.onlooker_lock_fired = False
        else:
            secondary_onlookers = [
                f
                for f in others
                if f.looking_at_screen and f.face_width_ratio >= cfg.min_onlooker_face_ratio
            ]
            onlooker_now = bool(primary is not None and len(secondary_onlookers) >= 1)

            if onlooker_now:
                s.peep_consecutive += 1
                s.peep_last_seen_at = now_s
                if s.peep_consecutive >= cfg.anti_peep_trigger_frames:
                    s.peep_active = True
            else:
                s.peep_consecutive = 0
                if s.peep_active and (now_s - s.peep_last_seen_at) >= cfg.anti_peep_clear_seconds:
                    s.peep_active = False
                    s.onlooker_lock_fired = False

            if (
                s.peep_active
                and identity_on
                and cfg.lock_on_onlooker
                and not s.onlooker_lock_fired
                and any(f.identity == STRANGER for f in secondary_onlookers)
            ):
                s.onlooker_lock_fired = True
                event_lock_windows = True

        effective_peep = s.peep_active or demo_peep
        if effective_peep and cfg.show_peep_alert_pill:
            if demo_peep and not s.peep_active:
                pill_text = "Privacy Shield (Prueba): Protección anti-mirones activa"
            else:
                pill_text = (
                    "Privacy Shield: rostro desconocido mirando tu pantalla"
                    if identity_on
                    else f"Privacy Shield: {max(2, faces_total)} rostros detectados"
                )

        # =====================================================================
        # 3. POSTURA & FATIGA VISUAL
        # =====================================================================
        demo_glow = now_s < s.demo_glow_until
        posture_intensity = 0.0
        blink_intensity = 0.0
        seconds_since_blink = 0.0
        posture_too_close_now = False

        can_check_wellness = (
            cfg.wellness_enabled
            and s.presence == PresenceState.PRESENT
            and not workstation_locked
            and not s.soft_lock_active
            and primary is not None
        )

        if not can_check_wellness:
            s.too_close_since = None
            s.good_posture_since = None
            s.posture_active = False
            s.blink_active = False
            s.last_blink_at = None
            s.blink_reliable_seen = False
            s.blink_unreliable_since = None
        else:
            assert primary is not None
            # --- 3a. Distance / Posture ---
            posture_too_close_now = primary_ratio >= cfg.posture_too_close_ratio
            if posture_too_close_now:
                s.good_posture_since = None
                if s.too_close_since is None:
                    s.too_close_since = now_s
                close_dur = now_s - s.too_close_since
                if close_dur >= cfg.posture_trigger_seconds:
                    s.posture_active = True
                    # Smoothly ramp intensity over 10s beyond trigger threshold.
                    ramp = min(1.0, 0.45 + 0.55 * ((close_dur - cfg.posture_trigger_seconds) / 10.0))
                    posture_intensity = ramp
            else:
                s.too_close_since = None
                if s.posture_active:
                    if s.good_posture_since is None:
                        s.good_posture_since = now_s
                    clear_dur = now_s - s.good_posture_since
                    if clear_dur >= cfg.posture_clear_seconds:
                        s.posture_active = False
                        s.good_posture_since = None
                    else:
                        posture_intensity = max(
                            0.0, 0.45 * (1.0 - clear_dur / cfg.posture_clear_seconds)
                        )

            # --- 3b. Blink / Visual Fatigue ---
            if cfg.blink_monitoring_enabled:
                if primary.looking_at_screen:
                    if blink_detected and blink_reliable:
                        self.record_blink(now_s, True)
                    else:
                        self.mark_blink_monitor_reliable(now_s, blink_reliable)

                    if s.blink_reliable_seen and s.last_blink_at is not None:
                        seconds_since_blink = max(0.0, now_s - s.last_blink_at)
                        if seconds_since_blink >= cfg.blink_alert_seconds:
                            s.blink_active = True
                            over = seconds_since_blink - cfg.blink_alert_seconds
                            blink_intensity = min(1.0, 0.40 + 0.60 * (over / 12.0))
                else:
                    # Looking away (e.g. keyboard/notes): pause stare timer cleanly after >=3s.
                    self.mark_blink_monitor_reliable(now_s, False)
                    s.blink_active = False
            else:
                s.blink_active = False
                s.blink_reliable_seen = False
                s.last_blink_at = None
                s.blink_unreliable_since = None

        if demo_glow:
            edge_glow_intensity = 0.85
            edge_glow_reason = GlowReason.POSTURE
        else:
            edge_glow_intensity = max(posture_intensity, blink_intensity)
            if posture_intensity > 0.01 and blink_intensity > 0.01:
                edge_glow_reason = GlowReason.BOTH
            elif posture_intensity > 0.01:
                edge_glow_reason = GlowReason.POSTURE
            elif blink_intensity > 0.01:
                edge_glow_reason = GlowReason.BLINK
            else:
                edge_glow_reason = GlowReason.NONE

        return ShieldActions(
            presence=s.presence,
            faces_total=faces_total,
            faces_looking=faces_looking,
            primary_face_ratio=round(primary_ratio, 3),
            peep_active=effective_peep,
            blur_sensitive=effective_peep and cfg.blur_sensitive_windows,
            dim_brightness=effective_peep and cfg.dim_brightness_on_peep,
            alert_pill_text=pill_text,
            event_pause_media=event_pause_media,
            event_resume_media=event_resume_media,
            event_lock_windows=event_lock_windows,
            event_wake_display=event_wake_display,
            soft_lock_active=s.soft_lock_active,
            edge_glow_intensity=round(edge_glow_intensity, 3),
            edge_glow_reason=edge_glow_reason,
            seconds_since_blink=round(seconds_since_blink, 1),
            posture_too_close=posture_too_close_now,
        )
