from __future__ import annotations

from privacy_shield.config import ShieldConfig
from privacy_shield.state_machine import GlowReason, PresenceState, PrivacyShieldEngine
from privacy_shield.vision import FaceObservation


def _face(
    width_ratio: float = 0.22,
    looking: bool = True,
    score: float = 0.90,
) -> FaceObservation:
    fw, fh = 240, 180
    w = width_ratio * fw
    h = w * 1.3
    return FaceObservation(
        x=50.0,
        y=30.0,
        w=w,
        h=h,
        score=score,
        right_eye=(65.0, 50.0),
        left_eye=(85.0, 50.0),
        nose=(75.0, 62.0),
        right_mouth=(67.0, 75.0),
        left_mouth=(83.0, 75.0),
        frame_w=fw,
        frame_h=fh,
        face_width_ratio=width_ratio,
        eye_dist_px=20.0,
        yaw_ratio=0.05 if looking else 0.9,
        looking_at_screen=looking,
    )


def test_unknown_with_no_faces_never_locks() -> None:
    engine = PrivacyShieldEngine(ShieldConfig(away_grace_seconds=2.0))
    for t in (0.0, 1.0, 5.0, 20.0):
        act = engine.update([], t)
        assert act.presence == PresenceState.UNKNOWN
        assert act.event_lock_windows is False
        assert act.event_pause_media is False


def test_anti_peep_debounce_hysteresis_and_profile_filtering() -> None:
    cfg = ShieldConfig(
        anti_peep_trigger_frames=2,
        anti_peep_clear_seconds=2.5,
        min_onlooker_face_ratio=0.055,
    )
    engine = PrivacyShieldEngine(cfg)
    primary = _face(0.24, looking=True)

    # Passerby in side profile -> no trigger
    act = engine.update([primary, _face(0.14, looking=False)], 1.0)
    assert act.peep_active is False

    # Tiny distant background poster -> no trigger
    act = engine.update([primary, _face(0.03, looking=True)], 2.0)
    assert act.peep_active is False

    # Real onlooker: frame 1 debounces, frame 2 triggers!
    onlooker = _face(0.12, looking=True)
    act1 = engine.update([primary, onlooker], 3.0)
    assert act1.peep_active is False
    act2 = engine.update([primary, onlooker], 3.6)
    assert act2.peep_active is True
    assert act2.blur_sensitive is True
    assert act2.dim_brightness is True
    assert act2.alert_pill_text is not None

    # Even if primary glances at keyboard, onlooker looking at screen keeps shield active
    act3 = engine.update([_face(0.24, looking=False), onlooker], 4.2)
    assert act3.peep_active is True

    # Onlooker leaves: hysteresis keeps shield active until clear_seconds pass
    act4 = engine.update([primary], 5.2)
    assert act4.peep_active is True
    act5 = engine.update([primary], 6.8)
    assert act5.peep_active is False
    assert act5.blur_sensitive is False
    assert act5.dim_brightness is False


def test_presence_away_grace_cancel_and_lock_wake() -> None:
    cfg = ShieldConfig(
        away_grace_seconds=4.0,
        wake_confirm_frames=2,
        wake_min_face_ratio=0.09,
        pause_media_on_away=True,
        auto_resume_media_on_return=True,
        lock_on_away=True,
        lock_mode="windows_lock",
    )
    engine = PrivacyShieldEngine(cfg)
    me = _face(0.23, looking=True)

    # Become present
    assert engine.update([me], 0.0).presence == PresenceState.PRESENT

    # Brief drop (e.g. picking up pen) -> AWAY_PENDING -> canceled on return
    a1 = engine.update([], 1.0)
    assert a1.presence == PresenceState.AWAY_PENDING
    a2 = engine.update([], 3.0)
    assert a2.presence == PresenceState.AWAY_PENDING
    assert a2.alert_pill_text is not None
    assert a2.event_lock_windows is False
    a3 = engine.update([me], 3.5)
    assert a3.presence == PresenceState.PRESENT
    assert a3.event_pause_media is False

    # Now actually walk away for coffee (>= 4.0s)
    engine.update([], 10.0)
    away = engine.update([], 14.1)
    assert away.presence == PresenceState.AWAY
    assert away.event_pause_media is True
    assert away.event_lock_windows is True

    # Subsequent away ticks do NOT re-fire pause/lock
    away2 = engine.update([], 16.0, workstation_locked=True)
    assert away2.event_pause_media is False
    assert away2.event_lock_windows is False

    # Distant passerby while away must NOT wake laptop
    passerby = _face(0.06, looking=True)
    assert engine.update([passerby], 18.0, workstation_locked=True).presence == PresenceState.AWAY
    assert engine.update([passerby], 19.0, workstation_locked=True).presence == PresenceState.AWAY

    # User sits back down (2 confirm frames) -> wakes display, waits for unlock to resume media
    w1 = engine.update([me], 20.0, workstation_locked=True)
    assert w1.presence == PresenceState.AWAY
    w2 = engine.update([me], 21.0, workstation_locked=True)
    assert w2.presence == PresenceState.PRESENT
    assert w2.event_wake_display is True
    assert w2.event_resume_media is False  # Still on Windows lock screen!

    # User enters PIN / Windows Hello -> desktop unlocks -> media resumes cleanly!
    w3 = engine.update([me], 23.0, workstation_locked=False)
    assert w3.event_resume_media is True
    assert w3.event_wake_display is False

    # Subsequent tick does not re-resume
    w4 = engine.update([me], 24.0, workstation_locked=False)
    assert w4.event_resume_media is False


def test_presence_soft_lock_mode() -> None:
    cfg = ShieldConfig(away_grace_seconds=2.0, lock_mode="soft_lock", wake_confirm_frames=1)
    engine = PrivacyShieldEngine(cfg)
    me = _face(0.24)
    engine.update([me], 0.0)
    engine.update([], 1.0)
    away = engine.update([], 3.1)
    assert away.presence == PresenceState.AWAY
    assert away.event_lock_windows is False
    assert away.soft_lock_active is True

    back = engine.update([me], 5.0)
    assert back.presence == PresenceState.PRESENT
    assert back.soft_lock_active is False
    assert back.event_wake_display is True


def test_external_manual_lock_transitions_cleanly() -> None:
    engine = PrivacyShieldEngine(ShieldConfig(away_grace_seconds=5.0))
    engine.update([_face(0.22)], 0.0)
    # User pressed Win+L and left
    act = engine.update([], 1.0, workstation_locked=True)
    assert act.presence == PresenceState.AWAY
    assert act.event_lock_windows is False


def test_posture_glow_and_calibration() -> None:
    cfg = ShieldConfig(
        posture_too_close_ratio=0.30,
        posture_trigger_seconds=10.0,
        posture_clear_seconds=2.0,
        blink_monitoring_enabled=False,
    )
    engine = PrivacyShieldEngine(cfg)
    close_face = _face(0.36)
    good_face = _face(0.22)

    assert engine.update([close_face], 0.0).edge_glow_intensity == 0.0
    assert engine.update([close_face], 9.0).edge_glow_intensity == 0.0

    # Crosses 10s trigger
    alert = engine.update([close_face], 10.5)
    assert alert.edge_glow_intensity > 0.4
    assert alert.edge_glow_reason == GlowReason.POSTURE
    assert alert.posture_too_close is True

    # Moves back at t=11.5 -> fades out over posture_clear_seconds (2.0s) and clears by t=13.6
    fading = engine.update([good_face], 11.5)
    assert 0.0 < fading.edge_glow_intensity < alert.edge_glow_intensity
    still_fading = engine.update([good_face], 13.0)
    assert 0.0 < still_fading.edge_glow_intensity < fading.edge_glow_intensity
    cleared = engine.update([good_face], 13.6)
    assert cleared.edge_glow_intensity == 0.0
    assert cleared.edge_glow_reason == GlowReason.NONE

    # Calibration sets threshold to 1.28x current ratio
    cal = engine.calibrate_posture_from_current()
    assert cal is not None
    assert abs(cal - round(0.22 * 1.28, 3)) < 1e-6


def test_blink_fatigue_glow_and_dark_room_suppression() -> None:
    cfg = ShieldConfig(
        posture_too_close_ratio=0.50,
        blink_monitoring_enabled=True,
        blink_alert_seconds=15.0,
    )
    engine = PrivacyShieldEngine(cfg)
    me = _face(0.22, looking=True)

    # Start reliable tracking at t=0
    a0 = engine.update([me], 0.0, blink_detected=False, blink_reliable=True)
    assert a0.edge_glow_intensity == 0.0

    # Brief single unreliable frame at t=8 does NOT erase stare timer
    engine.update([me], 8.0, blink_detected=False, blink_reliable=False)
    engine.update([me], 9.0, blink_detected=False, blink_reliable=True)

    # At t=16.0 without blink -> gentle blink fatigue edge glow activates
    a_warn = engine.update([me], 16.0, blink_detected=False, blink_reliable=True)
    assert a_warn.edge_glow_reason == GlowReason.BLINK
    assert a_warn.edge_glow_intensity > 0.35

    # Blink occurs -> clears immediately
    a_clear = engine.update([me], 16.5, blink_detected=True, blink_reliable=True)
    assert a_clear.edge_glow_intensity == 0.0
    assert a_clear.edge_glow_reason == GlowReason.NONE

    # Sustained dark room (>=3s unreliable) suppresses false blink warning
    engine.update([me], 20.0, blink_detected=False, blink_reliable=False)
    a_dark = engine.update([me], 24.0, blink_detected=False, blink_reliable=False)
    assert a_dark.edge_glow_intensity == 0.0


def test_demo_triggers_expire_cleanly() -> None:
    engine = PrivacyShieldEngine(ShieldConfig())
    engine.update([_face(0.20)], 0.0)
    engine.trigger_demo_peep(1.0, duration_s=3.0)
    engine.trigger_demo_glow(1.0, duration_s=3.0)

    active = engine.update([_face(0.20)], 2.0)
    assert active.peep_active is True
    assert active.edge_glow_intensity > 0.5

    after = engine.update([_face(0.20)], 4.5)
    assert after.peep_active is False
    assert after.edge_glow_intensity == 0.0


def test_manual_windows_unlock_transitions_away_to_present_without_redundant_wake() -> None:
    cfg = ShieldConfig(
        away_grace_seconds=2.0,
        pause_media_on_away=True,
        auto_resume_media_on_return=True,
        wake_confirm_frames=2,
    )
    engine = PrivacyShieldEngine(cfg)
    me = _face(0.22)
    engine.update([me], 0.0, workstation_locked=False)
    engine.update([], 1.0, workstation_locked=False)
    away = engine.update([], 3.5, workstation_locked=False)
    assert away.presence == PresenceState.AWAY
    assert away.event_pause_media is True
    assert away.event_lock_windows is True

    # Lock screen becomes active
    engine.update([], 4.0, workstation_locked=True)

    # User unlocks manually with keyboard/PIN before 2 face confirm frames arrive
    unlocked = engine.update([], 8.0, workstation_locked=False)
    assert unlocked.presence == PresenceState.PRESENT
    assert unlocked.event_wake_display is False
    assert unlocked.event_resume_media is True


def test_looking_away_at_keyboard_resets_blink_timer_after_grace() -> None:
    cfg = ShieldConfig(
        posture_too_close_ratio=0.50,
        blink_monitoring_enabled=True,
        blink_alert_seconds=12.0,
    )
    engine = PrivacyShieldEngine(cfg)
    looking = _face(0.22, looking=True)
    looking_down = _face(0.22, looking=False)

    engine.update([looking], 0.0, blink_detected=False, blink_reliable=True)
    # User looks down at keyboard for 5 seconds (>= 3s grace)
    engine.update([looking_down], 10.0, blink_detected=False, blink_reliable=False)
    engine.update([looking_down], 15.0, blink_detected=False, blink_reliable=False)

    # When user looks back at screen at t=16.0, stare timer restarts fresh (no instant false alert!)
    back = engine.update([looking], 16.0, blink_detected=False, blink_reliable=True)
    assert back.edge_glow_intensity == 0.0
    assert back.edge_glow_reason == GlowReason.NONE
