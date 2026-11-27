from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from privacy_shield.config import DEFAULT_RECOGNIZER_PATH, ShieldConfig
from privacy_shield.identity import OWNER, STRANGER, UNCERTAIN, OwnerIdentifier, classify_similarity
from privacy_shield.state_machine import PresenceState, PrivacyShieldEngine
from privacy_shield.vision import FaceObservation


def _face(ratio: float = 0.22, looking: bool = True, x: float = 60.0, identity: str | None = None) -> FaceObservation:
    w = ratio * 240.0
    return FaceObservation(
        x=x, y=30, w=w, h=w * 1.3, score=0.92,
        right_eye=(x + 20, 55), left_eye=(x + 48, 55), nose=(x + 34, 70),
        right_mouth=(x + 23, 86), left_mouth=(x + 45, 86),
        frame_w=240, frame_h=180, face_width_ratio=ratio,
        eye_dist_px=28.0, yaw_ratio=0.04 if looking else 0.9,
        looking_at_screen=looking, identity=identity,
    )


def test_classify_similarity_bands() -> None:
    assert classify_similarity(0.55, 0.40, 0.28) == OWNER
    assert classify_similarity(0.33, 0.40, 0.28) == UNCERTAIN
    assert classify_similarity(0.10, 0.40, 0.28) == STRANGER


def test_stranger_alone_locks_immediately_without_grace() -> None:
    eng = PrivacyShieldEngine(ShieldConfig(away_grace_seconds=30.0, intruder_trigger_frames=2))
    eng.update([_face(identity=OWNER)], 0.0)
    a1 = eng.update([_face(identity=STRANGER)], 1.0)
    assert a1.event_lock_windows is False and a1.alert_pill_text
    a2 = eng.update([_face(identity=STRANGER)], 2.0)
    assert a2.event_lock_windows is True
    assert a2.presence == PresenceState.AWAY
    # Does not re-fire while the same intruder episode continues.
    a3 = eng.update([_face(identity=STRANGER)], 3.0)
    assert a3.event_lock_windows is False


def test_stranger_cannot_wake_but_owner_can() -> None:
    eng = PrivacyShieldEngine(ShieldConfig(wake_confirm_frames=2, intruder_lock_enabled=False))
    eng.update([], 0.0, workstation_locked=True)
    for t in (1.0, 2.0, 3.0):
        a = eng.update([_face(identity=STRANGER)], t, workstation_locked=True)
        assert a.event_wake_display is False
    eng.update([_face(identity=OWNER)], 4.0, workstation_locked=True)
    a = eng.update([_face(identity=OWNER)], 5.0, workstation_locked=True)
    assert a.event_wake_display is True


def test_stranger_behind_owner_blurs_even_if_bigger() -> None:
    eng = PrivacyShieldEngine(ShieldConfig(anti_peep_trigger_frames=2))
    me = _face(0.15, identity=OWNER)
    other = _face(0.30, x=150.0, identity=STRANGER)
    eng.update([me], 0.0)
    eng.update([me, other], 1.0)
    a = eng.update([me, other], 2.0)
    assert a.peep_active and a.blur_sensitive
    assert a.event_lock_windows is False
    assert a.presence == PresenceState.PRESENT


def test_lock_on_onlooker_option() -> None:
    eng = PrivacyShieldEngine(ShieldConfig(anti_peep_trigger_frames=1, lock_on_onlooker=True))
    me = _face(identity=OWNER)
    a = eng.update([me, _face(0.12, x=150.0, identity=STRANGER)], 0.0)
    assert a.event_lock_windows is True


def test_uncertain_face_keeps_presence_but_no_intruder_lock() -> None:
    eng = PrivacyShieldEngine(ShieldConfig(away_grace_seconds=2.0))
    eng.update([_face(identity=OWNER)], 0.0)
    for t in (1.0, 2.0, 4.0, 6.0):
        a = eng.update([_face(identity=UNCERTAIN)], t)
        assert a.event_lock_windows is False
        assert a.presence == PresenceState.PRESENT


def test_identifier_tracks_and_sticky_owner(tmp_path: Path) -> None:
    ident = OwnerIdentifier(DEFAULT_RECOGNIZER_PATH, tmp_path / "owner.npy", recheck_s=5.0)
    assert not ident.enrolled
    frame = np.random.default_rng(0).integers(0, 255, (240, 320, 3), dtype=np.uint8)
    f = _face()
    assert ident.label(frame, [f], 0.0) == [f]  # not enrolled => passthrough

    emb = ident.embed(frame, f)
    assert emb is not None and emb.shape == (128,)
    np.save(tmp_path / "owner.npy", emb[None, :])
    ident.reload_gallery()
    out = ident.label(frame, [f], 0.0)
    assert out[0].identity == OWNER
    # Cached via IoU tracking within recheck window, even if the frame changes.
    out2 = ident.label(np.zeros_like(frame), [replace(f, x=f.x + 2)], 1.0)
    assert out2[0].identity == OWNER
