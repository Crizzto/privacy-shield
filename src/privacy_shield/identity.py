"""Offline owner face recognition (OpenCV SFace) with IoU tracking cache.

SFace only runs on faces YuNet already found, and each tracked face is re-verified at most
every ``recheck_s`` seconds, so the steady-state cost is ~12 ms every couple of seconds.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from .vision import FaceObservation

log = logging.getLogger(__name__)

OWNER = "owner"
STRANGER = "stranger"
UNCERTAIN = "uncertain"

# Faces whose eyes are closer than this (in camera pixels) are too small to recognize reliably.
MIN_RECOGNIZABLE_EYE_DIST_PX = 16.0


def face_to_row(face: FaceObservation, frame_w: int, frame_h: int) -> np.ndarray:
    """Rebuild a YuNet-style row (box + 5 landmarks) scaled to the full camera frame."""
    sx = frame_w / float(face.frame_w)
    sy = frame_h / float(face.frame_h)
    pts = (face.right_eye, face.left_eye, face.nose, face.right_mouth, face.left_mouth)
    row = [face.x * sx, face.y * sy, face.w * sx, face.h * sy]
    for px, py in pts:
        row.extend((px * sx, py * sy))
    row.append(face.score)
    return np.asarray(row, dtype=np.float32).reshape(1, 15)


def _iou(a: FaceObservation, b: FaceObservation) -> float:
    ax2, ay2 = a.x + a.w, a.y + a.h
    bx2, by2 = b.x + b.w, b.y + b.h
    iw = max(0.0, min(ax2, bx2) - max(a.x, b.x))
    ih = max(0.0, min(ay2, by2) - max(a.y, b.y))
    inter = iw * ih
    union = a.w * a.h + b.w * b.h - inter
    return inter / union if union > 0 else 0.0


def classify_similarity(sim: float, owner_thr: float, stranger_thr: float) -> str:
    if sim >= owner_thr:
        return OWNER
    if sim < stranger_thr:
        return STRANGER
    return UNCERTAIN


@dataclass
class _Track:
    face: FaceObservation
    label: str
    checked_at: float
    owner_hits: int = 0


class OwnerIdentifier:
    """Labels each detected face as owner / stranger / uncertain against an enrolled gallery."""

    def __init__(
        self,
        model_path: str | Path,
        gallery_path: str | Path,
        *,
        owner_threshold: float = 0.40,
        stranger_threshold: float = 0.28,
        recheck_s: float = 2.0,
    ) -> None:
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"SFace model file not found: {path}")
        self._recognizer = cv2.FaceRecognizerSF.create(str(path), "")
        self.gallery_path = Path(gallery_path)
        self.owner_threshold = float(owner_threshold)
        self.stranger_threshold = float(stranger_threshold)
        self.recheck_s = float(recheck_s)
        self._gallery: np.ndarray | None = None
        self._tracks: list[_Track] = []
        self.reload_gallery()

    # ------------------------------------------------------------------ gallery
    @property
    def enrolled(self) -> bool:
        return self._gallery is not None and len(self._gallery) > 0

    def reload_gallery(self) -> None:
        self._tracks = []
        if not self.gallery_path.is_file():
            self._gallery = None
            return
        try:
            g = np.load(self.gallery_path).astype(np.float32)
            g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-9
            self._gallery = g
        except Exception as exc:  # corrupted file
            log.warning("Could not load owner face gallery %s: %s", self.gallery_path, exc)
            self._gallery = None

    def embed(self, frame_bgr: np.ndarray, face: FaceObservation) -> np.ndarray | None:
        fh, fw = frame_bgr.shape[:2]
        eye_dist = face.eye_dist_px * fw / float(face.frame_w)
        if eye_dist < MIN_RECOGNIZABLE_EYE_DIST_PX:
            return None
        aligned = self._recognizer.alignCrop(frame_bgr, face_to_row(face, fw, fh))
        feat = self._recognizer.feature(aligned).reshape(-1).astype(np.float32)
        n = float(np.linalg.norm(feat))
        return feat / n if n > 0 else None

    def similarity(self, emb: np.ndarray) -> float:
        """Mean of the top-3 cosine similarities against the gallery (robust to pose)."""
        assert self._gallery is not None
        sims = self._gallery @ emb
        k = min(3, len(sims))
        return float(np.mean(np.sort(sims)[-k:]))

    # ------------------------------------------------------------------ runtime
    def label(
        self, frame_bgr: np.ndarray, faces: list[FaceObservation], now_s: float | None = None
    ) -> list[FaceObservation]:
        """Return faces with ``identity`` set, ordered owner-first then by size."""
        if not self.enrolled or not faces:
            self._tracks = [] if not faces else self._tracks
            return faces
        now_s = time.monotonic() if now_s is None else now_s

        new_tracks: list[_Track] = []
        used: set[int] = set()
        labeled: list[FaceObservation] = []
        for face in faces:
            best_i, best_iou = -1, 0.35
            for i, tr in enumerate(self._tracks):
                if i in used:
                    continue
                v = _iou(face, tr.face)
                if v > best_iou:
                    best_i, best_iou = i, v
            prev = self._tracks[best_i] if best_i >= 0 else None
            if best_i >= 0:
                used.add(best_i)

            if (
                prev is not None
                and prev.label != UNCERTAIN
                and (now_s - prev.checked_at) < self.recheck_s
            ):
                lbl, checked_at, hits = prev.label, prev.checked_at, prev.owner_hits
            else:
                emb = self.embed(frame_bgr, face)
                lbl = UNCERTAIN
                if emb is not None:
                    lbl = classify_similarity(
                        self.similarity(emb), self.owner_threshold, self.stranger_threshold
                    )
                hits = prev.owner_hits if prev is not None else 0
                # Sticky owner: a confirmed owner track that dips to "uncertain" (bad angle,
                # motion blur) keeps the owner label instead of flapping.
                if lbl == OWNER:
                    hits = min(hits + 1, 5)
                elif lbl == UNCERTAIN and hits > 0:
                    lbl, hits = OWNER, hits - 1
                else:
                    hits = 0
                checked_at = now_s
            out = replace(face, identity=lbl)
            labeled.append(out)
            new_tracks.append(_Track(out, lbl, checked_at, hits))

        self._tracks = new_tracks
        rank = {OWNER: 0, UNCERTAIN: 1, STRANGER: 1}
        labeled.sort(key=lambda f: (rank[f.identity or UNCERTAIN], -(f.w * f.h)))
        return labeled


def enroll_owner(
    camera,
    analyzer,
    identifier: OwnerIdentifier,
    *,
    samples: int = 20,
    timeout_s: float = 40.0,
    append: bool = False,
    printer=print,
) -> int:
    """Capture ``samples`` embeddings of the single visible face and save them as the gallery."""
    collected: list[np.ndarray] = []
    if append and identifier.gallery_path.is_file():
        collected.extend(np.load(identifier.gallery_path).astype(np.float32))
    start_n = len(collected)
    deadline = time.monotonic() + timeout_s
    last_take = 0.0
    last_msg = ""
    tips = [
        "Mira de frente a la pantalla",
        "Gira un poco la cabeza a la izquierda",
        "Gira un poco la cabeza a la derecha",
        "Inclina un poco la cabeza hacia abajo",
        "Vuelve al frente y acércate/aléjate un poco",
    ]
    while len(collected) - start_n < samples and time.monotonic() < deadline:
        ok, frame = camera.read()
        if not ok or frame is None:
            time.sleep(0.1)
            continue
        faces = analyzer.detect(frame)
        if len(faces) != 1:
            msg = "Necesito ver SOLO tu cara (1 rostro)" if faces else "No veo ningún rostro"
            if msg != last_msg:
                printer(f"  … {msg}")
                last_msg = msg
            time.sleep(0.15)
            continue
        now = time.monotonic()
        if now - last_take < 0.35:
            continue
        emb = identifier.embed(frame, faces[0])
        if emb is None:
            if last_msg != "far":
                printer("  … Acércate un poco a la cámara")
                last_msg = "far"
            continue
        collected.append(emb)
        last_take = now
        n = len(collected) - start_n
        tip = tips[min(len(tips) - 1, (n * len(tips)) // samples)]
        if tip != last_msg:
            printer(f"  → {tip}")
            last_msg = tip
        printer(f"    muestra {n}/{samples}")

    taken = len(collected) - start_n
    if taken < max(5, samples // 2):
        return taken
    identifier.gallery_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(identifier.gallery_path, np.stack(collected).astype(np.float32))
    identifier.reload_gallery()
    return taken
