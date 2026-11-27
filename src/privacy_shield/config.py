"""Configuration schema, validation, power profiles, and persistence."""

from __future__ import annotations

import json
import logging
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

IS_FROZEN = bool(getattr(sys, "frozen", False))
if IS_FROZEN:
    # Packaged .exe: read-only models ship inside the bundle; user config/face data live in
    # %APPDATA%\PrivacyShield so they survive reinstalls and never need admin rights.
    PROJECT_ROOT = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    USER_DIR = Path(os.environ.get("APPDATA") or Path.home()) / "PrivacyShield"
else:
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    USER_DIR = PROJECT_ROOT
DEFAULT_CONFIG_PATH = USER_DIR / "config.json"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "face_detection_yunet_2023mar.onnx"
DEFAULT_RECOGNIZER_PATH = PROJECT_ROOT / "models" / "face_recognition_sface_2021dec_int8.onnx"
DEFAULT_OWNER_FACE_PATH = USER_DIR / "data" / "owner_face.npy"


DEFAULT_SENSITIVE_KEYWORDS: list[str] = [
    # Bancos / Finanzas
    "banco",
    "bank",
    "bbva",
    "santander",
    "banorte",
    "citibanamex",
    "banamex",
    "hsbc",
    "scotiabank",
    "inbursa",
    "banregio",
    "banco azteca",
    "hey banco",
    "nubank",
    "cuenta nu",
    "nu méxico",
    "nu bank",
    "nu.com.mx",
    "mercado pago",
    "mercadopago",
    "paypal",
    "stripe",
    "revolut",
    "wise",
    "binance",
    "bitso",
    "wallet",
    # Chats / Correo
    "whatsapp",
    "telegram",
    "discord",
    "slack",
    "signal",
    "messenger",
    "gmail",
    "outlook",
    "proton mail",
    "protonmail",
    "microsoft teams",
    # Código privado / Gestores de contraseñas / Navegación privada
    "visual studio code",
    "code.exe",
    "pycharm",
    "intellij",
    "cursor.exe",
    "keepass",
    "1password",
    "bitwarden",
    "incognito",
    "incógnito",
    "inprivate",
]


@dataclass(frozen=True)
class PowerProfileSpec:
    """Sampling rates and resource limits for a power profile."""

    name: str
    face_interval_s: float
    away_interval_s: float
    blink_sample_interval_s: float
    enable_blink_sampling: bool
    motion_skip_max: int
    detect_width: int
    detect_height: int


POWER_PROFILES: dict[str, PowerProfileSpec] = {
    "balanced": PowerProfileSpec(
        name="balanced",
        face_interval_s=0.65,          # ~1.5 Hz full face check
        away_interval_s=1.20,          # ~0.8 Hz while away/locked
        blink_sample_interval_s=0.13,  # ~7.7 Hz lightweight eye-ROI only (catches ~130ms blinks)
        enable_blink_sampling=True,
        motion_skip_max=3,             # Skip up to 3 YuNet runs on static scene
        detect_width=240,
        detect_height=180,
    ),
    "eco": PowerProfileSpec(
        name="eco",
        face_interval_s=0.95,          # ~1.05 Hz full face check
        away_interval_s=1.80,          # ~0.55 Hz while away/locked
        blink_sample_interval_s=0.15,  # ~6.7 Hz lightweight eye-ROI only
        enable_blink_sampling=True,
        motion_skip_max=4,
        detect_width=240,
        detect_height=180,
    ),
    "ultra_eco": PowerProfileSpec(
        name="ultra_eco",
        face_interval_s=1.50,          # ~0.67 Hz full face check
        away_interval_s=2.50,          # ~0.40 Hz while away/locked
        blink_sample_interval_s=0.50,
        enable_blink_sampling=False,   # Save maximum battery under low power
        motion_skip_max=5,
        detect_width=200,
        detect_height=150,
    ),
}


@dataclass
class ShieldConfig:
    """All runtime settings for Privacy Shield."""

    # --- Camera & Vision ---
    camera_index: int = 0
    capture_width: int = 320
    capture_height: int = 240
    capture_fps: int = 15
    model_path: str = str(DEFAULT_MODEL_PATH)
    min_face_confidence: float = 0.72
    max_looking_yaw_ratio: float = 0.55
    min_onlooker_face_ratio: float = 0.055
    motion_threshold: float = 2.2

    # --- Resource / Power management ---
    power_mode: str = "auto"  # "auto" | "balanced" | "eco" | "ultra_eco"
    enable_eco_qos: bool = True
    low_battery_threshold_pct: int = 20

    # --- Feature 1: Anti-Mirones ---
    anti_peep_enabled: bool = True
    anti_peep_trigger_frames: int = 2
    anti_peep_clear_seconds: float = 2.5
    blur_sensitive_windows: bool = True
    blur_foreground_fallback: bool = False
    dim_brightness_on_peep: bool = True
    dim_brightness_level: int = 22  # 0..100
    show_peep_alert_pill: bool = True
    sensitive_keywords: list[str] = field(
        default_factory=lambda: list(DEFAULT_SENSITIVE_KEYWORDS)
    )

    # --- Feature 1b: Reconocimiento del dueño (SFace) ---
    identity_enabled: bool = True
    recognizer_model_path: str = str(DEFAULT_RECOGNIZER_PATH)
    owner_face_path: str = str(DEFAULT_OWNER_FACE_PATH)
    owner_match_threshold: float = 0.40  # cosine >= esto => eres tú
    stranger_threshold: float = 0.28  # cosine < esto => desconocido (entre ambos = dudoso)
    identity_recheck_seconds: float = 2.0
    intruder_lock_enabled: bool = True  # desconocido frente a la PC sin ti => bloquear ya
    intruder_trigger_frames: int = 2
    lock_on_onlooker: bool = False  # desconocido detrás de ti => además de difuminar, bloquear

    # --- Feature 2: Presencia Real ---
    presence_enabled: bool = True
    away_grace_seconds: float = 5.0
    pause_media_on_away: bool = True
    auto_resume_media_on_return: bool = False
    lock_on_away: bool = True
    lock_mode: str = "windows_lock"  # "windows_lock" | "soft_lock"
    wake_display_on_return: bool = True
    wake_confirm_frames: int = 2
    wake_min_face_ratio: float = 0.09  # Prevents distant passerby from waking PC

    # --- Feature 3: Postura & Fatiga Visual ---
    wellness_enabled: bool = True
    posture_too_close_ratio: float = 0.36  # Face width / frame width threshold
    posture_trigger_seconds: float = 15.0
    posture_clear_seconds: float = 3.0
    blink_monitoring_enabled: bool = True
    blink_drop_ratio: float = 0.78
    blink_alert_seconds: float = 20.0  # Warn if no blink detected for N seconds
    edge_glow_max_alpha: int = 135  # 0..255 subtle warm border
    edge_glow_border_px: int = 60

    # --- UI / Controls ---
    tray_enabled: bool = True
    hotkey_pause_enabled: bool = True  # Ctrl+Alt+Shift+P

    def validated(self) -> "ShieldConfig":
        """Clamp out-of-range values so corrupted configs never crash or spin CPU."""
        self.camera_index = max(0, int(self.camera_index))
        self.capture_width = max(160, min(1280, int(self.capture_width)))
        self.capture_height = max(120, min(720, int(self.capture_height)))
        self.capture_fps = max(5, min(30, int(self.capture_fps)))
        self.min_face_confidence = max(0.25, min(0.98, float(self.min_face_confidence)))
        self.max_looking_yaw_ratio = max(0.15, min(1.2, float(self.max_looking_yaw_ratio)))
        self.min_onlooker_face_ratio = max(0.02, min(0.40, float(self.min_onlooker_face_ratio)))
        self.motion_threshold = max(0.1, min(30.0, float(self.motion_threshold)))

        if self.power_mode not in ("auto", "balanced", "eco", "ultra_eco"):
            self.power_mode = "auto"
        self.low_battery_threshold_pct = max(5, min(50, int(self.low_battery_threshold_pct)))

        self.anti_peep_trigger_frames = max(1, min(15, int(self.anti_peep_trigger_frames)))
        self.anti_peep_clear_seconds = max(0.5, min(30.0, float(self.anti_peep_clear_seconds)))
        self.dim_brightness_level = max(0, min(100, int(self.dim_brightness_level)))

        self.owner_match_threshold = max(0.20, min(0.90, float(self.owner_match_threshold)))
        self.stranger_threshold = max(0.0, min(self.owner_match_threshold, float(self.stranger_threshold)))
        self.identity_recheck_seconds = max(0.3, min(30.0, float(self.identity_recheck_seconds)))
        self.intruder_trigger_frames = max(1, min(10, int(self.intruder_trigger_frames)))
        if not self.recognizer_model_path or not Path(self.recognizer_model_path).is_file():
            self.recognizer_model_path = str(DEFAULT_RECOGNIZER_PATH)
        if not self.owner_face_path:
            self.owner_face_path = str(DEFAULT_OWNER_FACE_PATH)

        self.away_grace_seconds = max(1.0, min(300.0, float(self.away_grace_seconds)))
        if self.lock_mode not in ("windows_lock", "soft_lock"):
            self.lock_mode = "windows_lock"
        self.wake_confirm_frames = max(1, min(10, int(self.wake_confirm_frames)))
        self.wake_min_face_ratio = max(0.03, min(0.50, float(self.wake_min_face_ratio)))

        self.posture_too_close_ratio = max(0.12, min(0.80, float(self.posture_too_close_ratio)))
        self.posture_trigger_seconds = max(2.0, min(300.0, float(self.posture_trigger_seconds)))
        self.posture_clear_seconds = max(0.5, min(30.0, float(self.posture_clear_seconds)))
        self.blink_drop_ratio = max(0.45, min(0.95, float(self.blink_drop_ratio)))
        self.blink_alert_seconds = max(5.0, min(120.0, float(self.blink_alert_seconds)))
        self.edge_glow_max_alpha = max(20, min(220, int(self.edge_glow_max_alpha)))
        self.edge_glow_border_px = max(16, min(200, int(self.edge_glow_border_px)))

        if not isinstance(self.sensitive_keywords, list):
            self.sensitive_keywords = list(DEFAULT_SENSITIVE_KEYWORDS)
        else:
            self.sensitive_keywords = [
                str(k).strip() for k in self.sensitive_keywords if str(k).strip()
            ]
        # Portable fallback if project folder was moved and configured model_path is stale.
        if (not self.model_path or not Path(self.model_path).is_file()) and DEFAULT_MODEL_PATH.is_file():
            self.model_path = str(DEFAULT_MODEL_PATH)
        return self

    def resolve_power_profile(
        self,
        *,
        on_ac: bool | None,
        battery_pct: int | None,
        battery_saver: bool = False,
    ) -> PowerProfileSpec:
        """Select the active resource profile given current power telemetry."""
        if self.power_mode in POWER_PROFILES:
            return POWER_PROFILES[self.power_mode]

        # Auto mode
        if battery_saver:
            return POWER_PROFILES["ultra_eco"]
        if on_ac is False:
            if battery_pct is not None and battery_pct <= self.low_battery_threshold_pct:
                return POWER_PROFILES["ultra_eco"]
            return POWER_PROFILES["eco"]
        return POWER_PROFILES["balanced"]

    def save(self, path: Path | str = DEFAULT_CONFIG_PATH) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(asdict(self), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        tmp.replace(target)

    @classmethod
    def load(cls, path: Path | str = DEFAULT_CONFIG_PATH) -> "ShieldConfig":
        target = Path(path)
        if not target.exists():
            cfg = cls().validated()
            try:
                cfg.save(target)
            except OSError as exc:
                log.warning("Could not write default config to %s: %s", target, exc)
            return cfg

        try:
            raw: dict[str, Any] = json.loads(target.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError("Root JSON value must be an object")
        except Exception as exc:
            log.warning("Invalid config %s (%s); falling back to defaults", target, exc)
            return cls().validated()

        valid_fields = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in raw.items() if k in valid_fields}
        try:
            return cls(**filtered).validated()
        except Exception as exc:
            log.warning("Config field coercion failed (%s); using defaults", exc)
            return cls().validated()
