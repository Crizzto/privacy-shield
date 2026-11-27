from __future__ import annotations

import json
from pathlib import Path

from privacy_shield.config import ShieldConfig


def test_load_creates_default_config(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    assert not cfg_path.exists()
    cfg = ShieldConfig.load(cfg_path)
    assert cfg_path.exists()
    assert cfg.power_mode == "auto"
    assert cfg.anti_peep_enabled is True
    assert len(cfg.sensitive_keywords) > 10


def test_save_and_reload_roundtrip(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    cfg = ShieldConfig(
        power_mode="eco",
        dim_brightness_level=15,
        away_grace_seconds=8.5,
        lock_mode="soft_lock",
        sensitive_keywords=["BBVA", "WhatsApp"],
    )
    cfg.save(cfg_path)
    loaded = ShieldConfig.load(cfg_path)
    assert loaded.power_mode == "eco"
    assert loaded.dim_brightness_level == 15
    assert loaded.away_grace_seconds == 8.5
    assert loaded.lock_mode == "soft_lock"
    assert loaded.sensitive_keywords == ["BBVA", "WhatsApp"]


def test_corrupted_json_falls_back_to_defaults(tmp_path: Path) -> None:
    cfg_path = tmp_path / "broken.json"
    cfg_path.write_text("{not valid json!!!", encoding="utf-8")
    cfg = ShieldConfig.load(cfg_path)
    assert cfg.power_mode == "auto"
    assert cfg.capture_width == 320


def test_non_object_json_falls_back_to_defaults(tmp_path: Path) -> None:
    cfg_path = tmp_path / "list.json"
    cfg_path.write_text("[1, 2, 3]", encoding="utf-8")
    cfg = ShieldConfig.load(cfg_path)
    assert cfg.anti_peep_enabled is True


def test_unknown_keys_ignored_and_bounds_clamped(tmp_path: Path) -> None:
    cfg_path = tmp_path / "clamped.json"
    cfg_path.write_text(
        json.dumps(
            {
                "unknown_future_key": 123,
                "power_mode": "turbo_invalid",
                "lock_mode": "invalid_lock",
                "dim_brightness_level": 999,
                "away_grace_seconds": 0.01,
                "capture_fps": 240,
                "edge_glow_max_alpha": 500,
                "sensitive_keywords": ["  ", "Banco", ""],
            }
        ),
        encoding="utf-8",
    )
    cfg = ShieldConfig.load(cfg_path)
    assert cfg.power_mode == "auto"
    assert cfg.lock_mode == "windows_lock"
    assert cfg.dim_brightness_level == 100
    assert cfg.away_grace_seconds == 1.0
    assert cfg.capture_fps == 30
    assert cfg.edge_glow_max_alpha == 220
    assert cfg.sensitive_keywords == ["Banco"]


def test_resolve_power_profile_auto_and_overrides() -> None:
    cfg = ShieldConfig(power_mode="auto", low_battery_threshold_pct=20)
    assert cfg.resolve_power_profile(on_ac=True, battery_pct=100, battery_saver=False).name == "balanced"
    assert cfg.resolve_power_profile(on_ac=False, battery_pct=75, battery_saver=False).name == "eco"
    assert cfg.resolve_power_profile(on_ac=False, battery_pct=18, battery_saver=False).name == "ultra_eco"
    assert cfg.resolve_power_profile(on_ac=True, battery_pct=90, battery_saver=True).name == "ultra_eco"

    cfg.power_mode = "ultra_eco"
    assert cfg.resolve_power_profile(on_ac=True, battery_pct=100, battery_saver=False).name == "ultra_eco"
    cfg.power_mode = "balanced"
    assert cfg.resolve_power_profile(on_ac=False, battery_pct=10, battery_saver=True).name == "balanced"


def test_default_keywords_avoid_false_positives_on_common_spanish_english_titles() -> None:
    from privacy_shield.config import DEFAULT_SENSITIVE_KEYWORDS
    from privacy_shield.win32_system import match_sensitive_window

    cfg = ShieldConfig().validated()
    assert "nu" not in [k.lower() for k in cfg.sensitive_keywords]
    assert len(DEFAULT_SENSITIVE_KEYWORDS) > 20

    # Common Spanish/English windows that MUST NOT match as sensitive!
    for title, proc in (
        ("Nueva pestaña - Google Chrome", "chrome.exe"),
        ("Nuevo documento de texto - Bloc de notas", "notepad.exe"),
        ("Menú Inicio", "StartMenuExperienceHost.exe"),
        ("Linux Manual - Firefox", "firefox.exe"),
        ("YouTube - Música 10 minutos", "chrome.exe"),
        ("Continue Setup", "installer.exe"),
    ):
        assert match_sensitive_window(title, proc, cfg.sensitive_keywords) is False, title

    # Genuine sensitive windows MUST match
    for title, proc in (
        ("BBVA México - Google Chrome", "chrome.exe"),
        ("Cuenta Nu - Estado de cuenta", "chrome.exe"),
        ("Nubank Web", "msedge.exe"),
        ("MercadoPago - Inicio", "chrome.exe"),
        ("WhatsApp", "ApplicationFrameHost.exe"),
        ("main.py - privacy-shield", "Code.exe"),
        ("Ventana de Incógnito - Chrome", "chrome.exe"),
    ):
        assert match_sensitive_window(title, proc, cfg.sensitive_keywords) is True, title


def test_stale_model_path_falls_back_to_bundled_model(tmp_path: Path) -> None:
    from privacy_shield.config import DEFAULT_MODEL_PATH

    cfg_path = tmp_path / "moved.json"
    cfg_path.write_text(
        json.dumps({"model_path": r"C:\nonexistent\moved\face_detection_yunet_2023mar.onnx"}),
        encoding="utf-8",
    )
    cfg = ShieldConfig.load(cfg_path)
    assert Path(cfg.model_path) == DEFAULT_MODEL_PATH
