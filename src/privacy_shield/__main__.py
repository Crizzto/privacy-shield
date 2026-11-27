"""CLI entry point for Privacy Shield + Presencia Inteligente."""

from __future__ import annotations

import argparse
import logging
import sys
import threading
import time
from pathlib import Path

from . import __version__
from .config import DEFAULT_CONFIG_PATH, ShieldConfig
from .daemon import PrivacyShieldDaemon, acquire_single_instance_mutex
from .metrics import ResourceMonitor, enable_efficiency_mode
from .state_machine import GlowReason
from .win32_overlays import OverlayState
from .win32_system import enable_dpi_awareness, find_sensitive_windows
from .win32_tray import TrayStatus, Win32UIController


def _run_ui_self_test(config: ShieldConfig, seconds: float = 4.5) -> int:
    """Demonstrate the subtle warm edge glow + alert pill (+ blur if sensitive window open)."""
    enable_dpi_awareness()
    done = threading.Event()
    ui = Win32UIController(
        on_command=lambda _cmd: done.set(),
        tray_enabled=False,
        hotkey_enabled=False,
    )

    def _driver() -> None:
        if not ui.wait_ready(5.0):
            return
        sensitive = tuple(
            find_sensitive_windows(config.sensitive_keywords, blur_foreground_fallback=False)
        )
        # Phase 1: Warm edge glow (posture / eye strain)
        ui.post_state(
            OverlayState(
                edge_glow_intensity=0.80,
                edge_glow_reason=GlowReason.POSTURE,
                edge_glow_max_alpha=config.edge_glow_max_alpha,
                edge_glow_border_px=config.edge_glow_border_px,
                alert_pill_text="Prueba Privacy Shield: Aviso cálido de postura/fatiga",
            ),
            TrayStatus(),
        )
        if done.wait(seconds / 2.0):
            ui.request_quit()
            return
        # Phase 2: Anti-mirones alert pill + selective blur on any open sensitive window
        ui.post_state(
            OverlayState(
                blur_rects=sensitive,
                edge_glow_intensity=0.0,
                edge_glow_reason=GlowReason.NONE,
                alert_pill_text=(
                    f"Prueba Anti-Mirones: {len(sensitive)} ventana(s) sensible(s) protegida(s)"
                ),
            ),
            TrayStatus(),
        )
        done.wait(seconds / 2.0)
        ui.post_state(OverlayState(), TrayStatus())
        time.sleep(0.15)
        ui.request_quit()

    t = threading.Thread(target=_driver, daemon=True)
    t.start()
    ui.run_message_loop()
    t.join(timeout=2.0)
    return 0


def _run_benchmark(config: ShieldConfig, seconds: float) -> int:
    """Run real camera + YuNet + motion gate + blink detector for N seconds and report CPU/RAM."""
    # Disable destructive OS actions during benchmark (no screen lock or dimming!).
    config.lock_on_away = False
    config.pause_media_on_away = False
    config.dim_brightness_on_peep = False
    config.blur_sensitive_windows = False

    eco = enable_efficiency_mode() if config.enable_eco_qos else False
    mon = ResourceMonitor(eco_qos_active=eco)
    daemon = PrivacyShieldDaemon(config, headless=True)

    print(f"Privacy Shield v{__version__} — Benchmark en vivo ({seconds:.1f}s, EcoQoS={eco})...")
    mon.sample()
    t0 = time.monotonic()
    stats = daemon.run(duration_seconds=seconds)
    elapsed = max(0.01, time.monotonic() - t0)
    snap = mon.sample()

    skip_pct = (
        (100.0 * stats.yunet_skipped_by_motion / stats.total_face_ticks)
        if stats.total_face_ticks > 0
        else 0.0
    )
    print(f"Duración real       : {elapsed:.2f} s")
    print(f"Perfil activo       : {daemon.active_profile.name}")
    print(f"CPU promedio total  : {snap.cpu_percent:.2f} %")
    print(f"RAM Working Set     : {snap.rss_mb:.1f} MB (Privada: {snap.private_mb:.1f} MB)")
    print(
        f"Ciclos rostro       : {stats.total_face_ticks} "
        f"(YuNet={stats.yunet_runs}, omitidos por estática={stats.yunet_skipped_by_motion} [{skip_pct:.0f}%])"
    )
    print(
        f"Micro-muestras ojos : {stats.blink_micro_samples} "
        f"(parpadeos detectados={stats.blinks_detected})"
    )
    if stats.last_actions:
        a = stats.last_actions
        print(
            f"Último estado       : presencia={a.presence.value}, rostros={a.faces_total}, "
            f"mirando={a.faces_looking}, ratio_rostro={a.primary_face_ratio}"
        )
    return 0


def _ensure_console() -> None:
    """Give the windowed .exe / pythonw a real console for the enrollment wizard."""
    import os
    import sys

    if os.name != "nt":
        return
    import ctypes

    k32 = ctypes.windll.kernel32
    if sys.stdout is None or not k32.GetConsoleWindow():
        k32.AllocConsole()
        sys.stdout = open("CONOUT$", "w", encoding="utf-8", buffering=1)
        sys.stderr = sys.stdout
        sys.stdin = open("CONIN$", "r", encoding="utf-8")
    k32.SetConsoleOutputCP(65001)
    k32.SetConsoleTitleW("Privacy Shield — Registrar mi rostro")
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    except Exception:
        pass


def _run_enroll(config: ShieldConfig, *, append: bool) -> int:
    from .camera import LowPowerCamera
    from .identity import OwnerIdentifier, enroll_owner
    from .vision import YuNetFaceAnalyzer

    print("=== Registro de tu rostro (100% local, nada sale de tu PC) ===")
    print("Siéntate como siempre, solo tú frente a la cámara. Empieza en 2 s…")
    identifier = OwnerIdentifier(config.recognizer_model_path, config.owner_face_path)
    analyzer = YuNetFaceAnalyzer(
        config.model_path, input_size=(320, 240), score_threshold=config.min_face_confidence
    )
    camera = LowPowerCamera(
        camera_index=config.camera_index,
        width=config.capture_width,
        height=config.capture_height,
        fps=config.capture_fps,
    )
    import time

    time.sleep(2.0)
    try:
        n = enroll_owner(camera, analyzer, identifier, append=append)
    finally:
        camera.close()
    if not identifier.enrolled or n < 5:
        print(f"✗ Solo capturé {n} muestras. Revisa la luz y que solo se vea tu cara.")
        return 1
    print(f"✓ Listo: {n} muestras guardadas en {identifier.gallery_path}")
    print("  Reinicia Privacy Shield para que use tu rostro.")
    return 0


def _setup_logging(verbose: bool) -> None:
    """Console logging when there is a console; otherwise a tiny rotating log file."""
    import sys
    from logging.handlers import RotatingFileHandler

    from .config import USER_DIR

    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    level = logging.DEBUG if verbose else logging.INFO
    if sys.stderr is not None:
        logging.basicConfig(level=level, format=fmt, datefmt="%H:%M:%S")
        return
    try:
        USER_DIR.mkdir(parents=True, exist_ok=True)
        handler: logging.Handler = RotatingFileHandler(
            USER_DIR / "privacy_shield.log", maxBytes=256_000, backupCount=1, encoding="utf-8"
        )
    except OSError:
        handler = logging.NullHandler()
    handler.setFormatter(logging.Formatter(fmt, datefmt="%Y-%m-%d %H:%M:%S"))
    logging.basicConfig(level=level, handlers=[handler])

    def _hook(exc_type, exc, tb) -> None:
        logging.getLogger("privacy_shield").critical("Error fatal", exc_info=(exc_type, exc, tb))

    sys.excepthook = _hook


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="privacy-shield",
        description="Privacy Shield + Presencia Inteligente (100% offline, ultra bajo consumo)",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Ruta a config.json")
    parser.add_argument(
        "--power",
        choices=["auto", "balanced", "eco", "ultra_eco"],
        default=None,
        help="Sobrescribir perfil de consumo",
    )
    parser.add_argument(
        "--lock-mode",
        choices=["windows_lock", "soft_lock"],
        default=None,
        help="Modo de bloqueo al ausentarse",
    )
    parser.add_argument("--headless", action="store_true", help="Ejecutar sin bandeja ni overlays")
    parser.add_argument("--test-ui", action="store_true", help="Prueba visual rápida de overlays (4.5s)")
    parser.add_argument(
        "--benchmark",
        type=float,
        default=None,
        metavar="SEGUNDOS",
        help="Medir consumo real de CPU y RAM durante N segundos y salir",
    )
    parser.add_argument(
        "--enroll", action="store_true", help="Registrar TU rostro (reemplaza el registro anterior)"
    )
    parser.add_argument(
        "--enroll-add",
        action="store_true",
        help="Agregar más muestras de tu rostro (otra luz, lentes, etc.)",
    )
    parser.add_argument("--wait-exit", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--verbose", action="store_true", help="Mostrar logs detallados")
    args = parser.parse_args(argv)

    _setup_logging(args.verbose)

    cfg = ShieldConfig.load(args.config)
    if args.power:
        cfg.power_mode = args.power
    if args.lock_mode:
        cfg.lock_mode = args.lock_mode
    cfg.validated()

    if args.enroll or args.enroll_add:
        _ensure_console()
        rc = _run_enroll(cfg, append=args.enroll_add)
        if args.wait_exit:
            try:
                input("\nPresiona Enter para cerrar…")
            except (EOFError, OSError, RuntimeError):
                pass
        return rc

    if args.test_ui:
        return _run_ui_self_test(cfg)

    if args.benchmark is not None:
        return _run_benchmark(cfg, max(2.0, args.benchmark))

    mutex = acquire_single_instance_mutex()
    if mutex is None:
        logging.getLogger(__name__).warning(
            "Privacy Shield ya está en ejecución (instancia única). Saliendo."
        )
        return 0

    daemon = PrivacyShieldDaemon(cfg, config_path=args.config, headless=args.headless)
    daemon.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
