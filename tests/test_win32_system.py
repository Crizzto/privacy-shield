from __future__ import annotations

import os

import numpy as np

from privacy_shield.win32_overlays import (
    build_edge_strip_masks,
    build_edge_vignette_alpha,
    fill_premultiplied_bgra,
)
from privacy_shield.win32_system import (
    BrightnessManager,
    WindowsBrightnessBackend,
    enable_dpi_awareness,
    find_sensitive_windows,
    is_rect_mostly_covered,
    match_sensitive_window,
)


class _FakeBrightnessBackend:
    def __init__(self, initial: int | None = 80, fail_set: bool = False) -> None:
        self.level = initial
        self.fail_set = fail_set
        self.set_calls: list[int] = []

    def get_level(self) -> int | None:
        return self.level

    def set_level(self, level: int) -> bool:
        if self.fail_set:
            return False
        self.level = level
        self.set_calls.append(level)
        return True


def test_match_sensitive_window() -> None:
    kws = ["BBVA", "WhatsApp", "code.exe", "incognito"]
    assert match_sensitive_window("BBVA México - Google Chrome", "chrome.exe", kws) is True
    assert match_sensitive_window("Mi Chat - WhatsApp", "WhatsApp.exe", kws) is True
    assert match_sensitive_window("secret.py - Workspace", "Code.exe", kws) is True
    assert match_sensitive_window("YouTube - Google Chrome", "chrome.exe", kws) is False
    assert match_sensitive_window("Anything", "app.exe", []) is False


def test_is_rect_mostly_covered() -> None:
    target = (100, 100, 500, 400)
    assert is_rect_mostly_covered(target, []) is False
    # Partial 50% overlap -> NOT covered
    assert is_rect_mostly_covered(target, [(300, 100, 700, 400)]) is False
    # Full maximized window above -> covered
    assert is_rect_mostly_covered(target, [(0, 0, 1920, 1080)]) is True
    # Zero area -> treated as covered
    assert is_rect_mostly_covered((10, 10, 10, 10), []) is True


def test_brightness_manager_dim_restore_and_no_brighten() -> None:
    be = _FakeBrightnessBackend(initial=80)
    mgr = BrightnessManager(backend=be)

    # Dim saves 80 and sets 20
    mgr.set_dimmed(True, 20)
    assert mgr.is_dimmed is True
    assert mgr.saved_level == 80
    assert be.level == 20

    # Calling dim again is a no-op (doesn't overwrite saved 80 with 20!)
    mgr.set_dimmed(True, 20)
    assert mgr.saved_level == 80
    assert be.set_calls == [20]

    # Restore brings exact 80 back
    mgr.set_dimmed(False, 20)
    assert mgr.is_dimmed is False
    assert be.level == 80
    assert be.set_calls == [20, 80]

    # Never brighten an already dark screen (current=15 <= target=22)
    be2 = _FakeBrightnessBackend(initial=15)
    mgr2 = BrightnessManager(backend=be2)
    mgr2.set_dimmed(True, 22)
    assert mgr2.is_dimmed is False
    assert be2.level == 15
    assert be2.set_calls == []

    # Graceful no-op when backend returns None or fails set
    be3 = _FakeBrightnessBackend(initial=None)
    mgr3 = BrightnessManager(backend=be3)
    mgr3.set_dimmed(True, 20)
    assert mgr3.is_dimmed is False


def test_edge_vignette_mask_and_premultiplied_bgra() -> None:
    mask = build_edge_vignette_alpha(320, 200, border_px=30)
    assert mask.shape == (200, 320)
    # Exact center must be 100% transparent!
    assert float(mask[100, 160]) == 0.0
    # Outer edge must be peak intensity (1.0)
    assert float(mask[0, 160]) == 1.0
    assert float(mask[199, 160]) == 1.0
    assert float(mask[100, 0]) == 1.0
    assert float(mask[100, 319]) == 1.0

    bgra = fill_premultiplied_bgra(mask, rgb=(255, 132, 38), max_alpha=140, intensity=0.8)
    assert bgra.shape == (200, 320, 4)
    assert bgra.dtype == np.uint8
    # Center completely zeroed
    assert np.all(bgra[100, 160] == 0)
    # Premultiplied invariant: B, G, R <= A everywhere
    assert np.all(bgra[:, :, 0] <= bgra[:, :, 3])
    assert np.all(bgra[:, :, 1] <= bgra[:, :, 3])
    assert np.all(bgra[:, :, 2] <= bgra[:, :, 3])
    # Warm color at edge: R > G > B
    edge_px = bgra[0, 160]
    assert edge_px[3] > 100
    assert edge_px[2] > edge_px[1] > edge_px[0]

    # Zero intensity yields all zeros
    zero = fill_premultiplied_bgra(mask, rgb=(255, 132, 38), max_alpha=140, intensity=0.0)
    assert np.all(zero == 0)


def test_real_win32_find_sensitive_windows_visibility_and_occlusion() -> None:
    """Create real Win32 top-level windows to deeply test EnumWindows + DWM bounds + occlusion."""
    if os.name != "nt":
        return
    enable_dpi_awareness()
    import ctypes
    import ctypes.wintypes as wt

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetModuleHandleW.argtypes = [wt.LPCWSTR]
    kernel32.GetModuleHandleW.restype = wt.HMODULE
    user32.CreateWindowExW.argtypes = [
        wt.DWORD, wt.LPCWSTR, wt.LPCWSTR, wt.DWORD,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        wt.HWND, wt.HMENU, wt.HINSTANCE, wt.LPVOID,
    ]
    user32.CreateWindowExW.restype = wt.HWND
    user32.ShowWindow.argtypes = [wt.HWND, ctypes.c_int]
    user32.DestroyWindow.argtypes = [wt.HWND]
    user32.SetWindowPos.argtypes = [
        wt.HWND, wt.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wt.UINT
    ]

    hinst = kernel32.GetModuleHandleW(None)
    WS_POPUP = 0x80000000
    WS_EX_NOACTIVATE = 0x08000000
    SW_HIDE = 0
    SW_SHOWNOACTIVATE = 4
    HWND_TOP = ctypes.c_void_p(0)

    # Use built-in "STATIC" class so no custom WndProc registration is needed
    hwnd_bank = user32.CreateWindowExW(
        WS_EX_NOACTIVATE, "STATIC", "BBVA Banca Privada - Chrome",
        WS_POPUP, 120, 120, 400, 300, None, None, hinst, None,
    )
    hwnd_pub = user32.CreateWindowExW(
        WS_EX_NOACTIVATE, "STATIC", "YouTube Musica - Chrome",
        WS_POPUP, 600, 120, 400, 300, None, None, hinst, None,
    )
    assert hwnd_bank and hwnd_pub
    try:
        user32.ShowWindow(hwnd_bank, SW_SHOWNOACTIVATE)
        user32.ShowWindow(hwnd_pub, SW_SHOWNOACTIVATE)

        # Own PID excluded by default -> returns empty for our synthetic windows
        assert not any(w.hwnd == hwnd_bank for w in find_sensitive_windows(["bbva"]))

        # Passing own_pid=-1 inspects our real Win32 test windows end-to-end
        found = find_sensitive_windows(["bbva"], own_pid=-1)
        matched = [w for w in found if w.hwnd == hwnd_bank]
        assert len(matched) == 1
        assert matched[0].width == 400
        assert matched[0].height == 300
        assert matched[0].left == 120
        assert matched[0].top == 120
        assert matched[0].process_name.lower() == "python.exe"
        assert not any(w.hwnd == hwnd_pub for w in found)

        # Hide sensitive window -> must disappear from results
        user32.ShowWindow(hwnd_bank, SW_HIDE)
        found_hidden = find_sensitive_windows(["bbva"], own_pid=-1)
        assert not any(w.hwnd == hwnd_bank for w in found_hidden)

        # Show sensitive window again, then move non-sensitive window directly on top of it
        user32.ShowWindow(hwnd_bank, SW_SHOWNOACTIVATE)
        user32.SetWindowPos(hwnd_pub, HWND_TOP, 100, 100, 500, 400, 0x0010 | 0x0040)
        found_occluded = find_sensitive_windows(["bbva"], own_pid=-1)
        assert not any(w.hwnd == hwnd_bank for w in found_occluded)
    finally:
        user32.DestroyWindow(hwnd_pub)
        user32.DestroyWindow(hwnd_bank)


def test_edge_strip_masks_match_full_vignette_exactly_and_save_ram() -> None:
    w, h, b = 640, 360, 40
    full = build_edge_vignette_alpha(w, h, b)
    strips = build_edge_strip_masks(w, h, b, origin_x=10, origin_y=20)
    assert len(strips) == 4

    # Reassemble strips into an empty canvas and verify pixel-for-pixel equality with full vignette!
    canvas = np.zeros((h, w), dtype=np.float32)
    total_strip_pixels = 0
    for sx, sy, sw, sh, smask in strips:
        lx, ly = sx - 10, sy - 20
        assert smask.shape == (sh, sw)
        # Ensure zero overlap between strips
        assert np.all(canvas[ly : ly + sh, lx : lx + sw] == 0.0)
        canvas[ly : ly + sh, lx : lx + sw] = smask
        total_strip_pixels += sw * sh

    assert np.allclose(canvas, full, atol=1e-6)
    # 1080p strip footprint must be < 20% of full-screen pixel count (>5x RAM savings)
    strips_1080 = build_edge_strip_masks(1920, 1080, 60)
    px_1080 = sum(sw * sh for _, _, sw, sh, _ in strips_1080)
    assert px_1080 < (1920 * 1080) * 0.20


def test_brightness_active_channel_selection() -> None:
    assert WindowsBrightnessBackend._select_active_channel(1, 90, 50, False) == 90
    assert WindowsBrightnessBackend._select_active_channel(2, 90, 50, True) == 50
    assert WindowsBrightnessBackend._select_active_channel(3, 90, 50, True) == 90
    assert WindowsBrightnessBackend._select_active_channel(3, 90, 50, False) == 50


def test_transparent_overlay_does_not_occlude_sensitive_window() -> None:
    """A click-through transparent HUD above a bank window must NOT prevent blurring."""
    if os.name != "nt":
        return
    enable_dpi_awareness()
    import ctypes
    import ctypes.wintypes as wt

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetModuleHandleW.argtypes = [wt.LPCWSTR]
    kernel32.GetModuleHandleW.restype = wt.HMODULE
    user32.CreateWindowExW.argtypes = [
        wt.DWORD, wt.LPCWSTR, wt.LPCWSTR, wt.DWORD,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        wt.HWND, wt.HMENU, wt.HINSTANCE, wt.LPVOID,
    ]
    user32.CreateWindowExW.restype = wt.HWND
    user32.ShowWindow.argtypes = [wt.HWND, ctypes.c_int]
    user32.DestroyWindow.argtypes = [wt.HWND]
    user32.SetWindowPos.argtypes = [
        wt.HWND, wt.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wt.UINT
    ]

    hinst = kernel32.GetModuleHandleW(None)
    WS_POPUP = 0x80000000
    WS_EX_NOACTIVATE = 0x08000000
    WS_EX_TRANSPARENT = 0x00000020
    WS_EX_LAYERED = 0x00080000
    HWND_TOP = ctypes.c_void_p(0)

    hwnd_bank = user32.CreateWindowExW(
        WS_EX_NOACTIVATE, "STATIC", "Santander Banca - Chrome",
        WS_POPUP, 120, 120, 400, 300, None, None, hinst, None,
    )
    hwnd_hud = user32.CreateWindowExW(
        WS_EX_NOACTIVATE | WS_EX_TRANSPARENT | WS_EX_LAYERED, "STATIC", "Game Overlay HUD",
        WS_POPUP, 80, 80, 600, 500, None, None, hinst, None,
    )
    assert hwnd_bank and hwnd_hud
    try:
        user32.ShowWindow(hwnd_bank, 4)
        user32.ShowWindow(hwnd_hud, 4)
        user32.SetWindowPos(hwnd_hud, HWND_TOP, 80, 80, 600, 500, 0x0010 | 0x0040)
        found = find_sensitive_windows(["santander"], own_pid=-1)
        assert any(w.hwnd == hwnd_bank for w in found)
    finally:
        user32.DestroyWindow(hwnd_hud)
        user32.DestroyWindow(hwnd_bank)
