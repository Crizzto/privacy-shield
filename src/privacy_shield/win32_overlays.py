"""Zero-bloat native Win32 GPU-composited overlays (DWM Acrylic Blur, Warm Edge Glow, Alert Pill).

Overlays are non-activating (WS_EX_NOACTIVATE), hidden from Alt+Tab/Taskbar (WS_EX_TOOLWINDOW),
and must be owned & updated on the UI thread. Edge glow and alert pill windows are layered
click-through surfaces; DWM Acrylic blur masks and the soft-lock curtain use non-layered windows
so Windows 11 Acrylic compositing remains active.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import logging
import os
from dataclasses import dataclass

import numpy as np

from .state_machine import GlowReason
from .win32_system import (
    WindowRect,
    enable_dpi_awareness,
    get_primary_monitor_rect,
    get_virtual_screen_rect,
)

log = logging.getLogger(__name__)

_IS_WINDOWS = os.name == "nt"

# Window styles & extended styles
_WS_POPUP = 0x80000000
_WS_EX_TOPMOST = 0x00000008
_WS_EX_TRANSPARENT = 0x00000020
_WS_EX_TOOLWINDOW = 0x00000080
_WS_EX_LAYERED = 0x00080000
_WS_EX_NOACTIVATE = 0x08000000

_SW_HIDE = 0
_SW_SHOWNOACTIVATE = 4

_HWND_TOPMOST = ctypes.c_void_p(-1)
_SWP_NOACTIVATE = 0x0010
_SWP_SHOWWINDOW = 0x0040
_SWP_NOMOVE = 0x0002
_SWP_NOSIZE = 0x0001

_WM_PAINT = 0x000F
_WM_ERASEBKGND = 0x0014
_LWA_ALPHA = 0x00000002
_ULW_ALPHA = 0x00000002
_AC_SRC_OVER = 0x00
_AC_SRC_ALPHA = 0x01
_DIB_RGB_COLORS = 0
_BI_RGB = 0
_SRCCOPY = 0x00CC0020
_ANTIALIASED_QUALITY = 4
_TRANSPARENT_BK = 1
_DT_CENTER = 0x00000001
_DT_VCENTER = 0x00000004
_DT_SINGLELINE = 0x00000020
_DT_END_ELLIPSIS = 0x00008000

_WCA_ACCENT_POLICY = 19
_ACCENT_ENABLE_BLURBEHIND = 3
_ACCENT_ENABLE_ACRYLICBLURBEHIND = 4
_DWMWA_WINDOW_CORNER_PREFERENCE = 33
_DWMWCP_ROUND = 2


@dataclass(frozen=True)
class OverlayState:
    """Thread-safe snapshot posted from the vision loop to the Win32 UI thread."""

    blur_rects: tuple[WindowRect, ...] = ()
    soft_lock: bool = False
    edge_glow_intensity: float = 0.0
    edge_glow_reason: GlowReason = GlowReason.NONE
    edge_glow_max_alpha: int = 135
    edge_glow_border_px: int = 60
    alert_pill_text: str | None = None


def build_edge_vignette_alpha(width: int, height: int, border_px: int) -> np.ndarray:
    """Build normalized [0.0..1.0] quadratic falloff mask strictly on outer borders."""
    w = max(1, int(width))
    h = max(1, int(height))
    b = max(4, min(int(border_px), w // 3, h // 3))

    mask = np.zeros((h, w), dtype=np.float32)
    ramp = ((b - np.arange(b, dtype=np.float32)) / float(b)) ** 2  # 1.0 at edge -> 0.0 inward

    # Top and bottom strips
    mask[:b, :] = np.maximum(mask[:b, :], ramp[:, None])
    mask[h - b :, :] = np.maximum(mask[h - b :, :], ramp[::-1, None])
    # Left and right strips
    mask[:, :b] = np.maximum(mask[:, :b], ramp[None, :])
    mask[:, w - b :] = np.maximum(mask[:, w - b :], ramp[None, ::-1])
    return mask


def build_edge_strip_masks(
    width: int,
    height: int,
    border_px: int,
    origin_x: int = 0,
    origin_y: int = 0,
) -> list[tuple[int, int, int, int, np.ndarray]]:
    """Build 4 non-overlapping edge strips (top, bottom, left, right) matching the full vignette.

    Uses ~6x less RAM than a full-screen layered window and avoids center-screen GPU overdraw.
    Returns list of (x, y, w, h, unit_mask_f32).
    """
    w = max(12, int(width))
    h = max(12, int(height))
    b = max(4, min(int(border_px), w // 3, h // 3))
    ramp = ((b - np.arange(b, dtype=np.float32)) / float(b)) ** 2  # 1.0 at outer edge -> 0.0 inward

    # Top strip: (b, w) with mitered left/right corners
    top = np.broadcast_to(ramp[:, None], (b, w)).copy()
    top[:, :b] = np.maximum(top[:, :b], ramp[None, :])
    top[:, w - b :] = np.maximum(top[:, w - b :], ramp[None, ::-1])

    # Bottom strip: (b, w) with mitered left/right corners
    bottom = np.broadcast_to(ramp[::-1, None], (b, w)).copy()
    bottom[:, :b] = np.maximum(bottom[:, :b], ramp[None, :])
    bottom[:, w - b :] = np.maximum(bottom[:, w - b :], ramp[None, ::-1])

    side_h = max(1, h - 2 * b)
    left = np.broadcast_to(ramp[None, :], (side_h, b)).copy()
    right = np.broadcast_to(ramp[None, ::-1], (side_h, b)).copy()

    return [
        (origin_x, origin_y, w, b, top),
        (origin_x, origin_y + h - b, w, b, bottom),
        (origin_x, origin_y + b, b, side_h, left),
        (origin_x + w - b, origin_y + b, b, side_h, right),
    ]


def fill_premultiplied_bgra(
    unit_mask: np.ndarray,
    rgb: tuple[int, int, int],
    max_alpha: int,
    intensity: float,
    out_bgra: np.ndarray | None = None,
) -> np.ndarray:
    """Populate a premultiplied BGRA uint8 buffer for Win32 UpdateLayeredWindow."""
    h, w = unit_mask.shape
    if out_bgra is None or out_bgra.shape != (h, w, 4):
        out_bgra = np.zeros((h, w, 4), dtype=np.uint8)
    else:
        out_bgra.fill(0)

    eff_alpha = max(0.0, min(255.0, float(max_alpha) * max(0.0, min(1.0, float(intensity)))))
    if eff_alpha < 1.0:
        return out_bgra

    r, g, b = rgb
    alpha_f = unit_mask * eff_alpha
    a_u8 = np.clip(alpha_f, 0, 255).astype(np.uint8)
    scale = alpha_f * (1.0 / 255.0)
    out_bgra[:, :, 0] = np.clip(b * scale, 0, 255).astype(np.uint8)
    out_bgra[:, :, 1] = np.clip(g * scale, 0, 255).astype(np.uint8)
    out_bgra[:, :, 2] = np.clip(r * scale, 0, 255).astype(np.uint8)
    out_bgra[:, :, 3] = a_u8
    return out_bgra


if _IS_WINDOWS:
    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _dwmapi = ctypes.WinDLL("dwmapi", use_last_error=True)

    _LRESULT = ctypes.c_ssize_t
    _WPARAM = ctypes.c_size_t
    _LPARAM = ctypes.c_ssize_t
    _WNDPROC = ctypes.WINFUNCTYPE(_LRESULT, wt.HWND, wt.UINT, _WPARAM, _LPARAM)

    class _WNDCLASSEXW(ctypes.Structure):
        _fields_ = [
            ("cbSize", wt.UINT),
            ("style", wt.UINT),
            ("lpfnWndProc", _WNDPROC),
            ("cbClsExtra", ctypes.c_int),
            ("cbWndExtra", ctypes.c_int),
            ("hInstance", wt.HINSTANCE),
            ("hIcon", wt.HICON),
            ("hCursor", wt.HANDLE),
            ("hbrBackground", wt.HBRUSH),
            ("lpszMenuName", wt.LPCWSTR),
            ("lpszClassName", wt.LPCWSTR),
            ("hIconSm", wt.HICON),
        ]

    class _PAINTSTRUCT(ctypes.Structure):
        _fields_ = [
            ("hdc", wt.HDC),
            ("fErase", wt.BOOL),
            ("rcPaint", wt.RECT),
            ("fRestore", wt.BOOL),
            ("fIncUpdate", wt.BOOL),
            ("rgbReserved", wt.BYTE * 32),
        ]

    class _ACCENT_POLICY(ctypes.Structure):
        _fields_ = [
            ("AccentState", ctypes.c_int),
            ("AccentFlags", ctypes.c_int),
            ("GradientColor", wt.DWORD),
            ("AnimationId", ctypes.c_int),
        ]

    class _WINDOWCOMPOSITIONATTRIBDATA(ctypes.Structure):
        _fields_ = [
            ("Attribute", ctypes.c_int),
            ("Data", ctypes.c_void_p),
            ("SizeOfData", ctypes.c_size_t),
        ]

    class _MARGINS(ctypes.Structure):
        _fields_ = [
            ("cxLeftWidth", ctypes.c_int),
            ("cxRightWidth", ctypes.c_int),
            ("cyTopHeight", ctypes.c_int),
            ("cyBottomHeight", ctypes.c_int),
        ]

    class _BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [
            ("biSize", wt.DWORD),
            ("biWidth", wt.LONG),
            ("biHeight", wt.LONG),
            ("biPlanes", wt.WORD),
            ("biBitCount", wt.WORD),
            ("biCompression", wt.DWORD),
            ("biSizeImage", wt.DWORD),
            ("biXPelsPerMeter", wt.LONG),
            ("biYPelsPerMeter", wt.LONG),
            ("biClrUsed", wt.DWORD),
            ("biClrImportant", wt.DWORD),
        ]

    class _BITMAPINFO(ctypes.Structure):
        _fields_ = [("bmiHeader", _BITMAPINFOHEADER), ("bmiColors", wt.DWORD * 3)]

    class _BLENDFUNCTION(ctypes.Structure):
        _fields_ = [
            ("BlendOp", wt.BYTE),
            ("BlendFlags", wt.BYTE),
            ("SourceConstantAlpha", wt.BYTE),
            ("AlphaFormat", wt.BYTE),
        ]

    _kernel32.GetModuleHandleW.argtypes = [wt.LPCWSTR]
    _kernel32.GetModuleHandleW.restype = wt.HMODULE

    _user32.DefWindowProcW.argtypes = [wt.HWND, wt.UINT, _WPARAM, _LPARAM]
    _user32.DefWindowProcW.restype = _LRESULT
    _user32.RegisterClassExW.argtypes = [ctypes.POINTER(_WNDCLASSEXW)]
    _user32.RegisterClassExW.restype = wt.ATOM
    _user32.UnregisterClassW.argtypes = [wt.LPCWSTR, wt.HINSTANCE]
    _user32.UnregisterClassW.restype = wt.BOOL
    _user32.CreateWindowExW.argtypes = [
        wt.DWORD, wt.LPCWSTR, wt.LPCWSTR, wt.DWORD,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        wt.HWND, wt.HMENU, wt.HINSTANCE, wt.LPVOID,
    ]
    _user32.CreateWindowExW.restype = wt.HWND
    _user32.DestroyWindow.argtypes = [wt.HWND]
    _user32.DestroyWindow.restype = wt.BOOL
    _user32.ShowWindow.argtypes = [wt.HWND, ctypes.c_int]
    _user32.ShowWindow.restype = wt.BOOL
    _user32.SetWindowPos.argtypes = [
        wt.HWND, wt.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wt.UINT
    ]
    _user32.SetWindowPos.restype = wt.BOOL
    _user32.SetLayeredWindowAttributes.argtypes = [wt.HWND, wt.COLORREF, wt.BYTE, wt.DWORD]
    _user32.SetLayeredWindowAttributes.restype = wt.BOOL
    _user32.UpdateLayeredWindow.argtypes = [
        wt.HWND, wt.HDC, ctypes.POINTER(wt.POINT), ctypes.POINTER(wt.SIZE),
        wt.HDC, ctypes.POINTER(wt.POINT), wt.COLORREF, ctypes.POINTER(_BLENDFUNCTION), wt.DWORD,
    ]
    _user32.UpdateLayeredWindow.restype = wt.BOOL
    _user32.InvalidateRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT), wt.BOOL]
    _user32.InvalidateRect.restype = wt.BOOL
    _user32.BeginPaint.argtypes = [wt.HWND, ctypes.POINTER(_PAINTSTRUCT)]
    _user32.BeginPaint.restype = wt.HDC
    _user32.EndPaint.argtypes = [wt.HWND, ctypes.POINTER(_PAINTSTRUCT)]
    _user32.EndPaint.restype = wt.BOOL
    _user32.GetClientRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]
    _user32.GetClientRect.restype = wt.BOOL
    _user32.FillRect.argtypes = [wt.HDC, ctypes.POINTER(wt.RECT), wt.HBRUSH]
    _user32.FillRect.restype = ctypes.c_int
    _user32.DrawTextW.argtypes = [wt.HDC, wt.LPCWSTR, ctypes.c_int, ctypes.POINTER(wt.RECT), wt.UINT]
    _user32.DrawTextW.restype = ctypes.c_int
    _user32.GetDC.argtypes = [wt.HWND]
    _user32.GetDC.restype = wt.HDC
    _user32.ReleaseDC.argtypes = [wt.HWND, wt.HDC]
    _user32.ReleaseDC.restype = ctypes.c_int
    _user32.SetWindowCompositionAttribute.argtypes = [
        wt.HWND, ctypes.POINTER(_WINDOWCOMPOSITIONATTRIBDATA)
    ]
    _user32.SetWindowCompositionAttribute.restype = wt.BOOL

    _gdi32.CreateSolidBrush.argtypes = [wt.COLORREF]
    _gdi32.CreateSolidBrush.restype = wt.HBRUSH
    _gdi32.CreateCompatibleDC.argtypes = [wt.HDC]
    _gdi32.CreateCompatibleDC.restype = wt.HDC
    _gdi32.DeleteDC.argtypes = [wt.HDC]
    _gdi32.DeleteDC.restype = wt.BOOL
    _gdi32.SelectObject.argtypes = [wt.HDC, wt.HGDIOBJ]
    _gdi32.SelectObject.restype = wt.HGDIOBJ
    _gdi32.DeleteObject.argtypes = [wt.HGDIOBJ]
    _gdi32.DeleteObject.restype = wt.BOOL
    _gdi32.SetBkMode.argtypes = [wt.HDC, ctypes.c_int]
    _gdi32.SetBkMode.restype = ctypes.c_int
    _gdi32.SetTextColor.argtypes = [wt.HDC, wt.COLORREF]
    _gdi32.SetTextColor.restype = wt.COLORREF
    _gdi32.CreateFontW.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        wt.DWORD, wt.DWORD, wt.DWORD, wt.DWORD, wt.DWORD, wt.DWORD, wt.DWORD, wt.DWORD, wt.LPCWSTR,
    ]
    _gdi32.CreateFontW.restype = wt.HFONT
    _gdi32.CreateDIBSection.argtypes = [
        wt.HDC, ctypes.POINTER(_BITMAPINFO), wt.UINT, ctypes.POINTER(ctypes.c_void_p), wt.HANDLE, wt.DWORD
    ]
    _gdi32.CreateDIBSection.restype = wt.HBITMAP
    _gdi32.BitBlt.argtypes = [
        wt.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        wt.HDC, ctypes.c_int, ctypes.c_int, wt.DWORD,
    ]
    _gdi32.BitBlt.restype = wt.BOOL

    _dwmapi.DwmSetWindowAttribute.argtypes = [wt.HWND, wt.DWORD, ctypes.c_void_p, wt.DWORD]
    _dwmapi.DwmSetWindowAttribute.restype = ctypes.c_long
    _dwmapi.DwmExtendFrameIntoClientArea.argtypes = [wt.HWND, ctypes.POINTER(_MARGINS)]
    _dwmapi.DwmExtendFrameIntoClientArea.restype = ctypes.c_long


def _apply_acrylic_blur(hwnd: int, abgr_tint: int = 0xD8201814) -> bool:
    """Apply Windows 11 DWM Acrylic frosted blur behind a non-layered hwnd."""
    if not _IS_WINDOWS or not hwnd:
        return False
    margins = _MARGINS(-1, -1, -1, -1)
    _dwmapi.DwmExtendFrameIntoClientArea(hwnd, ctypes.byref(margins))
    policy = _ACCENT_POLICY(_ACCENT_ENABLE_ACRYLICBLURBEHIND, 2, abgr_tint, 0)
    data = _WINDOWCOMPOSITIONATTRIBDATA(
        _WCA_ACCENT_POLICY, ctypes.addressof(policy), ctypes.sizeof(policy)
    )
    ok = bool(_user32.SetWindowCompositionAttribute(hwnd, ctypes.byref(data)))
    if not ok:
        policy2 = _ACCENT_POLICY(_ACCENT_ENABLE_BLURBEHIND, 0, 0, 0)
        data2 = _WINDOWCOMPOSITIONATTRIBDATA(
            _WCA_ACCENT_POLICY, ctypes.addressof(policy2), ctypes.sizeof(policy2)
        )
        ok = bool(_user32.SetWindowCompositionAttribute(hwnd, ctypes.byref(data2)))
    return ok


def _apply_rounded_corners(hwnd: int) -> None:
    if not _IS_WINDOWS or not hwnd:
        return
    pref = wt.DWORD(_DWMWCP_ROUND)
    _dwmapi.DwmSetWindowAttribute(
        hwnd, _DWMWA_WINDOW_CORNER_PREFERENCE, ctypes.byref(pref), ctypes.sizeof(pref)
    )


class Win32OverlayManager:
    """Owns all visual overlays on the UI thread with minimal RAM and 0% idle CPU."""

    _BLUR_CLASS = "PrivacyShieldBlurMaskWnd"
    _GLOW_CLASS = "PrivacyShieldEdgeGlowWnd"
    _PILL_CLASS = "PrivacyShieldAlertPillWnd"

    def __init__(self, max_blur_windows: int = 10) -> None:
        self._max_blur_windows = max_blur_windows
        self._initialized = False
        self._hinst: int = 0
        self._blur_hwnds: list[int] = []
        self._blur_labels: dict[int, str] = {}
        self._blur_last_geom: dict[int, tuple[int, int, int, int, str]] = {}
        self._blur_visible: set[int] = set()
        self._soft_lock_hwnd: int = 0
        self._soft_lock_visible: bool = False
        self._glow_hwnds: list[int] = []  # 4 thin border strips: top, bottom, left, right
        self._pill_hwnd: int = 0
        self._pill_text: str = ""
        self._pill_visible: bool = False

        # Keep references to WNDPROC callbacks to prevent GC crashes.
        self._procs: list[object] = []
        self._font_title: int = 0
        self._font_pill: int = 0
        self._brush_zero: int = 0
        self._brush_pill: int = 0
        self._brush_accent: int = 0

        # Cached edge-glow strip metadata (freed when hidden -> 0 MB idle RAM)
        self._glow_rect: tuple[int, int, int, int] = (0, 0, 0, 0)
        self._glow_border_px: int = 0
        self._glow_strips: list[tuple[int, int, int, int, np.ndarray]] | None = None
        self._last_glow_key: tuple[int, str, int, int, tuple[int, int, int, int]] = (
            -1, "", -1, -1, (0, 0, 0, 0)
        )
        self._glow_visible: bool = False

    def initialize(self) -> None:
        """Create Win32 window classes and hidden overlay windows (call on UI thread)."""
        if not _IS_WINDOWS or self._initialized:
            return
        enable_dpi_awareness()
        self._hinst = _kernel32.GetModuleHandleW(None)
        self._brush_zero = _gdi32.CreateSolidBrush(0x00000000)  # Pure transparent glass key for DWM
        self._brush_pill = _gdi32.CreateSolidBrush(0x00261D17)
        self._brush_accent = _gdi32.CreateSolidBrush(0x003098FF)  # Amber BGR
        # Use ANTIALIASED_QUALITY (grayscale) for crisp premultiplied alpha text on DWM Acrylic.
        self._font_title = _gdi32.CreateFontW(
            -20, 0, 0, 0, 600, 0, 0, 0, 1, 0, 0, _ANTIALIASED_QUALITY, 0, "Segoe UI"
        )
        self._font_pill = _gdi32.CreateFontW(
            -15, 0, 0, 0, 600, 0, 0, 0, 1, 0, 0, 5, 0, "Segoe UI"
        )

        self._register_class(self._BLUR_CLASS, self._blur_wndproc)
        self._register_class(self._GLOW_CLASS, self._passthrough_wndproc)
        self._register_class(self._PILL_CLASS, self._pill_wndproc)

        # Pre-create 4 hidden thin edge-strip windows (top, bottom, left, right)
        self._glow_hwnds = []
        for idx in range(4):
            h = int(
                _user32.CreateWindowExW(
                    _WS_EX_LAYERED | _WS_EX_TRANSPARENT | _WS_EX_TOPMOST | _WS_EX_TOOLWINDOW | _WS_EX_NOACTIVATE,
                    self._GLOW_CLASS,
                    f"PrivacyShieldGlow{idx}",
                    _WS_POPUP,
                    0, 0, 16, 16,
                    None, None, self._hinst, None,
                ) or 0
            )
            if h:
                self._glow_hwnds.append(h)

        _, _, mw, _ = get_primary_monitor_rect()
        pill_w, pill_h = 390, 42
        pill_x = max(12, mw - pill_w - 20)
        pill_y = 20
        self._pill_hwnd = int(
            _user32.CreateWindowExW(
                _WS_EX_LAYERED | _WS_EX_TRANSPARENT | _WS_EX_TOPMOST | _WS_EX_TOOLWINDOW | _WS_EX_NOACTIVATE,
                self._PILL_CLASS,
                "PrivacyShieldAlert",
                _WS_POPUP,
                pill_x, pill_y, pill_w, pill_h,
                None, None, self._hinst, None,
            ) or 0
        )
        if self._pill_hwnd:
            _user32.SetLayeredWindowAttributes(self._pill_hwnd, 0, 232, _LWA_ALPHA)
            _apply_rounded_corners(self._pill_hwnd)

        # Soft-lock curtain: NOT click-through so mouse clicks are blocked while locked.
        self._soft_lock_hwnd = self._create_blur_window(
            "Privacy Shield — Bloqueo activo  •  Ctrl+Alt+Shift+P",
            click_through=False,
            rounded=False,
            abgr_tint=0xEC1A1410,
        )

        self._initialized = True

    def _register_class(self, name: str, callback) -> None:
        proc = _WNDPROC(callback)
        self._procs.append(proc)
        wc = _WNDCLASSEXW()
        wc.cbSize = ctypes.sizeof(_WNDCLASSEXW)
        wc.lpfnWndProc = proc
        wc.hInstance = self._hinst
        wc.lpszClassName = name
        _user32.RegisterClassExW(ctypes.byref(wc))

    def _create_blur_window(
        self,
        label: str,
        *,
        click_through: bool = True,
        rounded: bool = True,
        abgr_tint: int = 0xD8201814,
    ) -> int:
        # Do NOT add WS_EX_LAYERED / LWA_ALPHA here: it disables Windows 11 DWM Acrylic blur.
        ex = _WS_EX_TOPMOST | _WS_EX_TOOLWINDOW | _WS_EX_NOACTIVATE
        if click_through:
            ex |= _WS_EX_TRANSPARENT
        hwnd = int(
            _user32.CreateWindowExW(
                ex,
                self._BLUR_CLASS,
                "PrivacyShieldBlur",
                _WS_POPUP,
                0, 0, 100, 100,
                None, None, self._hinst, None,
            ) or 0
        )
        if hwnd:
            _apply_acrylic_blur(hwnd, abgr_tint=abgr_tint)
            if rounded:
                _apply_rounded_corners(hwnd)
            self._blur_labels[hwnd] = label
        return hwnd

    def _passthrough_wndproc(self, hwnd: int, msg: int, wparam: int, lparam: int) -> int:
        return int(_user32.DefWindowProcW(hwnd, msg, wparam, lparam))

    def _paint_acrylic_badge(self, hdc_dst: int, rc_w: int, rc_h: int, label: str) -> None:
        """Blit a compact premultiplied-alpha badge centered on a DWM Acrylic window."""
        if rc_w < 140 or rc_h < 68 or not label:
            return
        bw = min(rc_w - 28, 480)
        bh = min(rc_h - 20, 44)
        bx = (rc_w - bw) // 2
        by = (rc_h - bh) // 2

        hdc_mem = _gdi32.CreateCompatibleDC(hdc_dst)
        if not hdc_mem:
            return
        bmi = _BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = bw
        bmi.bmiHeader.biHeight = -bh
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = _BI_RGB
        bits_ptr = ctypes.c_void_p()
        hbitmap = _gdi32.CreateDIBSection(
            hdc_mem, ctypes.byref(bmi), _DIB_RGB_COLORS, ctypes.byref(bits_ptr), None, 0
        )
        try:
            if not hbitmap or not bits_ptr.value:
                return
            old_bmp = _gdi32.SelectObject(hdc_mem, hbitmap)
            old_font = _gdi32.SelectObject(hdc_mem, self._font_title)
            try:
                badge_rc = wt.RECT(0, 0, bw, bh)
                _user32.FillRect(hdc_mem, ctypes.byref(badge_rc), self._brush_zero)
                _gdi32.SetBkMode(hdc_mem, _TRANSPARENT_BK)
                _gdi32.SetTextColor(hdc_mem, 0x00FFFFFF)
                text_rc = wt.RECT(14, 0, bw - 14, bh)
                _user32.DrawTextW(
                    hdc_mem, label, -1, ctypes.byref(text_rc),
                    _DT_CENTER | _DT_VCENTER | _DT_SINGLELINE | _DT_END_ELLIPSIS,
                )

                # Convert grayscale text coverage on black DIB into valid premultiplied BGRA
                # over a sleek dark badge (A=220) so DWM renders crisp text with zero alpha glitches.
                buf = (ctypes.c_uint8 * (bw * bh * 4)).from_address(bits_ptr.value)
                arr = np.ctypeslib.as_array(buf).reshape(bh, bw, 4)
                txt_cov = arr[:, :, 0].astype(np.float32) * (1.0 / 255.0)
                inv = 1.0 - txt_cov
                # Badge background: RGB(20, 24, 34), A=216 -> premultiplied
                bg_a = 216.0
                out_a = np.clip(bg_a * inv + 255.0 * txt_cov, 0, 255)
                out_b = np.clip((34.0 * bg_a / 255.0) * inv + 250.0 * txt_cov, 0, 255)
                out_g = np.clip((24.0 * bg_a / 255.0) * inv + 245.0 * txt_cov, 0, 255)
                out_r = np.clip((20.0 * bg_a / 255.0) * inv + 240.0 * txt_cov, 0, 255)
                arr[:, :, 0] = out_b.astype(np.uint8)
                arr[:, :, 1] = out_g.astype(np.uint8)
                arr[:, :, 2] = out_r.astype(np.uint8)
                arr[:, :, 3] = out_a.astype(np.uint8)

                # Subtle 4px amber accent bar on left edge of badge (BGR: 48, 152, 255, A=255)
                arr[:, :4, 0] = 48
                arr[:, :4, 1] = 152
                arr[:, :4, 2] = 255
                arr[:, :4, 3] = 255

                _gdi32.BitBlt(hdc_dst, bx, by, bw, bh, hdc_mem, 0, 0, _SRCCOPY)
            finally:
                if old_font:
                    _gdi32.SelectObject(hdc_mem, old_font)
                if old_bmp:
                    _gdi32.SelectObject(hdc_mem, old_bmp)
        finally:
            if hbitmap:
                _gdi32.DeleteObject(hbitmap)
            _gdi32.DeleteDC(hdc_mem)

    def _blur_wndproc(self, hwnd: int, msg: int, wparam: int, lparam: int) -> int:
        if msg == _WM_ERASEBKGND:
            return 1
        if msg == _WM_PAINT:
            ps = _PAINTSTRUCT()
            hdc = _user32.BeginPaint(hwnd, ctypes.byref(ps))
            if hdc:
                rc = wt.RECT()
                _user32.GetClientRect(hwnd, ctypes.byref(rc))
                # Fill with pure zero (0,0,0,0) so DWM composites crisp Acrylic frosted glass.
                _user32.FillRect(hdc, ctypes.byref(rc), self._brush_zero)
                label = self._blur_labels.get(hwnd, "Protegido — Privacy Shield")
                self._paint_acrylic_badge(hdc, rc.right - rc.left, rc.bottom - rc.top, label)
                _user32.EndPaint(hwnd, ctypes.byref(ps))
            return 0
        return int(_user32.DefWindowProcW(hwnd, msg, wparam, lparam))

    def _pill_wndproc(self, hwnd: int, msg: int, wparam: int, lparam: int) -> int:
        if msg == _WM_ERASEBKGND:
            return 1
        if msg == _WM_PAINT:
            ps = _PAINTSTRUCT()
            hdc = _user32.BeginPaint(hwnd, ctypes.byref(ps))
            if hdc:
                rc = wt.RECT()
                _user32.GetClientRect(hwnd, ctypes.byref(rc))
                _user32.FillRect(hdc, ctypes.byref(rc), self._brush_pill)
                # Warm amber accent bar on left edge of pill
                accent_rc = wt.RECT(0, 0, 5, rc.bottom)
                _user32.FillRect(hdc, ctypes.byref(accent_rc), self._brush_accent)

                text_rc = wt.RECT(14, 0, rc.right - 10, rc.bottom)
                _gdi32.SetBkMode(hdc, _TRANSPARENT_BK)
                _gdi32.SetTextColor(hdc, 0x00F5F5F5)
                old_font = _gdi32.SelectObject(hdc, self._font_pill)
                _user32.DrawTextW(
                    hdc, self._pill_text, -1, ctypes.byref(text_rc),
                    _DT_VCENTER | _DT_SINGLELINE | _DT_END_ELLIPSIS,
                )
                if old_font:
                    _gdi32.SelectObject(hdc, old_font)
                _user32.EndPaint(hwnd, ctypes.byref(ps))
            return 0
        return int(_user32.DefWindowProcW(hwnd, msg, wparam, lparam))

    def apply(self, state: OverlayState) -> None:
        """Apply desired overlay state on the UI thread (no-op when unchanged)."""
        if not _IS_WINDOWS or not self._initialized:
            return
        self._apply_soft_lock(state.soft_lock)
        self._apply_blur_masks(() if state.soft_lock else state.blur_rects)
        self._apply_edge_glow(
            0.0 if state.soft_lock else state.edge_glow_intensity,
            state.edge_glow_reason,
            state.edge_glow_max_alpha,
            state.edge_glow_border_px,
        )
        self._apply_pill(None if state.soft_lock else state.alert_pill_text)

    def _apply_soft_lock(self, active: bool) -> None:
        if not self._soft_lock_hwnd:
            return
        if active:
            l, t, r, b = get_virtual_screen_rect()
            geom = (l, t, r - l, b - t, "soft_lock")
            if not self._soft_lock_visible or self._blur_last_geom.get(self._soft_lock_hwnd) != geom:
                self._blur_last_geom[self._soft_lock_hwnd] = geom
                _user32.SetWindowPos(
                    self._soft_lock_hwnd, _HWND_TOPMOST, l, t, r - l, b - t,
                    _SWP_NOACTIVATE | _SWP_SHOWWINDOW,
                )
                _user32.InvalidateRect(self._soft_lock_hwnd, None, False)
                self._soft_lock_visible = True
        elif self._soft_lock_visible:
            _user32.ShowWindow(self._soft_lock_hwnd, _SW_HIDE)
            self._soft_lock_visible = False

    def _apply_blur_masks(self, rects: tuple[WindowRect, ...]) -> None:
        targets = rects[: self._max_blur_windows]
        while len(self._blur_hwnds) < len(targets):
            h = self._create_blur_window("Protegido — Privacy Shield")
            if not h:
                break
            self._blur_hwnds.append(h)

        for idx, hwnd in enumerate(self._blur_hwnds):
            if idx < len(targets):
                wr = targets[idx]
                label = f"Protegido — {wr.process_name or wr.title[:28]}"
                geom = (wr.left, wr.top, wr.width, wr.height, label)
                if hwnd not in self._blur_visible or self._blur_last_geom.get(hwnd) != geom:
                    self._blur_labels[hwnd] = label
                    self._blur_last_geom[hwnd] = geom
                    _user32.SetWindowPos(
                        hwnd, _HWND_TOPMOST, wr.left, wr.top, wr.width, wr.height,
                        _SWP_NOACTIVATE | _SWP_SHOWWINDOW,
                    )
                    _user32.InvalidateRect(hwnd, None, False)
                    self._blur_visible.add(hwnd)
            elif hwnd in self._blur_visible:
                _user32.ShowWindow(hwnd, _SW_HIDE)
                self._blur_visible.discard(hwnd)

    def _apply_edge_glow(
        self,
        intensity: float,
        reason: GlowReason,
        max_alpha: int,
        border_px: int,
    ) -> None:
        if len(self._glow_hwnds) != 4:
            return

        # Quantize intensity into 5% steps so DWM redraws happen rarely (0% CPU steady-state).
        step = int(round(max(0.0, min(1.0, intensity)) * 20))
        if step <= 0 or reason == GlowReason.NONE:
            if self._glow_visible:
                for hwnd in self._glow_hwnds:
                    _user32.ShowWindow(hwnd, _SW_HIDE)
                self._glow_visible = False
                # Release strip masks when hidden -> 0 MB idle RAM overhead.
                self._glow_strips = None
                self._last_glow_key = (0, "", max_alpha, border_px, (0, 0, 0, 0))
            return

        vrect = get_virtual_screen_rect()
        key = (step, reason.value, max_alpha, border_px, vrect)
        if key == self._last_glow_key and self._glow_visible:
            return
        self._last_glow_key = key

        vl, vt, vr, vb = vrect
        vw, vh = max(12, vr - vl), max(12, vb - vt)
        if (
            self._glow_strips is None
            or vrect != self._glow_rect
            or border_px != self._glow_border_px
        ):
            self._glow_rect = vrect
            self._glow_border_px = border_px
            self._glow_strips = build_edge_strip_masks(vw, vh, border_px, origin_x=vl, origin_y=vt)

        if reason == GlowReason.BLINK:
            rgb = (255, 178, 64)   # Soft warm honey for visual fatigue / not blinking
        elif reason == GlowReason.BOTH:
            rgb = (255, 102, 28)   # Deeper warm sunset for posture + eye strain
        else:
            rgb = (255, 132, 38)   # Warm amber for sitting too close

        for hwnd, (sx, sy, sw, sh, unit_mask) in zip(self._glow_hwnds, self._glow_strips):
            bgra = fill_premultiplied_bgra(
                unit_mask,
                rgb,
                max_alpha=max_alpha,
                intensity=step / 20.0,
            )
            self._update_layered_bitmap(hwnd, sx, sy, bgra)
            if not self._glow_visible:
                _user32.ShowWindow(hwnd, _SW_SHOWNOACTIVATE)
        self._glow_visible = True

    def _update_layered_bitmap(self, hwnd: int, dst_x: int, dst_y: int, bgra: np.ndarray) -> None:
        h, w = bgra.shape[:2]
        hdc_screen = _user32.GetDC(None)
        if not hdc_screen:
            return
        hdc_mem = _gdi32.CreateCompatibleDC(hdc_screen)
        if not hdc_mem:
            _user32.ReleaseDC(None, hdc_screen)
            return

        bmi = _BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = w
        bmi.bmiHeader.biHeight = -h  # Top-down DIB
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = _BI_RGB

        bits_ptr = ctypes.c_void_p()
        hbitmap = _gdi32.CreateDIBSection(
            hdc_mem, ctypes.byref(bmi), _DIB_RGB_COLORS, ctypes.byref(bits_ptr), None, 0
        )
        try:
            if hbitmap and bits_ptr.value:
                ctypes.memmove(bits_ptr.value, bgra.ctypes.data, bgra.nbytes)
                old_bmp = _gdi32.SelectObject(hdc_mem, hbitmap)
                pt_dst = wt.POINT(int(dst_x), int(dst_y))
                pt_src = wt.POINT(0, 0)
                sz = wt.SIZE(w, h)
                blend = _BLENDFUNCTION(_AC_SRC_OVER, 0, 255, _AC_SRC_ALPHA)
                _user32.UpdateLayeredWindow(
                    hwnd, hdc_screen, ctypes.byref(pt_dst), ctypes.byref(sz),
                    hdc_mem, ctypes.byref(pt_src), 0, ctypes.byref(blend), _ULW_ALPHA,
                )
                if old_bmp:
                    _gdi32.SelectObject(hdc_mem, old_bmp)
        finally:
            if hbitmap:
                _gdi32.DeleteObject(hbitmap)
            _gdi32.DeleteDC(hdc_mem)
            _user32.ReleaseDC(None, hdc_screen)

    def _apply_pill(self, text: str | None) -> None:
        if not self._pill_hwnd:
            return
        if not text:
            if self._pill_visible:
                _user32.ShowWindow(self._pill_hwnd, _SW_HIDE)
                self._pill_visible = False
                self._pill_text = ""
            return
        changed = text != self._pill_text
        self._pill_text = text
        if not self._pill_visible:
            _, _, mw, _ = get_primary_monitor_rect()
            pill_w = 390
            pill_x = max(12, mw - pill_w - 20)
            _user32.SetWindowPos(
                self._pill_hwnd, _HWND_TOPMOST, pill_x, 20, pill_w, 42,
                _SWP_NOACTIVATE | _SWP_SHOWWINDOW,
            )
            self._pill_visible = True
        if changed:
            _user32.InvalidateRect(self._pill_hwnd, None, False)

    def destroy(self) -> None:
        """Destroy all Win32 windows and release GDI handles cleanly."""
        if not _IS_WINDOWS or not self._initialized:
            return
        for hwnd in list(self._blur_hwnds):
            if hwnd:
                _user32.DestroyWindow(hwnd)
        self._blur_hwnds.clear()
        self._blur_visible.clear()
        self._blur_last_geom.clear()
        for hwnd in list(self._glow_hwnds):
            if hwnd:
                _user32.DestroyWindow(hwnd)
        self._glow_hwnds.clear()
        for hwnd in (self._soft_lock_hwnd, self._pill_hwnd):
            if hwnd:
                _user32.DestroyWindow(hwnd)
        self._soft_lock_hwnd = 0
        self._soft_lock_visible = False
        self._pill_hwnd = 0
        for obj in (
            self._font_title, self._font_pill, self._brush_zero, self._brush_pill, self._brush_accent
        ):
            if obj:
                _gdi32.DeleteObject(obj)
        self._font_title = self._font_pill = 0
        self._brush_zero = self._brush_pill = self._brush_accent = 0
        self._glow_strips = None
        for cls_name in (self._BLUR_CLASS, self._GLOW_CLASS, self._PILL_CLASS):
            _user32.UnregisterClassW(cls_name, self._hinst)
        self._procs.clear()
        self._initialized = False
