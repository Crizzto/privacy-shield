"""Pure Win32 System Tray (Shell_NotifyIconW) + Global Hotkey + Message Pump.

Zero external GUI libraries (no PyQt, no Tkinter, no Pillow, no pystray).
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import logging
import os
import threading
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .win32_overlays import OverlayState, Win32OverlayManager

log = logging.getLogger(__name__)

_IS_WINDOWS = os.name == "nt"

_WM_NULL = 0x0000
_WM_DESTROY = 0x0002
_WM_COMMAND = 0x0111
_WM_HOTKEY = 0x0312
_WM_USER = 0x0400
_WM_TRAYICON = _WM_USER + 20
_WM_APP_SYNC = _WM_USER + 21
_WM_APP_QUIT = _WM_USER + 22
_WM_RBUTTONUP = 0x0205
_WM_LBUTTONDBLCLK = 0x0203

_NIM_ADD = 0x00000000
_NIM_MODIFY = 0x00000001
_NIM_DELETE = 0x00000002
_NIF_MESSAGE = 0x00000001
_NIF_ICON = 0x00000002
_NIF_TIP = 0x00000004

_MF_STRING = 0x00000000
_MF_GRAYED = 0x00000001
_MF_CHECKED = 0x00000008
_MF_POPUP = 0x00000010
_MF_SEPARATOR = 0x00000800
_TPM_LEFTALIGN = 0x0000
_TPM_BOTTOMALIGN = 0x0020
_TPM_NONOTIFY = 0x0080
_TPM_RETURNCMD = 0x0100

_MOD_ALT = 0x0001
_MOD_CONTROL = 0x0002
_MOD_SHIFT = 0x0004
_MOD_NOREPEAT = 0x4000
_VK_P = 0x50
_HOTKEY_PAUSE_ID = 101

# Menu command IDs
CMD_TOGGLE_PAUSE = 1001
CMD_TOGGLE_ANTI_PEEP = 1002
CMD_TOGGLE_PRESENCE = 1003
CMD_TOGGLE_WELLNESS = 1004
CMD_POWER_AUTO = 1010
CMD_POWER_BALANCED = 1011
CMD_POWER_ECO = 1012
CMD_POWER_ULTRA = 1013
CMD_CALIBRATE_POSTURE = 1020
CMD_TEST_PEEP = 1021
CMD_TEST_GLOW = 1022
CMD_OPEN_CONFIG = 1023
CMD_ENROLL_FACE = 1024
CMD_EXIT = 1099


@dataclass(frozen=True)
class TrayStatus:
    tooltip: str = "Privacy Shield: Iniciando..."
    icon_state: str = "ok"  # "ok" | "alert" | "warn" | "paused"
    status_header: str = "Privacy Shield"
    paused: bool = False
    anti_peep_enabled: bool = True
    presence_enabled: bool = True
    wellness_enabled: bool = True
    power_mode: str = "auto"


if _IS_WINDOWS:
    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _shell32 = ctypes.WinDLL("shell32", use_last_error=True)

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

    class _GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", wt.DWORD),
            ("Data2", wt.WORD),
            ("Data3", wt.WORD),
            ("Data4", wt.BYTE * 8),
        ]

    class _NOTIFYICONDATAW(ctypes.Structure):
        _fields_ = [
            ("cbSize", wt.DWORD),
            ("hWnd", wt.HWND),
            ("uID", wt.UINT),
            ("uFlags", wt.UINT),
            ("uCallbackMessage", wt.UINT),
            ("hIcon", wt.HICON),
            ("szTip", wt.WCHAR * 128),
            ("dwState", wt.DWORD),
            ("dwStateMask", wt.DWORD),
            ("szInfo", wt.WCHAR * 256),
            ("uVersion", wt.UINT),
            ("szInfoTitle", wt.WCHAR * 64),
            ("dwInfoFlags", wt.DWORD),
            ("guidItem", _GUID),
            ("hBalloonIcon", wt.HICON),
        ]

    class _ICONINFO(ctypes.Structure):
        _fields_ = [
            ("fIcon", wt.BOOL),
            ("xHotspot", wt.DWORD),
            ("yHotspot", wt.DWORD),
            ("hbmMask", wt.HBITMAP),
            ("hbmColor", wt.HBITMAP),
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

    class _MSG(ctypes.Structure):
        _fields_ = [
            ("hwnd", wt.HWND),
            ("message", wt.UINT),
            ("wParam", _WPARAM),
            ("lParam", _LPARAM),
            ("time", wt.DWORD),
            ("pt", wt.POINT),
            ("lPrivate", wt.DWORD),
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
    _user32.PostMessageW.argtypes = [wt.HWND, wt.UINT, _WPARAM, _LPARAM]
    _user32.PostMessageW.restype = wt.BOOL
    _user32.RegisterWindowMessageW.argtypes = [wt.LPCWSTR]
    _user32.RegisterWindowMessageW.restype = wt.UINT
    _user32.PostQuitMessage.argtypes = [ctypes.c_int]
    _user32.GetMessageW.argtypes = [ctypes.POINTER(_MSG), wt.HWND, wt.UINT, wt.UINT]
    _user32.GetMessageW.restype = wt.BOOL
    _user32.TranslateMessage.argtypes = [ctypes.POINTER(_MSG)]
    _user32.DispatchMessageW.argtypes = [ctypes.POINTER(_MSG)]
    _user32.CreatePopupMenu.argtypes = []
    _user32.CreatePopupMenu.restype = wt.HMENU
    _user32.DestroyMenu.argtypes = [wt.HMENU]
    _user32.AppendMenuW.argtypes = [wt.HMENU, wt.UINT, ctypes.c_size_t, wt.LPCWSTR]
    _user32.AppendMenuW.restype = wt.BOOL
    _user32.TrackPopupMenu.argtypes = [
        wt.HMENU, wt.UINT, ctypes.c_int, ctypes.c_int, ctypes.c_int, wt.HWND, ctypes.c_void_p
    ]
    _user32.TrackPopupMenu.restype = wt.BOOL
    _user32.GetCursorPos.argtypes = [ctypes.POINTER(wt.POINT)]
    _user32.SetForegroundWindow.argtypes = [wt.HWND]
    _user32.RegisterHotKey.argtypes = [wt.HWND, ctypes.c_int, wt.UINT, wt.UINT]
    _user32.RegisterHotKey.restype = wt.BOOL
    _user32.UnregisterHotKey.argtypes = [wt.HWND, ctypes.c_int]
    _user32.CreateIconIndirect.argtypes = [ctypes.POINTER(_ICONINFO)]
    _user32.CreateIconIndirect.restype = wt.HICON
    _user32.DestroyIcon.argtypes = [wt.HICON]
    _user32.GetDC.argtypes = [wt.HWND]
    _user32.GetDC.restype = wt.HDC
    _user32.ReleaseDC.argtypes = [wt.HWND, wt.HDC]

    _gdi32.CreateDIBSection.argtypes = [
        wt.HDC, ctypes.POINTER(_BITMAPINFO), wt.UINT, ctypes.POINTER(ctypes.c_void_p), wt.HANDLE, wt.DWORD
    ]
    _gdi32.CreateDIBSection.restype = wt.HBITMAP
    _gdi32.CreateBitmap.argtypes = [ctypes.c_int, ctypes.c_int, wt.UINT, wt.UINT, ctypes.c_void_p]
    _gdi32.CreateBitmap.restype = wt.HBITMAP
    _gdi32.DeleteObject.argtypes = [wt.HGDIOBJ]

    _shell32.Shell_NotifyIconW.argtypes = [wt.DWORD, ctypes.POINTER(_NOTIFYICONDATAW)]
    _shell32.Shell_NotifyIconW.restype = wt.BOOL


def _create_shield_icon(rgb: tuple[int, int, int]) -> int:
    """Generate a crisp 16x16 shield HICON directly in RAM without Pillow or .ico files."""
    if not _IS_WINDOWS:
        return 0
    size = 16
    img = np.zeros((size, size, 4), dtype=np.uint8)
    r, g, b = rgb

    # Simple symmetric shield silhouette
    for y in range(1, 15):
        if y <= 8:
            half_w = 6
        else:
            half_w = max(1, 6 - (y - 8))
        x1 = 8 - half_w
        x2 = 8 + half_w
        for x in range(x1, x2):
            border = (y in (1, 14)) or (x in (x1, x2 - 1))
            if border:
                img[y, x] = (min(255, b + 50), min(255, g + 50), min(255, r + 50), 255)
            else:
                img[y, x] = (b, g, r, 255)

    hdc = _user32.GetDC(None)
    bmi = _BITMAPINFO()
    bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
    bmi.bmiHeader.biWidth = size
    bmi.bmiHeader.biHeight = -size
    bmi.bmiHeader.biPlanes = 1
    bmi.bmiHeader.biBitCount = 32
    bmi.bmiHeader.biCompression = 0

    bits = ctypes.c_void_p()
    hcolor = _gdi32.CreateDIBSection(hdc, ctypes.byref(bmi), 0, ctypes.byref(bits), None, 0)
    hmask = _gdi32.CreateBitmap(size, size, 1, 1, None)
    _user32.ReleaseDC(None, hdc)
    try:
        if not hcolor or not bits.value or not hmask:
            return 0
        ctypes.memmove(bits.value, img.ctypes.data, img.nbytes)
        info = _ICONINFO(True, 0, 0, hmask, hcolor)
        hicon = _user32.CreateIconIndirect(ctypes.byref(info))
        return int(hicon or 0)
    finally:
        if hcolor:
            _gdi32.DeleteObject(hcolor)
        if hmask:
            _gdi32.DeleteObject(hmask)


class Win32UIController:
    """Runs the single Win32 message pump owning both overlays and the tray icon."""

    _CTRL_CLASS = "PrivacyShieldCtrlWnd"

    def __init__(
        self,
        *,
        on_command: Callable[[int], None],
        tray_enabled: bool = True,
        hotkey_enabled: bool = True,
    ) -> None:
        self._on_command = on_command
        self._tray_enabled = tray_enabled
        self._hotkey_enabled = hotkey_enabled

        self._overlays = Win32OverlayManager()
        self._lock = threading.Lock()
        self._pending_overlay: OverlayState = OverlayState()
        self._pending_tray: TrayStatus = TrayStatus()
        self._last_icon_state: str = ""
        self._last_tooltip: str = ""

        self._ctrl_hwnd: int = 0
        self._tray_added: bool = False
        self._wm_taskbar_created: int = 0
        self._quit_requested: bool = False
        self._icons: dict[str, int] = {}
        self._proc_ref: object | None = None
        self._ready = threading.Event()

    def wait_ready(self, timeout: float = 5.0) -> bool:
        return self._ready.wait(timeout)

    def post_state(self, overlay: OverlayState, tray: TrayStatus) -> None:
        """Thread-safe update posted from the vision thread to the Win32 UI thread."""
        with self._lock:
            if self._quit_requested:
                return
            self._pending_overlay = overlay
            self._pending_tray = tray
            hwnd = self._ctrl_hwnd
        if _IS_WINDOWS and hwnd:
            _user32.PostMessageW(hwnd, _WM_APP_SYNC, 0, 0)

    def request_quit(self) -> None:
        with self._lock:
            self._quit_requested = True
            hwnd = self._ctrl_hwnd
        if _IS_WINDOWS and hwnd:
            _user32.PostMessageW(hwnd, _WM_APP_QUIT, 0, 0)

    def run_message_loop(self) -> None:
        """Initialize UI windows + tray and block in GetMessageW (0.0% idle CPU)."""
        if not _IS_WINDOWS:
            self._ready.set()
            return

        hinst = _kernel32.GetModuleHandleW(None)
        self._wm_taskbar_created = int(_user32.RegisterWindowMessageW("TaskbarCreated") or 0)
        self._proc_ref = _WNDPROC(self._wndproc)
        wc = _WNDCLASSEXW()
        wc.cbSize = ctypes.sizeof(_WNDCLASSEXW)
        wc.lpfnWndProc = self._proc_ref
        wc.hInstance = hinst
        wc.lpszClassName = self._CTRL_CLASS
        _user32.RegisterClassExW(ctypes.byref(wc))

        hwnd = int(
            _user32.CreateWindowExW(
                0, self._CTRL_CLASS, "PrivacyShieldController", 0,
                0, 0, 0, 0, None, None, hinst, None,
            ) or 0
        )
        with self._lock:
            self._ctrl_hwnd = hwnd

        self._overlays.initialize()

        if self._tray_enabled and self._ctrl_hwnd:
            self._icons = {
                "ok": _create_shield_icon((46, 204, 113)),      # Green
                "warn": _create_shield_icon((243, 156, 18)),    # Amber
                "alert": _create_shield_icon((231, 76, 60)),    # Red
                "paused": _create_shield_icon((140, 148, 158)), # Gray
            }
            self._add_tray_icon()

        if self._hotkey_enabled and self._ctrl_hwnd:
            _user32.RegisterHotKey(
                self._ctrl_hwnd, _HOTKEY_PAUSE_ID,
                _MOD_CONTROL | _MOD_ALT | _MOD_SHIFT | _MOD_NOREPEAT,
                _VK_P,
            )

        self._ready.set()

        with self._lock:
            already_quit = self._quit_requested
        if already_quit:
            if self._ctrl_hwnd:
                _user32.DestroyWindow(self._ctrl_hwnd)
            self._cleanup()
            return

        msg = _MSG()
        try:
            while _user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                _user32.TranslateMessage(ctypes.byref(msg))
                _user32.DispatchMessageW(ctypes.byref(msg))
        finally:
            self._cleanup()

    def _add_tray_icon(self) -> None:
        nid = _NOTIFYICONDATAW()
        nid.cbSize = ctypes.sizeof(_NOTIFYICONDATAW)
        nid.hWnd = self._ctrl_hwnd
        nid.uID = 1
        nid.uFlags = _NIF_MESSAGE | _NIF_ICON | _NIF_TIP
        nid.uCallbackMessage = _WM_TRAYICON
        nid.hIcon = self._icons.get("ok", 0)
        nid.szTip = "Privacy Shield: Activo"
        if _shell32.Shell_NotifyIconW(_NIM_ADD, ctypes.byref(nid)):
            self._tray_added = True
            self._last_icon_state = "ok"
            self._last_tooltip = nid.szTip

    def _update_tray(self, status: TrayStatus) -> None:
        if not self._tray_added:
            return
        tip = status.tooltip[:127]
        if status.icon_state == self._last_icon_state and tip == self._last_tooltip:
            return
        nid = _NOTIFYICONDATAW()
        nid.cbSize = ctypes.sizeof(_NOTIFYICONDATAW)
        nid.hWnd = self._ctrl_hwnd
        nid.uID = 1
        nid.uFlags = _NIF_ICON | _NIF_TIP
        nid.hIcon = self._icons.get(status.icon_state, self._icons.get("ok", 0))
        nid.szTip = tip
        _shell32.Shell_NotifyIconW(_NIM_MODIFY, ctypes.byref(nid))
        self._last_icon_state = status.icon_state
        self._last_tooltip = tip

    def _show_context_menu(self) -> None:
        with self._lock:
            st = self._pending_tray

        menu = _user32.CreatePopupMenu()
        power_sub = _user32.CreatePopupMenu()
        if not menu or not power_sub:
            if power_sub:
                _user32.DestroyMenu(power_sub)
            if menu:
                _user32.DestroyMenu(menu)
            return
        sub_attached = False
        try:
            _user32.AppendMenuW(menu, _MF_STRING | _MF_GRAYED, 0, st.status_header)
            _user32.AppendMenuW(menu, _MF_SEPARATOR, 0, None)

            pause_label = (
                "Reanudar protección (Ctrl+Alt+Shift+P)"
                if st.paused
                else "Pausar protección (Ctrl+Alt+Shift+P)"
            )
            _user32.AppendMenuW(menu, _MF_STRING, CMD_TOGGLE_PAUSE, pause_label)
            _user32.AppendMenuW(menu, _MF_SEPARATOR, 0, None)

            _user32.AppendMenuW(
                menu, _MF_STRING | (_MF_CHECKED if st.anti_peep_enabled else 0),
                CMD_TOGGLE_ANTI_PEEP, "Anti-mirones automático",
            )
            _user32.AppendMenuW(
                menu, _MF_STRING | (_MF_CHECKED if st.presence_enabled else 0),
                CMD_TOGGLE_PRESENCE, "Presencia real (pausa + bloqueo)",
            )
            _user32.AppendMenuW(
                menu, _MF_STRING | (_MF_CHECKED if st.wellness_enabled else 0),
                CMD_TOGGLE_WELLNESS, "Postura y fatiga visual (bordes)",
            )
            _user32.AppendMenuW(menu, _MF_SEPARATOR, 0, None)

            for cmd, mode, label in (
                (CMD_POWER_AUTO, "auto", "Automático (según batería)"),
                (CMD_POWER_BALANCED, "balanced", "Balanceado (~1.5 Hz)"),
                (CMD_POWER_ECO, "eco", "Eco (~1.0 Hz)"),
                (CMD_POWER_ULTRA, "ultra_eco", "Ultra-Eco (~0.67 Hz, sin parpadeo)"),
            ):
                flags = _MF_STRING | (_MF_CHECKED if st.power_mode == mode else 0)
                _user32.AppendMenuW(power_sub, flags, cmd, label)
            if _user32.AppendMenuW(menu, _MF_POPUP, int(power_sub), "Perfil de consumo"):
                sub_attached = True

            _user32.AppendMenuW(menu, _MF_STRING, CMD_ENROLL_FACE, "Registrar mi rostro…")
            _user32.AppendMenuW(menu, _MF_STRING, CMD_CALIBRATE_POSTURE, "Calibrar postura actual")
            _user32.AppendMenuW(menu, _MF_SEPARATOR, 0, None)
            _user32.AppendMenuW(menu, _MF_STRING, CMD_TEST_PEEP, "Probar anti-mirones (4s)")
            _user32.AppendMenuW(menu, _MF_STRING, CMD_TEST_GLOW, "Probar aviso de bordes (4s)")
            _user32.AppendMenuW(menu, _MF_STRING, CMD_OPEN_CONFIG, "Abrir config.json")
            _user32.AppendMenuW(menu, _MF_SEPARATOR, 0, None)
            _user32.AppendMenuW(menu, _MF_STRING, CMD_EXIT, "Salir")

            pt = wt.POINT()
            _user32.GetCursorPos(ctypes.byref(pt))
            _user32.SetForegroundWindow(self._ctrl_hwnd)
            cmd_id = _user32.TrackPopupMenu(
                menu,
                _TPM_LEFTALIGN | _TPM_BOTTOMALIGN | _TPM_NONOTIFY | _TPM_RETURNCMD,
                pt.x, pt.y, 0, self._ctrl_hwnd, None,
            )
            # MSDN KB135788: force task switch so clicking outside dismisses cleanly next time.
            _user32.PostMessageW(self._ctrl_hwnd, _WM_NULL, 0, 0)
            if cmd_id:
                self._on_command(int(cmd_id))
        finally:
            if not sub_attached:
                _user32.DestroyMenu(power_sub)
            _user32.DestroyMenu(menu)

    def _wndproc(self, hwnd: int, msg: int, wparam: int, lparam: int) -> int:
        if msg == _WM_APP_SYNC:
            with self._lock:
                ov = self._pending_overlay
                tr = self._pending_tray
            self._overlays.apply(ov)
            self._update_tray(tr)
            return 0
        if msg == _WM_APP_QUIT:
            _user32.DestroyWindow(hwnd)
            return 0
        if msg == _WM_TRAYICON:
            ev = lparam & 0xFFFF
            if ev == _WM_RBUTTONUP:
                self._show_context_menu()
            elif ev == _WM_LBUTTONDBLCLK:
                self._on_command(CMD_TOGGLE_PAUSE)
            return 0
        if msg == _WM_HOTKEY and wparam == _HOTKEY_PAUSE_ID:
            self._on_command(CMD_TOGGLE_PAUSE)
            return 0
        if self._wm_taskbar_created and msg == self._wm_taskbar_created:
            if self._tray_enabled and self._ctrl_hwnd:
                self._tray_added = False
                self._add_tray_icon()
            return 0
        if msg == _WM_DESTROY:
            _user32.PostQuitMessage(0)
            return 0
        return int(_user32.DefWindowProcW(hwnd, msg, wparam, lparam))

    def _cleanup(self) -> None:
        if self._hotkey_enabled and self._ctrl_hwnd:
            _user32.UnregisterHotKey(self._ctrl_hwnd, _HOTKEY_PAUSE_ID)
        if self._tray_added and self._ctrl_hwnd:
            nid = _NOTIFYICONDATAW()
            nid.cbSize = ctypes.sizeof(_NOTIFYICONDATAW)
            nid.hWnd = self._ctrl_hwnd
            nid.uID = 1
            _shell32.Shell_NotifyIconW(_NIM_DELETE, ctypes.byref(nid))
            self._tray_added = False
        for hicon in self._icons.values():
            if hicon:
                _user32.DestroyIcon(hicon)
        self._icons.clear()
        self._overlays.destroy()
        hinst = _kernel32.GetModuleHandleW(None)
        _user32.UnregisterClassW(self._CTRL_CLASS, hinst)
        self._proc_ref = None
        self._ctrl_hwnd = 0
