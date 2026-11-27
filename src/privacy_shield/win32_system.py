"""Native Win32 system integrations: LCD IOCTL brightness, window scanner, lock/wake, GSMTC media."""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import logging
import os
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Protocol

from .metrics import get_power_status

log = logging.getLogger(__name__)

_IS_WINDOWS = os.name == "nt"

# Virtual screen / Desktop / Process constants
_GENERIC_READ = 0x80000000
_GENERIC_WRITE = 0x40000000
_FILE_SHARE_READ = 0x00000001
_FILE_SHARE_WRITE = 0x00000002
_OPEN_EXISTING = 3
_IOCTL_VIDEO_QUERY_DISPLAY_BRIGHTNESS = 0x00230498
_IOCTL_VIDEO_SET_DISPLAY_BRIGHTNESS = 0x0023049C
_DISPLAYPOLICY_AC = 1
_DISPLAYPOLICY_DC = 2
_DISPLAYPOLICY_BOTH = 3

_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_DWMWA_EXTENDED_FRAME_BOUNDS = 9
_DWMWA_CLOAKED = 14
_DESKTOP_SWITCHDESKTOP = 0x0100
_ES_SYSTEM_REQUIRED = 0x00000001
_ES_DISPLAY_REQUIRED = 0x00000002
_INPUT_MOUSE = 0
_MOUSEEVENTF_MOVE = 0x0001
_CREATE_NO_WINDOW = 0x08000000

_GWL_EXSTYLE = -20
_WS_EX_TRANSPARENT = 0x00000020
_WS_EX_TOOLWINDOW = 0x00000080
_WS_EX_LAYERED = 0x00080000
_LWA_COLORKEY = 0x00000001
_LWA_ALPHA = 0x00000002

_SM_XVIRTUALSCREEN = 76
_SM_YVIRTUALSCREEN = 77
_SM_CXVIRTUALSCREEN = 78
_SM_CYVIRTUALSCREEN = 79

_HWND_BROADCAST = ctypes.c_void_p(0xFFFF)
_WM_SYSCOMMAND = 0x0112
_SC_MONITORPOWER = 0xF170
_POWER_REQUEST_DISPLAY_REQUIRED = 0
_POWER_REQUEST_CONTEXT_VERSION = 0
_POWER_REQUEST_CONTEXT_SIMPLE_STRING = 0x1

_IGNORED_CLASSES = frozenset({
    "Progman",
    "WorkerW",
    "Shell_TrayWnd",
    "Shell_SecondaryTrayWnd",
    "Windows.UI.Core.CoreWindow",
})


@dataclass(frozen=True)
class WindowRect:
    hwnd: int
    left: int
    top: int
    right: int
    bottom: int
    title: str
    process_name: str

    @property
    def width(self) -> int:
        return max(0, self.right - self.left)

    @property
    def height(self) -> int:
        return max(0, self.bottom - self.top)


def match_sensitive_window(title: str, process_name: str, keywords: list[str]) -> bool:
    """Case-insensitive substring match against window title or executable name."""
    if not keywords:
        return False
    haystack_title = (title or "").lower()
    haystack_proc = (process_name or "").lower()
    for kw in keywords:
        k = kw.lower().strip()
        if not k:
            continue
        if k in haystack_title or k in haystack_proc:
            return True
    return False


def is_rect_mostly_covered(target: tuple[int, int, int, int], occluders: list[tuple[int, int, int, int]]) -> bool:
    """Return True if any single higher-Z opaque window covers >=95% of target's area."""
    l, t, r, b = target
    area = max(0, r - l) * max(0, b - t)
    if area <= 0:
        return True
    for ol, ot, or_, ob in occluders:
        il = max(l, ol)
        it = max(t, ot)
        ir = min(r, or_)
        ib = min(b, ob)
        if ir > il and ib > it:
            inter = (ir - il) * (ib - it)
            if inter / area >= 0.95:
                return True
    return False


if _IS_WINDOWS:
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _dwmapi = ctypes.WinDLL("dwmapi", use_last_error=True)

    class _DISPLAY_BRIGHTNESS(ctypes.Structure):
        _fields_ = [
            ("ucDisplayPolicy", wt.BYTE),
            ("ucACBrightness", wt.BYTE),
            ("ucDCBrightness", wt.BYTE),
        ]

    class _POWER_REASON_CONTEXT(ctypes.Structure):
        _fields_ = [
            ("Version", wt.ULONG),
            ("Flags", wt.DWORD),
            ("SimpleReasonString", wt.LPWSTR),
        ]

    class _MOUSEINPUT(ctypes.Structure):
        _fields_ = [
            ("dx", wt.LONG),
            ("dy", wt.LONG),
            ("mouseData", wt.DWORD),
            ("dwFlags", wt.DWORD),
            ("time", wt.DWORD),
            ("dwExtraInfo", ctypes.c_size_t),
        ]

    class _KEYBDINPUT(ctypes.Structure):
        _fields_ = [
            ("wVk", wt.WORD),
            ("wScan", wt.WORD),
            ("dwFlags", wt.DWORD),
            ("time", wt.DWORD),
            ("dwExtraInfo", ctypes.c_size_t),
        ]

    class _HARDWAREINPUT(ctypes.Structure):
        _fields_ = [
            ("uMsg", wt.DWORD),
            ("wParamL", wt.WORD),
            ("wParamH", wt.WORD),
        ]

    class _INPUT_UNION(ctypes.Union):
        _fields_ = [
            ("mi", _MOUSEINPUT),
            ("ki", _KEYBDINPUT),
            ("hi", _HARDWAREINPUT),
        ]

    class _INPUT(ctypes.Structure):
        _fields_ = [
            ("type", wt.DWORD),
            ("union", _INPUT_UNION),
        ]

    _kernel32.CreateFileW.argtypes = [
        wt.LPCWSTR, wt.DWORD, wt.DWORD, ctypes.c_void_p, wt.DWORD, wt.DWORD, wt.HANDLE
    ]
    _kernel32.CreateFileW.restype = wt.HANDLE

    _kernel32.DeviceIoControl.argtypes = [
        wt.HANDLE, wt.DWORD, ctypes.c_void_p, wt.DWORD,
        ctypes.c_void_p, wt.DWORD, ctypes.POINTER(wt.DWORD), ctypes.c_void_p,
    ]
    _kernel32.DeviceIoControl.restype = wt.BOOL

    _kernel32.CloseHandle.argtypes = [wt.HANDLE]
    _kernel32.CloseHandle.restype = wt.BOOL

    _kernel32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
    _kernel32.OpenProcess.restype = wt.HANDLE

    _kernel32.QueryFullProcessImageNameW.argtypes = [
        wt.HANDLE, wt.DWORD, wt.LPWSTR, ctypes.POINTER(wt.DWORD)
    ]
    _kernel32.QueryFullProcessImageNameW.restype = wt.BOOL

    _kernel32.SetThreadExecutionState.argtypes = [wt.DWORD]
    _kernel32.SetThreadExecutionState.restype = wt.DWORD

    _kernel32.PowerCreateRequest.argtypes = [ctypes.POINTER(_POWER_REASON_CONTEXT)]
    _kernel32.PowerCreateRequest.restype = wt.HANDLE
    _kernel32.PowerSetRequest.argtypes = [wt.HANDLE, ctypes.c_int]
    _kernel32.PowerSetRequest.restype = wt.BOOL
    _kernel32.PowerClearRequest.argtypes = [wt.HANDLE, ctypes.c_int]
    _kernel32.PowerClearRequest.restype = wt.BOOL

    _WNDENUMPROC = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    _user32.EnumWindows.argtypes = [_WNDENUMPROC, wt.LPARAM]
    _user32.EnumWindows.restype = wt.BOOL
    _user32.IsWindowVisible.argtypes = [wt.HWND]
    _user32.IsWindowVisible.restype = wt.BOOL
    _user32.IsIconic.argtypes = [wt.HWND]
    _user32.IsIconic.restype = wt.BOOL
    _user32.GetWindowLongW.argtypes = [wt.HWND, ctypes.c_int]
    _user32.GetWindowLongW.restype = wt.LONG
    _user32.GetLayeredWindowAttributes.argtypes = [
        wt.HWND, ctypes.POINTER(wt.COLORREF), ctypes.POINTER(wt.BYTE), ctypes.POINTER(wt.DWORD)
    ]
    _user32.GetLayeredWindowAttributes.restype = wt.BOOL
    _user32.GetWindowTextLengthW.argtypes = [wt.HWND]
    _user32.GetWindowTextLengthW.restype = ctypes.c_int
    _user32.GetWindowTextW.argtypes = [wt.HWND, wt.LPWSTR, ctypes.c_int]
    _user32.GetWindowTextW.restype = ctypes.c_int
    _user32.GetClassNameW.argtypes = [wt.HWND, wt.LPWSTR, ctypes.c_int]
    _user32.GetClassNameW.restype = ctypes.c_int
    _user32.GetWindowThreadProcessId.argtypes = [wt.HWND, ctypes.POINTER(wt.DWORD)]
    _user32.GetWindowThreadProcessId.restype = wt.DWORD
    _user32.GetWindowRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]
    _user32.GetWindowRect.restype = wt.BOOL
    _user32.GetForegroundWindow.argtypes = []
    _user32.GetForegroundWindow.restype = wt.HWND
    _user32.OpenInputDesktop.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
    _user32.OpenInputDesktop.restype = wt.HANDLE
    _user32.CloseDesktop.argtypes = [wt.HANDLE]
    _user32.CloseDesktop.restype = wt.BOOL
    _user32.LockWorkStation.argtypes = []
    _user32.LockWorkStation.restype = wt.BOOL
    _user32.SendInput.argtypes = [wt.UINT, ctypes.POINTER(_INPUT), ctypes.c_int]
    _user32.SendInput.restype = wt.UINT
    _user32.SendNotifyMessageW.argtypes = [wt.HWND, wt.UINT, ctypes.c_size_t, ctypes.c_ssize_t]
    _user32.SendNotifyMessageW.restype = wt.BOOL
    _user32.GetSystemMetrics.argtypes = [ctypes.c_int]
    _user32.GetSystemMetrics.restype = ctypes.c_int

    _dwmapi.DwmGetWindowAttribute.argtypes = [wt.HWND, wt.DWORD, ctypes.c_void_p, wt.DWORD]
    _dwmapi.DwmGetWindowAttribute.restype = ctypes.c_long


def enable_dpi_awareness() -> None:
    """Ensure coordinates match physical pixels on high-DPI laptop screens."""
    if not _IS_WINDOWS:
        return
    try:
        fn = _user32.SetProcessDpiAwarenessContext
        fn.argtypes = [ctypes.c_void_p]
        fn.restype = wt.BOOL
        if fn(ctypes.c_void_p(-4)):  # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
            return
    except Exception:
        pass
    try:
        _user32.SetProcessDPIAware()
    except Exception:
        pass


def get_primary_monitor_rect() -> tuple[int, int, int, int]:
    """Return (0, 0, width, height) of the primary display."""
    if not _IS_WINDOWS:
        return (0, 0, 1920, 1080)
    w = _user32.GetSystemMetrics(0)
    h = _user32.GetSystemMetrics(1)
    return (0, 0, max(1, w), max(1, h))


def get_virtual_screen_rect() -> tuple[int, int, int, int]:
    """Return (left, top, right, bottom) covering all attached displays."""
    if not _IS_WINDOWS:
        return (0, 0, 1920, 1080)
    vx = _user32.GetSystemMetrics(_SM_XVIRTUALSCREEN)
    vy = _user32.GetSystemMetrics(_SM_YVIRTUALSCREEN)
    vw = _user32.GetSystemMetrics(_SM_CXVIRTUALSCREEN)
    vh = _user32.GetSystemMetrics(_SM_CYVIRTUALSCREEN)
    if vw <= 0 or vh <= 0:
        return get_primary_monitor_rect()
    return (int(vx), int(vy), int(vx + vw), int(vy + vh))


def is_workstation_locked() -> bool:
    """Return True when the Windows Lock Screen / Winlogon desktop is active."""
    if not _IS_WINDOWS:
        return False
    hdesk = _user32.OpenInputDesktop(0, False, _DESKTOP_SWITCHDESKTOP)
    if not hdesk:
        return True
    _user32.CloseDesktop(hdesk)
    return False


def lock_workstation() -> bool:
    if not _IS_WINDOWS:
        return False
    return bool(_user32.LockWorkStation())


def _pulse_display_power_request() -> None:
    """Pulse a DisplayRequired PowerRequest (~150ms) so Modern Standby S0 wakes even when locked."""
    try:
        ctx = _POWER_REASON_CONTEXT(
            _POWER_REQUEST_CONTEXT_VERSION,
            _POWER_REQUEST_CONTEXT_SIMPLE_STRING,
            "Privacy Shield: usuario detectado frente a la pantalla",
        )
        hreq = _kernel32.PowerCreateRequest(ctypes.byref(ctx))
        if not hreq or hreq in (-1, 0xFFFFFFFF, 0xFFFFFFFFFFFFFFFF):
            return
        try:
            if _kernel32.PowerSetRequest(hreq, _POWER_REQUEST_DISPLAY_REQUIRED):
                time.sleep(0.15)
                _kernel32.PowerClearRequest(hreq, _POWER_REQUEST_DISPLAY_REQUIRED)
        finally:
            _kernel32.CloseHandle(hreq)
    except Exception as exc:
        log.debug("PowerRequest display wake pulse failed: %s", exc)


def wake_display() -> None:
    """Wake a dimmed/off monitor immediately when the user returns (works on Modern Standby & Lock Screen)."""
    if not _IS_WINDOWS:
        return
    try:
        # 1. Official Windows Modern Standby / Lock Screen wake via DisplayRequired PowerRequest.
        threading.Thread(
            target=_pulse_display_power_request, daemon=True, name="display-wake"
        ).start()
        # 2. Reset display idle timer + non-blocking monitor-on broadcast.
        _kernel32.SetThreadExecutionState(_ES_DISPLAY_REQUIRED | _ES_SYSTEM_REQUIRED)
        _user32.SendNotifyMessageW(_HWND_BROADCAST, _WM_SYSCOMMAND, _SC_MONITORPOWER, -1)
        # 3. Best-effort input nudge for unlocked desktop / screensaver dismissal.
        inputs = (_INPUT * 2)()
        inputs[0].type = _INPUT_MOUSE
        inputs[0].union.mi = _MOUSEINPUT(1, 0, 0, _MOUSEEVENTF_MOVE, 0, 0)
        inputs[1].type = _INPUT_MOUSE
        inputs[1].union.mi = _MOUSEINPUT(-1, 0, 0, _MOUSEEVENTF_MOVE, 0, 0)
        _user32.SendInput(2, inputs, ctypes.sizeof(_INPUT))
    except Exception as exc:
        log.debug("wake_display failed: %s", exc)


class BrightnessBackend(Protocol):
    def get_level(self) -> int | None: ...
    def set_level(self, level: int) -> bool: ...


class WindowsBrightnessBackend:
    """0.02 ms kernel \\\\.\\LCD IOCTL brightness control with WMI fallback."""

    def _open_lcd(self) -> int | None:
        if not _IS_WINDOWS:
            return None
        h = _kernel32.CreateFileW(
            r"\\.\LCD",
            _GENERIC_READ | _GENERIC_WRITE,
            _FILE_SHARE_READ | _FILE_SHARE_WRITE,
            None,
            _OPEN_EXISTING,
            0,
            None,
        )
        if not h or h in (-1, 0xFFFFFFFF, 0xFFFFFFFFFFFFFFFF):
            return None
        return h

    def _query_lcd_raw(self, h: int) -> tuple[int, int, int] | None:
        db = _DISPLAY_BRIGHTNESS()
        returned = wt.DWORD(0)
        ok = _kernel32.DeviceIoControl(
            h,
            _IOCTL_VIDEO_QUERY_DISPLAY_BRIGHTNESS,
            None,
            0,
            ctypes.byref(db),
            ctypes.sizeof(db),
            ctypes.byref(returned),
            None,
        )
        if not ok:
            return None
        return (int(db.ucDisplayPolicy), int(db.ucACBrightness), int(db.ucDCBrightness))

    @staticmethod
    def _select_active_channel(policy: int, ac: int, dc: int, on_ac: bool | None) -> int:
        if policy == _DISPLAYPOLICY_AC:
            return ac
        if policy == _DISPLAYPOLICY_DC:
            return dc
        # DISPLAYPOLICY_BOTH (3) or unknown: pick channel matching current AC/DC power line.
        return ac if on_ac is True else dc

    def get_level(self) -> int | None:
        h = self._open_lcd()
        if h is not None:
            try:
                raw = self._query_lcd_raw(h)
                if raw is not None:
                    policy, ac, dc = raw
                    on_ac = get_power_status().on_ac if policy not in (_DISPLAYPOLICY_AC, _DISPLAYPOLICY_DC) else None
                    return self._select_active_channel(policy, ac, dc, on_ac)
            finally:
                _kernel32.CloseHandle(h)

        # Fallback: WMI
        if not _IS_WINDOWS:
            return None
        try:
            res = subprocess.run(
                [
                    "powershell", "-NoProfile", "-NonInteractive", "-Command",
                    "(Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightness).CurrentBrightness",
                ],
                capture_output=True, text=True, timeout=4, creationflags=_CREATE_NO_WINDOW,
            )
            txt = res.stdout.strip().splitlines()
            if txt and txt[0].isdigit():
                return int(txt[0])
        except Exception as exc:
            log.debug("WMI brightness get failed: %s", exc)
        return None

    def set_level(self, level: int) -> bool:
        clamped = max(0, min(100, int(level)))
        h = self._open_lcd()
        if h is not None:
            try:
                # Preserve the inactive power-line brightness channel (AC vs DC) instead of overwriting both.
                raw = self._query_lcd_raw(h)
                if raw is not None:
                    policy, ac, dc = raw
                    if policy == _DISPLAYPOLICY_AC:
                        db = _DISPLAY_BRIGHTNESS(_DISPLAYPOLICY_AC, clamped, dc)
                    elif policy == _DISPLAYPOLICY_DC:
                        db = _DISPLAY_BRIGHTNESS(_DISPLAYPOLICY_DC, ac, clamped)
                    else:
                        on_ac = get_power_status().on_ac
                        if on_ac is True:
                            db = _DISPLAY_BRIGHTNESS(policy, clamped, dc)
                        elif on_ac is False:
                            db = _DISPLAY_BRIGHTNESS(policy, ac, clamped)
                        else:
                            db = _DISPLAY_BRIGHTNESS(_DISPLAYPOLICY_BOTH, clamped, clamped)
                else:
                    db = _DISPLAY_BRIGHTNESS(_DISPLAYPOLICY_BOTH, clamped, clamped)
                returned = wt.DWORD(0)
                ok = bool(
                    _kernel32.DeviceIoControl(
                        h,
                        _IOCTL_VIDEO_SET_DISPLAY_BRIGHTNESS,
                        ctypes.byref(db),
                        ctypes.sizeof(db),
                        None,
                        0,
                        ctypes.byref(returned),
                        None,
                    )
                )
                if ok:
                    return True
            finally:
                _kernel32.CloseHandle(h)

        # Fallback: WMI
        if not _IS_WINDOWS:
            return False
        try:
            cmd = (
                f"(Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightnessMethods)"
                f" | Invoke-CimMethod -MethodName WmiSetBrightness -Arguments @{{Timeout=1;Brightness={clamped}}}"
            )
            res = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", cmd],
                capture_output=True, text=True, timeout=4, creationflags=_CREATE_NO_WINDOW,
            )
            return res.returncode == 0
        except Exception as exc:
            log.debug("WMI brightness set failed: %s", exc)
            return False


class BrightnessManager:
    """Stateful dimmer that always restores the user's exact pre-alert brightness."""

    def __init__(self, backend: BrightnessBackend | None = None) -> None:
        self._backend: BrightnessBackend = backend or WindowsBrightnessBackend()
        self._saved_level: int | None = None
        self._is_dimmed = False

    @property
    def is_dimmed(self) -> bool:
        return self._is_dimmed

    @property
    def saved_level(self) -> int | None:
        return self._saved_level

    def set_dimmed(self, dim: bool, target_level: int) -> None:
        if dim:
            if self._is_dimmed:
                return
            current = self._backend.get_level()
            if current is None:
                return
            # Never brighten an already dark display when an onlooker appears.
            if current <= target_level:
                return
            if self._backend.set_level(target_level):
                self._saved_level = current
                self._is_dimmed = True
        else:
            self.restore()

    def restore(self) -> None:
        if self._is_dimmed and self._saved_level is not None:
            self._backend.set_level(self._saved_level)
        self._is_dimmed = False
        self._saved_level = None


def _get_process_name(pid: int) -> str:
    if not _IS_WINDOWS or pid <= 0:
        return ""
    hproc = _kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not hproc:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(512)
        size = wt.DWORD(512)
        if _kernel32.QueryFullProcessImageNameW(hproc, 0, buf, ctypes.byref(size)):
            return os.path.basename(buf.value)
        return ""
    finally:
        _kernel32.CloseHandle(hproc)


def _get_window_rect_accurate(hwnd: int) -> tuple[int, int, int, int] | None:
    rect = wt.RECT()
    hr = _dwmapi.DwmGetWindowAttribute(
        hwnd, _DWMWA_EXTENDED_FRAME_BOUNDS, ctypes.byref(rect), ctypes.sizeof(rect)
    )
    if hr != 0:
        if not _user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return None
    return (int(rect.left), int(rect.top), int(rect.right), int(rect.bottom))


def _is_window_opaque_occluder(hwnd: int) -> bool:
    """Return False for click-through overlays, tool windows, or translucent layered windows."""
    ex = int(_user32.GetWindowLongW(hwnd, _GWL_EXSTYLE))
    if ex & (_WS_EX_TRANSPARENT | _WS_EX_TOOLWINDOW):
        return False
    if ex & _WS_EX_LAYERED:
        cr = wt.COLORREF(0)
        alpha = wt.BYTE(255)
        flags = wt.DWORD(0)
        ok = bool(
            _user32.GetLayeredWindowAttributes(
                hwnd, ctypes.byref(cr), ctypes.byref(alpha), ctypes.byref(flags)
            )
        )
        if not ok:
            # Per-pixel UpdateLayeredWindow surface (e.g., HUDs/widgets) — treat as non-occluding.
            return False
        if (flags.value & _LWA_COLORKEY) or ((flags.value & _LWA_ALPHA) and alpha.value < 230):
            return False
    return True


def find_sensitive_windows(
    keywords: list[str],
    *,
    blur_foreground_fallback: bool = False,
    own_pid: int | None = None,
) -> list[WindowRect]:
    """Enumerate visible, uncloaked, unoccluded sensitive windows in top-to-bottom Z-order."""
    if not _IS_WINDOWS:
        return []
    my_pid = own_pid if own_pid is not None else os.getpid()
    fg_hwnd = _user32.GetForegroundWindow()

    sensitive: list[WindowRect] = []
    occluders: list[tuple[int, int, int, int]] = []
    foreground_candidate: WindowRect | None = None

    def _cb(hwnd: int, _lparam: int) -> bool:
        if not _user32.IsWindowVisible(hwnd) or _user32.IsIconic(hwnd):
            return True

        cloaked = wt.DWORD(0)
        if _dwmapi.DwmGetWindowAttribute(
            hwnd, _DWMWA_CLOAKED, ctypes.byref(cloaked), ctypes.sizeof(cloaked)
        ) == 0 and cloaked.value != 0:
            return True

        pid = wt.DWORD(0)
        _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value == my_pid:
            return True

        cls_buf = ctypes.create_unicode_buffer(128)
        _user32.GetClassNameW(hwnd, cls_buf, 128)
        if cls_buf.value in _IGNORED_CLASSES:
            return True

        rect = _get_window_rect_accurate(hwnd)
        if rect is None:
            return True
        l, t, r, b = rect
        if (r - l) < 80 or (b - t) < 60:
            return True

        tlen = _user32.GetWindowTextLengthW(hwnd)
        title = ""
        if tlen > 0:
            tbuf = ctypes.create_unicode_buffer(min(tlen + 1, 512))
            _user32.GetWindowTextW(hwnd, tbuf, len(tbuf))
            title = tbuf.value

        proc_name = _get_process_name(int(pid.value))
        if not title and not proc_name:
            return True

        wr = WindowRect(hwnd=hwnd, left=l, top=t, right=r, bottom=b, title=title, process_name=proc_name)

        if hwnd == fg_hwnd:
            nonlocal foreground_candidate
            foreground_candidate = wr

        opaque = _is_window_opaque_occluder(hwnd)
        if match_sensitive_window(title, proc_name, keywords):
            if not is_rect_mostly_covered(rect, occluders):
                sensitive.append(wr)
            if opaque:
                occluders.append(rect)
        elif opaque:
            occluders.append(rect)
        return True

    cb_ref = _WNDENUMPROC(_cb)
    _user32.EnumWindows(cb_ref, 0)

    if not sensitive and blur_foreground_fallback and foreground_candidate is not None:
        return [foreground_candidate]
    return sensitive


class MediaController:
    """Pauses ONLY actively playing Windows media sessions via WinRT GSMTC (never unpauses silence)."""

    _PS_GSMTC_PREAMBLE = (
        "Add-Type -AssemblyName System.Runtime.WindowsRuntime; "
        "$tMgr = [Windows.Media.Control.GlobalSystemMediaTransportControlsSessionManager,"
        "Windows.Media.Control,ContentType=WindowsRuntime]; "
        "$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { "
        "$_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 "
        "-and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]; "
        "function Await($op, $t) { "
        "$x = $asTask.MakeGenericMethod($t).Invoke($null, @($op)); $x.Wait(); $x.Result }; "
        "$mgr = Await ($tMgr::RequestAsync()) ($tMgr); "
    )

    _PS_PAUSE_PLAYING = (
        _PS_GSMTC_PREAMBLE
        + "foreach ($s in $mgr.GetSessions()) { "
        "  try { "
        "    $info = $s.GetPlaybackInfo(); "
        "    if ($null -ne $info -and $info.PlaybackStatus.ToString() -eq 'Playing') { "
        "      $null = Await ($s.TryPauseAsync()) ([bool]); "
        "      Write-Output $s.SourceAppUserModelId "
        "    } "
        "  } catch {} "
        "}"
    )

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._paused_apps: list[str] = []
        self._op_seq = 0
        self._pause_done = threading.Event()
        self._pause_done.set()

    def pause_playing_async(self) -> None:
        if not _IS_WINDOWS:
            return
        with self._lock:
            self._op_seq += 1
            seq = self._op_seq
            self._pause_done.clear()
        threading.Thread(target=self._pause_worker, args=(seq,), daemon=True, name="gsmtc-pause").start()

    def _pause_worker(self, seq: int) -> None:
        apps: list[str] = []
        try:
            res = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", self._PS_PAUSE_PLAYING],
                capture_output=True, text=True, timeout=6, creationflags=_CREATE_NO_WINDOW,
            )
            apps = [line.strip() for line in res.stdout.splitlines() if line.strip()]
            if apps:
                log.info("Paused active media sessions: %s", apps)
        except Exception as exc:
            log.warning("GSMTC pause failed: %s", exc)
        finally:
            superseded = False
            with self._lock:
                if self._op_seq == seq:
                    self._paused_apps = apps
                else:
                    # A resume was requested while this pause was in flight!
                    superseded = bool(apps)
                self._pause_done.set()
            if superseded:
                self._resume_worker(apps)

    def resume_paused_async(self) -> None:
        if not _IS_WINDOWS:
            return
        with self._lock:
            # Incrementing _op_seq also signals any in-flight _pause_worker to auto-resume.
            self._op_seq += 1
            apps = list(self._paused_apps)
            self._paused_apps.clear()
        if not apps:
            return
        threading.Thread(
            target=self._resume_worker, args=(apps,), daemon=True, name="gsmtc-resume"
        ).start()

    def _resume_worker(self, apps: list[str]) -> None:
        if not apps:
            return
        escaped = ",".join("'" + a.replace("'", "''") + "'" for a in apps)
        script = (
            self._PS_GSMTC_PREAMBLE
            + f"$targets = @({escaped}); "
            "foreach ($s in $mgr.GetSessions()) { "
            "  try { "
            "    $info = $s.GetPlaybackInfo(); "
            "    if ($null -ne $info -and ($targets -contains $s.SourceAppUserModelId) "
            "-and ($info.PlaybackStatus.ToString() -eq 'Paused')) { "
            "      $null = Await ($s.TryPlayAsync()) ([bool]) "
            "    } "
            "  } catch {} "
            "}"
        )
        try:
            subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
                capture_output=True, text=True, timeout=6, creationflags=_CREATE_NO_WINDOW,
            )
        except Exception as exc:
            log.warning("GSMTC resume failed: %s", exc)


class SystemAdapter(Protocol):
    """Abstract OS boundary for clean integration testing."""

    def is_locked(self) -> bool: ...
    def lock(self) -> bool: ...
    def wake_display(self) -> None: ...
    def set_dimmed(self, dim: bool, level: int) -> None: ...
    def restore_brightness(self) -> None: ...
    def pause_media(self) -> None: ...
    def resume_media(self) -> None: ...
    def find_sensitive_windows(self, keywords: list[str], fallback_fg: bool) -> list[WindowRect]: ...


class WindowsSystemAdapter:
    """Production Windows OS adapter."""

    def __init__(self) -> None:
        self.brightness = BrightnessManager()
        self.media = MediaController()

    def is_locked(self) -> bool:
        return is_workstation_locked()

    def lock(self) -> bool:
        return lock_workstation()

    def wake_display(self) -> None:
        wake_display()

    def set_dimmed(self, dim: bool, level: int) -> None:
        self.brightness.set_dimmed(dim, level)

    def restore_brightness(self) -> None:
        self.brightness.restore()

    def pause_media(self) -> None:
        self.media.pause_playing_async()

    def resume_media(self) -> None:
        self.media.resume_paused_async()

    def find_sensitive_windows(self, keywords: list[str], fallback_fg: bool) -> list[WindowRect]:
        return find_sensitive_windows(keywords, blur_foreground_fallback=fallback_fg)
