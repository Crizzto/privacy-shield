"""Zero-dependency Windows process resource telemetry, power status, and EcoQoS."""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import os
import time
from dataclasses import dataclass

_IS_WINDOWS = os.name == "nt"

if _IS_WINDOWS:
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _psapi = ctypes.WinDLL("psapi", use_last_error=True)

    _kernel32.GetCurrentProcess.argtypes = []
    _kernel32.GetCurrentProcess.restype = wt.HANDLE

    class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", wt.DWORD),
            ("PageFaultCount", wt.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    class _PROCESS_POWER_THROTTLING_STATE(ctypes.Structure):
        _fields_ = [
            ("Version", wt.ULONG),
            ("ControlMask", wt.ULONG),
            ("StateMask", wt.ULONG),
        ]

    class _SYSTEM_POWER_STATUS(ctypes.Structure):
        _fields_ = [
            ("ACLineStatus", wt.BYTE),
            ("BatteryFlag", wt.BYTE),
            ("BatteryLifePercent", wt.BYTE),
            ("SystemStatusFlag", wt.BYTE),
            ("BatteryLifeTime", wt.DWORD),
            ("BatteryFullLifeTime", wt.DWORD),
        ]

    _psapi.GetProcessMemoryInfo.argtypes = [
        wt.HANDLE,
        ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
        wt.DWORD,
    ]
    _psapi.GetProcessMemoryInfo.restype = wt.BOOL

    _kernel32.GetProcessTimes.argtypes = [
        wt.HANDLE,
        ctypes.POINTER(wt.FILETIME),
        ctypes.POINTER(wt.FILETIME),
        ctypes.POINTER(wt.FILETIME),
        ctypes.POINTER(wt.FILETIME),
    ]
    _kernel32.GetProcessTimes.restype = wt.BOOL

    _kernel32.SetPriorityClass.argtypes = [wt.HANDLE, wt.DWORD]
    _kernel32.SetPriorityClass.restype = wt.BOOL

    _kernel32.SetProcessInformation.argtypes = [
        wt.HANDLE,
        wt.DWORD,
        ctypes.c_void_p,
        wt.DWORD,
    ]
    _kernel32.SetProcessInformation.restype = wt.BOOL

    _kernel32.GetSystemPowerStatus.argtypes = [ctypes.POINTER(_SYSTEM_POWER_STATUS)]
    _kernel32.GetSystemPowerStatus.restype = wt.BOOL

_BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
_PROCESS_POWER_THROTTLING = 4
_PROCESS_POWER_THROTTLING_CURRENT_VERSION = 1
_PROCESS_POWER_THROTTLING_EXECUTION_SPEED = 0x1


@dataclass(frozen=True)
class PowerStatus:
    on_ac: bool | None
    battery_pct: int | None
    battery_saver: bool


@dataclass(frozen=True)
class ResourceSnapshot:
    rss_mb: float
    private_mb: float
    cpu_percent: float
    eco_qos_active: bool


def enable_efficiency_mode() -> bool:
    """Apply Windows 11 EcoQoS (Efficiency Mode) and Below-Normal priority."""
    if not _IS_WINDOWS:
        return False
    hproc = _kernel32.GetCurrentProcess()
    _kernel32.SetPriorityClass(hproc, _BELOW_NORMAL_PRIORITY_CLASS)
    state = _PROCESS_POWER_THROTTLING_STATE(
        Version=_PROCESS_POWER_THROTTLING_CURRENT_VERSION,
        ControlMask=_PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
        StateMask=_PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
    )
    ok = bool(
        _kernel32.SetProcessInformation(
            hproc,
            _PROCESS_POWER_THROTTLING,
            ctypes.byref(state),
            ctypes.sizeof(state),
        )
    )
    return ok


def get_power_status() -> PowerStatus:
    """Query AC/Battery/Battery-Saver status via kernel32."""
    if not _IS_WINDOWS:
        return PowerStatus(on_ac=True, battery_pct=None, battery_saver=False)
    sps = _SYSTEM_POWER_STATUS()
    if not _kernel32.GetSystemPowerStatus(ctypes.byref(sps)):
        return PowerStatus(on_ac=None, battery_pct=None, battery_saver=False)

    on_ac: bool | None
    if sps.ACLineStatus == 1:
        on_ac = True
    elif sps.ACLineStatus == 0:
        on_ac = False
    else:
        on_ac = None

    pct = int(sps.BatteryLifePercent) if sps.BatteryLifePercent <= 100 else None
    saver = bool(sps.SystemStatusFlag & 1)
    return PowerStatus(on_ac=on_ac, battery_pct=pct, battery_saver=saver)


def get_memory_mb() -> tuple[float, float]:
    """Return (working_set_mb, private_commit_mb) for the current process."""
    if not _IS_WINDOWS:
        return (0.0, 0.0)
    pmc = _PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(pmc)
    hproc = _kernel32.GetCurrentProcess()
    if not _psapi.GetProcessMemoryInfo(hproc, ctypes.byref(pmc), pmc.cb):
        return (0.0, 0.0)
    return (
        pmc.WorkingSetSize / (1024.0 * 1024.0),
        pmc.PagefileUsage / (1024.0 * 1024.0),
    )


def _process_cpu_seconds() -> float:
    if not _IS_WINDOWS:
        return time.process_time()
    c, e, k, u = wt.FILETIME(), wt.FILETIME(), wt.FILETIME(), wt.FILETIME()
    hproc = _kernel32.GetCurrentProcess()
    if not _kernel32.GetProcessTimes(
        hproc, ctypes.byref(c), ctypes.byref(e), ctypes.byref(k), ctypes.byref(u)
    ):
        return time.process_time()
    kt = (k.dwHighDateTime << 32) | k.dwLowDateTime
    ut = (u.dwHighDateTime << 32) | u.dwLowDateTime
    return (kt + ut) / 1e7


class ResourceMonitor:
    """Tracks rolling process CPU% and RAM without external dependencies."""

    def __init__(self, eco_qos_active: bool = False) -> None:
        self._eco_qos = eco_qos_active
        self._ncpu = max(1, os.cpu_count() or 1)
        self._last_wall = time.monotonic()
        self._last_cpu = _process_cpu_seconds()
        self._last_cpu_pct = 0.0

    def sample(self) -> ResourceSnapshot:
        now = time.monotonic()
        cpu_now = _process_cpu_seconds()
        dt = now - self._last_wall
        if dt >= 0.5:
            dcpu = max(0.0, cpu_now - self._last_cpu)
            self._last_cpu_pct = min(100.0, (dcpu / (dt * self._ncpu)) * 100.0)
            self._last_wall = now
            self._last_cpu = cpu_now
        rss, priv = get_memory_mb()
        return ResourceSnapshot(
            rss_mb=round(rss, 1),
            private_mb=round(priv, 1),
            cpu_percent=round(self._last_cpu_pct, 2),
            eco_qos_active=self._eco_qos,
        )
