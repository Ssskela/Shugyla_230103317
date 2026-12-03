import ctypes
import hashlib
import json
import os
import socket
from ctypes import wintypes
from pathlib import Path

try:
    import resource
except ImportError:
    resource = None


def get_machine_seed(worker_id: int) -> str:
    try:
        user = os.getlogin()
    except OSError:
        user = os.environ.get("USERNAME", os.environ.get("USER", "student"))
    host = os.uname().nodename if hasattr(os, "uname") else socket.gethostname()
    raw = f"{host}:{user}:{worker_id}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]



def _win32_rusage() -> dict:
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)

    kernel32.GetCurrentProcess.restype = wintypes.HANDLE

    kernel32.GetProcessTimes.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(wintypes.FILETIME),
        ctypes.POINTER(wintypes.FILETIME),
        ctypes.POINTER(wintypes.FILETIME),
        ctypes.POINTER(wintypes.FILETIME),
    ]
    kernel32.GetProcessTimes.restype = wintypes.BOOL

    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
        wintypes.DWORD,
    ]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

    h_proc = kernel32.GetCurrentProcess()

    creation = wintypes.FILETIME()
    exit_t = wintypes.FILETIME()
    kernel_t = wintypes.FILETIME()
    user_t = wintypes.FILETIME()

    if not kernel32.GetProcessTimes(
        h_proc,
        ctypes.byref(creation),
        ctypes.byref(exit_t),
        ctypes.byref(kernel_t),
        ctypes.byref(user_t),
    ):
        raise ctypes.WinError(ctypes.get_last_error())

    def ft_to_sec(ft):
        val = (ft.dwHighDateTime << 32) | ft.dwLowDateTime
        return val / 10_000_000

    pmc = _PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(pmc)

    if not psapi.GetProcessMemoryInfo(
        h_proc, ctypes.byref(pmc), pmc.cb
    ):
        raise ctypes.WinError(ctypes.get_last_error())

    return {
        "self_utime": ft_to_sec(user_t),
        "self_stime": ft_to_sec(kernel_t),
        "self_maxrss": pmc.PeakWorkingSetSize // 1024,
        "self_nvcsw": 0,
        "self_nivcsw": 0,
        "child_utime": 0.0,
        "child_stime": 0.0,
        "child_maxrss": 0,
        "child_nvcsw": 0,
        "child_nivcsw": 0,
    }


def get_rusage_snapshot() -> dict:
    if resource is None:
        return _win32_rusage()
    self_ru = resource.getrusage(resource.RUSAGE_SELF)
    child_ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    return {
        "self_utime": self_ru.ru_utime,
        "self_stime": self_ru.ru_stime,
        "self_maxrss": self_ru.ru_maxrss,
        "self_nvcsw": self_ru.ru_nvcsw,
        "self_nivcsw": self_ru.ru_nivcsw,
        "child_utime": child_ru.ru_utime,
        "child_stime": child_ru.ru_stime,
        "child_maxrss": child_ru.ru_maxrss,
        "child_nvcsw": child_ru.ru_nvcsw,
        "child_nivcsw": child_ru.ru_nivcsw,
    }


def compute_rusage_delta(before: dict, after: dict) -> dict:
    return {
        "parent_utime_s": round(after["self_utime"] - before["self_utime"], 6),
        "parent_stime_s": round(after["self_stime"] - before["self_stime"], 6),
        "children_utime_s": round(after["child_utime"] - before["child_utime"], 6),
        "children_stime_s": round(after["child_stime"] - before["child_stime"], 6),
        "peak_rss_parent_kb": after["self_maxrss"],
        "peak_rss_children_kb": after["child_maxrss"],
        "parent_nvcsw": after["self_nvcsw"] - before["self_nvcsw"],
        "parent_nivcsw": after["self_nivcsw"] - before["self_nivcsw"],
        "children_nvcsw": after["child_nvcsw"] - before["child_nvcsw"],
        "children_nivcsw": after["child_nivcsw"] - before["child_nivcsw"],
    }


def compute_gustafson_metrics(p: int, t_p: float, t_1_baseline: float, t_serial: float) -> dict:
    alpha_p = t_serial / t_p if t_p > 0 else 0.0
    e_weak = t_1_baseline / t_p if t_p > 0 else 0.0
    s_scaled = p - alpha_p * (p - 1)
    return {
        "alpha_p": round(alpha_p, 6),
        "E_weak": round(e_weak, 6),
        "S_scaled": round(s_scaled, 6),
    }


def append_jsonl(filepath: str, record: dict) -> None:
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
        f.flush()
        os.fsync(f.fileno())