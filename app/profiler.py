"""What this PC has, and what is free right now: RAM, GPU memory, disk, and which programs hold the RAM.

Standard library only (ctypes on Windows). snapshot() is cheap enough to call once a second, except for the
GPU numbers, which start nvidia-smi (gpu=False leaves them out).
"""
import csv
import ctypes
import os
import platform
import shutil
import subprocess
from ctypes import wintypes

GB = 1_000_000_000
WINDOWS = os.name == "nt"


class _MemoryStatus(ctypes.Structure):
    _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
        (n, ctypes.c_uint64) for n in ("total", "free", "commit_total", "commit_free", "v_total", "v_free", "v_ext")]


class _PowerStatus(ctypes.Structure):
    _fields_ = [(n, ctypes.c_ubyte) for n in ("ac", "flag", "percent", "saver")] + [
        ("life", ctypes.c_uint32), ("full", ctypes.c_uint32)]


class _UnicodeString(ctypes.Structure):
    _fields_ = [("length", ctypes.c_ushort), ("maximum", ctypes.c_ushort), ("buffer", ctypes.c_void_p)]


class _ProcessInfo(ctypes.Structure):   # SYSTEM_PROCESS_INFORMATION, up to the fields read here
    _fields_ = [("next", ctypes.c_uint32), ("threads", ctypes.c_uint32), ("private_ws", ctypes.c_int64),
                ("faults", ctypes.c_uint32), ("threads_high", ctypes.c_uint32), ("cycles", ctypes.c_uint64),
                ("created", ctypes.c_int64), ("user", ctypes.c_int64), ("kernel", ctypes.c_int64),
                ("name", _UnicodeString), ("priority", ctypes.c_int32), ("pid", ctypes.c_void_p),
                ("parent", ctypes.c_void_p), ("handles", ctypes.c_uint32), ("session", ctypes.c_uint32)]


def memory():
    """{'total', 'free', 'commit_free'} in bytes. commit_free: what Windows can still promise, page file included."""
    if WINDOWS:
        status = _MemoryStatus(length=ctypes.sizeof(_MemoryStatus))
        if not ctypes.WinDLL("kernel32").GlobalMemoryStatusEx(ctypes.byref(status)):
            raise OSError("Windows did not report its memory")
        return {"total": status.total, "free": status.free, "commit_free": status.commit_free}
    pages = os.sysconf("SC_PAGE_SIZE")
    free = os.sysconf("SC_AVPHYS_PAGES") * pages
    return {"total": os.sysconf("SC_PHYS_PAGES") * pages, "free": free, "commit_free": free}


def battery():
    """{'on_battery', 'percent'}; percent is None on a PC without a battery."""
    if WINDOWS:
        s = _PowerStatus()
        if ctypes.WinDLL("kernel32").GetSystemPowerStatus(ctypes.byref(s)):
            return {"on_battery": s.ac == 0, "percent": s.percent if s.percent <= 100 and not s.flag & 128 else None}
    return {"on_battery": False, "percent": None}


def cpu():
    """{'name', 'cores', 'avx2'}: the released engine needs AVX2."""
    name, avx2 = platform.processor(), True
    if WINDOWS:
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                name = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
        avx2 = bool(ctypes.WinDLL("kernel32").IsProcessorFeaturePresent(40))   # PF_AVX2_INSTRUCTIONS_AVAILABLE
    return {"name": name, "cores": os.cpu_count() or 1, "avx2": avx2}


def nvidia_smi():
    found = shutil.which("nvidia-smi")
    if not found and WINDOWS:
        beside = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "nvidia-smi.exe")
        found = beside if os.path.isfile(beside) else None
    return found


def parse_gpus(text):
    """nvidia-smi's CSV rows as [{'name', 'total', 'free', 'compute', 'driver'}], sizes in bytes."""
    gpus = []
    for row in csv.reader(text.splitlines(), skipinitialspace=True):
        try:
            gpus.append({"name": row[0], "total": int(float(row[1])) << 20, "free": int(float(row[2])) << 20,
                         "compute": float(row[3]), "driver": row[4]})
        except (IndexError, ValueError):   # a header, an error line, a card that answers [N/A]
            continue
    return gpus


def gpus():
    """The NVIDIA cards, [] when there are none or the driver does not answer."""
    smi = nvidia_smi()
    if not smi:
        return []
    try:
        out = subprocess.run([smi, "--query-gpu=name,memory.total,memory.free,compute_cap,driver_version",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10,
                             creationflags=0x08000000 if WINDOWS else 0)   # no console window
    except (OSError, subprocess.SubprocessError):
        return []
    return parse_gpus(out.stdout) if out.returncode == 0 else []


def processes():
    """[{'pid', 'name', 'ram', 'session', 'parent'}]: every process and the RAM only it holds (Task Manager's number).
    One system call, so protected processes are in it too. [] where Windows does not answer."""
    if not WINDOWS:
        return []
    query = ctypes.WinDLL("ntdll").NtQuerySystemInformation
    query.argtypes = [ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ulong, ctypes.POINTER(ctypes.c_ulong)]
    query.restype = ctypes.c_long
    size, need = 1 << 20, ctypes.c_ulong()
    for _ in range(6):   # the list can grow between two calls
        buf = ctypes.create_string_buffer(size)
        status = query(5, buf, size, ctypes.byref(need))   # SystemProcessInformation
        if status == 0:
            break
        if status & 0xFFFFFFFF != 0xC0000004:   # not "the buffer is too small"
            return []
        size = max(size * 2, need.value + (1 << 16))
    else:
        return []
    found, at = [], 0
    while True:
        p = _ProcessInfo.from_buffer(buf, at)
        if p.pid:   # 0 is the idle process
            name = ctypes.wstring_at(p.name.buffer, p.name.length // 2) if p.name.buffer else "System"
            found.append({"pid": p.pid, "name": name, "ram": p.private_ws, "session": p.session,
                          "parent": p.parent or 0})
        if not p.next:
            return found
        at += p.next


def by_program(procs):
    """Processes with the same name added up, largest first: [{'name', 'ram', 'count', 'pids'}]."""
    groups = {}
    for p in procs:
        g = groups.setdefault(p["name"].lower(), {"name": p["name"], "ram": 0, "count": 0, "pids": []})
        g["ram"] += p["ram"]
        g["count"] += 1
        g["pids"].append(p["pid"])
    return sorted(groups.values(), key=lambda g: -g["ram"])


def disk_free(path):
    """Free bytes on the drive that holds path (which need not exist yet)."""
    path = os.path.abspath(path)
    while not os.path.exists(path):
        parent = os.path.dirname(path)
        if parent == path:
            return 0
        path = parent
    return shutil.disk_usage(path).free


def drives():
    """Fixed drives as [(root, free bytes)], most free first."""
    if not WINDOWS:
        return [("/", disk_free("/"))]
    kernel32, found = ctypes.WinDLL("kernel32"), []
    kernel32.GetDriveTypeW.argtypes = [wintypes.LPCWSTR]
    mask = kernel32.GetLogicalDrives()
    for i in range(26):
        root = f"{chr(65 + i)}:\\"
        if mask >> i & 1 and kernel32.GetDriveTypeW(root) == 3:   # DRIVE_FIXED
            try:
                found.append((root, shutil.disk_usage(root).free))
            except OSError:
                continue
    return sorted(found, key=lambda d: -d[1])


def snapshot(gpu=True, programs=False):
    snap = {"cpu": cpu(), "ram": memory(), "power": battery(), "gpus": gpus() if gpu else []}
    if programs:
        snap["programs"] = by_program(processes())
    return snap
