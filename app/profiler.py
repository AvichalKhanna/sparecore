"""What this PC has, and what is free right now: RAM, GPU memory, disk, and which programs hold the RAM.

Standard library only (ctypes on Windows). snapshot() is cheap enough to call once a second, except for the
GPU numbers, which start another program (gpu=False leaves them out).
"""
import csv
import ctypes
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from ctypes import wintypes
from pathlib import Path

GB = 1_000_000_000
WINDOWS, MAC = os.name == "nt", sys.platform == "darwin"
NVIDIA = 0x10DE   # its PCI vendor number


def _answer(*command):
    """What a small system program prints, or "" when it is missing or fails."""
    try:
        out = subprocess.run(command, capture_output=True, text=True, timeout=10,
                             creationflags=0x08000000 if WINDOWS else 0)   # no console window
    except (OSError, subprocess.SubprocessError):
        return ""
    return out.stdout if out.returncode == 0 else ""


def _read(path):
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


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
    """{'total', 'free', 'commit_free'} in bytes. free counts the file cache, which the system gives back when asked.
    commit_free: what Windows can still promise, page file included; 0 elsewhere (not a limit there)."""
    if WINDOWS:
        status = _MemoryStatus(length=ctypes.sizeof(_MemoryStatus))
        if not ctypes.WinDLL("kernel32").GlobalMemoryStatusEx(ctypes.byref(status)):
            raise OSError("Windows did not report its memory")
        return {"total": status.total, "free": status.free, "commit_free": status.commit_free}
    if MAC:
        total = int(_answer("sysctl", "-n", "hw.memsize") or 0)
        return {"total": total, "free": parse_vm_stat(_answer("vm_stat"), total), "commit_free": 0}
    kb = {name: int(size) for name, size in re.findall(r"^(\w+):\s+(\d+) kB", _read("/proc/meminfo"), re.M)}
    return {"total": kb["MemTotal"] * 1024, "free": kb.get("MemAvailable", kb["MemFree"]) * 1024, "commit_free": 0}


def parse_vm_stat(text, total=0):
    """macOS: bytes the system can give a program, from vm_stat's page counts. As Activity Monitor counts it: all of
    the memory but the programs' own (anonymous pages, less the purgeable ones), the wired pages and the compressor's.
    Cached files count as free, also the recently used ones on the active list: a model file another engine has just
    read (llama.cpp maps it) sits there, about all of the memory on a Mac that ran it. Without the anonymous count
    (old macOS) or the total: the free, inactive, speculative and purgeable pages."""
    size = re.search(r"page size of (\d+) bytes", text)
    if not size:
        return 0
    page = int(size[1])
    count = {name.lower(): int(n) for name, n in re.findall(r'^"?([A-Za-z][\w -]*?)"?:\s+(\d+)\.', text, re.M)}
    least = page * sum(count.get("pages " + k, 0) for k in ("free", "inactive", "speculative", "purgeable"))
    if not total or "anonymous pages" not in count or "pages wired down" not in count:
        return least
    held = (count["anonymous pages"] - count.get("pages purgeable", 0) + count["pages wired down"]
            + count.get("pages occupied by compressor", 0))
    return max(least, total - page * held)


def battery():
    """{'on_battery', 'percent'}; percent is None on a PC without a battery."""
    if WINDOWS:
        s = _PowerStatus()
        if ctypes.WinDLL("kernel32").GetSystemPowerStatus(ctypes.byref(s)):
            return {"on_battery": s.ac == 0, "percent": s.percent if s.percent <= 100 and not s.flag & 128 else None}
    elif MAC:
        text = _answer("pmset", "-g", "batt")
        percent = re.search(r"(\d+)%", text)
        return {"on_battery": "'Battery Power'" in text, "percent": int(percent[1]) if percent else None}
    else:
        for supply in Path("/sys/class/power_supply").glob("BAT*"):
            percent = _read(supply / "capacity").strip()
            return {"on_battery": _read(supply / "status").strip() == "Discharging",
                    "percent": int(percent) if percent.isdigit() else None}
    return {"on_battery": False, "percent": None}


def cpu():
    """{'name', 'cores', 'avx2'}: the engine is compiled for AVX2 or, on ARM, for the dot product instructions, and
    'avx2' says whether this processor has what its build needs."""
    name, avx2 = platform.processor(), True
    if MAC:
        name = _answer("sysctl", "-n", "machdep.cpu.brand_string").strip() or name
        avx2 = platform.machine() == "arm64" or "AVX2" in _answer("sysctl", "-n", "machdep.cpu.leaf7_features")
    elif not WINDOWS:
        info = _read("/proc/cpuinfo")
        model = re.search(r"^model name\s*:\s*(.+)$", info, re.M)
        name = model[1].strip() if model else name or platform.machine()
        avx2 = bool(re.search(r"^(flags|Features)\s*:.*\b(avx2|asimddp)\b", info, re.M))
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
    return parse_gpus(_answer(smi, "--query-gpu=name,memory.total,memory.free,compute_cap,driver_version",
                              "--format=csv,noheader,nounits"))


def vulkan_gpus():
    """The cards Vulkan reports (vulkan_devices.py), [] without Vulkan."""
    text = _answer(sys.executable, str(Path(__file__).with_name("vulkan_devices.py")))
    try:
        return [{**g, "api": "vulkan"} for g in json.loads(text or "[]")]
    except ValueError:
        return []


def all_gpus(backends):
    """Every graphics card an engine built with these backends can use. An NVIDIA card is listed once."""
    if "metal" in backends and MAC and platform.machine() == "arm64":
        ram = memory()
        return [{"name": cpu()["name"] + " GPU", "api": "metal", "integrated": True, "total": ram["total"], "free": ram["free"]}]
    cards = gpus() if "cuda" in backends else []
    if "vulkan" in backends:
        cards += [g for g in vulkan_gpus() if not (cards and g["vendor"] == NVIDIA)]
    return cards


def processes():
    """[{'pid', 'name', 'ram', 'session', 'parent'}]: every process and the RAM only it holds (Task Manager's number).
    One system call, so protected processes are in it too. [] where Windows does not answer. On macOS and Linux also
    'path' (the program's file, '' when it may not be read) and 'uid' (its user)."""
    if MAC:
        rows = [line.split(None, 4) for line in _answer("ps", "-axo", "pid=,ppid=,rss=,uid=,comm=").splitlines()]
        return [{"pid": int(r[0]), "name": os.path.basename(r[4]), "ram": int(r[2]) * 1024, "session": 0,
                 "parent": int(r[1]), "uid": int(r[3]), "path": r[4] if r[4].startswith("/") else ""}
                for r in rows if len(r) == 5 and r[3].isdigit()]
    if not WINDOWS:
        found = []
        for entry in Path("/proc").glob("[0-9]*"):
            status = dict(re.findall(r"^(\w+):\s*(.*)$", _read(entry / "status"), re.M))
            if "Name" in status:   # it can end while we look; a kernel thread has no memory lines
                kb = status.get("RssAnon", "0 kB").split()[0]
                try:
                    path = os.readlink(entry / "exe")
                except OSError:
                    path = ""   # another user's, or a kernel thread
                found.append({"pid": int(entry.name), "name": status["Name"], "ram": int(kb) * 1024, "session": 0,
                              "parent": int(status.get("PPid", 0)), "uid": int((status.get("Uid") or "-1").split()[0]),
                              "path": path})
        return found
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
    """Fixed drives as [(root, free bytes)], most free first; elsewhere than on Windows the home folder's."""
    if not WINDOWS:
        return [(str(Path.home()), disk_free(Path.home()))]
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


def snapshot(gpu=True, programs=False, backends=("cuda",)):
    snap = {"cpu": cpu(), "ram": memory(), "power": battery(), "gpus": all_gpus(backends) if gpu else []}
    if programs:
        snap["programs"] = by_program(processes())
    return snap
