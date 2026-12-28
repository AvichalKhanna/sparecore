"""Closing other programs to make room, only when memory is short and only the ones the user picks.

Left out of the offer: Windows' own programs, services and other users' programs, terminals, and every program this one
was started from. A program with a window is asked to close, as its X button does; if its window stays open (it may be
asking to save something) it is left alone. What has no window, or outlives its window, is ended.
"""
import ctypes
import os
import sys
import time
from ctypes import wintypes

import profiler

BIG = 250_000_000   # bytes of RAM: below this, closing a program is not worth the question
TERMINALS = {"windowsterminal.exe", "openconsole.exe", "conhost.exe", "wezterm-gui.exe", "alacritty.exe", "mintty.exe",
             "conemu64.exe", "conemuc64.exe", "tabby.exe", "hyper.exe"}
DRIVERS = ("\\nvidia corporation\\", "\\amd\\", "\\intel\\", "\\windows defender\\")
QUERY, TERMINATE, SYNCHRONIZE = 0x1000, 0x0001, 0x00100000


def _kernel32():
    k = ctypes.WinDLL("kernel32")
    k.OpenProcess.argtypes, k.OpenProcess.restype = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD], wintypes.HANDLE
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    k.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    k.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, wintypes.LPDWORD]
    return k


def _path(kernel32, handle):
    text, size = ctypes.create_unicode_buffer(32768), wintypes.DWORD(32768)
    return text.value if kernel32.QueryFullProcessImageNameW(handle, 0, text, ctypes.byref(size)) else ""


def path_of(pid):
    """The program's file, or an empty string for a process that is gone or that this user may not look at."""
    kernel32 = _kernel32()
    handle = kernel32.OpenProcess(QUERY, False, pid)
    if not handle:
        return ""
    try:
        return _path(kernel32, handle)
    finally:
        kernel32.CloseHandle(handle)


def closable(procs, me, path_of=path_of, windows=None):
    """[{'name', 'path', 'ram', 'pids'}], largest first: what may be offered to the user for closing."""
    windows = (windows or os.environ.get("SystemRoot") or "C:\\Windows").lower().rstrip("\\") + "\\"
    by_pid = {p["pid"]: p for p in procs}
    if me not in by_pid:
        return []
    ours, pid = set(), me   # this program and what it was started from
    while pid in by_pid and pid not in ours:
        ours.add(pid)
        pid = by_pid[pid]["parent"]
    groups = {}
    for p in procs:
        if p["session"] != by_pid[me]["session"] or p["session"] == 0 or p["name"].lower() in TERMINALS:
            continue
        path = path_of(p["pid"])
        low = path.lower()
        if not path or low.startswith(windows) or any(d in low for d in DRIVERS):
            continue
        g = groups.setdefault(low, {"name": os.path.splitext(p["name"])[0], "path": path, "ram": 0, "pids": []})
        g["ram"] += p["ram"]
        g["pids"].append(p["pid"])
    return sorted((g for g in groups.values() if g["ram"] >= BIG and not ours & set(g["pids"])), key=lambda g: -g["ram"])


def picked(answer, count):
    """The positions meant by an answer such as "1 3", "1,3" or "all". Anything unclear means none."""
    words = answer.replace(",", " ").lower().split()
    if words in (["all"], ["a"]):
        return list(range(count))
    if not words or not all(w.isascii() and w.isdigit() and 1 <= int(w) <= count for w in words):
        return []
    return sorted({int(w) - 1 for w in words})


def _windows_of(pids):
    user32, found = ctypes.WinDLL("user32"), []
    kind = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user32.EnumWindows.argtypes = [kind, wintypes.LPARAM]
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, wintypes.LPDWORD]

    def look(window, _):
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(window, ctypes.byref(pid))
        if pid.value in pids and user32.IsWindowVisible(window):
            found.append(window)
        return True
    user32.EnumWindows(kind(look), 0)
    return found


def close(program, wait=6.0):
    """Closes one program from closable(). True once it is gone, False when it was left open."""
    pids = {pid for pid in program["pids"] if path_of(pid).lower() == program["path"].lower()}   # numbers get reused
    user32 = ctypes.WinDLL("user32")
    user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    for window in _windows_of(pids):
        user32.PostMessageW(window, 0x0010, 0, 0)   # WM_CLOSE
    end = time.monotonic() + wait
    while _windows_of(pids):
        if time.monotonic() > end:
            return False
        time.sleep(0.2)
    kernel32, gone = _kernel32(), True
    for pid in pids:
        handle = kernel32.OpenProcess(QUERY | TERMINATE | SYNCHRONIZE, False, pid)
        if not handle:
            continue   # it ended by itself, or it may not be ended; the check below tells
        if _path(kernel32, handle).lower() == program["path"].lower():
            kernel32.TerminateProcess(handle, 0)
        kernel32.CloseHandle(handle)
    end = time.monotonic() + 3
    while (gone := not any(path_of(pid).lower() == program["path"].lower() for pid in pids)) is False:
        if time.monotonic() > end:
            break
        time.sleep(0.1)
    return gone


def offer(say):
    """Asks which of the big programs to close, and closes those. True when at least one was closed."""
    if os.name != "nt" or not sys.stdin or not sys.stdin.isatty():
        return False
    found = closable(profiler.processes(), os.getpid())
    if not found:
        return False
    say("\nMemory is very low. These programs use the most, and closing some would help:")
    for i, p in enumerate(found, 1):
        many = f"  ({len(p['pids'])} processes)" if len(p["pids"]) > 1 else ""
        say(f"  {i}. {p['name']:24} {p['ram'] / profiler.GB:.1f} GB{many}")
    say("Save your work in them first: what is not saved can be lost.")
    try:
        chosen = picked(input("Close which? Numbers such as 1 2, or all. Enter closes none: "), len(found))
    except (EOFError, KeyboardInterrupt):
        say("")
        chosen = []
    if not chosen:
        say("Nothing was closed.\n")
        return False
    closed = 0
    for i in chosen:
        done = close(found[i])
        closed += done
        say(f"  {found[i]['name']}: " + ("closed" if done else "still open (it may be asking you something), so it was left alone"))
    say("")
    return closed > 0
