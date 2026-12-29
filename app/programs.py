"""Closing other programs to make room, only the ones the user picks: offered when memory is short, and on asking
(sparecore cleanup).

Left out of the offer: the system's own programs, services and other users' programs, terminals, and every program this
one was started from. On Windows a program with a window is asked to close, as its X button does; if its window stays
open (it may be asking to save something) it is left alone. What has no window, or outlives its window, is ended. On a
Mac an app is asked to quit, as Cmd+Q does; other programs on macOS and Linux get SIGTERM, the polite request. What
does not end is left alone: nothing is killed there.
"""
import ctypes
import os
import re
import signal
import subprocess
import sys
import time

if os.name == "nt":
    from ctypes import wintypes

import profiler

BIG = 250_000_000   # bytes of RAM: below this, closing a program is not worth the question
TERMINALS = {"windowsterminal.exe", "openconsole.exe", "conhost.exe", "wezterm-gui.exe", "alacritty.exe", "mintty.exe",
             "conemu64.exe", "conemuc64.exe", "tabby.exe", "hyper.exe"}
DRIVERS = ("\\nvidia corporation\\", "\\amd\\", "\\intel\\", "\\windows defender\\")
QUERY, TERMINATE, SYNCHRONIZE = 0x1000, 0x0001, 0x00100000
# macOS and Linux: the system's folders, the desktop's own programs and the terminals
SYSTEM_DIRS = ("/System/", "/usr/libexec/", "/usr/sbin/", "/sbin/", "/Library/Apple/", "/usr/lib/systemd/",
               "/lib/systemd/", "/usr/bin/gnome-", "/usr/libexec/gnome-")
DESKTOP = {"windowserver", "finder", "dock", "loginwindow", "systemuiserver", "controlcenter", "kernel_task",
           "spotlight", "notificationcenter", "systemd", "gnome-shell", "xorg", "xwayland", "kwin_x11", "kwin_wayland",
           "plasmashell", "pipewire", "wireplumber", "pulseaudio", "dbus-daemon", "dbus-broker", "gdm", "sddm",
           "lightdm", "mutter", "cinnamon", "xfwm4", "xfce4-panel", "nautilus", "tracker-miner-fs-3", "sshd", "tmux",
           "screen", "login", "bash", "zsh", "sh", "fish"}
POSIX_TERMINALS = {"terminal", "iterm2", "gnome-terminal-server", "konsole", "xterm", "kitty", "alacritty", "wezterm-gui",
                   "tilix", "xfce4-terminal", "terminator", "ghostty", "warp"}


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


def app_of(path):
    """macOS: the app bundle a program belongs to (its helpers too: Chrome's are inside Chrome.app), else ''."""
    m = re.match(r"(.*?/[^/]+\.app)/", path)
    return m[1] if m else ""


def closable_posix(procs, me, uid):
    """macOS and Linux: closable()'s answer. The user's own programs, an app's helpers counted with the app."""
    by_pid = {p["pid"]: p for p in procs}
    ours, pid = set(), me
    while pid in by_pid and pid not in ours:
        ours.add(pid)
        pid = by_pid[pid]["parent"]
    groups = {}
    for p in procs:
        path, name = p.get("path") or "", p["name"].lower()
        if p.get("uid") != uid or not path or p["pid"] in ours or name in DESKTOP or name in POSIX_TERMINALS:
            continue
        if path.startswith(SYSTEM_DIRS) or path.startswith("/Applications/Utilities/Terminal.app"):
            continue
        app = app_of(path)
        if app and os.path.basename(app)[:-4].lower() in POSIX_TERMINALS | DESKTOP:
            continue
        key = app or path
        g = groups.setdefault(key, {"name": os.path.basename(app)[:-4] if app else p["name"], "path": key,
                                    "app": bool(app), "ram": 0, "pids": []})
        g["ram"] += p["ram"]
        g["pids"].append(p["pid"])
    ancestors = {by_pid[p]["path"] for p in ours if by_pid.get(p, {}).get("path")}
    return sorted((g for g in groups.values() if g["ram"] >= BIG and not any(a.startswith(g["path"]) for a in ancestors)),
                  key=lambda g: -g["ram"])


def closable(procs, me, path_of=path_of, windows=None):
    """[{'name', 'path', 'ram', 'pids'}], largest first: what may be offered to the user for closing."""
    if os.name != "nt" and path_of is globals()["path_of"]:
        return closable_posix(procs, me, os.getuid())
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


def _alive(pid, path):
    """macOS and Linux: whether pid is still that program (numbers get reused)."""
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    if sys.platform == "darwin":
        out = subprocess.run(["ps", "-o", "stat=,comm=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
        state, _, comm = out.partition(" ")
        if not out or state.startswith("Z"):   # gone, or ended and only waiting to be collected
            return False
        return comm.strip().startswith(path) if path else True
    try:
        return os.readlink(f"/proc/{pid}/exe").startswith(path)
    except OSError:
        return False


def close_posix(program, wait=8.0):
    pids = [pid for pid in program["pids"] if _alive(pid, program["path"])]
    if program.get("app") and sys.platform == "darwin":
        name = os.path.basename(program["path"])[:-4].replace('"', "")
        subprocess.run(["osascript", "-e", f'tell application "{name}" to quit'], capture_output=True, timeout=30)
    else:
        for pid in pids:
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
    end = time.monotonic() + wait
    while any(_alive(pid, program["path"]) for pid in pids):
        if time.monotonic() > end:
            return False
        time.sleep(0.2)
    return True


def close(program, wait=6.0):
    """Closes one program from closable(). True once it is gone, False when it was left open."""
    if os.name != "nt":
        return close_posix(program)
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


def offer(say, intro="\nMemory is very low. These programs use the most, and closing some would help:", found=None,
          top=12):
    """Asks which of the big programs to close, and closes those. True when at least one was closed."""
    if not sys.stdin or not sys.stdin.isatty():
        return False
    found = (closable(profiler.processes(), os.getpid()) if found is None else found)[:top]
    if not found:
        return False
    say(intro)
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
