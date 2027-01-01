"""The chat's own commands beyond the basics: /usage, /memory, /report. Kept apart from chat.py, which runs the turns."""
import csv
import io
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import ui as look

# ---------------------------------------------------------------- /usage
USAGE_FILE = "usage.json"


class Usage:
    """Tokens this chat sent to the model and got back, and the same since the first chat (home/usage.json).
    'Newly read' is an estimate: each request's prompt minus what the previous one left in the engine's cache."""
    def __init__(self, home):
        self.path = Path(home) / USAGE_FILE if home else None
        self.chat = {"requests": 0, "sent": 0, "new": 0, "generated": 0, "seconds": 0.0}
        self.started = time.time()
        self.prev = 0
        self.all = {"requests": 0, "sent": 0, "new": 0, "generated": 0, "seconds": 0.0, "chats": 0, "since": time.strftime("%Y-%m-%d")}
        if self.path and self.path.is_file():
            try:
                self.all.update(json.loads(self.path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                pass
        self.all["chats"] += 1
        self._save()

    def add(self, prompt, generated, seconds):
        new = max(0, prompt - self.prev) if self.prev else prompt
        self.prev = prompt + generated
        for d in (self.chat, self.all):
            d["requests"] += 1
            d["sent"] += prompt
            d["new"] += new
            d["generated"] += generated
            d["seconds"] += seconds
        self._save()

    def reset_context(self):
        self.prev = 0

    def _save(self):
        if self.path:
            try:
                self.path.write_text(json.dumps(self.all), encoding="utf-8")
            except OSError:
                pass

    def show(self, ui):
        def block(title, d):
            ui.write("\n  " + ui.c(look.BOLD, title) + "\n")
            rows = [("Requests to the model", f"{d['requests']:,}"),
                    ("Tokens generated", f"{d['generated']:,}"),
                    ("Prompt tokens sent", f"{d['sent']:,}  " + ui.c(look.GREY, "(the whole conversation, every request)")),
                    ("Newly read (estimate)", f"{d['new']:,}  " + ui.c(look.GREY, "(the rest came from the engine's cache)")),
                    ("Time generating", f"{d['seconds'] / 60:.1f} min")]
            if d["seconds"] > 0 and d["generated"]:
                rows.append(("Average speed", f"{d['generated'] / d['seconds']:.1f} tok/s"))
            for k, v in rows:
                ui.write(f"    {ui.c(look.GREY, f'{k:24}')}{v}\n")
        block("This chat", self.chat)
        block(f"All chats since {self.all.get('since', '?')}  ({self.all['chats']} chats)", self.all)
        ui.write("\n")


# ---------------------------------------------------------------- /memory
# never offered for closing: Windows itself, or this chat and its model
KEEP = {"system", "registry", "memory compression", "smss.exe", "csrss.exe", "wininit.exe", "winlogon.exe",
        "services.exe", "lsass.exe", "svchost.exe", "dwm.exe", "fontdrvhost.exe", "msmpeng.exe", "lsaiso.exe",
        "secure system", "system idle process", "conhost.exe", "sihost.exe", "ctfmon.exe", "explorer.exe",
        "windowsterminal.exe", "openconsole.exe", "powershell.exe", "pwsh.exe", "cmd.exe", "python.exe",
        "pythonw.exe", "qwen36.exe", "exec-core.exe", "claude.exe", "node.exe", "searchindexer.exe", "audiodg.exe",
        "nvcontainer.exe", "nvdisplay.container.exe", "spoolsv.exe", "taskhostw.exe", "runtimebroker.exe",
        "bash.exe", "sh.exe", "mintty.exe", "wsl.exe", "wslhost.exe"}   # shells, like cmd and PowerShell above
LABEL = {"qwen36.exe": "the model (SpareCore engine)", "exec-core.exe": "SpareCore tools", "python.exe": "Python (this chat among them)",
         "msedge.exe": "Microsoft Edge", "chrome.exe": "Google Chrome", "firefox.exe": "Firefox", "code.exe": "VS Code",
         "msedgewebview2.exe": "Edge WebView (used by other apps)", "explorer.exe": "Windows Explorer",
         "memory compression": "Windows memory compression", "svchost.exe": "Windows services",
         "msmpeng.exe": "Windows Defender", "dwm.exe": "Windows desktop", "onedrive.exe": "OneDrive",
         "teams.exe": "Teams", "ms-teams.exe": "Teams", "discord.exe": "Discord", "spotify.exe": "Spotify",
         "searchhost.exe": "Windows Search", "phoneexperiencehost.exe": "Phone Link", "widgets.exe": "Widgets"}


def _processes():
    """[(name, total MB, [pids])] largest first, a program's processes added together (tasklist: no extra packages)."""
    if os.name != "nt":
        out = subprocess.run(["ps", "-eo", "pid=,rss=,comm="], capture_output=True, text=True).stdout
        rows = []
        for line in out.splitlines():
            p = line.split(None, 2)
            if len(p) == 3:
                rows.append((os.path.basename(p[2]), int(p[0]), int(p[1]) / 1024))
    else:
        out = subprocess.run(["tasklist", "/FO", "CSV", "/NH"], capture_output=True, text=True,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
        rows = []
        for r in csv.reader(io.StringIO(out)):
            if len(r) >= 5:
                kb = "".join(ch for ch in r[4] if ch.isdigit())
                if kb and r[1].isdigit():
                    rows.append((r[0], int(r[1]), int(kb) / 1024))
    groups = {}
    for name, pid, mb in rows:
        g = groups.setdefault(name, [0.0, []])
        g[0] += mb
        g[1].append(pid)
    return sorted(((n, mb, pids) for n, (mb, pids) in groups.items()), key=lambda x: -x[1])


def _ram():
    if os.name == "nt":
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                        ("avail", ctypes.c_ulonglong), ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong),
                        ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("ae", ctypes.c_ulonglong)]
        m = MS()
        m.len = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.total / 2**30, m.avail / 2**30
    return None, None


def _key_wait(sec):
    """A key if one is pressed within sec seconds, else None (the live /memory refreshes in between)."""
    if os.name == "nt":
        import msvcrt
        end = time.time() + sec
        while time.time() < end:
            if msvcrt.kbhit():
                return look._read_key()
            time.sleep(0.05)
        return None
    import select
    return look._read_key() if select.select([sys.stdin], [], [], sec)[0] else None


def _memory_live(ui, top=15):
    """/memory in its dialog, live: the list refreshes every 1.5 s; the arrows pick a program, Enter or X closes
    the ones marked with a cross (forced, like Task Manager's End task); Windows and SpareCore's own are kept."""
    at, msg = 0, ""
    while True:
        total, free = _ram()
        shown = _processes()[:top]
        at = min(at, max(0, len(shown) - 1))
        big = max((mb for _, mb, _ in shown), default=1)
        out = []
        if total:
            used, w = total - free, 30
            fill = int(w * used / total)
            out.append("\n  " + ui.c(look.BOLD, "Memory") + f"  {used:.1f} of {total:.1f} GB in use, "
                       + ui.c(look.GREEN if free > 1.5 else look.YELLOW, f"{free:.1f} GB free") + ui.c(look.GREY, "   live") + "\n  "
                       + ui.c(look.BRAND, "\u2588" * fill) + ui.c(look.GREY, "\u2591" * (w - fill)) + "\n\n")
        for i, (name, mb, pids) in enumerate(shown):
            low = name.lower()
            kept = low in KEEP
            x = ui.c(look.GREY, "   ") if kept else ui.c(look.RED, " \u2715 ")
            ptr = ui.c(look.BRAND + look.BOLD, "\u276f") if i == at else " "
            bar = ui.c(look.BRAND, "\u2587" * max(1, int(12 * mb / big)))
            count = f" \u00d7{len(pids)}" if len(pids) > 1 else ""
            size = f"{mb / 1024 if mb >= 1024 else mb:7.1f} {'GB' if mb >= 1024 else 'MB'}"
            label = (name[:26] + count) if i != at else ui.c(look.BOLD, f"{name[:26] + count:31}")
            out.append(f" {ptr}{x}{label if i == at else f'{label:31}'} {size}  {bar:14}"
                       + ui.c(look.GREY, f" {LABEL.get(low, '')}" + (" (kept)" if kept else "")) + "\n")
        out.append("\n  " + ui.c(look.GREY, "\u2191\u2193 pick \u00b7 Enter or X closes a program marked \u2715 (forced: unsaved work is lost) \u00b7 Esc returns") + "\n")
        if msg:
            out.append("  " + msg + "\n")
        ui.panel_clear()
        ui.write("".join(out))
        ui.panel_dirty = False   # Esc leaves at once
        k = _key_wait(1.5)
        if k is None:
            continue
        if k in ("esc", "q", "Q"):
            return
        if k == "up":
            at = (at - 1) % max(1, len(shown))
        elif k == "down":
            at = (at + 1) % max(1, len(shown))
        elif k in ("enter", "x", "X") and shown:
            name, mb, pids = shown[at]
            if name.lower() in KEEP:
                msg = ui.c(look.GREY, f"{name} is kept: it is Windows itself or part of SpareCore")
                continue
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            if os.name == "nt":
                for pid in pids:
                    subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True, creationflags=flags)
            else:
                subprocess.run(["kill", "-9"] + [str(p) for p in pids], capture_output=True)
            time.sleep(0.6)
            gone = not any(n == name for n, _, _ in _processes())
            msg = (ui.c(look.GREEN, "\u2713") + f" {name} closed, about {mb:,.0f} MB freed") if gone else ui.c(look.RED, f"{name} is still running (it may need administrator rights)")


def memory(ui, top=15):
    if getattr(ui, "panel", None) and getattr(ui, "alt", False) and ui.live and sys.stdin.isatty():
        return _memory_live(ui, top)
    total, free = _ram()
    procs = _processes()
    if total:
        used = total - free
        w = 30
        fill = int(w * used / total)
        ui.write("\n  " + ui.c(look.BOLD, "Memory") + f"  {used:.1f} of {total:.1f} GB in use, "
                 + ui.c(look.GREEN if free > 1.5 else look.YELLOW, f"{free:.1f} GB free") + "\n  "
                 + ui.c(look.BRAND, "\u2588" * fill) + ui.c(look.GREY, "\u2591" * (w - fill)) + "\n\n")
    shown = procs[:top]
    big = max((mb for _, mb, _ in shown), default=1)
    for i, (name, mb, pids) in enumerate(shown, 1):
        low = name.lower()
        what = LABEL.get(low, "")
        tag = ui.c(look.GREY, " (kept)") if low in KEEP else ""
        bar = ui.c(look.BRAND, "\u2587" * max(1, int(12 * mb / big)))
        count = f" \u00d7{len(pids)}" if len(pids) > 1 else ""
        ui.write(f"  {i:2}. {name[:26] + count:31} {mb / 1024 if mb >= 1024 else mb:7.1f} {'GB' if mb >= 1024 else 'MB'}  {bar:14}"
                 + ui.c(look.GREY, f" {what}") + tag + "\n")
    closable = [p for p in shown if p[0].lower() not in KEEP]
    if not closable or not ui.live:
        ui.write("\n")
        return
    ui.write("\n")
    options = [f"{n}  ({mb:,.0f} MB{', ' + str(len(p)) + ' processes' if len(p) > 1 else ''})" for n, mb, p in closable] + ["Close nothing"]
    ui.write("  " + ui.c(look.BOLD, "Close a program to free its memory?") + ui.c(look.GREY, "  (programs marked kept are Windows or SpareCore)") + "\n")
    k = look.choose(ui, options, esc=len(options) - 1)
    if k >= len(closable):
        return
    name, mb, pids = closable[k]
    ui.write("  " + ui.c(look.YELLOW, f"Close {name}? Unsaved work in it will be lost.") + "\n")
    if look.choose(ui, ["Yes, close it", "No"], esc=1) != 0:
        return
    _close(ui, name, pids)


def _close(ui, name, pids):
    """Asked to close first (as the window's X would); forced only if it stays and the user says so."""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    if os.name == "nt":
        subprocess.run(["taskkill", "/IM", name], capture_output=True, creationflags=flags)
    else:
        subprocess.run(["kill"] + [str(p) for p in pids], capture_output=True)
    time.sleep(2)
    left = [p for n, _, p in _processes() if n == name]
    if not left:
        ui.write("  " + ui.c(look.GREEN, "\u2713") + f" {name} closed\n\n")
        return
    ui.write("  " + ui.c(look.YELLOW, f"{name} did not close when asked (it may be showing a save prompt).") + "\n")
    if look.choose(ui, ["Force it closed (unsaved work is lost)", "Leave it"], esc=1) == 0:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/IM", name], capture_output=True, creationflags=flags)
        else:
            subprocess.run(["kill", "-9"] + [str(p) for p in left[0]], capture_output=True)
        time.sleep(1)
        gone = not any(n == name for n, _, _ in _processes())
        ui.write("  " + (ui.c(look.GREEN, "\u2713") + f" {name} closed" if gone else ui.c(look.RED, f"{name} is still running")) + "\n\n")


# ---------------------------------------------------------------- /report
def report(ui, home, model, state, talk, engine_log=None):
    """A bug report written to home/reports: what went wrong (asked), the last messages, tool results, the
    engine's log, versions. Nothing is sent anywhere: the file is for the user to look at and pass on."""
    if not home:
        ui.note("no home folder: the report has nowhere to go", look.YELLOW)
        return
    ui.write("\n  " + ui.c(look.BOLD, "What went wrong?") + ui.c(look.GREY, "  (one line; Enter alone to skip)") + "\n")
    try:
        what = input("  " + look.ARROW + " ").strip()
    except (EOFError, KeyboardInterrupt):
        return
    folder = Path(home) / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / time.strftime("report_%Y-%m-%d_%H-%M-%S.md")
    lines = [f"# SpareCore bug report, {time.strftime('%Y-%m-%d %H:%M')}", "",
             f"**What went wrong:** {what or '(not said)'}", "",
             "## Setup", "",
             f"- model: {model}", f"- context: {state.used:,} of {state.ctx or '?'} tokens in use",
             f"- system: {platform.platform()}, Python {platform.python_version()}",
             f"- folder: {Path.cwd()}"]
    total, free = _ram()
    if total:
        lines.append(f"- memory: {free:.1f} of {total:.1f} GB free")
    for k in sorted(os.environ):
        if k.startswith(("SPARECORE_", "COLI_", "Q36")) and "KEY" not in k and "TOKEN" not in k:
            lines.append(f"- {k}={os.environ[k]}")
    lines += ["", "## Last messages", ""]
    for m in talk[-12:]:
        if m.get("role") == "system":
            continue
        body = m.get("content") or ""
        if m.get("tool_calls"):
            body += "\n" + "\n".join(f"call {c['function']['name']}: {c['function']['arguments'][:800]}" for c in m["tool_calls"])
        lines += [f"### {m.get('role')}{' (' + m['name'] + ')' if m.get('name') else ''}", "", "```", body[:3000], "```", ""]
    if engine_log and Path(engine_log).is_file():
        try:
            tail = Path(engine_log).read_text(encoding="utf-8", errors="replace").splitlines()[-80:]
            lines += ["## Engine log (last 80 lines)", "", "```", *tail, "```", ""]
        except OSError:
            pass
    path.write_text("\n".join(lines), encoding="utf-8")
    ui.write("  " + ui.c(look.GREEN, "\u2713") + f" Report saved: {path}\n"
             + ui.c(look.GREY, "    Nothing was sent anywhere. Check it for anything private before you share it.") + "\n\n")


# ---------------------------------------------------------------- /rewind: files as they were before each message
FILE_KEYS = ("path", "out", "output", "to", "dest", "target")
CHANGES = {"write_file", "edit_file", "create_artifact", "edit_document", "convert_document", "image_edit"}


class Rewind:
    """Before a tool changes a file, the file as it was (or that it did not exist) is kept in home/rewind, per user
    message. /rewind puts the files back and can drop the conversation from that message on. Changes made by shell
    commands and programs are not seen, so they are not undone."""
    def __init__(self, home):
        import shutil as _sh
        self.root = Path(home) / "rewind" / time.strftime("%Y%m%d_%H%M%S") if home else None
        self.turns = []   # [{"mark": len(talk) before the message, "text": message, "files": [(path, backup or None)]}]
        self._sh = _sh

    def begin(self, mark, text):
        self.turns.append({"mark": mark, "text": text, "files": []})

    def before(self, name, args):
        if name not in CHANGES or not self.turns or not self.root or not isinstance(args, dict):
            return
        turn = self.turns[-1]
        for k in FILE_KEYS:
            p = args.get(k)
            if not isinstance(p, str) or not p.strip():
                continue
            path = Path(os.path.expandvars(os.path.expanduser(p)))
            if any(f[0] == path for f in turn["files"]):
                continue   # kept once a message: its state before the message
            if path.is_file():
                if path.stat().st_size > 50 << 20:
                    continue
                keep = self.root / str(len(self.turns)) / f"{len(turn['files'])}_{path.name}"
                keep.parent.mkdir(parents=True, exist_ok=True)
                self._sh.copy2(path, keep)
                turn["files"].append((path, keep))
            elif not path.exists():
                turn["files"].append((path, None))

    def menu(self, ui):
        """Returns the talk mark to cut the conversation back to, or None."""
        if not self.turns:
            ui.note("nothing to rewind yet")
            return None
        recent = self.turns[-8:][::-1]
        opts = []
        for t in recent:
            n = len(t["files"])
            opts.append(f"{t['text'][:50]!s:52} " + (f"({n} file{'s' if n != 1 else ''} changed)" if n else "(no files changed)"))
        ui.write("\n  " + ui.c(look.BOLD, "Rewind to before which message?") + "\n")
        k = look.choose(ui, opts + ["Cancel"], esc=len(opts))
        if k >= len(opts):
            return None
        idx = len(self.turns) - 1 - k
        files = [f for t in self.turns[idx:] for f in t["files"]]
        what = look.choose(ui, ["Undo the file changes and the conversation from there",
                                "Undo the file changes only", "Undo the conversation only", "Cancel"], esc=3)
        if what == 3:
            return None
        if what in (0, 1):
            first_state = {}   # the oldest backup of each file: its state before that message
            for path, keep in files:
                first_state.setdefault(path, keep)
            for path, keep in first_state.items():
                try:
                    if keep is None:
                        if path.exists():
                            path.unlink()
                            ui.write(f"  {ui.c(look.RED, '-')} removed {path}\n")
                    else:
                        self._sh.copy2(keep, path)
                        mark = ui.c(look.GREEN, "\u21ba")
                        ui.write(f"  {mark} restored {path}\n")
                except OSError as e:
                    ui.write(f"  {ui.c(look.YELLOW, '!')} {path}: {e}\n")
            if not first_state:
                ui.note("no file changes to undo from there")
            ui.note("changes made by shell commands or programs are not undone")
        if what in (0, 2):
            mark = self.turns[idx]["mark"]
            del self.turns[idx:]
            return mark
        return None


# ---------------------------------------------------------------- /resume: sessions saved as messages
def save_talk(log, talk):
    """The conversation's messages beside its transcript (<session>.json): what /resume loads."""
    if log and getattr(log, "f", None):
        try:
            log.path.with_suffix(".json").write_text(json.dumps([m for m in talk if m.get("role") != "system"]), encoding="utf-8")
        except (OSError, TypeError):
            pass


def _from_markdown(text):
    """Messages back out of an older transcript that has no .json: its User and Assistant parts."""
    out, who, buf = [], None, []
    for line in text.splitlines() + ["## End"]:
        if line.startswith("## "):
            if who in ("User", "Assistant") and "".join(buf).strip():
                out.append({"role": "user" if who == "User" else "assistant", "content": "\n".join(buf).strip()})
            who, buf = line[3:].strip(), []
        else:
            buf.append(line)
    return out


def sessions(home, current=None):
    folder = Path(home) / "sessions" if home else None
    if not folder or not folder.is_dir():
        return []
    out = []
    for md in sorted(folder.glob("*.md"), key=lambda p: -p.stat().st_mtime):
        if current and md == current:
            continue
        js = md.with_suffix(".json")
        try:
            msgs = json.loads(js.read_text(encoding="utf-8")) if js.is_file() else _from_markdown(md.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        firsts = [m["content"] for m in msgs if m.get("role") == "user" and isinstance(m.get("content"), str) and not m["content"].startswith("(")]
        if firsts:
            out.append((md, msgs, firsts[0]))
    return out


def resume_menu(ui, home, current):
    found = sessions(home, current)[:12]
    if not found:
        ui.note("no earlier sessions to resume")
        return None
    opts = []
    for md, msgs, first in found:
        when = md.stem.replace("_", " ")[:16].replace("-", ":", 4).replace(":", "-", 2)
        n = sum(1 for m in msgs if m.get("role") == "user")
        opts.append(f"{when}  {first.splitlines()[0][:46]!s:47} {n} message{'s' if n != 1 else ''}")
    ui.write("\n  " + ui.c(look.BOLD, "Resume which session?") + "\n")
    k = look.choose(ui, opts + ["Cancel"], esc=len(opts))
    if k >= len(opts):
        return None
    return found[k]


# ---------------------------------------------------------------- /export, /copy
def export(ui, talk, arg=""):
    path = Path(arg).expanduser() if arg else Path.cwd() / time.strftime("conversation_%Y-%m-%d_%H-%M.md")
    if path.is_dir():
        path = path / time.strftime("conversation_%Y-%m-%d_%H-%M.md")
    lines = [f"# Conversation, {time.strftime('%Y-%m-%d %H:%M')}", ""]
    for m in talk:
        role = m.get("role")
        if role == "system":
            continue
        if role == "user":
            lines += ["## You", "", m.get("content") or "", ""]
        elif role == "assistant":
            if m.get("content"):
                lines += ["## Assistant", "", m["content"], ""]
            for c in m.get("tool_calls") or []:
                lines += [f"*Used {look.TOOL_NAMES.get(c['function']['name'], c['function']['name'])}*", ""]
        elif role == "tool":
            body = (m.get("content") or "").strip()
            lines += ["<details><summary>Result</summary>", "", "```", body[:4000], "```", "</details>", ""]
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines), encoding="utf-8")
        ui.write("  " + ui.c(look.GREEN, "\u2713") + f" Saved {path}\n")
    except OSError as e:
        ui.error(f"Could not save {path}: {e}")


def copy_text(text):
    """Text to the clipboard (Windows: the clipboard API; elsewhere pbcopy or xclip)."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        k, u = ctypes.windll.kernel32, ctypes.windll.user32
        k.GlobalAlloc.restype = wintypes.HGLOBAL
        k.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
        k.GlobalLock.restype = ctypes.c_void_p
        k.GlobalLock.argtypes = [wintypes.HGLOBAL]
        k.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
        u.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
        data = (text + "\0").encode("utf-16-le")
        if not u.OpenClipboard(None):
            return False
        try:
            u.EmptyClipboard()
            h = k.GlobalAlloc(0x0002, len(data))
            ptr = k.GlobalLock(h)
            ctypes.memmove(ptr, data, len(data))
            k.GlobalUnlock(h)
            return bool(u.SetClipboardData(13, h))
        finally:
            u.CloseClipboard()
    for cmd in (["pbcopy"], ["xclip", "-selection", "clipboard"], ["wl-copy"]):
        try:
            subprocess.run(cmd, input=text.encode(), check=True)
            return True
        except (OSError, subprocess.CalledProcessError):
            continue
    return False


# ---------------------------------------------------------------- /doctor
def doctor(ui, port, runtime, home):
    import shutil as _sh
    import urllib.request
    rows = []
    def check(name, ok, detail, fix=""):
        rows.append((name, ok, detail, fix))
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(f"http://127.0.0.1:{port}/v1/models", timeout=3) as r:
            ids = [m["id"] for m in json.loads(r.read()).get("data", [])]
        check("Model", True, f"answering on port {port}: {', '.join(ids)}")
    except Exception as e:
        check("Model", False, f"not answering on port {port} ({e})", "start it again with sparecore harness MODEL")
    if runtime:
        ok, out = runtime.call("process_list", "{}")
        check("Tools", ok, f"exec-core running, {len(runtime.tools)} tools" if ok else out, "" if ok else "restart the chat")
    else:
        check("Tools", False, "off", "SPARECORE_TOOLS=0 is set, or exec-core was not found")
    node = _sh.which("node")
    if node:
        v = subprocess.run([node, "--version"], capture_output=True, text=True).stdout.strip()
        check("Node.js", True, f"{v} (makes PowerPoint files)")
    else:
        check("Node.js", False, "not found: PowerPoint files cannot be made", "install Node.js 18 or newer")
    smi = _sh.which("nvidia-smi")
    if smi:
        q = subprocess.run([smi, "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True).stdout.strip().splitlines()
        if q:
            name, used, tot = [x.strip() for x in q[0].split(",")]
            check("GPU", True, f"{name}, {int(used) / 1024:.1f} of {int(tot) / 1024:.1f} GB in use")
    else:
        check("GPU", None, "no NVIDIA GPU found: the processor does the work")
    total, free = _ram()
    if total:
        check("Memory", free >= 1.0, f"{free:.1f} of {total:.1f} GB free", "" if free >= 1.0 else "/memory shows what to close")
    if home:
        du = _sh.disk_usage(Path(home).anchor or home)
        check("Disk", du.free > 5 << 30, f"{du.free / 2**30:.0f} GB free on {Path(home).anchor}", "" if du.free > 5 << 30 else "free some space: caches and models need room")
        sess = Path(home) / "sessions"
        n = len(list(sess.glob("*.md"))) if sess.is_dir() else 0
        check("Memory of chats", True, f"{n} sessions saved in {sess}")
    keys = [k for k in ("BRAVE_API_KEY", "SPARECORE_SEARCH_URL") if os.environ.get(k)]
    check("Web search", True if keys else None, "using " + ", ".join(keys) if keys else "free engines only: they can be slow or refuse at times",
          "" if keys else "set BRAVE_API_KEY for steadier search")
    ui.write("\n  " + ui.c(look.BOLD, "Checking the setup") + "\n\n")
    for name, ok, detail, fix in rows:
        mark = ui.c(look.GREEN, "\u2713") if ok else ui.c(look.YELLOW, "\u25cb") if ok is None else ui.c(look.RED, "\u2717")
        ui.write(f"  {mark} {ui.c(look.BOLD, f'{name:16}')} {detail}\n")
        if fix:
            ui.write(f"    {'':16} {ui.c(look.GREY, fix)}\n")
    ui.write("\n")


# ---------------------------------------------------------------- /init and project notes
NOTES = "SPARECORE.md"
INIT_PROMPT = ("Look through this folder ({cwd}): list it, read the main files (readme, build files, entry points). "
               "Then write " + NOTES + " in this folder with write_file: what the project is, how to build, run and test "
               "it, how it is laid out, and the conventions to follow. Keep it under 60 lines, facts only, nothing "
               "you did not see. If " + NOTES + " exists, improve it instead.")


def project_notes():
    p = Path.cwd() / NOTES
    if p.is_file():
        try:
            text = p.read_text(encoding="utf-8")[:6000]
            return [{"role": "user", "content": f"(Notes about this project, from {p}. Follow them.)\n\n{text}"},
                    {"role": "assistant", "content": "Noted. I will follow the project notes."}]
        except OSError:
            pass
    return []


# ---------------------------------------------------------------- /config
SETTINGS = [  # (setting, environment variable, values, what it does)
    ("Live preview in the browser", "SPARECORE_LIVE_PREVIEW", ["1", "0"], "decks and documents build live in a browser tab"),
    ("Smooth text", "SPARECORE_SMOOTH", ["1", "0"], "replies flow at an even pace"),
    ("Show thinking", "SPARECORE_SHOW_THINKING", ["0", "1"], "the model's thinking shown as it writes"),
    ("Pinned input bar", "SPARECORE_PLAIN_UI", ["0", "1"], "the bar fixed at the bottom (1: the plain layout); from the next chat"),
    ("Save transcripts", "SPARECORE_TRANSCRIPTS", ["1", "0"], "chats saved for /resume and recall; from the next chat"),
    ("RAM kept free (GB)", "SPARECORE_RESERVE_GB", ["1.0", "0.6", "1.5", "2.0"], "left for other programs; from the next model start"),
]
CONFIG = "config.json"


def load_config(home):
    """Saved settings into the environment; a variable set by hand wins."""
    p = Path(home) / CONFIG if home else None
    if p and p.is_file():
        try:
            for k, v in json.loads(p.read_text(encoding="utf-8")).items():
                os.environ.setdefault(k, str(v))
        except (OSError, ValueError):
            pass


def config(ui, home):
    p = Path(home) / CONFIG if home else None
    saved = {}
    if p and p.is_file():
        try:
            saved = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    at = 0
    while True:
        if hasattr(ui, "panel_clear"):
            ui.panel_clear()   # in a dialog: the menu drawn again in place after each change
        def now(var, values):
            return os.environ.get(var, values[0])
        def show(var, values):
            v = now(var, values)
            if values[0] in ("0", "1") and set(values) == {"0", "1"}:
                on = v == "1"
                if var == "SPARECORE_PLAIN_UI":
                    on = not on
                return "on" if on else "off"
            return v
        opts = [f"{name:30} {show(var, vals):5} {ui.c(look.GREY, what)}" for name, var, vals, what in SETTINGS]
        ui.write("\n  " + ui.c(look.BOLD, "Settings") + ui.c(look.GREY, "  (Enter changes one; saved for later chats)") + "\n")
        k = look.choose(ui, opts + ["Done"], esc=len(opts), start=at)
        if k >= len(opts):
            return
        at = k   # the pointer stays on the row just changed
        name, var, vals, _ = SETTINGS[k]
        cur = now(var, vals)
        nxt = vals[(vals.index(cur) + 1) % len(vals)] if cur in vals else vals[0]
        os.environ[var] = nxt
        saved[var] = nxt
        if p:
            try:
                p.write_text(json.dumps(saved, indent=1), encoding="utf-8")
            except OSError:
                pass


# ---------------------------------------------------------------- /permissions
def permissions(ui, runtime, allowed):
    if not runtime:
        ui.note("tools are off")
        return
    asks = sorted(runtime.ask)
    at = 0
    while True:
        if hasattr(ui, "panel_clear"):
            ui.panel_clear()   # in a dialog: the menu drawn fresh after each switch
        every = all(n in allowed for n in asks)   # the first row switches every tool at once
        top = f"{'All tools':16} " + (ui.c(look.GREEN, "allowed for this chat") + ui.c(look.GREY, "  (Enter: ask first again)") if every
                                      else ui.c(look.YELLOW, "allow every tool for this chat, without asking"))
        opts = [top] + [f"{look.TOOL_NAMES.get(n, n):16} " + (ui.c(look.GREEN, "allowed for this chat") if n in allowed else ui.c(look.GREY, "asks first"))
                        for n in asks]
        ui.write("\n  " + ui.c(look.BOLD, "Permissions") + ui.c(look.GREY, "  (Enter switches one; the rest of the tools only read, and run at once)") + "\n")
        k = look.choose(ui, opts + ["Done"], esc=len(opts), start=at)
        if k >= len(opts):
            return
        at = k
        if k == 0:
            if every:
                allowed.difference_update(set(asks) | look.WEB_GROUP)
            else:
                allowed.update(set(asks) | look.WEB_GROUP)
            continue
        n = asks[k - 1]
        group = look.WEB_GROUP if n in look.WEB_GROUP else {n}   # the web tools go together
        if n in allowed:
            allowed.difference_update(group)
        else:
            allowed.update(group)
