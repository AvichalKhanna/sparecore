"""The engine strip under the input bar: where the model lives right now, measured, not estimated.
GPU memory (nvidia-smi), the engine's RAM (its working set) and how fast it reads the disk (its I/O counters: the
experts streaming from the SSD), and the writing speed. A thread samples every 1.5 s and redraws the strip in place.
Windows only for the process counters; elsewhere the strip shows what it can."""
import os
import shutil
import subprocess
import threading
import time

BLOCKS = " \u258f\u258e\u258d\u258c\u258b\u258a\u2589\u2588"
SPARK = "\u2581\u2582\u2583\u2584\u2585\u2586\u2587\u2588"


def bar(frac, cells=5):
    """A bar of eighths: 0..1 in `cells` characters."""
    frac = max(0.0, min(1.0, frac))
    full = frac * cells
    whole = int(full)
    part = int((full - whole) * 8)
    return ("\u2588" * whole + (BLOCKS[part] if whole < cells and part else "")).ljust(cells)


def spark(values, n=8):
    vals = list(values)[-n:]
    if not vals:
        return ""
    top = max(vals) or 1
    return "".join(SPARK[min(7, int(v / top * 7.999))] if v > 0 else " " for v in vals)


def gb(n):
    return f"{n / 2**30:.1f}G"


class _Proc:
    """The engine process's working set and bytes read, through the Windows API (no extra packages)."""
    def __init__(self, name="qwen36.exe"):
        self.name, self.pid, self.h = name, None, None

    def _find(self):
        try:
            out = subprocess.run(["tasklist", "/FI", f"IMAGENAME eq {self.name}", "/FO", "CSV", "/NH"], capture_output=True,
                                 text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), timeout=5).stdout
        except (OSError, subprocess.TimeoutExpired):
            return
        for line in out.splitlines():
            parts = [p.strip('"') for p in line.split('","')]
            if len(parts) > 1 and parts[1].isdigit():
                self.pid = int(parts[1])
                import ctypes
                self.h = ctypes.windll.kernel32.OpenProcess(0x1000 | 0x0400, False, self.pid)   # limited query + VM read
                return

    def sample(self):
        """(working set bytes, bytes read so far) or None."""
        if os.name != "nt":
            return None
        if not self.h:
            self._find()
            if not self.h:
                return None
        import ctypes
        from ctypes import wintypes

        class IO(ctypes.Structure):
            _fields_ = [(n, ctypes.c_ulonglong) for n in ("ro", "wo", "oo", "rb", "wb", "ob")]

        class MEM(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("pf", wintypes.DWORD)] + [(n, ctypes.c_size_t) for n in
                        ("peak_ws", "ws", "qpp", "qp", "qnpp", "qnp", "pagefile", "peak_pagefile")]
        io, mem = IO(), MEM()
        mem.cb = ctypes.sizeof(MEM)
        ok1 = ctypes.windll.kernel32.GetProcessIoCounters(self.h, ctypes.byref(io))
        ok2 = ctypes.windll.psapi.GetProcessMemoryInfo(self.h, ctypes.byref(mem), mem.cb)
        if not (ok1 and ok2):
            self.h = None   # the engine restarted: found again next time
            return None
        return mem.ws, io.rb


def _ram_total():
    if os.name != "nt":
        return None
    import ctypes

    class MS(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                    ("avail", ctypes.c_ulonglong)] + [(n, ctypes.c_ulonglong) for n in ("tp", "ap", "tv", "av", "ae")]
    m = MS()
    m.len = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.total, m.avail


class Meter:
    """Samples the machine and keeps what the strip shows; `speeds` gets the writing speed of each reply."""
    def __init__(self):
        self.proc = _Proc()
        self.smi = shutil.which("nvidia-smi")
        self.gpu = None          # (used, total) bytes
        self.ram = None          # (engine's working set, total) bytes
        self.ssd = []            # bytes a second, recent samples
        self.speeds = []         # tok/s of recent replies (and of the one being written)
        self.live = None         # [tokens, since] of the reply being written
        self.port = None         # the server's port: the engine's own token rate while it writes (/health live)
        self.engine_now = None   # (tok/s over its last 32 tokens, when read)
        self._last = None
        self._gpu_at = 0.0
        self.halt = threading.Event()
        self.on_change = None

    def start(self, on_change):
        self.on_change = on_change
        threading.Thread(target=self._run, daemon=True).start()

    def stop(self):
        self.halt.set()

    # ---- the writing speed, from the chat
    def token(self):
        """A token written: the live speed is over the last two seconds."""
        now = time.monotonic()
        if self.live is None:
            self.live = []
        self.live.append(now)
        while self.live and now - self.live[0] > 2.0:
            self.live.pop(0)

    def reply_done(self, speed):
        self.live = None
        if speed:
            self.speeds.append(speed)
            self.speeds = self.speeds[-12:]

    def speed_now(self):
        # the engine counts every token; the chat sees pieces, and a file being written comes in fewer, bigger ones
        # (the server holds text while it checks for the end of a field), which made the speed look 2-4x too low
        if self.live and self.engine_now and time.monotonic() - self.engine_now[1] < 3:
            return self.engine_now[0]
        if self.live:
            now = time.monotonic()
            span = now - self.live[0]
            if now - self.live[-1] > 2.0:   # nothing for a while (a tool runs, the prompt is read)
                return 0.0
            if len(self.live) > 2 and span > 0.4:
                return (len(self.live) - 1) / span
        return self.speeds[-1] if self.speeds else None

    # ---- sampling
    def _run(self):
        while not self.halt.wait(0.5 if self.live else 1.5):   # twice a second while the model writes
            try:
                self.sample()
            except Exception:
                continue
            if self.on_change:
                try:
                    self.on_change()
                except Exception:
                    pass

    def sample(self):
        now = time.monotonic()
        if self.live and self.port:
            try:
                import json, urllib.request
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=1) as r:
                    live = json.loads(r.read()).get("live") or []
                w = [x for x in live if x.get("state") == "writing" and x.get("tokens", 0) > 4]
                self.engine_now = (max(float(x.get("tok_s_now") or 0) for x in w), now) if w else None
            except Exception:
                self.engine_now = None
        s = self.proc.sample()
        tot = _ram_total()
        if s:
            ws, rb = s
            self.engine_ws = ws
            if self._last:
                dt = now - self._last[0]
                if dt > 0:
                    self.ssd.append(max(0, rb - self._last[1]) / dt)
                    self.ssd = self.ssd[-8:]
            self._last = (now, rb)
        if tot:   # the PC's RAM in use, as Task Manager shows it: the engine's own working set leaves out the
            self.ram = (tot[0] - tot[1], tot[0])   # model's mapped file and the file cache, so it reads far too low
        if self.smi and now - self._gpu_at > 3:
            self._gpu_at = now
            try:
                out = subprocess.run([self.smi, "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=5,
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.strip().splitlines()
                if out:
                    used, total = (int(x) for x in out[0].split(","))
                    self.gpu = (used * 2**20, total * 2**20)
            except (OSError, ValueError, subprocess.TimeoutExpired):
                self.smi = None

    def strip(self, c, look):
        """The strip's text: c(style, text) colours it."""
        parts = []
        if self.gpu:
            u, t = self.gpu
            parts.append(c(look.GREY, "GPU ") + c(look.BRAND, bar(u / t)) + " " + gb(u))
        if self.ram:
            u, t = self.ram
            parts.append(c(look.GREY, "RAM ") + c(look.ACORN, bar(u / t)) + f" {(t - u) / 2**30:.1f}G free")   # the bar: how full; the number: what is left
        if self.ssd:
            rate = self.ssd[-1]
            shown = f"{rate / 2**20:.0f}MB/s" if rate >= 2**20 else "idle"
            parts.append(c(look.GREY, "SSD ") + c(look.ACORN, spark(self.ssd, 5)) + " " + shown)
        sp = self.speed_now()
        if sp is not None:
            parts.append(c(look.BOLD, f"{sp:.1f} tok/s") + " " + c(look.BRAND, spark(self.speeds + ([sp] if self.live else []), 6)))
        sep = c(look.GREY, "  \u2502  ")
        return sep.join(parts)
