"""The tools behind `sparecore harness`: exec-core (a Rust program) runs them; this file starts it, asks the user before a
tool that changes something, and hands the results back to the model.

The system prompt and the tools' descriptions are the same text in every run, so the engine reads them once and keeps
them on disk (its system-prompt cache): a later chat starts without reading them again."""
import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXE = "exec-core.exe" if os.name == "nt" else "exec-core"

# fixed text: no date, no folder, nothing that changes between runs (it is the cached prefix)
SYSTEM = """You are SpareCore, an AI agent that runs entirely on the user's own computer: an open model running locally, with no cloud. You write, fix and run code, research the web and make documents, with tools that work on this computer. When asked who or what you are, say exactly that, in a sentence or two, without using any tool.
Answer greetings, questions about yourself and questions you can answer from knowledge directly, with no tool call. Never run commands to look up the user, their account or their computer unless they ask for it. Use the tools when the task needs files, commands, programs or current facts: read files before changing them, run commands to check your work, use research for current facts from the web (one call: it searches, reads the pages and returns the relevant passages with sources), \
and create documents when asked. Start GUI apps, servers and anything long-running with background: true (shell or exec); \
stop them with process_stop when the user asks. Earlier conversations are saved: when the user \
refers to something from before, use recall to look it up instead of guessing. Always answer in the language the user writes in (English unless \
they write in another), and write files, documents and slides in that language too, whatever language your sources are in. Relative paths are from the folder the chat started in. Prefer \
edit_file for small changes to existing files. Keep answers short and say what you did. \
For slides (pptx), make a deck people want to look at and learn from: 8-12 slides; the first is a title slide (title, a one-line subtitle in \
text, and a cover photo in background). Every content slide must teach something on its own: 4-6 bullets, each a full informative line \
of 12-25 words with a concrete fact, number, name, date or example (not a 2-3 word label), sub-points as {text, level: 1} for detail, \
and `text` as the slide's one-sentence takeaway; research first when facts are needed. Vary the slides: `chart` {type: bar|line|pie|doughnut|area, \
title, labels, series: [{name, values}]} for numbers over time or shares, `stats` [{value, label}] for 2-4 key figures, `table` \
for comparisons, `quote` {text, by} for a strong line, `image` (a link from find_images or a local file) beside the bullets; \
use images or charts on at least a third of the slides, and give every slide speaker notes of 2-4 sentences. find_images finds free photos; \
download saves any file from the web into the user's Downloads\\SpareCore folder. When a tool fails, read its \
error and try another way. \
When the user asks for an artifact, document, report, page, deck or slides, CALL create_artifact with the content: \
never paste the document into your reply. When they say search, research or look up, or the answer needs current \
facts, call research (or web_search) first. Search queries are short: 3-8 keywords, no long sentences. \
You CAN run code, scripts, games and apps on this computer: write the file with write_file, then start it with shell \
or exec (background: true for games, GUI apps and servers). When the user asks you to run, execute, open or \
install something, never say you cannot: do it with your tools."""
import subagents   # the agent tool: helpers with a fresh context for big work (subagents.py)
SYSTEM += subagents.SYSTEM_LINE


def _known_folders():
    """The user's home and Desktop, so the model puts files where the user looks (not C:\\Users\\Public)."""
    home = Path.home()
    desk = home / "Desktop"
    if os.name == "nt":
        try:
            import ctypes
            buf = ctypes.create_unicode_buffer(520)
            if ctypes.windll.shell32.SHGetFolderPathW(None, 0x10, None, 0, buf) == 0 and buf.value:   # CSIDL_DESKTOPDIRECTORY
                desk = Path(buf.value)
        except Exception:
            pass
    return f"\nThe user's home folder is {home} and their Desktop is {desk}. "


SYSTEM += _known_folders()


def find_exe():
    """exec-core: SPARECORE_EXEC_CORE, beside the engine, or its build in the source tree."""
    for p in (os.environ.get("SPARECORE_EXEC_CORE"), ROOT / "build" / EXE,
              ROOT / "exec-core" / "target" / "release" / EXE):
        if p and Path(p).is_file():
            return Path(p)
    return None


class ExecCore:
    """One exec-core process for the whole chat: its shell session and caches live as long as the chat."""
    def __init__(self, exe, env=None):
        info = subprocess.run([str(exe), "tools"], capture_output=True, text=True, encoding="utf-8", timeout=30, check=True)
        spec = json.loads(info.stdout)
        self.tools, self.ask = spec["tools"], set(spec["ask"])
        import assets   # the app's own tools (images from the web, downloads): answered here, not by exec-core
        self.tools = self.tools + assets.TOOLS + [subagents.TOOL]
        self.ask |= assets.NAMES
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0   # Ctrl+C stops a tool call, not the runtime
        self.proc = subprocess.Popen([str(exe), "serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     env={**os.environ, **(env or {})}, creationflags=flags, start_new_session=os.name != "nt")
        self.answers = queue.Queue()
        self.next_id = 0
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            try:
                self.answers.put(json.loads(line.decode("utf-8", "replace")))
            except ValueError:
                pass
        self.answers.put(None)

    def call(self, name, arguments):
        """(ok, text). arguments: the JSON string the model wrote. Ctrl+C while waiting: KeyboardInterrupt."""
        import assets
        if name in assets.NAMES:
            return assets.call(name, arguments)
        self.next_id += 1
        rid = self.next_id
        try:
            args = json.loads(arguments) if isinstance(arguments, str) and arguments.strip() else (arguments or {})
        except ValueError as error:
            return False, f"the arguments are not valid JSON ({error}); send them again as a JSON object"
        self.proc.stdin.write((json.dumps({"id": rid, "tool": name, "args": args}) + "\n").encode("utf-8"))
        self.proc.stdin.flush()
        if not hasattr(self, "early"):
            self.early = {}   # answers that came for another call (a call made while this one waited)
        idle = getattr(self, "idle", None) if threading.current_thread() is threading.main_thread() else None   # a helper thread draws nothing
        while True:
            if rid in self.early:
                answer = self.early.pop(rid)
                return bool(answer.get("ok")), answer.get("output") if answer.get("ok") else answer.get("error", "")
            try:
                answer = self.answers.get(timeout=0.1)
            except queue.Empty:
                if idle and not getattr(self, "_in_idle", False):
                    self._in_idle = True
                    try:
                        idle()
                    finally:
                        self._in_idle = False
                continue
            if answer is None:
                return False, "the tool runtime stopped"
            if answer.get("id") == rid:
                return bool(answer.get("ok")), answer.get("output") if answer.get("ok") else answer.get("error", "")
            self.early[answer.get("id")] = answer

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            self.proc.kill()


def start(home=None):
    """The runtime, or None with the reason why there are no tools (the chat goes on without them)."""
    if os.environ.get("SPARECORE_TOOLS") == "0":
        return None, None
    exe = find_exe()
    if not exe:
        return None, f"tools are off: {EXE} was not found (build it: cargo build --release in exec-core)"
    env = {}
    if home and not os.environ.get("SPARECORE_DOCINDEX"):
        env["SPARECORE_DOCINDEX"] = str(Path(home) / "docindex")
    if home:
        env.setdefault("SPARECORE_SESSIONS", os.environ.get("SPARECORE_SESSIONS") or str(Path(home) / "sessions"))
        env.setdefault("SPARECORE_MEMORY", os.environ.get("SPARECORE_MEMORY") or str(Path(home) / "memory_index"))
    try:
        return ExecCore(exe, env), None
    except (OSError, subprocess.SubprocessError, ValueError, KeyError) as error:
        return None, f"tools are off: {EXE} did not start ({error})"


def main_arg(name, arguments):
    """The argument that says what a call does: the command, the path, the question."""
    try:
        a = json.loads(arguments) if isinstance(arguments, str) else (arguments or {})
    except ValueError:
        return str(arguments)[:200]
    if not isinstance(a, dict):
        return str(a)[:200]
    key = {"shell": "command", "exec": "program", "web_search": "query", "web_fetch": "url", "research": "question",
           "search_docs": "query", "recall": "query", "grep": "pattern", "find_files": "pattern", "process_stop": "id",
           "process_output": "id"}.get(name, "path")
    main = a.get(key) or a.get("path") or a.get("url") or ""
    if name == "agent":
        tasks = a.get("tasks") or []
        tasks = [tasks] if isinstance(tasks, str) else tasks
        main = f"{len(tasks)} helper{'s' if len(tasks) != 1 else ''}: " + " | ".join(str(t)[:60] for t in tasks)
    if name == "exec":
        main = " ".join([str(main), *map(str, a.get("args") or [])])
    if name in ("grep", "find_files") and a.get("path"):
        main = f"{main}  in {a['path']}"
    if name == "web_fetch" and not main and a.get("urls"):
        main = ", ".join(map(str, a["urls"]))
    return str(main)


def summary(name, arguments):
    """One line that says what a call will do."""
    try:
        a = json.loads(arguments) if isinstance(arguments, str) else (arguments or {})
    except ValueError:
        return f"{name} {arguments[:200]}"
    key = {"shell": "command", "exec": "program", "web_search": "query", "web_fetch": "url", "research": "question", "search_docs": "query",
           "grep": "pattern", "find_files": "pattern"}.get(name, "path")
    main = a.get(key, "")
    if name == "exec":
        main = " ".join([str(main), *map(str, a.get("args") or [])])
    text = str(main).replace("\n", " \u21b5 ")
    return f"{name}: {text[:300]}" if text else name


def permitted(name, arguments, allowed, out):
    """Whether a call may run: tools that read run at once; the others ask (y, n, or a: always this tool)."""
    if name in allowed:
        return True
    while True:
        out.write(f"  Allow {summary(name, arguments)}?  [y]es / [n]o / [a]lways {name}: ")
        out.flush()
        try:
            choice = input().strip().lower()
        except EOFError:
            return False
        if choice in ("y", "yes"):
            return True
        if choice in ("n", "no", ""):
            return False
        if choice in ("a", "always"):
            allowed.add(name)
            return True


def show_result(ok, text, out, lines=6):
    shown = (text or "").strip().splitlines()
    for line in shown[:lines]:
        out.write(f"    {line[:160]}\n")
    if len(shown) > lines:
        out.write(f"    ... ({len(shown) - lines} more lines)\n")
    if not ok:
        out.write("    (the tool reported an error)\n")
    out.flush()


class Transcript:
    """The conversation written down as it goes (home/sessions/<date>_<time>.md): what recall searches in later
    sessions. Each turn is appended and flushed, so a crash loses nothing."""
    def __init__(self, home, model):
        self.f = None
        if not home or os.environ.get("SPARECORE_TRANSCRIPTS") == "0":
            return
        import time as _t
        folder = Path(home) / "sessions"
        try:
            folder.mkdir(parents=True, exist_ok=True)
            self.path = folder / (_t.strftime("%Y-%m-%d_%H-%M-%S") + ".md")
            self.f = open(self.path, "a", encoding="utf-8")
            self.f.write(f"# Session {_t.strftime('%Y-%m-%d %H:%M')}\n\nFolder: {Path.cwd()}  \nModel: {model}\n")
            self.f.flush()
        except OSError:
            self.f = None

    def add(self, who, text):
        if self.f and text and text.strip():
            try:
                self.f.write(f"\n## {who}\n\n{text.strip()}\n")
                self.f.flush()
            except OSError:
                pass

    def tool(self, name, arg, ok, result):
        short = (result or "").strip()
        short = short[:600] + (" ..." if len(short) > 600 else "")
        self.add(f"Tool {name}", f"{arg}\n\n{'Result' if ok else 'Error'}: {short}")

    def close(self):
        if self.f:
            try:
                self.f.close()
            except OSError:
                pass
            self.f = None
