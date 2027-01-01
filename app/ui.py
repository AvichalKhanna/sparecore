"""The chat's look, in the manner of Claude Code: a header box, a status line over the prompt, a spinner while the engine
works, replies with their Markdown shown (bold, code, headings, code blocks), tool calls as `● Tool(argument)` with the
first lines of their result under `└`, and a permission box. Plain ANSI: no package beyond Python's own. NO_COLOR, or
output that is not a terminal, gives the same text without colours or animation."""
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ESC = "\033["
RESET, BOLD, DIM, ITALIC = ESC + "0m", ESC + "1m", ESC + "2m", ESC + "3m"
ORANGE, GREEN, RED, CYAN, YELLOW, GREY, BLUE = (ESC + c for c in ("38;5;209m", "38;5;114m", "38;5;203m", "38;5;117m",
                                                                  "38;5;221m", "38;5;245m", "38;5;111m"))
BRAND = ESC + "38;2;34;160;107m"   # SpareCore green, the logo's chip (#22a06b)
UNDER = ESC + "4m"
ACORN = ESC + "38;2;181;121;66m"   # the second colour: a warm acorn brown
FUR = ESC + "38;5;252m"            # the squirrel, light on a dark terminal
DOT, ELBOW, STAR, ARROW = "\u25cf", "\u2514", "\u25a0", "\u276f"
# the logo (assets/icon.png) in blocks, two pixels a character; G: the green chip
SQUIRREL = [
    "               \u2584\u2584\u2584",
    "        \u2584\u2584  \u2584\u2588\u2588\u2588\u2588\u2588\u2588\u2588\u2584",
    "      \u2584\u2588\u2588\u2588  \u2588\u2588\u2588\u2580\u2580\u2580\u2588\u2588",
    "     \u2588\u2588\u2580\u2588\u2588\u2584 \u2588\u2588\u2588\u2584",
    "    \u2588\u2588\u2588\u2588\u2588\u2588\u2580 \u2588\u2588\u2588\u2588\u2588\u2584",
    "  GGG  \u2588\u2588\u2584\u2584  \u2580\u2580\u2588\u2588\u2588\u2588\u2584",
    " GGGG\u2584\u2584\u2588\u2588\u2588\u2588\u2588\u2584   \u2580\u2588\u2588\u2588\u2588",
    "  GG   \u2584\u2588\u2588\u2588\u2588\u2588   \u2584\u2588\u2588\u2588\u2588",
    "       \u2588\u2580\u2584\u2588\u2588\u2588\u2588\u2588\u2588\u2588\u2588\u2588\u2580",
    "      \u2588\u2588\u2588\u2588\u2588\u2588\u2588\u2580\u2588\u2588\u2580\u2580",
]
ART_W = 22
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def vis(text):
    """the width text takes on screen"""
    return len(_ANSI.sub("", text))


SPIN = "\u280b\u2819\u2839\u2838\u283c\u2834\u2826\u2827\u2807\u280f"

VERBS = ["Thinking", "Pondering", "Working", "Mulling", "Considering", "Brewing", "Cooking", "Crafting", "Musing",
         "Computing", "Figuring", "Puzzling", "Reasoning", "Churning", "Noodling"]


def verb():
    return random.choice(VERBS)


TOOL_NAMES = {"agent": "Helpers", "find_images": "Images", "download": "Download", "shell": "Shell", "exec": "Run", "read_file": "Read", "write_file": "Write", "edit_file": "Edit",
              "list_dir": "List", "find_files": "Find", "grep": "Search", "web_search": "WebSearch", "web_fetch": "WebFetch",
              "research": "Research", "read_document": "ReadDocument", "create_artifact": "Create",
              "edit_document": "EditDocument", "convert_document": "Convert", "image_edit": "ImageEdit",
              "index_docs": "IndexDocs", "search_docs": "SearchDocs", "process_list": "Processes",
              "process_output": "ProcessOutput", "process_stop": "Stop", "recall": "Recall"}


def _enable_windows_ansi():
    if os.name != "nt":
        return True
    try:
        import ctypes
        k = ctypes.windll.kernel32
        h = k.GetStdHandle(-11)
        mode = ctypes.c_uint32()
        if not k.GetConsoleMode(h, ctypes.byref(mode)):
            return False
        return bool(k.SetConsoleMode(h, mode.value | 0x0004))   # ENABLE_VIRTUAL_TERMINAL_PROCESSING
    except Exception:
        return False


_STOP = {"a", "an", "the", "please", "can", "could", "you", "u", "me", "my", "i", "to", "for", "of", "and", "on", "in",
         "make", "write", "create", "give", "about", "with", "some", "is", "it", "this", "that", "do", "what", "how", "bro",
         "hey", "hi", "hello", "now", "just", "pls", "plz", "want", "need", "would", "like", "be", "will", "okay", "ok"}


def short_title(text, words=4):
    """A few words that name a request ("make me a ppt about iron man" -> "Ppt Iron Man"), for the window's title."""
    picked = []
    for w in re.findall(r"[\w.+#-]+", text or ""):
        if w.lower() in _STOP or len(w) < 2:
            continue
        picked.append(w if w.isupper() or any(c.isdigit() for c in w) else w[:1].upper() + w[1:])
        if len(picked) >= words:
            break
    return " ".join(picked)[:40]


class WindowTitle:
    """The terminal window's title: "SpareCore", then the session's short title, a dot in front while the model
    works. The title it had before comes back when the chat ends."""
    def __init__(self, out):
        self.out, self.base, self.topic, self.busy = out, "SpareCore", "", False
        self.before = None
        if os.name == "nt":
            try:
                import ctypes
                buf = ctypes.create_unicode_buffer(512)
                if ctypes.windll.kernel32.GetConsoleTitleW(buf, 512):
                    self.before = buf.value
            except Exception:
                pass

    def _set(self, text):
        try:
            if os.name == "nt":
                import ctypes
                ctypes.windll.kernel32.SetConsoleTitleW(text)
            else:
                self.out.write(f"\x1b]0;{text}\x07")
                self.out.flush()
        except Exception:
            pass

    def show(self):
        name = self.base + (f" \u00b7 {self.topic}" if self.topic else "")
        self._set(("\u25cf " if self.busy else "") + name)

    def name(self, text):
        t = short_title(text)
        if t and not self.topic:
            self.topic = t
            self.show()

    def reset(self):
        self.topic = ""
        self.show()

    def working(self, on):
        if on != self.busy:
            self.busy = on
            self.show()

    def restore(self):
        if self.before is not None:
            self._set(self.before)
        elif os.name != "nt":
            self._set("")


def _quiet_thread_errors(log_dir=None):
    """A background thread's error (the meter, the spinner, a ticker) is written to ui_errors.log, never
    printed: a traceback printed into the pinned bar breaks the whole screen. The thread ends; the chat goes on."""
    import traceback
    def hook(a):
        if a.exc_type is SystemExit:
            return
        try:
            base = Path(log_dir or os.environ.get("SPARECORE_ENGINE_HOME") or Path.home() / ".sparecore")
            base.mkdir(parents=True, exist_ok=True)
            with open(base / "ui_errors.log", "a", encoding="utf-8") as f:
                f.write(time.strftime("%Y-%m-%d %H:%M:%S") + f" thread {a.thread.name if a.thread else '?'}\n")
                f.write("".join(traceback.format_exception(a.exc_type, a.exc_value, a.exc_traceback)) + "\n")
        except Exception:
            pass
    threading.excepthook = hook


_quiet_thread_errors()


def guarded(fn):
    """A drawing method that must never raise: a failed redraw is logged and skipped, the next one repairs it."""
    import functools
    @functools.wraps(fn)
    def run(*a, **k):
        try:
            return fn(*a, **k)
        except Exception:
            e = sys.exc_info()
            threading.excepthook(type("A", (), {"exc_type": e[0], "exc_value": e[1], "exc_traceback": e[2],
                                                "thread": threading.current_thread()}))
    return run


_CSI = re.compile(r"\x1b\[([0-9;?]*)([A-Za-z])|\x1b[78]|\x1b\][^\x07]*\x07")


def _cell_w(ch):
    import unicodedata
    if unicodedata.combining(ch):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") or ord(ch) >= 0x1F300 else 1


class Transcript:
    """Everything the chat printed, as lines (with their colours), for the full-screen view: the window shows its
    end, the mouse wheel and PgUp/PgDn scroll back through it above the pinned box, and at exit it is printed to the
    normal screen. It follows the cursor moves the chat makes in place: \r, erase line (K, 2K), erase below (J) and
    up (A), as the spinner, the menus and the helpers' board use them; other moves (absolute places) are not text."""
    MAX = 8000

    def __init__(self):
        self.lines, self.row, self.at0 = [""], 0, False   # at0: the cursor at the line's start (text replaces it)
        self.dropped = 0

    def feed(self, text):
        pos = 0
        for m in _CSI.finditer(text):
            if m.start() > pos:
                self._text(text[pos:m.start()])
            pos = m.end()
            arg, cmd = m.group(1), m.group(2)
            if cmd == "m":
                self._put(m.group(0))
            elif cmd == "A":
                self.row = max(0, self.row - int(arg or 1))
                self.at0 = True
            elif cmd == "K":
                if arg == "2" or self.at0:
                    self.lines[self.row] = ""
            elif cmd == "J" and not arg:
                if self.at0:
                    self.lines[self.row] = ""
                del self.lines[self.row + 1:]
        if pos < len(text):
            self._text(text[pos:])

    def _put(self, piece):
        if self.at0:
            self.lines[self.row] = ""
            self.at0 = False
        self.lines[self.row] += piece

    def _text(self, t):
        parts = t.split("\n")
        for k, part in enumerate(parts):
            if k:
                self.row += 1
                if self.row == len(self.lines):
                    self.lines.append("")
                    self.at0 = False
                else:
                    self.at0 = True
            if "\r" in part:
                part = part.rsplit("\r", 1)[1]
                self.at0 = True
                if not part:
                    continue
            if part:
                self._put(part)
        if len(self.lines) > self.MAX:
            cut = len(self.lines) - self.MAX + 1000
            del self.lines[:cut]
            self.row -= cut
            self.dropped += cut

    @staticmethod
    def wrap(line, w):
        """A line's screen rows at w columns, each starting with the colours still on from the row before."""
        rows, cur, n, on = [], "", 0, ""
        pos = 0
        for m in list(re.finditer(r"\x1b\[[0-9;]*m", line)) + [None]:
            end = m.start() if m else len(line)
            for ch in line[pos:end]:
                cw = _cell_w(ch)
                if n + cw > w:
                    rows.append(cur + "\x1b[0m")
                    cur, n = on, 0
                cur += ch
                n += cw
            if m:
                seq = m.group(0)
                on = "" if seq in ("\x1b[0m", "\x1b[m") else on + seq
                cur += seq
                pos = m.end()
        rows.append(cur)
        return rows

    def tail(self, w, count, skip=0):
        """(the last `count` screen rows after skipping `skip` rows from the end, rows in all, the cursor's row
        counted from the end of all rows (0: the last), the cursor's column)."""
        out, total, cur_back, col = [], 0, 0, 0
        for i in range(len(self.lines) - 1, -1, -1):
            rows = self.wrap(self.lines[i], w)
            if i == self.row:
                cur_back = total   # its last row, counted from the end
                col = 0 if self.at0 else len(re.sub(r"\x1b\[[0-9;]*m", "", rows[-1]))
            for r in reversed(rows):
                if skip <= total < skip + count:
                    out.append(r)
                total += 1
            if total >= skip + count and i < self.row:
                break
        return out[::-1], total, cur_back, col

    def rows_total(self, w):
        return sum(len(self.wrap(l, w)) for l in self.lines)


class Ui:
    def __init__(self, out=None):
        self.out = out or sys.stdout
        tty = hasattr(self.out, "isatty") and self.out.isatty()
        if tty and hasattr(self.out, "reconfigure"):
            try:
                self.out.reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass
        self.color = tty and not os.environ.get("NO_COLOR") and _enable_windows_ansi()
        self.live = tty
        self._spin = None
        self.lock = threading.Lock()
        self.fixed = False       # the bottom bar pinned (a scroll region above it)
        self.typing = False      # the cursor is in the box (the prompt): redraws must not save the cursor
        self.placeholder = None  # grey text in the empty box (the model being prepared)
        self.flash = None        # a short note for the next prompt
        self.H = self.W = 0
        self.info = ["", ""]     # the two lines under the bar
        self.panel = None        # a command's panel open on the alternate screen (its title): the bar and meters wait
        self.panel_dirty = False # written to since the last menu: closing it waits for a key so it can be read
        self.T = Transcript()    # what the chat printed (the full-screen view scrolls through it)
        self.alt = False         # full screen: the chat on the alternate screen, the box pinned, scrolling in the app
        self.scroll = 0          # rows scrolled back from the end (0: following the conversation)
        self.unseen = False      # output arrived while scrolled back
        self.pin_mark = 0        # the transcript's line when full screen began: printed back to the normal screen at exit

    # ---------------------------------------------------------------- basics
    def c(self, style, text):
        return f"{style}{text}{RESET}" if self.color else text

    def write(self, text):
        with self.lock:
            if not self.panel and text:
                self.T.feed(text)
                if self.alt and self.scroll:
                    self.unseen = True   # kept for when the view is back at the end; the scrolled-back page stays still
                    return
            if self.panel:
                self.panel_dirty = self.panel_dirty or bool(text.strip())
                if self.alt and text:   # full screen: the command's output goes into its dialog box, drawn over the chat
                    self.pbuf.feed(text)
                    self.out.write(self._dialog())
                    self.out.flush()
                    return
            elif self.fixed and self.typing and text:
                # the cursor is in the box (the user is at the prompt): text printed there would scroll the whole
                # screen, the box with it. It goes to the conversation's saved place instead, that place is
                # saved again after it, and the cursor goes back into the box.
                ed = getattr(self, "editor", None)
                col = ed.row(self.W - 2)[1] if ed else 5
                text = "\x1b8" + text + "\x1b7" + ESC + f"{self.H - self.BAR + 2};{min(col, self.W - 1)}H" + ESC + "?25h"
            self.out.write(text)
            self.out.flush()

    def width(self):
        return max(40, min(shutil.get_terminal_size((100, 30)).columns, 120))

    # ---------------------------------------------------------------- the pinned bottom bar
    BAR = 5   # rows: the box (3) and two lines of information
    GAP = 2   # blank rows kept between the conversation and the box: text scrolls up before it reaches them

    def pin(self):
        """The bottom rows held for the typing bar; everything else scrolls above it."""
        if not (self.live and self.color) or os.environ.get("SPARECORE_PLAIN_UI") == "1":
            return
        if os.name != "nt" and not sys.stdin.isatty():
            return   # the box reads keys itself: without a terminal to read them from, the plain layout
        size = shutil.get_terminal_size((0, 0))
        if size.lines < 14 or size.columns < 40:
            return
        self.H, self.W = size.lines, size.columns
        self.fixed = True
        if sys.stdin.isatty() and os.environ.get("SPARECORE_TYPEAHEAD") != "0":
            try:
                self.editor = Editor(self)
            except (ImportError, OSError):
                self.editor = None
        if os.name != "nt" and not getattr(self, "editor", None):
            self.fixed = False   # macOS/Linux: the box needs the key reader; without it input() wrote under the bar
            return
        if os.environ.get("SPARECORE_FULLSCREEN", "1") != "0":
            # full screen, as Claude Code's: the chat on the alternate screen, where the terminal does not scroll the
            # box away; the wheel comes as arrow keys (alternate scroll, 1007) and scrolls the transcript instead
            self.alt = True
            self.pin_mark = len(self.T.lines) - 1 + self.T.dropped
            with self.lock:
                self.out.write(ESC + "?1049h" + ESC + "?1007h" + ESC + "2J")
                self.out.flush()
            self.repaint()
            return
        # the region above the bar (the cursor goes to its top): output fills it, then scrolls up under the bar
        self.write(ESC + f"1;{self.H - self.BAR - self.GAP}r" + ESC + "1;1H")

    def unpin(self):
        k = getattr(getattr(self, "editor", None), "k", None)
        if hasattr(k, "cooked"):
            k.cooked()   # macOS/Linux: the terminal as it was
        if self.fixed and self.alt:
            self.fixed = self.alt = False
            with self.lock:
                # back to the normal screen, the conversation printed there (its lines since full screen began)
                start = max(0, self.pin_mark - self.T.dropped)
                body = "\n".join(self.T.lines[start:]).rstrip("\n ")
                self.out.write(ESC + "r" + ESC + "?1007l" + ESC + "?1049l" + ESC + "0m" + body + "\n")
                self.out.flush()
        elif self.fixed:
            self.fixed = False
            self.write(ESC + "r" + ESC + f"{self.H};1H\n")

    @guarded
    def resized(self):
        """The window's size changed: the scroll region set again, the old bar's rows cleared and the bar drawn at
        the new size, the cursor back in the box when the user is typing. True when it changed."""
        if not self.fixed or self.panel:
            return False
        size = shutil.get_terminal_size((self.W, self.H))
        if (size.lines, size.columns) == (self.H, self.W) or size.lines < 12:
            return False
        if self.alt:
            self.H, self.W = size.lines, size.columns
            with self.lock:
                self.out.write(ESC + "2J")
                self.out.flush()
            self.repaint()
            self.bar(typing=self.typing)
            ed = getattr(self, "editor", None)
            if ed and self.typing:
                ed.draw(True)
            return True
        with self.lock:
            old_top = self.H - self.BAR - self.GAP
            self.H, self.W = size.lines, size.columns
            bottom = self.H - self.BAR - self.GAP
            out = ""
            if not self.typing:
                out += "\x1b7"   # the conversation's place (the reply goes on there)
            out += ESC + f"1;{bottom}r"   # (this moves the cursor home)
            out += ESC + f"{min(old_top, bottom) + 1};1H" + ESC + "J"   # the old bar's rows, wherever they were
            if not self.typing:
                out += "\x1b8"
            self.out.write(out)
            self.out.flush()
        self.bar(typing=self.typing)
        ed = getattr(self, "editor", None)
        if ed and self.typing:
            ed.draw(True)   # the cursor back in the box
        return True

    def _check_size(self):
        size = shutil.get_terminal_size((self.W, self.H))
        if (size.lines, size.columns) != (self.H, self.W) and size.lines >= 12:
            self.H, self.W = size.lines, size.columns
            if self.alt:
                with self.lock:
                    self.out.write(ESC + "2J")
                    self.out.flush()
                self.repaint()
                return
            self.write(ESC + f"1;{self.H - self.BAR - self.GAP}r" + ESC + f"{self.H - self.BAR - self.GAP};1H")

    def region(self):
        return self.H - self.BAR - self.GAP

    def repaint(self):
        """Full screen: the conversation's rows drawn above the box, its end (or the page scrolled back to); at the
        end the cursor at the conversation's place (while typing: that place saved, the cursor back in the box)."""
        if not self.alt or self.panel:
            return
        with self.lock:
            B, w = self.region(), max(20, self.W)
            rows, total, cur_back, col = self.T.tail(w, B, self.scroll)
            top_pad = B - len(rows) if total > B else 0   # a short conversation starts at the top, as a fresh window
            first = 1 + top_pad if total > B else 1
            out = ESC + "?25l" + ESC + f"1;{B}r"
            for k in range(B):
                out += ESC + f"{k + 1};1H" + ESC + "2K"
                j = k - (first - 1)
                if 0 <= j < len(rows):
                    out += rows[j] + ESC + "0m"
            if self.scroll:
                tag = f" \u2191 scrolled back {self.scroll} lines \u00b7 " + ("new output below \u00b7 " if self.unseen else "") + "End or Esc returns "
                out += ESC + f"{B};{max(1, w - len(tag))}H" + ESC + "7m" + tag + ESC + "0m"
            else:
                self.unseen = False
                crow = (len(rows) - 1 - cur_back) + first if total > B else (total - 1 - cur_back) + 1
                crow = min(max(1, crow), B)
                out += ESC + f"{crow};{min(col, w - 1) + 1}H"
            if self.typing:
                ed = getattr(self, "editor", None)
                bcol = ed.row(self.W - 2)[1] if ed else 5
                out += ("\x1b7" if not self.scroll else "") + ESC + f"{self.H - self.BAR + 2};{min(bcol, self.W - 1)}H" + ESC + "?25h"
            elif not self.scroll and not self._spin:
                out += ESC + "?25h"
            self.out.write(out)
            self.out.flush()

    def scroll_by(self, rows):
        """Full screen: the view moved back (rows > 0) or forward through the transcript; False when not full screen."""
        if not self.alt or self.panel:
            return False
        B = self.region()
        most = max(0, self.T.rows_total(max(20, self.W)) - B)
        new = min(max(0, self.scroll + rows), most)
        if new != self.scroll:
            self.scroll = new
            self.repaint()
        return True

    def scroll_end(self):
        if self.alt and self.scroll:
            self.scroll = 0
            self.repaint()
            return True
        return False

    def bar(self, typing=False):
        """The box and the lines under it, drawn in place; the cursor goes back where it was (or into the box)."""
        if not self.fixed or self.panel:
            return
        self._check_size()
        w, top = self.W, self.H - self.BAR + 1
        box_t = self.c(GREY, "\u256d" + "\u2500" * (w - 2) + "\u256e")
        box_m = self.c(GREY, "\u2502") + " " * (w - 2) + self.c(GREY, "\u2502")
        box_b = self.c(GREY, "\u2570" + "\u2500" * (w - 2) + "\u256f")
        hint = "" if typing else self.c(GREY, "  " + ("waiting for the model..." if self._spin else ""))
        ed = getattr(self, "editor", None)
        if ed and (ed.buf or ed.queue):
            box_m = self.c(GREY, "\u2502") + " " + ed.row(w - 2)[0] + " " + self.c(GREY, "\u2502")   # w wide
        info = ed.info_rows(w) if ed else [clip(x, w - 1) for x in self.info_lines()]
        rows = [box_t, box_m, box_b, info[0], info[1]]
        out = "\x1b7"   # the cursor kept
        gap = ed.queue_rows(w) if ed else [""] * self.GAP
        for k in range(self.GAP):   # the padding above the box: clear, or the queued messages
            out += ESC + f"{top - self.GAP + k};1H" + ESC + "2K" + gap[k]
        for k, r in enumerate(rows):
            out += ESC + f"{top + k};1H" + ESC + "2K" + r
        if not typing:
            if not (ed and (ed.buf or ed.queue)):
                out += ESC + f"{top + 1};3H" + self.c(GREY, ARROW + hint)
            out += "\x1b8"
        else:
            out += ESC + f"{top + 1};3H"
        with self.lock:
            self.out.write(out)
            self.out.flush()

    def set_info(self, model, used=None, ctx=None, speed=None, allowed=0, shells=()):
        """What the two lines under the bar say; the first is drawn fresh each time (the meter changes it)."""
        self._model, self._speed = model, speed
        folder, repo, branch = getattr(self, "where", self.place())
        b = [folder + (" " + self.c(BLUE, f"\u2387 {branch}") + self.c(GREY, "") if repo else "")]
        if used is not None:
            self.kv_used, self.kv_extra = used, 0   # the context gauge: measured now; it counts up while the model writes
        if ctx:
            self.kv_ctx = ctx
        hints = ["/help", "Ctrl+O expand", "Ctrl+C stop"]
        if shells:   # the background shells first: what is running is worth more than the hints
            names = ", ".join(f"{sid} {label[:24]}" for sid, label in shells[:3]) + (f" +{len(shells) - 3}" if len(shells) > 3 else "")
            hints = [self.c(CYAN, f"\u29c9 {len(shells)} running: {names}"), "/shells"]
        if allowed:
            hints.insert(0, f"{allowed} tool(s) always allowed")
        self.info = [None, "  " + self.c(GREY, " \u00b7 ").join(b + [self.c(GREY, h) for h in hints])]

    def info_lines(self):
        """The two lines under the bar: the engine strip (live), then the place and hints."""
        model = getattr(self, "_model", "")
        mark = self.c(BRAND, "\u25a0") + " " + self.c(BOLD, model)
        meter = getattr(self, "meter", None)
        strip = meter.strip(self.c, sys.modules[__name__]) if meter else ""
        if not strip and getattr(self, "_speed", None):
            strip = self.c(BOLD, f"{self._speed:.1f} tok/s")
        gauge = self.kv_gauge()
        dl = getattr(self, "downloads", None)   # models downloading in the background (/models get)
        if dl:
            gauge = (gauge + "  \u2502  " if gauge else "") + self.c(CYAN, dl)
        first = "  " + mark + ("   " + strip if strip else "") + ("  \u2502  " + gauge if gauge and strip else "   " + gauge if gauge else "")
        return [first, self.info[1] or ""]

    def kv_gauge(self):
        """The context (the engine's KV cache) in use, live: what the last reply measured, plus the tokens read and
        written since. Its colour turns yellow at 60%, red at 85%, where the oldest messages are soon squeezed."""
        ctx = getattr(self, "kv_ctx", 0)
        if not ctx:
            return ""
        used = getattr(self, "kv_used", 0) + getattr(self, "kv_extra", 0)
        pct = min(100, 100 * used // ctx)
        tone = BRAND if pct < 60 else YELLOW if pct < 85 else RED
        cells = 8
        fill = used / ctx * cells
        full = int(fill)
        part = " \u258f\u258e\u258d\u258c\u258b\u258a\u2589"[int((fill - full) * 8)] if full < cells else ""
        bar = ("\u2588" * min(full, cells) + part.strip()).ljust(cells, "\u2591")[:cells]
        note = ""
        if pct >= 95:
            note = self.c(RED, " full: older messages get squeezed")
        elif pct >= 85:
            note = self.c(RED, " nearly full \u00b7 /squeeze")
        return (self.c(GREY, "CTX ") + self.c(tone, bar) + " " + self.c(BOLD, f"{used / 1000:.1f}k")
                + self.c(GREY, f"/{ctx // 1000}k") + note)

    @guarded
    def run_instant(self):
        """Commands typed while the model works that only show something (/memory, /usage...): run now, between
        the reply's pieces. The spinner and the paced text wait while the panel prints; the reply goes on below."""
        ed = getattr(self, "editor", None)
        handler = getattr(self, "instant", None)
        if not (ed and ed.instant and callable(handler)):
            return
        spin = self._spin
        label, t0 = (spin.label, spin.t0) if spin else (None, None)
        self.stop_spin()
        pace = getattr(self, "active_pace", None)
        lock = pace.lock if pace else threading.Lock()
        with lock:   # the paced text holds still
            md = getattr(self, "active_md", None)
            self.write("\n" if (md and md.col) else "")
            while ed.instant:
                text = ed.instant.pop(0)
                self.write(self.c(GREY, f"{ARROW} ") + text + "\n")
                try:
                    handler(text)
                except Exception as error:
                    self.error(f"{text}: {error}")
            if md and md.started:
                self.write("\n" + self.c(GREY, "  \u2026") + "\n  ")   # the reply goes on
                md.col = 2
        if label:
            self.spin(label)
            if self._spin:
                self._spin.t0 = t0
        ed.draw(self.typing)

    # ---------------------------------------------------------------- a command's panel (its own screen)
    def panel_open(self, title):
        """A command that only shows something (/memory, /usage, /status...) opens on the terminal's alternate screen,
        as a window of its own over the chat: the conversation stays as it was underneath, and nothing the command
        prints mixes into a reply being written. False when the terminal cannot (plain output then)."""
        if not (self.live and self.color and self.fixed) or self.panel or os.environ.get("SPARECORE_PANEL") == "0":
            return False
        ed = getattr(self, "editor", None)
        if ed:
            ed.paused = True
        with self.lock:
            # the cursor at the conversation's place first (while typing, the terminal's one saved place holds it):
            # entering the alternate screen saves the cursor, leaving it restores that same place
            if self.alt:   # full screen: a dialog box over the bottom of the window, the conversation still above it
                self.pbuf, self.pscroll, self.panel, self.panel_dirty = Transcript(), 0, title, False
                self.out.write(self._dialog())
                self.out.flush()
                return True
            else:
                self.out.write(("\x1b8" if self.typing else "") + ESC + "?1049h" + ESC + "2J" + ESC + "H" + ESC + "?25l")
            w = max(40, self.W or self.width())
            head = f" {title} "
            self.out.write(self.c(BRAND, "\u256d\u2500") + self.c(BOLD, head) + self.c(BRAND, "\u2500" * max(0, w - len(head) - 4) + "\u256e")
                           + "\n" + self.c(GREY, "  Esc or Enter closes this and returns to the chat") + "\n")
            self.out.flush()
            self.panel, self.panel_dirty = title, False
        return True

    def panel_close(self):
        """Back to the chat: a key first when the panel's last output has not been answered by a menu choice."""
        if not self.panel:
            return
        ed = getattr(self, "editor", None)
        if ed:
            ed.paused = True
        try:
            if self.panel_dirty and sys.stdin.isatty() and self.alt:
                with self.lock:
                    self.pwait = True
                    self.out.write(self._dialog())
                    self.out.flush()
                while True:
                    k = _read_key()
                    if k in ("esc", "enter", "q", " "):
                        break
                    if k in ("up", "down"):   # a dialog longer than the window: the arrows (and the wheel) scroll it
                        with self.lock:
                            most = max(0, self.pbuf.rows_total(self._dlg_geom()[4]) - (1 if self.pbuf.lines[-1] == "" else 0) - self._dialog_rows())
                            self.pscroll = min(most, max(0, self.pscroll + (1 if k == "up" else -1) * 3))
                            self.out.write(self._dialog())
                            self.out.flush()
            elif self.panel_dirty and sys.stdin.isatty():
                with self.lock:
                    self.out.write("\n" + self.c(GREY, "  press Esc or Enter to return") + ESC + "?25l")
                    self.out.flush()
                while _read_key() not in ("esc", "enter", "q", " "):
                    pass
        except KeyboardInterrupt:
            pass
        finally:
            if self.alt:
                with self.lock:
                    title, self.panel, self.pwait = self.panel, None, False
                    self.out.write(ESC + "2J")
                    self.out.flush()
                if ed:
                    ed.paused = False
                self.write(self.c(GREY, f"  \u23bf {title} closed") + "\n")
                self.repaint()
                self.bar(self.typing)
                if ed and self.typing:
                    ed.draw(True)
            else:   # the plain layout (no `return` in finally: it would hide an error)
                with self.lock:
                    out = ESC + "?1049l"   # the chat's screen back, the cursor at the conversation's place
                    if self.typing:   # the place saved again, the cursor back in the box
                        ed2 = getattr(self, "editor", None)
                        col = ed2.row(self.W - 2)[1] if ed2 else 5
                        out += "\x1b7" + ESC + f"{self.H - self.BAR + 2};{min(col, self.W - 1)}H"
                    self.out.write(out + ESC + "?25h")
                    self.out.flush()
                    title, self.panel = self.panel, None
                if ed:
                    ed.paused = False
                self.write(self.c(GREY, f"  \u23bf {title} closed") + "\n")
                if self.fixed:
                    self.bar(self.typing)

    def panel_clear(self):
        """A menu drawn again from its top (/permissions after each switch): the dialog starts empty."""
        if self.panel and self.alt:
            with self.lock:
                self.pbuf, self.pscroll = Transcript(), 0
        elif self.panel:   # the plain layout's own screen: wiped, its title line drawn again
            with self.lock:
                w = max(40, self.W or self.width())
                head = f" {self.panel} "
                self.out.write(ESC + "2J" + ESC + "H" + self.c(BRAND, "\u256d\u2500") + self.c(BOLD, head)
                               + self.c(BRAND, "\u2500" * max(0, w - len(head) - 4) + "\u256e") + "\n")
                self.out.flush()

    def _dlg_geom(self):
        """The dialog's box, centred over the chat like Claude Code's: 90% of the window each way.
        Returns (left, top, box width, box height, inner width, content rows), 1-based screen positions."""
        H, W = self.H, max(40, self.W)
        bw = max(40, min(W - 2, int(W * 0.9)))
        bh = max(8, min(H - 1, int(H * 0.9)))
        return (W - bw) // 2 + 1, (H - bh) // 2 + 1, bw, bh, bw - 4, bh - 2

    def _dialog_rows(self):
        """The dialog's content rows: fixed, 90% of the window less its two borders."""
        return self._dlg_geom()[5]

    def _dialog(self):
        """Full screen: the conversation stays behind, dimmed, and the command's dialog box sits over it, centred and
        covering 90% of the window: its title in the top border, its text inside, the keys in the bottom border.
        Returns the text to write (the caller holds the lock)."""
        H, w = self.H, max(40, self.W)
        left, top, bw, bh, iw, ch = self._dlg_geom()
        rows, total, _, _ = self.T.tail(w, H, self.scroll)
        first = 1 + (H - len(rows)) if total > H else 1
        out = ESC + "?25l" + ESC + "r"
        for k in range(H):   # the chat behind, dimmed
            out += ESC + f"{k + 1};1H" + ESC + "2K"
            j = k - (first - 1)
            if 0 <= j < len(rows):
                out += ESC + "2m" + _ANSI.sub("", rows[j]) + ESC + "0m"
        col = ESC + f"{{}};{left}H"
        head = f" {self.panel} "
        out += col.format(top) + self.c(BRAND, "\u256d\u2500") + self.c(BOLD, head) + self.c(BRAND, "\u2500" * max(0, bw - 3 - len(head)) + "\u256e")
        trail = 1 if self.pbuf.lines[-1] == "" else 0
        body, btotal, _, _ = self.pbuf.tail(iw, ch, self.pscroll + trail)
        btotal -= trail
        body = body[:ch] + [""] * (ch - len(body[:ch]))
        for k, r in enumerate(body):
            r = clip(r, iw)
            pad = max(0, iw - vis(r))
            out += col.format(top + 1 + k) + self.c(BRAND, "\u2502") + " " + r + ESC + "0m" + " " * pad + " " + self.c(BRAND, "\u2502")
        keys = " Esc closes " + ("\u00b7 \u2191\u2193 scroll " if btotal > ch else "") if getattr(self, "pwait", False) else ""
        out += col.format(top + bh - 1) + self.c(BRAND, "\u2570") + self.c(GREY, keys) + self.c(BRAND, "\u2500" * max(0, bw - 2 - len(keys)) + "\u256f")
        return out

    @guarded
    def redraw_box(self):
        """The box's middle row redrawn in place (its placeholder changed)."""
        ed = getattr(self, "editor", None)
        if self.fixed and ed:
            ed.draw(self.typing)

    @guarded
    def redraw_info(self):
        """The two lines under the bar, redrawn in place (the meter calls this)."""
        if not self.fixed or self.panel:
            return
        ed = getattr(self, "editor", None)
        rows = ed.info_rows(self.W) if ed else [clip(x, self.W - 1) for x in self.info_lines()]
        body = ESC + f"{self.H - 1};1H" + ESC + "2K" + rows[0] + ESC + f"{self.H};1H" + ESC + "2K" + rows[1]
        with self.lock:
            # The terminal keeps ONE saved cursor place. While the user types at the prompt it holds the
            # conversation's place, so a redraw then must not save over it: it puts the cursor back in the box.
            if self.typing:
                col = ed.row(self.W - 2)[1] if ed else 5
                out = body + ESC + f"{self.H - self.BAR + 2};{min(col, self.W - 1)}H" + ESC + "?25h"
            else:
                out = "\x1b7" + body + "\x1b8"
            self.out.write(out)
            self.out.flush()

    # ---------------------------------------------------------------- header and prompt
    @staticmethod
    def place():
        """(folder shown with ~, repo name or None, branch or None)"""
        cwd = Path.cwd()
        home = Path.home()
        try:
            shown = "~\\" + str(cwd.relative_to(home)) if cwd != home else "~"
        except ValueError:
            shown = str(cwd)
        repo = branch = None
        try:
            flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            top = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, timeout=3, creationflags=flags)
            if top.returncode == 0 and top.stdout.strip():
                repo = Path(top.stdout.strip()).name
                br = subprocess.run(["git", "branch", "--show-current"], capture_output=True, text=True, timeout=3, creationflags=flags)
                branch = br.stdout.strip() or "detached"
        except (OSError, subprocess.SubprocessError):
            pass
        return shown.replace("~\\.", "~"), repo, branch

    def header(self, model, tools, note=None, ctx=None):
        folder, repo, branch = self.place()
        self.where = (folder, repo, branch)
        if self.live and self.color:
            self.write(ESC + "2J" + ESC + "3J" + ESC + "H")
            self.pin()
        w = min(self.width(), 78)
        lines = ["", self.c(BOLD, "SpareCore") + self.c(GREY, "  local AI, on this PC only"), "",
                 self.c(GREY, "model   ") + model, self.c(GREY, "folder  ") + folder]
        lines.append(self.c(GREY, "repo    ") + (self.c(BLUE, f"{repo}  \u2387 {branch}") if repo else self.c(GREY, "not a git repository")))
        if ctx:
            lines.append(self.c(GREY, "context ") + f"{ctx:,} tokens")
        if tools:
            lines.append(self.c(GREY, "tools   ") + f"{tools} tools, asks before it changes anything")
        elif note:
            lines.append(self.c(GREY, "tools   ") + self.c(YELLOW, note[: w - 14]))
        lines += ["", self.c(GREY, "/help \u00b7 /new \u00b7 /status \u00b7 Ctrl+C stops \u00b7 /exit")]
        if w >= 70 and self.color:
            art = [self.c(FUR, r).replace("G", self.c(BRAND, "\u2588") + (FUR if self.color else "")) for r in SQUIRREL]
            art = [a + " " * (ART_W - vis(a)) for a in art]
            n = max(len(art), len(lines))
            art += [" " * ART_W] * (n - len(art))
            lines += [""] * (n - len(lines))
            lines = [a + "  " + t for a, t in zip(art, lines)]
        top = self.c(BRAND, "\u256d" + "\u2500" * (w - 2) + "\u256e")
        bot = self.c(BRAND, "\u2570" + "\u2500" * (w - 2) + "\u256f")
        body = []
        for text in lines:
            text = clip(text, w - 4)   # a long note, folder or model name never pushes the right border out
            pad = max(0, w - 4 - vis(text))
            body.append(self.c(BRAND, "\u2502") + " " + text + " " * pad + " " + self.c(BRAND, "\u2502"))
        self.write("\n" + top + "\n" + "\n".join(body) + "\n" + bot + "\n")

    def status(self, model, used=None, ctx=None, speed=None):
        folder, repo, branch = getattr(self, "where", self.place())
        bits = [folder]
        if repo:
            bits.append(f"\u2387 {branch}")
        bits.append(model)
        if used:
            bits.append(f"{used / 1000:.1f}k" + (f"/{ctx // 1000}k" if ctx else "") + " context")
        if speed:
            bits.append(f"{speed:.1f} tok/s")
        return self.c(GREY, "  " + " \u00b7 ".join(bits))

    def busy(self, on):
        if self.live:
            self.write(ESC + ("?25l" if on else "?25h"))

    def prompt(self, model, used=None, ctx=None, speed=None):
        self.busy(False)
        if self.flash:
            self.note(self.flash)
            self.flash = None
        if self.fixed:
            self.bar(typing=True)
            self.typing = True
            try:
                ed = getattr(self, "editor", None)
                text = ed.read_line() if ed else input(self.c(BOLD, f"{ARROW} "))
            finally:
                with self.lock:
                    self.typing = False
                    self.out.write("\x1b8")   # back where the conversation was
                    self.out.flush()
                self.bar()             # the box empty again, in its place
            if text.strip():
                self.write("\n" + self.c(GREY, f"{ARROW} ") + text + "\n")
            return text
        """One input box at the bottom with the status under it; once sent, both are wiped and the message stays as
        `> message` in the conversation."""
        if not (self.live and self.color):
            self.write("\n")
            return input("> ")
        w = self.width()
        top = self.c(GREY, "\u256d" + "\u2500" * (w - 2) + "\u256e")
        mid = self.c(GREY, "\u2502") + " " * (w - 2) + self.c(GREY, "\u2502")
        bot = self.c(GREY, "\u2570" + "\u2500" * (w - 2) + "\u256f")
        self.write("\n" + top + "\n" + mid + "\n" + bot + "\n" + self.status(model, used, ctx, speed))
        self.write("\r" + ESC + "2A" + ESC + "2C")   # onto the box's line, after its border
        text = input(self.c(BOLD, f"{ARROW} "))
        rows = 1 + (4 + vis(text)) // w   # the lines the typing took
        self.write("\r" + ESC + f"{rows + 1}A" + ESC + "J")   # the box and the status gone
        if text.strip():
            self.write(self.c(GREY, f"{ARROW} ") + text + "\n")
        return text

    def more_prompt(self):
        return input(self.c(GREY, "  ") if self.color else "... ")

    # ---------------------------------------------------------------- spinner
    def spin(self, label):
        self.stop_spin()
        if not self.live:
            return
        s = Spinner(self, label)
        self._spin = s
        s.start()

    def stop_spin(self):
        s, self._spin = self._spin, None
        if s:
            return s.stop()
        return 0.0

    def relabel(self, label):
        if self._spin:
            self._spin.label = label

    # ---------------------------------------------------------------- blocks
    def note(self, text, style=GREY):
        self.write(self.c(style, f"  {text}") + "\n")

    def error(self, text):
        self.write(self.c(RED, f"  {text}") + "\n")

    def thought(self, seconds):
        self.write(self.c(GREY + ITALIC, f"{STAR} Thought for {seconds:.0f}s") + "\n")

    def tool_call(self, name, arg):
        shown = TOOL_NAMES.get(name, name)
        arg = (arg or "").replace("\n", " \u21b5 ")
        if len(arg) > self.width() - len(shown) - 6:
            arg = arg[: self.width() - len(shown) - 9] + "..."
        self.write("\n" + self.c(GREEN, DOT) + " " + self.c(BOLD, shown) + (self.c(GREY, f"({arg})") if arg else "") + "\n")

    def _summary(self, name, text, arg):
        """A tool's result said cleanly, for the tools whose raw output is long: which pages or files were read."""
        import re as _re
        from urllib.parse import urlparse
        t = (text or "").strip()
        def site(u):
            h = urlparse(u).netloc
            return h[4:] if h.startswith("www.") else h
        if name == "research" and t.startswith("[searched"):
            head = t.splitlines()[0]
            m1 = _re.search(r"searched (\d+) quer\w* in (\d+) ms", head)
            m2 = _re.search(r"read (\d+) of (\d+) pages in (\d+) ms", head)
            m3 = _re.search(r"(\d+) kept\]", head)
            top = []
            if m1:
                top.append(f"Searched {m1.group(1)} quer{'y' if m1.group(1) == '1' else 'ies'} \u00b7 {int(m1.group(2)) / 1000:.1f} s")
            if m2:
                top.append(f"Read {m2.group(1)} of {m2.group(2)} pages \u00b7 {int(m2.group(3)) / 1000:.1f} s")
            if m3:
                top.append(f"{m3.group(1)} passages kept")
            rows = ["   ".join(top)]
            for line in t.splitlines():
                m = _re.match(r"^\[(\d+)\] (.*?) - (https?://\S+)(?: \(not read: (.*)\))?$", line)
                if m:
                    title = m.group(2)[:46]
                    mark = self.c(RED, "\u2717") if m.group(4) else self.c(GREEN, "\u2713")
                    why = self.c(GREY, f"  ({m.group(4)})") if m.group(4) else ""
                    rows.append(f"{mark} {title:<46} " + self.c(GREY, site(m.group(3))) + why)
            return rows
        if name == "web_fetch" and t.startswith("[read"):
            rows = [t.splitlines()[0].strip("[]").replace(" in ", " \u00b7 ").capitalize()]
            lines = t.splitlines()
            for i, line in enumerate(lines):
                if line.startswith("## ") and i + 1 < len(lines):
                    u = lines[i + 1].strip()
                    bad = i + 2 < len(lines) and lines[i + 2].startswith("(could not be read")
                    mark = self.c(RED, "\u2717") if bad else self.c(GREEN, "\u2713")
                    rows.append(f"{mark} {line[3:][:46]:<46} " + self.c(GREY, site(u) if u.startswith("http") else u))
            return rows
        if name in ("read_file", "read_document") and t:
            n = len(t.splitlines())
            return [f"Read {Path(arg).name if arg else 'the file'} \u00b7 {n} lines"]
        if name == "recall" and t:
            sessions = sorted(set(_re.findall(r"session (\S+)", t)))
            if sessions:
                found = len(_re.findall(r"^\[\d+\] session", t, _re.M))
                return [f"Found {found} passages in {len(sessions)} earlier session(s)"] + \
                       [self.c(GREY, s.replace("_", " ")) for s in sessions[:5]]
        return None

    def link(self, url, text):
        """Text that opens url when clicked (an OSC 8 hyperlink: Windows Terminal, VS Code, iTerm and most new
        terminals; elsewhere it is plain text)."""
        if not (url and self.color):
            return text
        return f"\x1b]8;;{url}\x1b\\{text}\x1b]8;;\x1b\\"

    def tool_result(self, ok, text, lines=5, name=None, arg=None, idx=None):
        pv = getattr(self, "preview", None)
        link = f"{pv.url}result/{idx}" if idx and pv and getattr(pv, "url", None) else None
        more = (self.c(GREY, " \u00b7 ") + self.link(link, self.c(GREY + UNDER, "click to expand")) + self.c(GREY, " (ctrl+o here)")
                if link else self.c(GREY, " \u00b7 ctrl+o to expand") if idx else "")
        pretty = self._summary(name, text, arg) if ok and name else None
        if pretty:
            for i, r in enumerate(pretty):
                self.write(self.c(GREY, f"  {ELBOW}  " if i == 0 else "     ") + r + (more if i == len(pretty) - 1 else "") + "\n")
            self.write("\n")
            return
        rows = (text or "").strip().splitlines()
        rows = [r for i, r in enumerate(rows) if r.strip() or (i and rows[i - 1].strip())]
        if not rows:
            rows = ["(done, no output)"]
        w = self.width() - 8
        style = GREY if ok else RED
        for i, r in enumerate(rows[:lines]):
            lead = f"  {ELBOW}  " if i == 0 else "     "
            self.write(self.c(GREY, lead) + self.c(style, r[:w] + ("..." if len(r) > w else "")) + "\n")
        if len(rows) > lines:
            self.write(self.c(GREY, f"     \u2026 +{len(rows) - lines} lines") + more + "\n")
        self.write("\n")

    def ask(self, name, arg, args=None, shown=False):
        """Whether a call may run: 'y', 'a' (and the rest of this chat) or 'n'. args: the call's arguments, for a
        preview (an edit's changes, a new file's first lines when they were not shown as it was written)."""
        shown_name = TOOL_NAMES.get(name, name)
        args = args if isinstance(args, dict) else {}
        what = {"shell": "Run this command", "exec": "Run this program", "write_file": "Write this file",
                "edit_file": "Make this change", "web_search": "Search the web", "web_fetch": "Read this page",
                "research": "Look this up on the web", "create_artifact": "Create this file",
                "edit_document": "Change this document", "convert_document": "Convert this document",
                "image_edit": "Change this image", "process_stop": "Stop this program"}.get(name, f"Use {shown_name}")
        if name == "edit_file" and isinstance(args.get("old_text"), str) and isinstance(args.get("new_text"), str):
            show_diff(self, args["old_text"], args["new_text"])
        elif not shown and name in STREAM_BODY and isinstance(args.get("content"), str):
            rows = args["content"].splitlines()
            for i, r in enumerate(rows[:12]):
                self.write(self.c(GREY, f"  {i + 1:4} \u2502 ") + r[: self.width() - 12] + "\n")
            if len(rows) > 12:
                self.write(self.c(GREY, f"       \u2026 +{len(rows) - 12} lines") + "\n")
        size = ""
        if name in STREAM_BODY and isinstance(args.get("content"), str):
            c = args["content"]
            size = self.c(GREY, f"  {len(c.splitlines())} lines, {len(c.encode()) / 1024:.1f} KB")
        self.write("\n" + self.c(YELLOW, "  \u25b2 ") + self.c(BOLD, what + "?") + size + "\n")
        group = "web access (search, pages, research, images, downloads)" if name in WEB_GROUP else shown_name
        k = choose(self, ["Yes", f"Yes, and allow {group} for the rest of this chat", "No"], esc=2)
        return ("y", "a", "n")[k]   # the options' order: Yes, Yes always, No

    def done(self, seconds, speed=None, cached=0, web=None):
        """The receipt under a reply: how long, how fast, what the engine's cache saved, and what left the PC."""
        took = f"{seconds:.1f}s" if seconds < 60 else f"{int(seconds // 60)}m {int(seconds % 60)}s"
        bits = [took] + ([f"{speed:.1f} tok/s"] if speed else [])
        if cached:
            bits.append(f"{cached / 1000:.1f}k tokens from cache" if cached >= 1000 else f"{cached} tokens from cache")
        if web:
            used = ", ".join(f"{n} {k}" for k, n in web.items())
            where = self.c(ACORN, f"web: {used} sent online") + self.c(GREY, " \u00b7 everything else stayed on this PC")
        else:
            where = self.c(BRAND, "nothing left this PC")
        line = "  " + self.c(BRAND, "\u2713") + " " + self.c(GREY, " \u00b7 ".join(bits) + " \u00b7 ") + where
        if vis(line) > self.width() - 2:   # too long for the window: what left the PC goes on its own line
            line = "  " + self.c(BRAND, "\u2713") + " " + self.c(GREY, " \u00b7 ".join(bits)) + "\n    " + where
        self.write("\n" + line + "\n")

    def stats(self, count, speed, first, used=None):
        bits = [f"{count} tokens", f"{speed:.1f} tok/s", f"first token {first:.1f}s"]
        if used:
            bits.append(f"{used:,} in context")
        self.write("\n\n" + self.c(GREY, "  " + " \u00b7 ".join(bits)) + "\n")


_CODES = re.compile(r"(\x1b\[[0-9;?]*[A-Za-z])")


def clip(text, n):
    """At most n visible characters (colour codes kept), an ellipsis where it was cut."""
    if vis(text) <= n:
        return text
    out, seen, i = [], 0, 0
    while i < len(text):
        if text[i] == "\x1b":
            j = text.find("m", i)
            j = len(text) - 1 if j < 0 else j
            out.append(text[i:j + 1])
            i = j + 1
            continue
        if seen >= n - 1:
            break
        out.append(text[i])
        seen += 1
        i += 1
    return "".join(out) + "\u2026" + RESET


class Spinner(threading.Thread):
    """Drawn in place 12 times a second: the line is overwritten (never blanked first), the cursor hidden, each frame
    one write, so nothing flickers."""
    PULSE = [ESC + f"38;2;{r};{g};{b}m" for r, g, b in
             ((34, 160, 107), (52, 178, 124), (74, 196, 142), (96, 212, 160), (74, 196, 142), (52, 178, 124))]

    def __init__(self, ui, label):
        super().__init__(daemon=True)
        self.ui, self.label, self.t0, self.halt = ui, label, time.monotonic(), threading.Event()

    def frame(self, i):
        sec = time.monotonic() - self.t0
        glyph = SPIN[i % len(SPIN)]
        if self.ui.color:
            head = self.PULSE[(i // 2) % len(self.PULSE)] + glyph + " " + self.label + "\u2026" + RESET
        else:
            head = glyph + " " + self.label + "..."
        return "\r" + head + self.ui.c(GREY, f" ({sec:.0f}s \u00b7 Ctrl+C to stop)") + ESC + "K"

    def run(self):
        i = 0
        with self.ui.lock:
            if not self.ui.scroll:
                self.ui.out.write(ESC + "?25l" + self.frame(0))   # the first frame at once, the cursor hidden
            self.ui.out.flush()
        while not self.halt.wait(0.08):
            i += 1
            with self.ui.lock:
                if self.halt.is_set():
                    break
                if self.ui.scroll:   # full screen, scrolled back: the page stays still
                    continue
                self.ui.out.write(self.frame(i))
                self.ui.out.flush()

    def stop(self):
        self.halt.set()
        self.join(0.5)
        with self.ui.lock:
            if not self.ui.scroll:
                self.ui.out.write("\r" + ESC + "K" + ESC + "?25h")
            self.ui.out.flush()
        return time.monotonic() - self.t0


class Markdown:
    """Streams a reply with its Markdown shown: **bold**, `code`, # headings, ``` blocks. A marker that may continue in
    the next piece is held back until it does."""
    def __init__(self, ui):
        self.ui, self.hold, self.bold, self.code, self.block, self.head, self.sol, self.started = ui, "", False, False, False, False, True, False
        self.col, self.word, self.wlen = 0, [], 0   # wrapping: the column, the word not yet written

    # wrapped between words at the window's edge, each line padded by two spaces: a word is held until it ends,
    # then goes on this line or the next
    def _put(self, pieces):
        limit = self.ui.width() - 2
        out = []
        def flush():
            out.extend(self.word)
            self.col += self.wlen
            self.word, self.wlen = [], 0
        parts = []
        for piece in pieces:
            parts.extend(x for x in _CODES.split(piece) if x)
        for piece in parts:
            if piece.startswith("\x1b"):
                (self.word if self.word else out).append(piece)
                continue
            for ch in piece:
                if ch == "\n":
                    flush()
                    out.append("\n")
                    self.col = 0
                elif ch == " ":
                    flush()
                    if self.col >= limit:
                        out.append("\n  ")
                        self.col = 2
                    else:
                        out.append(" ")
                        self.col += 1
                else:
                    if self.col + self.wlen + 1 > limit and self.col > 2:
                        out.append("\n  ")   # the word goes to the next line
                        self.col = 2
                    self.word.append(ch)
                    self.wlen += 1
                    if self.wlen >= limit - 2:   # a word longer than a whole line: cut
                        flush()
                        out.append("\n  ")
                        self.col = 2
        if out:
            self.ui.write("".join(out))

    def _style(self):
        if not self.ui.color:
            return ""
        s = RESET
        if self.block:
            return s + CYAN
        if self.head or self.bold:
            s += BOLD
        if self.code:
            s += CYAN
        return s

    def feed(self, text):
        if not self.started:
            self.started = True
            self.ui.write(self.ui.c(BOLD, DOT) + " ")
            self.col = 2
        text = self.hold + text
        self.hold = ""
        out = []
        i = 0
        while i < len(text):
            ch = text[i]
            rest = text[i:]
            if self.sol:
                # a line's start: a fence, a heading, or nothing special. Not sure yet: wait for more.
                if len(rest) < 4 and "\n" not in rest and rest.strip("`# ") == "" and rest:
                    self.hold = rest
                    break
                if rest.startswith("```"):
                    self.block = not self.block
                    nl = rest.find("\n")
                    if nl < 0:
                        self.hold = rest
                        break
                    lang = rest[3:nl].strip()
                    if self.block and lang:
                        out.append((self.ui.c(GREY, f"  {lang}") if self.ui.color else f"  {lang}") + "\n  ")
                    elif self.block:
                        out.append("  ")
                    out.append(self._style())
                    i += nl + 1
                    if not self.block:
                        out.append("")
                    self.sol = True
                    continue
                if not self.block and ch == "#":
                    j = 0
                    while j < len(rest) and rest[j] == "#":
                        j += 1
                    if j < len(rest) and rest[j] == " ":
                        self.head = True
                        out.append(self._style())
                        i += j + 1
                        self.sol = False
                        continue
                self.sol = False
                if self.block:
                    out.append("  ")
            if ch == "\n":
                self.head = False
                out.append(self._style() + "\n  ")
                self.sol = True
                i += 1
                continue
            if not self.block:
                if ch == "*" and rest.startswith("**"):
                    self.bold = not self.bold
                    out.append(self._style())
                    i += 2
                    continue
                if ch == "*" and len(rest) == 1:
                    self.hold = "*"
                    break
                if ch == "`":
                    if len(rest) < 3 and rest.strip("`") == "":
                        self.hold = rest
                        break
                    self.code = not self.code
                    out.append(self._style())
                    i += 1
                    continue
            out.append(ch)
            i += 1
        self._put(out)

    def end(self):
        if self.hold:
            h, self.hold = self.hold, ""
            self._put([h])
        if self.word:
            self.ui.write("".join(self.word))
            self.word, self.wlen = [], 0
        if self.started and self.ui.color:
            self.ui.write(RESET)


# ---------------------------------------------------------------- a tool call as the model writes it
def partial_str(args, key):
    """The JSON string value of `key` in arguments still being written: (text so far, finished) or (None, False)."""
    import re as _re
    m = _re.search(r'"%s"\s*:\s*"' % _re.escape(key), args)
    if not m:
        return None, False
    out, i, n = [], m.end(), len(args)
    esc = {"n": "\n", "t": "\t", "r": "", '"': '"', "\\": "\\", "/": "/", "b": "", "f": ""}
    while i < n:
        ch = args[i]
        if ch == '"':
            return "".join(out), True
        if ch == "\\":
            if i + 1 >= n:
                break
            e = args[i + 1]
            if e == "u":
                if i + 6 > n:
                    break
                try:
                    out.append(chr(int(args[i + 2:i + 6], 16)))
                except ValueError:
                    pass
                i += 6
                continue
            out.append(esc.get(e, e))
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out), False


STREAM_BODY = {"write_file": "content", "create_artifact": "content"}   # tools whose text the stream already showed
HEAD_KEY = {"recall": "query", "process_stop": "id", "process_output": "id", "shell": "command", "exec": "program", "research": "question",
            "web_search": "query", "web_fetch": "url"}


class ToolStream:
    """Shows a tool call while the model writes it: `● Create` as soon as the tool is chosen, then its arguments as
    they are typed. The JSON is read as it comes (events: a container opens or closes, a value starts, a character,
    a value ends); a renderer turns the events into something readable. The default writes `key: value`; artifacts
    and files have their own (slides as cards, a document as a page, a file as numbered lines)."""
    def __init__(self, ui):
        self.ui, self.name, self.headed = ui, "", False
        self.pos, self.stack, self.expect_key, self.key = 0, [], False, ""
        self.in_str, self.is_key, self.keybuf, self.scalar = False, False, "", False
        self.col, self.cont = 0, "      "
        self.r = None

    # ---- output
    def out(self, text, style=None):
        if not text:
            return
        self.ui.write(self.ui.c(style, text) if style else text)
        nl = text.rfind("\n")
        self.col = vis(text) - vis(text[: nl + 1]) if nl >= 0 else self.col + vis(text)

    def line(self, text="", style=None):
        """A new line (the current one ended first)."""
        self.out("\n" if self.col else "")
        self.out(text, style)

    def ch(self, c, style):
        """A character of a value, wrapped between words; a newline in the value continues under `cont`."""
        w = self.ui.width() - 4
        if c == "\n":
            self.out("\n" + self.cont)
        elif c == "\r":
            return
        elif c == " " and self.col >= w - 18:
            self.out("\n" + self.cont)
        else:
            if self.col >= w:
                self.out("\n" + self.cont)
            self.out(c, style)

    def path(self):
        """The keys from the top to the value being written: ('slides', 0, 'bullets', 2)"""
        return tuple(e[1] for e in self.stack[1:]) + ((self.key,) if self.stack and self.stack[-1][0] == "obj" else
                                                     (self.stack[-1][2],) if self.stack else ())

    # ---- the JSON as it comes
    def feed(self, name, args):
        self.name = name or self.name
        if not self.name:
            return False
        if self.name == "create_artifact" and getattr(self.ui, "preview", None):
            self.ui.preview.update(args)
        if not self.headed:
            self.ui.stop_spin()
            self.r = (ArtifactView if self.name == "create_artifact" else FileView if self.name == "write_file"
                      else KeyView)(self)
            self.ui.write("\n" + self.ui.c(GREEN, DOT) + " " + self.ui.c(BOLD, TOOL_NAMES.get(self.name, self.name)))
            self.col = 2 + len(TOOL_NAMES.get(self.name, self.name))
            self.headed = True
        esc = {"n": "\n", "t": "    ", "r": "\r", '"': '"', "\\": "\\", "/": "/", "b": "", "f": ""}
        i, n = self.pos, len(args)
        while i < n:
            c = args[i]
            if self.in_str:
                if c == "\\":
                    if i + 1 >= n:
                        break
                    e = args[i + 1]
                    if e == "u":
                        if i + 6 > n:
                            break
                        try:
                            d = chr(int(args[i + 2:i + 6], 16))
                        except ValueError:
                            d = ""
                        i += 6
                    else:
                        d = esc.get(e, e)
                        i += 2
                    if self.is_key:
                        self.keybuf += d
                    else:
                        self.r.char(d)
                    continue
                if c == '"':
                    self.in_str = False
                    if self.is_key:
                        self.key, self.keybuf = self.keybuf, ""
                    else:
                        self.r.end()
                    i += 1
                    continue
                if self.is_key:
                    self.keybuf += c
                else:
                    self.r.char(c)
                i += 1
                continue
            if self.scalar:
                if c in ",}] \n\r\t":
                    self.scalar = False
                    self.r.end()
                    continue
                self.r.char(c)
                i += 1
                continue
            if c in " \n\r\t":
                pass
            elif c in "{[":
                kind = "obj" if c == "{" else "arr"
                if self.stack and self.stack[-1][0] == "arr":
                    self.stack[-1][2] += 1
                where = self.key if self.stack and self.stack[-1][0] == "obj" else (self.stack[-1][2] if self.stack else None)
                self.r.open(kind, self.path() if self.stack else ())
                self.stack.append([kind, where, -1])
                self.expect_key = kind == "obj"
            elif c in "}]":
                if self.stack:
                    kind = self.stack[-1][0]
                    here = tuple(e[1] for e in self.stack[1:])   # the container's own place
                    self.stack.pop()
                    self.r.close(kind, here)
            elif c == ",":
                if self.stack and self.stack[-1][0] == "obj":
                    self.expect_key = True
            elif c == ":":
                self.expect_key = False
            elif c == '"':
                self.in_str = True
                self.is_key = bool(self.stack) and self.stack[-1][0] == "obj" and self.expect_key
                if not self.is_key:
                    if self.stack[-1][0] == "arr":
                        self.stack[-1][2] += 1
                    self.r.start(self.path())
            else:
                self.scalar = True
                if self.stack and self.stack[-1][0] == "arr":
                    self.stack[-1][2] += 1
                self.r.start(self.path())
                continue
            i += 1
        self.pos = i
        return True

    def finish(self):
        if self.col:
            self.out("\n")
        if self.name == "create_artifact" and getattr(self.ui, "preview", None):
            self.ui.preview.done()


class KeyView:
    """Any tool: `key: value`, nested lists indented."""
    def __init__(self, ts):
        self.t = ts

    def indent(self, path):
        return "    " + "  " * max(0, len(path) - 1)

    def open(self, kind, path):
        if path:
            label = path[-1]
            self.t.line(self.indent(path) + (f"{label}:" if isinstance(label, str) else "-"), GREY)

    def close(self, kind, path):
        pass

    def start(self, path):
        label = path[-1] if path else ""
        ind = self.indent(path)
        self.t.line(ind)
        self.t.out(f"{label}: " if isinstance(label, str) else "- ", GREY)
        self.t.cont = ind + "  "

    def char(self, c):
        self.t.ch(c, FUR)

    def end(self):
        self.t.out("\n")


class FileView(KeyView):
    """write_file: the path beside the tool's name, then the file as numbered lines."""
    def __init__(self, ts):
        super().__init__(ts)
        self.n, self.field = 0, None

    def start(self, path):
        self.field = path[-1] if path else None
        if self.field == "path":
            self.t.out("  ")
        elif self.field == "content":
            self.n = 1
            self.t.line(self.t.ui.c(GREY, f"  {self.n:4} \u2502 "))
            self.t.cont = "         "
        else:
            super().start(path)

    def char(self, c):
        if self.field == "path":
            self.t.out(c, GREY)
        elif self.field == "content":
            if c == "\n":
                self.n += 1
                self.t.out("\n" + self.t.ui.c(GREY, f"  {self.n:4} \u2502 "))
            elif c != "\r":
                w = self.t.ui.width() - 4
                if self.t.col < w:
                    self.t.out(c, FUR)
        else:
            super().char(c)

    def end(self):
        self.t.out("\n")
        self.field = None


class LiveMd:
    """A document's Markdown drawn as it streams, a character at a time. A line's start is held until it is
    clear what it is (a heading, a rule, a list item, a quote); inline, **bold** and `code` change the style and
    their markers are not shown, and a link shows its text only (its address when it is a web one, dimmed)."""
    def __init__(self, view):
        self.v, self.t = view, view.t
        self.head = ""          # the start of the line, held until it is known
        self.sol = True
        self.style = FUR        # the line's style (a heading: bold)
        self.bold = self.code = False
        self.link = None        # None, "text" (inside [..]), "url" (inside (..), hidden)
        self.url = ""
        self.star = False       # a "*" seen: one more makes "**"
        self.fence = False      # inside ``` ... ```

    def _cur(self):
        if self.fence or self.code:
            return CYAN
        if self.bold:
            return BOLD
        return self.style

    def _nl(self):
        self.t.out("\n" + self.t.cont)

    def _start(self, head):
        """The line's start decided: its prefix drawn, the rest of `head` fed as text."""
        h = head
        st = h.lstrip(" ")
        ind = " " * min(len(h) - len(st), 6)
        if st.startswith("```"):
            self.fence = not self.fence
            return "skipline"
        if self.fence:
            self.t.out(h, CYAN)
            return ""
        m = re.match(r"(#{1,6}) ", st)
        if m:
            self.style = BOLD
            if len(m.group(1)) == 1:
                self.style = BOLD + BRAND   # the title: green too
            return st[m.end():]
        if re.fullmatch(r"(-{3,}|\*{3,}|_{3,})", st.strip()):
            self.t.out(self.t.ui.c(GREY, "\u2500" * 40))
            return "rule"
        m = re.match(r"[-*+] ", st)
        if m:
            self.t.out(ind + self.t.ui.c(BRAND, "\u2022") + " ")
            return st[m.end():]
        m = re.match(r"(\d+)[.)] ", st)
        if m:
            self.t.out(ind + self.t.ui.c(BRAND, m.group(1) + ".") + " ")
            return st[m.end():]
        if st.startswith("> "):
            self.t.out(self.t.ui.c(GREY, "\u2503 "))
            self.style = GREY
            return st[2:]
        if st.startswith("|"):
            self.style = FUR   # a table row: shown as written, its bars dimmed below
            return h
        return h

    def feed(self, c):
        if c == "\r":
            return
        if self.sol:
            if c == "\n":
                if self.head:   # a line made only of its start (a rule, a fence, a short line)
                    rest = self._start(self.head)
                    if rest not in ("rule", "skipline"):
                        for ch in rest:
                            self._char(ch)
                self.head, self.style, self.bold, self.code, self.link = "", FUR, False, False, None
                self._nl()
                return
            self.head += c
            st = self.head.lstrip(" ")
            undecided = (not st or (st[0] in "#-*+_>`|" and len(st) < 7 and " " not in st[1:] and st.strip(st[0]) == "")
                         or (st[0].isdigit() and len(st) < 5 and re.fullmatch(r"\d+[.)]?", st)))
            if undecided:
                return
            rest = self._start(self.head)
            self.head, self.sol = "", False
            if rest == "skipline":
                self.skip = True
                return
            for ch in ("" if rest == "rule" else rest):
                self._char(ch)
            return
        if getattr(self, "skip", False):   # the rest of a ``` line (its language)
            if c == "\n":
                self.skip = False
                self.sol = True
            return
        if c == "\n":
            if self.star:
                self.star = False
            self.sol, self.style, self.bold, self.code, self.link = True, FUR, False, False, None
            self._nl()
            return
        self._char(c)

    def _char(self, c):
        if self.fence:
            self.t.ch(c, CYAN)
            return
        if self.link == "url":
            if c == ")":
                u = self.url
                self.link, self.url = None, ""
                if u.startswith("http"):
                    self.t.out(" " + self.t.ui.c(GREY, u if len(u) < 50 else u[:47] + "..."))
            else:
                self.url += c
            return
        if self.link == "close":
            if c == "(":
                self.link = "url"
                return
            self.link = None
            self.t.ch("]", self._cur())
        if c == "*" or c == "_" and self.star:
            if self.star:
                self.star = False
                self.bold = not self.bold
            else:
                self.star = True
            return
        if self.star:   # a lone "*": shown after all
            self.star = False
            self.t.ch("*", self._cur())
        if c == "`":
            self.code = not self.code
            return
        if c == "[" and not self.code:
            self.link = "text"
            return
        if c == "]" and self.link == "text":
            self.link = "close"
            return
        if c == "|" and self.style == FUR and not self.code:
            self.t.ch(c, GREY)
            return
        self.t.ch(c, self._cur())


class ArtifactView(KeyView):
    """create_artifact: the file's name and kind, its title, slides as cards built as they are written, a
    document's text as a page (headings bold), a table's rows, a chart's numbers."""
    KINDS = {"pptx": "PowerPoint", "docx": "Word", "pdf": "PDF", "xlsx": "Excel", "csv": "CSV", "md": "Markdown",
             "html": "Web page", "svg": "Picture", "json": "JSON", "yaml": "YAML", "zip": "Zip", "txt": "Text"}

    def __init__(self, ts):
        super().__init__(ts)
        self.field, self.path_buf, self.slide, self.sol, self.bold = None, "", 0, True, False
        self.bar = self.t.ui.c(BRAND, "\u2502") + " "
        self.ext, self.mode, self.drew, self.n, self.lead = "", None, False, 0, ""

    PAGES = {"md", "markdown", "docx", "pdf", "odt", "rtf", "txt"}

    def _gutter(self, n=None):
        """The left margin of a code line: its number, or a dotted bar where a long line goes on."""
        return "    " + self.t.ui.c(GREY, (f"{n:4} " if n else "     ") + ("\u2502 " if n else "\u2506 "))

    def _code_char(self, c):
        if c == "\n":
            self.n += 1
            self.t.out("\n" + self._gutter(self.n))
        elif c == "\r":
            return
        else:
            if self.t.col >= self.t.ui.width() - 2:
                self.t.out("\n" + self._gutter())   # a long line goes on below, marked
            self.t.out(c, FUR)

    def card_w(self):
        return min(self.t.ui.width() - 10, 60)

    def open(self, kind, path):
        if len(path) == 2 and path[0] == "slides" and kind == "obj":
            self.slide += 1
            name = f" Slide {self.slide} "
            self.t.line("    " + self.t.ui.c(BRAND, "\u256d\u2500" + name + "\u2500" * max(4, self.card_w() - len(name) - 2)))
        elif path in (("slides",), ("rows",), ("data",), ("chart",)) or (len(path) >= 2 and path[0] == "slides"):
            pass
        else:
            super().open(kind, path)

    def close(self, kind, path):
        if len(path) == 2 and path[0] == "slides" and kind == "obj":
            self.t.line("    " + self.t.ui.c(BRAND, "\u2570" + "\u2500" * (self.card_w() - 1)) + "\n")
            self.t.col = 0

    def start(self, path):
        f = path[-1] if path else None
        self.field = (path[0], f) if path and path[0] == "slides" else f
        if f == "path" and len(path) == 1:
            self.path_buf = ""
            return
        if len(path) == 1 and f == "title":
            self.t.line("    ")
            self.t.cont = "    "
            return
        if len(path) == 1 and f in ("content", "typst", "text", "markdown", "body", "html", "code"):
            self.field, self.mode, self.lead, self.drew = "content", None, "", True
            if self.ext:   # the kind known from the path: a page for prose, numbered lines for code
                self._begin("page" if self.ext in self.PAGES else "code")
            return
        if path and path[0] == "slides":
            ind = "    " + self.bar
            if f == "title":
                self.t.line(ind)
            elif (isinstance(f, int) and len(path) >= 3 and path[-2] in ("bullets", "points")) or f in ("bullets", "points"):
                self.t.line(ind + "  " + self.t.ui.c(BRAND, "\u2022") + " ")
                self.field, self.sol = ("slides", "bulletstr" if isinstance(f, str) else "bullet"), True
            elif f == "notes":
                self.t.line(ind + self.t.ui.c(GREY, "  notes: "))
            elif isinstance(f, str):
                self.t.line(ind + self.t.ui.c(GREY, f"  {f}: "))
            else:
                self.t.line(ind + "    ")
            self.t.cont = ind + "    "
            return
        super().start(path)

    def _begin(self, mode):
        self.mode = mode
        if mode == "page":
            self.t.line("    " + self.t.ui.c(BRAND, "\u256d\u2500 Document " + "\u2500" * 30))
            self.t.line("    " + self.bar)
            self.t.cont = "    " + self.bar
            self.sol, self.bold = True, False
            self.md = LiveMd(self)
        else:
            self.n = 1
            self.t.line(self._gutter(1))
        for ch in self.lead:   # what was held while deciding
            self.char(ch)
        self.lead = ""

    def char(self, c):
        f = self.field
        if f == "path":
            self.path_buf += c
            return
        if f == "content" and self.mode is None:
            # the kind not known yet: the first real character decides (markup or code -> code; words -> page)
            self.lead += c
            if c.strip():
                lead, self.lead = self.lead, ""
                self.mode = "deciding"
                self._begin("code" if c in "<{[(/@$;=" or lead.lstrip().startswith(("import ", "def ", "function ", "const ", "#include", "#!", "package ")) else "page")
                self.lead = ""
                for ch in lead:
                    self.char(ch)
            return
        if f == "content" and self.mode == "code":
            self._code_char(c)
            return
        if f == "title":
            self.t.ch(c, BOLD)
        elif f == "content":
            self.md.feed(c)
        elif f == ("slides", "title"):
            self.t.ch(c, BOLD)
        elif f == ("slides", "bulletstr"):   # one string of bullets: a line each, its "- " dropped
            if c == "\n":
                self.t.line("    " + self.bar + "  " + self.t.ui.c(BRAND, "\u2022") + " ")
                self.sol = True
            elif self.sol and c in "-*\u2022 ":
                return
            else:
                self.sol = False
                self.t.ch(c, FUR)
        elif isinstance(f, tuple) and f[1] == "notes":
            self.t.ch(c, GREY)
        else:
            self.t.ch(c, FUR)

    def end(self):
        f = self.field
        if f == "content" and self.mode == "code":
            self.t.line("    " + self.t.ui.c(GREY, f"     \u2570\u2500 {self.n} lines"))
            self.t.out("\n")
            self.field = None
            return
        if f == "path":
            pth = self.path_buf
            name = pth.replace("\\", "/").rsplit("/", 1)[-1]
            ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
            folder = pth[: len(pth) - len(name)].rstrip("\\/")
            home = str(Path.home())
            if folder.lower().startswith(home.lower()):
                folder = "~" + folder[len(home):]
            self.ext = ext
            label = self.t.ui.c(BOLD, name) + self.t.ui.c(GREY, f"  {folder} \u00b7 {self.KINDS.get(ext, ext.upper())}")
            if self.drew:   # the path came after the content: said on its own line
                self.t.line("    " + self.t.ui.c(GREY, "saved as ") + label)
            else:
                self.t.out("  " + label)
        elif f == "content":
            self.t.line("    " + self.t.ui.c(BRAND, "\u2570" + "\u2500" * 40))
        self.t.out("\n")
        self.field = None


# ---------------------------------------------------------------- a menu chosen with the arrows
def _read_key():
    """'up', 'down', 'enter', 'esc', or the character typed."""
    if os.name == "nt":
        import msvcrt
        ch = msvcrt.getwch()
        if ch in ("\x00", "\xe0"):
            k = msvcrt.getwch()
            return {"H": "up", "P": "down"}.get(k, "")
        if ch == "\r":
            return "enter"
        if ch == "\x1b":
            return "esc"
        if ch == "\x03":
            raise KeyboardInterrupt
        return ch
    import termios, tty
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = sys.stdin.read(1)
        if ch == "\x1b":
            import select
            if select.select([sys.stdin], [], [], 0.05)[0]:
                seq = sys.stdin.read(2)
                return {"[A": "up", "[B": "down"}.get(seq, "")
            return "esc"
        if ch in ("\r", "\n"):
            return "enter"
        if ch == "\x03":
            raise KeyboardInterrupt
        return ch
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def choose(ui, options, esc=None, start=0):
    """The index chosen with the arrows and Enter, a number key, or Esc (esc: its index); the pointer starts on start."""
    ed = getattr(ui, "editor", None)
    if ed:
        ed.paused = True
    try:
        return _choose(ui, options, esc, start)
    finally:
        if getattr(ui, "panel", None):
            ui.panel_dirty = False   # the menu was answered: the panel closes without another key
        elif ed:
            ed.paused = False


def _choose(ui, options, esc=None, start=0):
    if not (ui.live and ui.color) or not sys.stdin.isatty():
        for i, o in enumerate(options):
            ui.write(f"    {i + 1}. {o}\n")
        while True:
            try:
                c = input("    > ").strip()
            except EOFError:
                return esc if esc is not None else len(options) - 1
            if c.isdigit() and 1 <= int(c) <= len(options):
                return int(c) - 1
            if c.lower() in ("y", "yes"):
                return 0
            if c.lower() in ("n", "no", "") and esc is not None:
                return esc
    at = start if 0 <= start < len(options) else 0

    def draw(first):
        if not first:
            ui.write(ESC + f"{len(options)}A")
        for i, o in enumerate(options):
            mark = ui.c(BRAND + BOLD, f"  {ARROW} {i + 1}. {o}") if i == at else ui.c(GREY, f"    {i + 1}. ") + o
            ui.write("\r" + ESC + "2K" + mark + "\n")
    ui.write(ESC + "?25l")   # the cursor hidden while choosing
    try:
        draw(True)
        while True:
            k = _read_key()
            if k == "up":
                at = (at - 1) % len(options)
            elif k == "down":
                at = (at + 1) % len(options)
            elif k == "enter":
                return at
            elif k == "esc" and esc is not None:
                at = esc
                draw(False)
                return esc
            elif k.isdigit() and 1 <= int(k) <= len(options):
                at = int(k) - 1
                draw(False)
                return at
            elif k.lower() == "y":
                at = 0
                draw(False)
                return 0
            elif k.lower() == "n" and esc is not None:
                at = esc
                draw(False)
                return esc
            else:
                continue
            draw(False)
    finally:
        ui.write(ESC + "?25h")


def show_diff(ui, old, new, limit=24):
    """An edit as removed (red) and added (green) lines."""
    import difflib
    rows = list(difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm="", n=1))[2:]
    w = ui.width() - 10
    for r in rows[:limit]:
        if r.startswith("@@"):
            ui.write(ui.c(GREY, "     \u22ee") + "\n")
        elif r.startswith("-"):
            ui.write(ui.c(RED, f"   - {r[1:][:w]}") + "\n")
        elif r.startswith("+"):
            ui.write(ui.c(GREEN, f"   + {r[1:][:w]}") + "\n")
        else:
            ui.write(ui.c(GREY, f"     {r[1:][:w]}") + "\n")
    if len(rows) > limit:
        ui.write(ui.c(GREY, f"     \u2026 +{len(rows) - limit} lines") + "\n")


class Pacer(threading.Thread):
    """Text drawn at an even pace (60 frames a second) instead of in the bursts the model sends: each frame takes a
    share of what is waiting, so a burst spreads over ~0.1 s and the text never falls behind."""
    def __init__(self, sink):
        super().__init__(daemon=True)
        self.sink, self.buf, self.lock, self.halt = sink, "", threading.Lock(), threading.Event()
        self.idle = threading.Event()
        self.idle.set()
        self.start()

    def put(self, text):
        if text:
            with self.lock:
                self.buf += text
                self.idle.clear()

    def run(self):
        while not self.halt.is_set():
            time.sleep(1 / 60)
            with self.lock:   # taken and drawn under one lock: a flush never interleaves with a frame
                if not self.buf:
                    self.idle.set()
                    continue
                n = max(1, -(-len(self.buf) // 6))   # a sixth of the backlog, at least a character
                piece, self.buf = self.buf[:n], self.buf[n:]
                self.sink(piece)

    def flush(self):
        """Everything waiting drawn now (before a tool call, at the end)."""
        with self.lock:
            piece, self.buf = self.buf, ""
            if piece:
                self.sink(piece)
        self.idle.set()

    def close(self):
        self.halt.set()
        self.join(0.2)
        self.flush()



WEB_GROUP = {"research", "web_search", "web_fetch", "find_images", "download"}   # one permission: they all go online the same way

INSTANT = {"/models", "/memory", "/ram", "/usage", "/status", "/shells", "/tools", "/help", "/checkup", "/doctor", "/more", "/copy"}
PANEL = {"/memory", "/ram", "/usage", "/models", "/status", "/shells", "/tools", "/help", "/checkup", "/doctor"}   # shown on a screen of their own


class PosixKeys:
    """msvcrt's kbhit() and getwch() on macOS and Linux, for the Editor: the terminal in cbreak mode (keys one at a
    time, no echo; output and Ctrl+C as usual) while the box reads, back to normal while it is paused (menus, input()
    prompts) and at exit. The keys as the Windows console gives them: Enter "\r", Backspace "\x08", the arrows
    "\xe0H"/"\xe0P", Esc "\x1b"; other escape sequences (other arrows, F-keys) are dropped."""
    def __init__(self):
        import termios, tty, atexit
        self.termios, self.tty = termios, tty
        self.fd = sys.stdin.fileno()
        self.saved = termios.tcgetattr(self.fd)
        self.pending = []
        self.raw = False
        atexit.register(self.cooked)
        self.cbreak()

    def cbreak(self):
        if not self.raw:
            self.tty.setcbreak(self.fd, self.termios.TCSANOW)
            self.raw = True

    def cooked(self):
        if self.raw:
            try:
                self.termios.tcsetattr(self.fd, self.termios.TCSADRAIN, self.saved)
            except Exception:
                pass
            self.raw = False

    def _ready(self, wait=0.0):
        import select
        try:
            return bool(select.select([self.fd], [], [], wait)[0])
        except (OSError, ValueError):
            return False

    def _byte_char(self):
        """One character from the terminal (a UTF-8 sequence read whole)."""
        b = os.read(self.fd, 1)
        if not b:
            return "\x04"
        n = 1 if b[0] < 0x80 else 2 if b[0] >> 5 == 6 else 3 if b[0] >> 4 == 14 else 4 if b[0] >> 3 == 30 else 1
        while len(b) < n and self._ready(0.05):
            b += os.read(self.fd, 1)
        return b.decode("utf-8", "replace")

    def _fill(self):
        ch = self._byte_char()
        if ch == "\x1b":
            if not self._ready(0.03):
                self.pending.append("\x1b")   # Esc alone
                return
            seq = ""
            while self._ready(0.01) and len(seq) < 8:
                seq += self._byte_char()
                if seq[-1].isalpha() or seq[-1] == "~":
                    break
            code = {"[A": "H", "OA": "H", "[B": "P", "OB": "P", "[5~": "I", "[6~": "Q", "[H": "G", "[1~": "G",
                    "[F": "O", "[4~": "O"}.get(seq)
            if code:
                self.pending += ["\xe0", code]
            return   # anything else: not a key the box uses
        self.pending.append({"\n": "\r", "\x7f": "\x08"}.get(ch, ch))

    def kbhit(self):
        if self.pending:
            return True
        if not self._ready():
            return False
        self._fill()
        return bool(self.pending)

    def getwch(self):
        while not self.pending:
            self._fill()
        return self.pending.pop(0)


class Editor:
    """The input box's line editor (Windows console; macOS and Linux through PosixKeys). It reads keys without blocking, so it also runs while the model
    works: what is typed then shows in the box, and Enter queues the message, sent when the reply ends. Menus pause
    it (they read keys of their own). A paste of several lines stays one message: an Enter with more keys already
    waiting is a line break, not a send."""
    def __init__(self, ui):
        if os.name == "nt":
            import msvcrt
            self.k = msvcrt
        else:
            self.k = PosixKeys()
        self.ui = ui
        self.buf, self.queue = "", []
        self.paused = False
        self.sel = 0        # the suggestion chosen with the arrows
        self.push_now = False   # Enter on an empty box with messages queued: stop the reply, send them
        self.instant = []       # commands that only show something: run at once, even mid-reply
        self.pastes = 0         # pastes so far, for their tags
        self.commands = []  # [(command, what it does)]: set by the chat
        self.halt = threading.Event()
        self.thread = None

    @property
    def paused(self):
        return self._paused

    @paused.setter
    def paused(self, value):
        """Menus and prompts read keys of their own: the terminal back to normal for them (macOS/Linux)."""
        self._paused = value
        k = getattr(self, "k", None)
        if hasattr(k, "cbreak"):
            k.cooked() if value else k.cbreak()

    # ---- the box's middle row
    def row(self, w):
        """The text inside the box (between its borders), w columns wide."""
        lines = self.buf.split("\n")
        text = lines[-1]
        more = ""
        if len(lines) > 1:   # a paste of several lines: a tag in its place, what is typed after it shown
            tag = self.ui.c(CYAN, f"[Pasted text #{self.pastes} +{len(lines) - 1} lines]")
            text, more = "", tag + (" " + lines[-1] if lines[-1] else "")
        tail = ""
        room = w - 4 - vis(more) - vis(tail)
        if len(text) > room:
            text = "\u2026" + text[-(room - 1):]
        if not text and not more and self.ui.placeholder:
            hint = self.ui.placeholder[: max(0, room)]
            body = self.ui.c(BOLD, ARROW) + " " + self.ui.c(GREY, hint)
            return body + " " * max(0, w - 2 - vis(body)), 5
        body = self.ui.c(BOLD, ARROW) + " " + text + more
        return body + " " * max(0, w - 2 - vis(body) - vis(tail)) + tail, 3 + 2 + len(text) + vis(more)

    def queue_rows(self, w):
        """The GAP rows above the box: the messages waiting to be sent, oldest first, dimmed."""
        rows = [""] * self.ui.GAP
        if not self.queue:
            return rows
        shown = self.queue[: self.ui.GAP]
        if len(self.queue) > self.ui.GAP:
            shown = self.queue[: self.ui.GAP - 1]
        for i, q in enumerate(shown):
            line = q.replace("\n", " \u23ce ")
            if q.startswith("/"):   # a command: it runs (it is not sent to the model)
                rows[i] = clip("  " + self.ui.c(GREY, "\u23f5 ") + self.ui.c(BRAND, line) + self.ui.c(GREY, "  command"), w - 34)
            else:
                rows[i] = clip("  " + self.ui.c(GREY, "\u23f5 " + line), w - 34)
        if len(self.queue) > self.ui.GAP:
            rows[-1] = "  " + self.ui.c(GREY, f"\u23f5 +{len(self.queue) - len(shown)} more")
        cmd = self.queue[0].startswith("/")
        label = ("stopping the reply\u2026" if self.push_now else
                 "after this reply \u00b7 Enter: now" if cmd else "press Enter to send now")
        rows[0] = clip(rows[0], w - 32) + " " * max(0, w - 32 - vis(clip(rows[0], w - 32))) + self.ui.c(GREY, f"{label:>30}")
        return rows

    def matches(self):
        """The commands that begin with what is typed, while it is a command still being written."""
        b = self.buf
        if not b.startswith("/") or " " in b or "\n" in b:
            return []
        return [(c, d) for c, d in self.commands if c.startswith(b.lower())]

    def info_rows(self, w):
        """The two lines under the box: the suggestions while a command is typed, else the chat's own lines."""
        m = self.matches()
        if not m:
            return [clip(x, w - 1) for x in self.ui.info_lines()]
        self.sel %= len(m)
        c, d = m[self.sel]
        first = "  " + self.ui.c(BRAND, ARROW + " " + c) + "  " + self.ui.c(GREY, d)
        rest = [x for i, (x, _) in enumerate(m) if i != self.sel]
        second = "    " + self.ui.c(GREY, "  ".join(rest[:12]) if rest else "Tab completes \u00b7 Enter runs")
        if rest:
            second += self.ui.c(GREY, "   \u2191\u2193 choose \u00b7 Tab completes")
        return [clip(first, w - 1), clip(second, w - 1)]

    def complete(self):
        m = self.matches()
        if m:
            self.buf = m[self.sel % len(m)][0]
            self.sel = 0

    def draw(self, cursor_in_box):
        ui = self.ui
        if not ui.fixed or ui.panel:
            return
        w = ui.W
        r = ui.H - ui.BAR + 2
        body, col = self.row(w - 2)
        rows = self.info_rows(w)
        top = ui.H - ui.BAR + 1
        out = "" if cursor_in_box else "\x1b7"
        for k, q in enumerate(self.queue_rows(w)):
            out += ESC + f"{top - ui.GAP + k};1H" + ESC + "2K" + q
        out += ESC + f"{r};2H" + " " + body[:10_000] + ESC + f"{r};{w}H" + ui.c(GREY, "\u2502")
        out += ESC + f"{ui.H - 1};1H" + ESC + "2K" + rows[0] + ESC + f"{ui.H};1H" + ESC + "2K" + rows[1]
        out += ESC + f"{r};{min(col, w - 1)}H" + ESC + "?25h" if cursor_in_box else "\x1b8"
        with ui.lock:
            ui.out.write(out)
            ui.out.flush()

    # ---- keys
    def key(self):
        """A key: 'enter', 'back', 'clear', 'skip', or text."""
        ch = self.k.getwch()
        if ch in ("\x00", "\xe0"):
            return {"H": "up", "P": "down", "I": "pgup", "Q": "pgdn", "G": "home", "O": "end"}.get(self.k.getwch(), "skip")
        if ch == "\x03":
            raise KeyboardInterrupt
        if ch == "\t":
            return "tab"
        if ch == "\x0f":
            return "expand"
        if ch == "\r":
            return "\n" if self.k.kbhit() else "enter"   # more keys waiting: a paste, so a line break
        if ch == "\x08":
            return "back"
        if ch in ("\x1b", "\x15"):
            return "clear"
        if ch < " " and ch not in "\t":
            return "skip"
        return ch

    def apply(self, k):
        if k == "\n" and "\n" not in self.buf:
            self.pastes += 1
        ui = self.ui
        if k in ("pgup", "pgdn", "home", "end"):   # full screen: the conversation scrolled above the box
            page = max(3, ui.region() - 2) if getattr(ui, "alt", False) else 0
            if k == "end":
                ui.scroll_end()
            elif k == "home":
                ui.scroll_by(10 ** 9)
            else:
                ui.scroll_by(page if k == "pgup" else -page)
            return
        if k in ("up", "down"):
            n = len(self.matches())
            if n:
                self.sel = (self.sel + (1 if k == "down" else -1)) % n
            elif getattr(ui, "alt", False):   # the wheel (alternate scroll sends it as the arrows) or the arrows
                ui.scroll_by(3 if k == "up" else -3)
            return
        if k == "clear" and getattr(ui, "scroll", 0):
            ui.scroll_end()   # Esc while scrolled back: to the end, the text typed kept
            return
        if k == "tab":
            self.complete()
            return
        self.sel = 0 if k not in ("skip",) else self.sel
        if k == "back":
            self.buf = self.buf[:-1]
        elif k == "clear":
            self.buf = ""
        elif k not in ("skip", "enter"):
            self.buf += k

    def read_line(self):
        """At the prompt: a message queued while the model worked, or one typed now."""
        if self.queue:
            # the queued messages go as one (as they were typed while the model worked); not drawn here: the cursor is in the box and the conversation's place is the one saved (a draw
            # that saved again would make the message print over the box); the prompt redraws the bar after
            # a command runs on its own, as a command; the messages before the next command go as one message
            if self.queue[0].startswith("/"):
                text = self.queue.pop(0)
            else:
                n = next((i for i, q in enumerate(self.queue) if q.startswith("/")), len(self.queue))
                text = "\n\n".join(self.queue[:n])
                del self.queue[:n]
            if not self.queue:
                self.push_now = False
            return text
        self.draw(True)
        while True:
            while not self.k.kbhit():   # waiting for a key: a resized window is redrawn at once
                self.ui.resized()
                time.sleep(0.03)
            k = self.key()
            if k == "expand":   # Ctrl+O: the last tool result in full
                self.draw(True)
                return "/more"
            if k == "enter":
                self.ui.scroll_end()
                m = self.matches()
                if m and self.buf not in [c for c, _ in m]:
                    self.complete()   # Enter on a part of a command: the chosen one runs
                text, self.buf = self.buf, ""
                self.draw(True)       # the lines under the box back to normal
                return text
            self.apply(k)
            self.draw(True)

    # ---- while the model works
    def start(self):
        if self.thread:
            return
        self.halt.clear()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        if self.thread:
            self.halt.set()
            self.thread.join(0.3)
            self.thread = None

    def _run(self):
        import _thread
        while not self.halt.is_set():
            if not self.paused:
                self.ui.resized()
            if self.paused or not self.k.kbhit():
                time.sleep(0.03)
                continue
            try:
                k = self.key()
            except KeyboardInterrupt:
                _thread.interrupt_main()   # Ctrl+C read here still stops the reply
                continue
            if k == "expand":   # Ctrl+O during a reply: the last result shown at once
                if "/more" not in self.instant:
                    self.instant.append("/more")
                self.draw(False)
                continue
            if k == "enter" and not self.buf.strip() and self.queue:
                self.push_now = True   # send the queue now: the reply stops at its next moment
                self.draw(False)
                continue
            if k == "enter":
                if self.matches() and self.buf not in [c for c, _ in self.matches()]:
                    self.complete()
                word = self.buf.strip().split(" ")[0].lower()
                if word in INSTANT:
                    self.instant.append(self.buf.strip())   # shown now, not after the reply
                elif self.buf.strip():
                    self.queue.append(self.buf)
                self.buf = ""
            else:
                self.apply(k)
            self.draw(False)
