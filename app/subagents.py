"""Sub-agents for `sparecore harness`: parallel chats. The agent hands self-contained parts of the work to helpers;
every helper is a conversation of its own (the same tools, a fresh context) and they all run AT ONCE, each in its
own thread with its own requests to the engine, which runs several conversations together (its KV_SLOTS: one
batch, each matrix read once for all of them). The main conversation gets back only each helper's report.

On the screen, as Claude Code shows its agents: one status line for all of them (each helper's current step), each
tool call as one short line under its helper, and at the end each helper's result in a few lines. A helper's
permission question (a tool that changes something) is asked here in the main thread, one at a time.

A helper cannot start helpers of its own. Where the engine holds fewer conversations than there are helpers (a
small GPU: one at a time), the others' requests wait for a place and start when one ends."""
import json
import queue
import threading
import time

NAME = "agent"
MAX_TASKS = 4       # helpers in one call
REPORT_CHARS = 6000 # a report's length as it goes back to the main conversation, at most

TOOL = {"type": "function", "function": {
    "name": NAME,
    "description": (
        "Start sub-agents: helpers that run IN PARALLEL, each a separate chat with the same tools and a fresh, empty "
        "context, each returning only a short report. Use it when the user asks for sub-agents, helpers or parallel "
        "work, or when the work is too big for one pass: many files to read or change, several topics to research, a "
        "task with independent parts. Give each helper one self-contained task with everything it needs (paths, "
        "names, what to produce, where to save it), since it does not see this conversation, and make the tasks "
        "independent (they run at the same time). Do not use it for small tasks you can do directly."),
    "parameters": {"type": "object", "properties": {
        "tasks": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": MAX_TASKS,
                  "description": f"1-{MAX_TASKS} independent tasks, one helper each, all run at once. Each a full "
                                 "instruction, e.g. 'Read every .py file in D:\\\\proj\\\\server and list each "
                                 "function that opens a network connection, with file and line.'"}},
        "required": ["tasks"]}}}

# The helper's own instructions go in its first user message, not in the system prompt: the system prompt and the
# tools stay the main conversation's, so the engine's copy of them (its system-prompt cache) serves every helper
# and none of them reads the 4K tokens of instructions again.
BRIEF = ("[You are a helper (sub-agent) the main assistant started for the task below, at the same time as others. "
         "You do not see its conversation with the user: everything you need is in the task. Do the task with your "
         "tools, then end with a short report for the main assistant: what you did, what you found, the paths of "
         "files you wrote, anything that failed. Do not ask the user questions; if something is unclear, make a "
         "sensible choice and say so in the report.]\n\nTask: ")

SYSTEM_LINE = (" For big work (many files, several research topics, independent parts) or when the user asks for "
               "sub-agents, use the agent tool: its helpers run in parallel, each with a self-contained task in its "
               "own context, and each returns a report.")


def report_cap(ctx, tasks):
    """A report's characters: all the reports together about a sixth of the context (~4 characters a token), so a
    small context (8K on a 4 GB card, the harness's own 4.2K-token prompt in it) still has room for the answer."""
    if not ctx:
        return REPORT_CHARS
    return max(1200, min(REPORT_CHARS, ctx * 4 // 6 // max(1, tasks)))


def tasks_of(arguments):
    """The tasks of a call, or (None, the error for the model)."""
    try:
        args = json.loads(arguments) if isinstance(arguments, str) else (arguments or {})
    except ValueError as error:
        return None, f"the arguments are not valid JSON ({error})"
    tasks = args.get("tasks")
    if isinstance(tasks, str):
        tasks = [tasks]
    if not isinstance(tasks, list) or not tasks or not all(isinstance(t, str) and t.strip() for t in tasks):
        return None, f"give tasks: a list of 1-{MAX_TASKS} task descriptions"
    if len(tasks) > MAX_TASKS:
        return None, f"at most {MAX_TASKS} tasks in one call; call again for the rest"
    return [t.strip() for t in tasks], None


class HelperRuntime:
    """The main tool runtime without the agent tool (a helper cannot start helpers); calls from several helper
    threads go through one lock to the runtime, which answers them in turn."""
    def __init__(self, runtime, lock):
        self._runtime, self._lock = runtime, lock
        self.tools = [t for t in runtime.tools if t["function"]["name"] != NAME]
        self.ask = runtime.ask

    def call(self, name, arguments):
        if name == NAME:
            return False, "a helper cannot start helpers of its own; do the work yourself"
        with self._lock:
            return self._runtime.call(name, arguments)


class Board:
    """What the helpers are doing, for the main thread to draw. Helper threads only post here; the main thread
    owns the screen."""
    def __init__(self, n):
        self.status = ["queued"] * n
        self.steps = [0] * n
        self.done = [False] * n
        self.ok = [True] * n
        self.t0 = [None] * n          # when each began working (None while it waits for the engine)
        self.t1 = [None] * n          # when each ended
        self.states = [None] * n      # each one's chat state (its tokens: .used)
        self.events = queue.Queue()   # ("line", text) | ("ask", (name, arg, parsed, shown), reply_queue) | ("wake", None)

    def line(self):
        return "Helpers  " + "  ·  ".join(f"{i + 1}: {'done' if self.done[i] else st}"
                                          for i, st in enumerate(self.status))

    def tokens(self, i):
        st = self.states[i]
        return int(getattr(st, "used", 0) or 0) if st is not None else 0

    def secs(self, i):
        if self.t0[i] is None:
            return 0.0
        return (self.t1[i] or time.monotonic()) - self.t0[i]


class HelperUi:
    """The ui a helper's turn() and reply() draw on: none of its text, its calls as one line under its number, its
    spinner as its status on the board, its questions asked by the main thread. The rest is the real ui's."""
    def __init__(self, ui, look, board, i):
        self._ui, self._look, self._board, self._i = ui, look, board, i
        self.live = False
        self.editor = None
        self.ready = None
        self.meter = None
        self._spin = None
        self.active_md = self.active_pace = None
        self.kv_used = self.kv_extra = 0

    def __getattr__(self, name):   # width(), c(), color...: the real ui's
        return getattr(self._ui, name)

    def write(self, text):
        pass

    def busy(self, *a):
        pass

    def spin(self, label):
        self._board.status[self._i] = "thinking"

    def stop_spin(self):
        return 0.0

    def relabel(self, label):
        pass

    def run_instant(self):
        pass

    def thought(self, seconds):
        pass

    def note(self, text, style=None):
        pass

    def tool_call(self, name, arg):
        shown = self._look.TOOL_NAMES.get(name, name)
        arg = (arg or "").replace("\n", " ")
        self._board.status[self._i] = f"{shown}({arg})" if arg else shown
        self._board.steps[self._i] += 1
        self._board.events.put(("wake", None))

    def tool_result(self, ok, text, **_):
        if not ok:
            body = (text or "").strip()
            self._board.status[self._i] = "failed: " + (body.splitlines() or ["failed"])[0] + " (trying another way)"
        else:
            self._board.status[self._i] = "thinking"
        self._board.events.put(("wake", None))

    def ask(self, name, arg, args=None, shown=False):
        reply = queue.Queue()
        self._board.status[self._i] = "waiting for you"
        self._board.events.put(("ask", (name, arg, args, shown), reply))
        return reply.get()


def engine_slots(port):
    """Conversations the engine holds at once (its KV slots, from /health); 1 when it does not say."""
    import urllib.request
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
            return max(1, int(json.loads(r.read().decode("utf-8", "replace")).get("kv_slots") or 1))
    except Exception:
        return 1


SPIN = "\u280b\u2819\u2839\u2838\u283c\u2834\u2826\u2827\u2807\u280f"


class LiveBoard:
    """The helpers drawn as Claude Code draws its agents: one block, redrawn in place (never scrolling), a line for
    each helper (its task, tool uses, tokens, time) and under it what it does now; a spinner line under the block.
    Only the main thread draws. Without a live terminal: a line per change, plain."""
    def __init__(self, ui, look, board, tasks):
        self.ui, self.look, self.board, self.tasks = ui, look, board, tasks
        self.rows = 0          # rows the last draw took (the cursor is on its last row, the spinner's)
        self.frame = 0
        self.started = time.monotonic()
        self.live = bool(getattr(ui, "live", False) and getattr(ui, "color", False))
        self.plain_seen = {}

    def _w(self):
        import shutil
        return max(40, shutil.get_terminal_size((100, 30)).columns - 1)

    @staticmethod
    def _clip(text, n):
        text = " ".join(str(text).split())
        return text if len(text) <= n else text[: max(1, n - 1)] + "\u2026"

    def _stats(self, i):
        b, parts = self.board, []
        parts.append(f"{b.steps[i]} tool use{'s' if b.steps[i] != 1 else ''}")
        t = b.tokens(i)
        if t:
            parts.append(f"{t / 1000:.1f}k tokens")
        if b.t0[i] is not None:
            parts.append(f"{b.secs(i):.0f}s")
        return " \u00b7 ".join(parts)

    def lines(self):
        """[(text, style)], every row clipped to the width (a wrapped row would break the redraw)."""
        b, w, L, out = self.board, self._w(), self.look, []
        n = len(self.tasks)
        running = sum(1 for i in range(n) if not b.done[i] and b.t0[i] is not None)
        left = n - sum(b.done)
        head = (f"{n} helper{'s' if n != 1 else ''} finished" if not left else
                f"Running {n} helper{'s' if n != 1 else ''}" + (f" ({running} at once)" if running and running < left else ""))
        out.append(("\u25cf " + head, "head"))
        for i, task in enumerate(self.tasks):
            last = i == n - 1
            branch, stem = ("\u2514\u2500 ", "   ") if last else ("\u251c\u2500 ", "\u2502  ")
            first = task.strip().splitlines()[0] if task.strip() else f"helper {i + 1}"
            stats = self._stats(i)
            name = self._clip(first, max(10, w - 3 - len(branch) - len(stats) - 3))
            out.append(("   " + branch + name + " \u00b7 " + stats, "task" if not b.done[i] else ("ok" if b.ok[i] else "bad")))
            if b.done[i]:
                now = "Done" if b.ok[i] else "Ended without a report"
            elif b.t0[i] is None:
                now = "Waiting for the engine (it runs one chat at a time on this GPU)"
            else:
                now = b.status[i] or "thinking"
            out.append(("   " + stem + "\u23bf  " + self._clip(now, w - 9 - len(stem)), "now"))
        return out

    def draw(self, final=False):
        if not self.live:
            return self._plain(final)
        ui, L = self.ui, self.look
        style = {"head": L.BOLD, "task": "", "ok": "", "bad": L.YELLOW, "now": L.GREY}
        rows = self.lines()
        body = []
        for k, (text, st) in enumerate(rows):
            if k == 0:
                dot = ui.c(L.GREEN if not final else L.GREEN, "\u25cf")
                body.append(dot + ui.c(L.BOLD, text[1:]))
            else:
                body.append(ui.c(style[st], text) if style[st] else text)
        if not final:
            self.frame += 1
            body.append(ui.c(L.GREEN, SPIN[self.frame % len(SPIN)]) + " "
                        + ui.c(L.GREY, f"Helpers working\u2026 ({time.monotonic() - self.started:.0f}s \u00b7 Ctrl+C to stop)"))
        # back to the block's first row, cleared down, drawn again: one write, so it does not flicker
        up = ("\r" + ESC + f"{self.rows - 1}A" if self.rows > 1 else "\r") if self.rows else ""
        # each row cleared as it is drawn (not erase-below: that would wipe the pinned box under the conversation)
        text = up + "\n".join("\r" + ESC + "2K" + b for b in body)
        extra = self.rows - len(body)
        if extra > 0:   # the block shrank (the spinner row gone): its old rows cleared, the cursor back
            text += ("\n\r" + ESC + "2K") * extra + ESC + f"{extra}A"
        text += "\n" if final else ""
        ui.write(ESC + "?25l" + text + (ESC + "?25h" if final else ""))   # through write: the transcript keeps it
        self.rows = 0 if final else len(body)

    def close(self):
        """The block left as it is (a question is asked under it, or the helpers ended): the next draw starts a new one."""
        if self.live and self.rows:
            self.ui.write("\r" + ESC + "2K" + ESC + "?25h")   # the spinner row cleared, the block kept above it
        self.rows = 0

    def _plain(self, final):
        for i in range(len(self.tasks)):
            b = self.board
            now = "done" if b.done[i] else ("waiting" if b.t0[i] is None else b.status[i])
            if self.plain_seen.get(i) != now:
                self.plain_seen[i] = now
                self.ui.write(f"  helper {i + 1} \u00b7 {self._clip(now, 100)}\n")


ESC = "\x1b["


def run(arguments, turn, port, model, ui, state, runtime, allowed, system, make_state, look):
    """Every task's helper, each turn() in its own thread; (ok, the reports for the main conversation). As many run at
    once as the engine holds conversations (its KV slots); where it holds one (a small GPU), each helper runs whole in
    turn, since helpers taking turns on one slot read each other's conversations again at every switch (seconds each)."""
    tasks, error = tasks_of(arguments)
    if error:
        return False, error
    n = len(tasks)
    board = Board(n)
    helper_runtime = HelperRuntime(runtime, threading.Lock())
    results = [None] * n
    started = time.monotonic()
    gate = threading.Semaphore(min(n, engine_slots(port)))
    order = threading.Condition()
    turn_of = [0]   # with fewer slots than helpers: they start in their order

    def work(i, task):
        talk = [{"role": "system", "content": system}, {"role": "user", "content": BRIEF + task}]
        sub = make_state(state)
        sub.quiet = f"helper {i + 1}"
        board.states[i] = sub
        with order:
            order.wait_for(lambda: turn_of[0] >= i)
        gate.acquire()
        with order:
            turn_of[0] = max(turn_of[0], i + 1)
            order.notify_all()
        board.t0[i] = time.monotonic()
        board.status[i] = "thinking"
        board.events.put(("wake", None))
        try:
            done = turn(port, model, talk, HelperUi(ui, look, board, i), sub, helper_runtime, allowed)
            report = next((m.get("content") for m in reversed(talk)
                           if m.get("role") == "assistant" and m.get("content")), "")
            results[i] = (bool(report), report or "(the helper ended without a report)", done)
        except Exception as error:   # a helper that fails is reported; the others and the main agent go on
            results[i] = (False, f"failed: {error}", False)
        finally:
            board.t1[i] = time.monotonic()
            board.ok[i] = bool(results[i] and results[i][0])
            board.done[i] = True
            gate.release()
            board.events.put(("wake", None))

    ui.stop_spin()
    ui.write("\n")
    live = LiveBoard(ui, look, board, tasks)
    threads = [threading.Thread(target=work, args=(i, t), daemon=True) for i, t in enumerate(tasks)]
    for t in threads:
        t.start()
    try:
        while not all(board.done) or not board.events.empty():
            live.draw()
            try:
                kind, item, *rest = board.events.get(timeout=0.12)
            except queue.Empty:
                continue
            if kind == "line":
                live.close()
                ui.write(ui.c(look.GREY, item) + "\n")
            elif kind == "ask":   # a helper's permission question, asked here like any other, under the block
                live.close()
                name, arg, parsed, shown = item
                choice = ui.ask(name, arg, parsed, shown=shown)
                if choice == "a":
                    allowed.update(look.WEB_GROUP if name in look.WEB_GROUP else {name})
                rest[0].put(choice)
                ui.write("\n")
    finally:
        live.draw(final=True)
    for t in threads:
        t.join(timeout=1)

    took = time.monotonic() - started
    cap = report_cap(state.ctx, n)
    reports, failed = [], 0
    for i, task in enumerate(tasks):
        ok, report, done = results[i] or (False, "(no result)", False)
        failed += not ok
        if len(report) > cap:
            report = report[:cap] + "\n(report cut here to fit the context)"
        reports.append(f"[helper {i + 1}] task: {task}\n{report}")
    ui.note(f"{n} helper{'s' if n != 1 else ''} finished in {took:.0f} s", look.GREY)
    return failed < n, "\n\n".join(reports)
