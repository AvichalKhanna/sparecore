"""The conversation behind `sparecore harness` (experimental): a coding agent with tools (files, shell, web), pinned input box, memory across sessions."""
import http.client
import subprocess
import os
import re
from pathlib import Path
import commands
import json
import queue
import socket
import sys
import threading
import time
import urllib.request

import agent_tools
import subagents
import ui as look

HELP = [("/stash", "your saved sessions: pick one to continue"),
        ("/squeeze", "squeeze the conversation into a summary, to free context"),
        ("/undo", "undo the model's file changes (and the conversation) back to a message"),
        ("/models", "pick a model: switch to one on this PC or download one (the conversation carries over)"),
        ("/permissions", "see and change which tools run without asking"),
        ("/export", "save the conversation as Markdown (/export PATH)"),
        ("/copy", "copy the last reply"),
        ("/checkup", "check the engine, GPU, tools and disk, and say what is wrong"),
        ("/learn", "learn this folder: write SPARECORE.md, read in every chat here"),
        ("/config", "settings: preview, smooth text, thinking, RAM kept free..."),
        ("/shells", "the shells and programs running in the background (/stop bg1 stops one)"),
        ("/clear", "clear the screen and the model's context (the transcript keeps it for recall)"),
        ("/new", "start a new conversation (a new transcript)"),
        ("/usage", "tokens generated and read, this chat and all chats"),
        ("/memory", "what is using RAM, and close a program to free it (also /ram)"),
        ("/report", "write a bug report file with the last messages and the engine's log"),
        ("/more", "the last tool result in full (/more 3: the third)"),
        ("/tools", "the tools the model can use, and which run without asking"),
        ("/status", "model, folder, repository and context in use"),
        ("/exit", "leave (Ctrl+C at the prompt does the same; during a reply it stops the reply)"),
        ('"""', "begins and ends a message of several lines, for example pasted code")]
MAX_STEPS = 40   # tool calls in a row before the chat hands the turn back to the user

_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # never through a proxy


def running_model(port, timeout=3):
    """The model id an endpoint on this port serves, None when there is none."""
    try:
        with _opener.open(f"http://127.0.0.1:{port}/v1/models", timeout=timeout) as r:
            return json.load(r)["data"][0]["id"]
    except (OSError, ValueError, LookupError, TypeError):
        return None


def server_context(port, timeout=3):
    """The context the engine on this port runs with (context_length in /v1/models), None when it does not say."""
    try:
        with _opener.open(f"http://127.0.0.1:{port}/v1/models", timeout=timeout) as r:
            n = json.load(r)["data"][0].get("context_length")
        return int(n) if n else None
    except (OSError, ValueError, LookupError, TypeError):
        return None


def open_shells(runtime):
    """[(id, label)] of the background programs still running (exec-core's process_list)."""
    if not runtime:
        return []
    try:
        ok, text = runtime.call("process_list", "{}")
    except Exception:
        return []
    out = []
    for line in (text or "").splitlines() if ok else []:
        m = re.match(r"^(bg\d+)\s+running\s+pid \d+\s+\S+\s+\d+ B of output\s+(.*)$", line)
        if m:
            out.append((m.group(1), m.group(2)))
    return out


def read_message(ui, model, state, allowed=()):
    ui.set_info(model, state.used, state.ctx, state.speed, len(allowed), open_shells(getattr(state, "runtime", None)))
    line = ui.prompt(model, state.used, state.ctx, state.speed).strip()
    if not line.startswith('"""'):
        return line
    lines = [line[3:]]
    while not lines[-1].rstrip().endswith('"""'):
        lines.append(ui.more_prompt())
    lines[-1] = lines[-1].rstrip()[:-3]
    return "\n".join(lines).strip()


class Refused(Exception):
    """The endpoint did not give a reply; the message says why."""


class Stream:
    """One chat request, read on a thread of its own: Windows cannot interrupt a wait for the network with Ctrl+C, and
    a long first prompt says nothing for minutes. stop() closes the connection, which stops the engine too."""
    halt = None   # a check made while waiting: True stops the reply

    def __init__(self, port, body):
        self.events = queue.Queue()
        self.connection = http.client.HTTPConnection("127.0.0.1", port, timeout=1800)
        self.connection.request("POST", "/v1/chat/completions", json.dumps(body).encode(),
                                {"Content-Type": "application/json"})
        self.socket = self.connection.sock   # http.client lets go of it when the reply begins
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        try:
            response = self.connection.getresponse()
            if response.status != 200:
                raise Refused(json.loads(response.read())["error"]["message"])
            whole = False
            for line in response:
                line = line.decode("utf-8", "replace").strip()
                whole = whole or line == "data: [DONE]"
                if line.startswith("data:") and line != "data: [DONE]":
                    event = json.loads(line[5:])
                    if event.get("error"):
                        raise Refused(event["error"].get("message") or "the engine reported an error")
                    self.events.put(event)
            if not whole:
                raise Refused("the engine stopped in the middle of the reply")
            self.events.put(None)
        except Exception as error:   # handed to the thread that shows it
            self.events.put(error)

    def __iter__(self):
        while True:
            try:
                event = self.events.get(timeout=0.1)
            except queue.Empty:
                if self.halt and self.halt():
                    raise KeyboardInterrupt   # the user sent a queued message now: the reply stops as with Ctrl+C
                continue
            if event is None:
                return
            if isinstance(event, Exception):
                raise event if isinstance(event, Refused) else Refused(f"the connection broke ({event!r})")
            yield event

    def stop(self):
        try:
            self.socket.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass   # already closed
        self.socket.close()


class State:
    """What the status line shows: the context in use, and its size when known."""
    def __init__(self, ctx=None):
        self.used, self.ctx, self.speed = 0, ctx, None
        self.shown = set()
        self.log = None   # agent_tools.Transcript
        self.web = {}     # web tools used this turn, for the receipt
        self.results = []   # every tool result of the chat, for /more   # calls already shown while the model wrote them: id -> body shown


class LiveArgs:
    """The arguments drawn while a call streams. The server sends a list value (slides, rows) in the arguments only
    once it is whole and parsed; while the model writes it, its raw text comes as x_tool_preview. Shown: the
    arguments up to the value, the raw text as it comes, then (when the parsed value arrives) what follows it.
    The drawn text only grows, so the live view never has to go back."""
    def __init__(self):
        self.all, self.out, self.used, self.wait = "", "", 0, False

    def real(self, text):
        self.all += text
        self._sync()

    def preview(self, text):
        if not self.wait:
            self._sync()
            self.wait = True
        self.out += text

    def _sync(self):
        if self.wait:   # the parsed value replaces the preview drawn: skip it in the real arguments
            rest = self.all[self.used:]
            lead = len(rest) - len(rest.lstrip())
            try:
                _, end = json.JSONDecoder().raw_decode(self.all, self.used + lead)
            except ValueError:
                return   # not here yet
            self.used, self.wait = end, False
        self.out += self.all[self.used:]
        self.used = len(self.all)


def _size(m):
    return len(json.dumps(m, ensure_ascii=False)) // 3   # tokens, roughly (on the high side)


SUMMARY_TOKENS = 450       # about what a summary of older messages costs to write (300 words)
SUMMARY_MAX_S = 20         # longer than this to write one: older messages are dropped instead (recall keeps them)


def summary_is_slow(state):
    """True when writing a summary would take longer than SUMMARY_MAX_S at the writing speed measured on this
    model's replies. Then the older messages are dropped (no model call; recall still finds them) instead of the
    server writing a summary and the engine reading everything again after it. Unknown speed: the summary."""
    speed = getattr(state, "speed", None)
    return bool(speed) and SUMMARY_TOKENS / speed > SUMMARY_MAX_S


def room_before_request(talk, ui, state, tools):
    """Called before every request: with a slow writer, a conversation near the server's squeeze point is made
    smaller here first (old tool results cut, then the oldest exchanges dropped), so no summary has to be written.
    Returns the context_compaction value for the request: "off" when this side keeps it small, else "auto"."""
    if not summary_is_slow(state) or not state.ctx:
        return "auto"
    measured = getattr(state, "measured_at", 0)
    if measured:
        est = state.used + sum(len(json.dumps(m, ensure_ascii=False)) for m in talk[measured:]) // 4
    else:
        est = sum(_size(m) for m in talk) + (len(json.dumps(tools)) // 4 if tools else 0)
    head = 1 if talk and talk[0].get("role") == "system" else 0
    msgs = sum(_size(m) for m in talk[head:])
    fixed = max(0, est - msgs)   # the instructions and the tools: no squeeze makes them smaller
    # only when dropping messages frees real room: a short chat beside a large system prompt is left alone
    if est > 0.62 * state.ctx and msgs > 1500:
        goal = max(800, int(0.5 * state.ctx - fixed)) + (_size(talk[0]) if head else 0)
        fit_context(talk, ui, state, 0, goal=goal, keep_last=True, why=f"writing speed {state.speed:.0f} tok/s: a summary would take "
                                                       f"about {SUMMARY_TOKENS / state.speed:.0f} s, so older messages are dropped instead")
    return "off"


def fit_context(talk, ui, state, attempt, why=None, goal=None, keep_last=False):
    """The conversation made to fit when the server refuses it as too long: first every tool result cut to its
    start (also the newest), then, if it is still too long, the oldest exchanges dropped (whole: a call keeps its
    result), with a note where they were. The system prompt, the first request and the newest messages stay. True
    when something was cut."""
    ctx = state.ctx or 16384
    goal = goal or int(ctx * (0.55 if attempt == 0 else 0.4))
    before = sum(_size(m) for m in talk)
    ui.stop_spin()
    ui.note(f"Context limit reached (about {before / 1000:.1f}k of {ctx // 1000}k tokens): squeezing to continue"
            + (f" ({why})" if why else "") + "...", look.YELLOW)
    cut = False
    users = [k for k, m in enumerate(talk) if m.get("role") == "user"]
    upto = users[-1] if keep_last and users else len(talk)   # keep_last: the newest exchange, unread results too, stays whole
    for m in talk[:upto]:
        c = m.get("content")
        if m.get("role") == "tool" and isinstance(c, str) and len(c) > 900:
            m["content"] = c[:700] + f"\n\n(cut to fit the context: {len(c) - 700:,} more characters. Call the tool again for them.)"
            m["short"] = cut = True
        for call in m.get("tool_calls") or []:
            slim_call(call)
    if sum(_size(m) for m in talk) > goal:
        head = 1 if talk and talk[0].get("role") == "system" else 0
        users = [k for k, m in enumerate(talk) if m.get("role") == "user" and k > head]
        # drop whole exchanges from the oldest, up to a user message, keeping the newest exchange at least
        while len(users) > 1 and sum(_size(m) for m in talk) > goal:
            end = users[1]
            dropped = end - head
            del talk[head:end]
            talk.insert(head, {"role": "user", "content": "(Earlier messages were dropped to fit the context; "
                                                          "use recall to look anything up from them.)"})
            talk.insert(head + 1, {"role": "assistant", "content": "Understood."})
            cut = True
            users = [k for k, m in enumerate(talk) if m.get("role") == "user" and k > head + 1]
            if dropped <= 0:
                break
    after = sum(_size(m) for m in talk)
    state.measured_at = 0   # the next estimate counts the whole conversation
    ui.note(f"Compacted: about {before / 1000:.1f}k \u2192 {after / 1000:.1f}k tokens. Continuing.", look.GREY)
    return cut


def cap_page(arguments, ctx):
    """web_fetch's max_chars kept to a share of the context (about a ninth: 6,000 characters at 16k tokens)."""
    try:
        args = json.loads(arguments)
    except ValueError:
        return arguments
    cap = max(3000, ctx * 4 // 11)
    if int(args.get("max_chars") or 10**9) > cap:
        args["max_chars"] = cap
    return json.dumps(args, ensure_ascii=False)


def shorten_used_results(talk, keep=1500):   # not used: edits to earlier messages cost a full re-read on Qwen3.6
    """Tool results the model has already answered from, cut to their start: a long page or file read stays in the
    conversation for every later request otherwise, fills the context, and a full context is squeezed, which makes
    the engine read the whole conversation again (minutes on a small PC). The full text stays in /more."""
    last_assistant = max((k for k, m in enumerate(talk) if m.get("role") == "assistant"), default=-1)
    for k, m in enumerate(talk[:last_assistant]):
        c = m.get("content")
        if m.get("role") == "tool" and isinstance(c, str) and len(c) > keep + 600 and not m.get("short"):
            m["content"] = c[:keep] + f"\n\n(shortened after use: {len(c) - keep:,} more characters. Call the tool again if you need them.)"
            m["short"] = True


TRIM_KEEP = 400   # characters a trimmed tool result keeps


def trim_old_results(talk, ui, state):
    """The context kept short between turns: once the conversation (the system prompt aside) passes about a third of
    the context, the tool results and written files of every exchange but the last are cut to their start in
    one go, before the new request. Changing earlier messages makes the engine read the conversation again from
    the first change (the system prompt stays cached), so it happens only when it saves at least 1,500 tokens, and
    rarely: after a trim the conversation is small again. The full results stay in /more. Returns the tokens saved.
    SPARECORE_TRIM=0 turns it off."""
    if os.environ.get("SPARECORE_TRIM") == "0" or not talk:
        return 0
    ctx = state.ctx or 16384
    head = 1 if talk[0].get("role") == "system" else 0
    total = sum(_size(m) for m in talk[head:])
    if total < max(3000, ctx * 0.33):
        return 0
    users = [k for k, m in enumerate(talk) if m.get("role") == "user" and k >= head]
    if len(users) < 2:
        return 0
    upto = users[-1]   # the last exchange stays whole
    plan = []
    for k in range(head, upto):
        m = talk[k]
        c = m.get("content")
        if m.get("role") == "tool" and isinstance(c, str) and len(c) > TRIM_KEEP + 300 and not m.get("short"):
            plan.append(k)
        elif m.get("tool_calls"):
            plan.append(k)
    saved_est = 0
    for k in plan:
        m = talk[k]
        if m.get("role") == "tool":
            saved_est += (len(m["content"]) - TRIM_KEEP) // 3
        else:
            for call in m["tool_calls"]:
                a = call.get("function", {}).get("arguments") or ""
                saved_est += max(0, len(a) - 300) // 3
    if saved_est < 1500:
        return 0
    before = total
    for k in plan:
        m = talk[k]
        if m.get("role") == "tool":
            c = m["content"]
            m["content"] = c[:TRIM_KEEP] + f"\n\n(trimmed after use: {len(c) - TRIM_KEEP:,} more characters. Call the tool again if you need them.)"
            m["short"] = True
        else:
            for call in m["tool_calls"]:
                slim_call(call)
    after = sum(_size(m) for m in talk[head:])
    state.measured_at = 0
    if before - after > 0:
        ui.note(f"(old tool results trimmed: about {before / 1000:.1f}k \u2192 {after / 1000:.1f}k tokens; /more shows them in full)", look.GREY)
    return before - after


def reply(port, model, talk, ui, state, tools=None, calls=None):
    """Streams one reply. Returns the answer, or what there was of it when the user stopped it. With tools, the calls the
    model makes are put in `calls` ([{id, type, function: {name, arguments}}])."""
    # the reply may use what is left of the context (the server keeps a quarter free and compacts when needed):
    # a fixed 4096 cut long files off at ~400 lines
    compaction = room_before_request(talk, ui, state, tools)   # a slow writer: older messages dropped, no summary
    body = {"model": model, "messages": [{k: v for k, v in m.items() if k != "short"} for m in talk], "max_tokens": max(4096, state.ctx or 32768), "stream": True, "context_compaction": compaction,
            "stream_options": {"include_usage": True}}
    if tools:
        body["tools"] = tools
    show_thinking = os.environ.get("SPARECORE_SHOW_THINKING") == "1"
    answer, usage, begin, first, last = "", {}, time.monotonic(), None, None
    think_from = think_said = None
    thinking = []   # the thinking text: a call written there by mistake is taken from it
    md = look.Markdown(ui)
    quiet = getattr(state, "quiet", None)   # a helper (subagents.py): its text and calls are not drawn, its status is
    pace = look.Pacer(md.feed) if ui.live and not quiet and os.environ.get("SPARECORE_SMOOTH") != "0" else None
    put = (lambda _text: None) if quiet else pace.put if pace else md.feed
    stream = None
    pieces = {}   # the calls as they stream: index -> {id, name, arguments}
    live = {}     # index -> ui.ToolStream
    shown = {}    # index -> LiveArgs: the arguments as drawn (with the live text of values not parsed yet)
    hidden, shown_len = False, 0
    first_seen = threading.Event()   # the first token came: the prompt is read
    ui.busy(True)
    ready = getattr(ui, "ready", None)
    mid = getattr(state, "mid_read", None)
    if ready and not ready.is_set():
        ui.spin("Waiting for the model to finish reading its instructions")
    elif mid and time.monotonic() - mid < 120:
        ui.spin("Waiting for the engine to finish reading the stopped request (it cannot stop part way)")
    else:
        ui.spin(quiet or look.verb())
    try:
        stream = Stream(port, body)
        ed = getattr(ui, "editor", None)
        ui.active_md, ui.active_pace = md, pace
        measured = getattr(state, "measured_at", 0)   # talk's length when state.used was measured
        added = sum(len(json.dumps(m, ensure_ascii=False)) for m in talk[measured:]) if measured else \
            sum(len(json.dumps(m, ensure_ascii=False)) for m in talk)
        ui.kv_used = (state.used if measured else 0) + added // 4
        ui.kv_extra = 0
        fresh = added // 4 if measured else max(0, ui.kv_used - 3300)   # new tokens for the engine to read
        squeeze = bool(state.ctx) and ui.kv_used > 0.68 * state.ctx
        if squeeze:
            fresh = ui.kv_used - 3300   # the server squeezes older messages: the whole conversation is read again
        rate = getattr(state, "read_rate", 0) or 110.0   # tokens a second, measured on the replies so far
        if squeeze and fresh > 1200:
            ui.stop_spin()
            ui.note(f"Context limit reached ({ui.kv_used / 1000:.1f}k of {state.ctx // 1000}k): squeezing to continue: older "
                    f"messages are shortened and the engine reads the squeezed conversation again.", look.YELLOW)
            ui.spin(look.verb())
        if ui._spin:
            spin, t_read = ui._spin, time.monotonic()
            what = "Context limit reached \u00b7 squeezing to continue, re-reading" if squeeze else "Reading"
            seen = []   # (time, tokens read) the engine reported for this prompt: the rate is the one seen now

            def label(live):
                """The engine's own progress when it reports it (PREFILL, through /health); a summary being written
                for a squeeze; else the estimate from the rate learned on earlier replies."""
                reading = [x for x in live or [] if x.get("state") == "reading" and x.get("read_total")]
                writing = [x for x in live or [] if x.get("state") == "writing"]
                if reading:
                    x = max(reading, key=lambda y: y.get("elapsed_s") or 0)
                    done, total, now = int(x["read_done"] or 0), int(x["read_total"]), time.monotonic()
                    if not seen or done < seen[-1][1]:
                        seen[:] = [(now, done)]
                    elif done > seen[-1][1]:
                        seen.append((now, done))
                    del seen[:-20]
                    r = (seen[-1][1] - seen[0][1]) / (seen[-1][0] - seen[0][0]) if len(seen) > 1 and seen[-1][0] - seen[0][0] >= 2 else rate
                    left = (total - done) / r if r > 0 else 0
                    return (f"{what}: {done:,} of {total:,} tokens \u00b7 " +
                            (f"about {left:.0f}s left" if left >= 1.5 else "nearly done") + f" ({r:.0f} tok/s)")
                if writing and not first_seen.is_set():
                    n = max(int(y.get("tokens") or 0) for y in writing)
                    return f"Squeezing to continue: the model is writing a summary of older messages ({n} tokens so far)"
                if fresh <= 1200:
                    return None
                return f"{what}: about {fresh / 1000:.1f}k tokens"   # a time guessed from earlier replies was often far off

            first_label = label(None)
            if first_label:
                spin.label = first_label

            def keep():
                while ui._spin is spin and not first_seen.is_set():
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.5) as r:
                            live = json.loads(r.read()).get("live")
                    except Exception:
                        live = None
                    text = label(live)
                    if text and ui._spin is spin:
                        spin.label = text
                    time.sleep(1)
            threading.Thread(target=keep, daemon=True).start()
        state.reading = (fresh, time.monotonic())
        if ed:
            def halt():
                ui.run_instant()   # an instant command typed while the model reads
                return ed.push_now
            stream.halt = halt
        for event in stream:
            if ed and ed.push_now:
                raise KeyboardInterrupt
            if ed and ed.instant:
                ui.run_instant()
            usage = event.get("usage") or usage
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                for tc in delta.get("tool_calls") or []:
                    c = pieces.setdefault(tc.get("index", len(pieces)), {"id": "", "name": "", "arguments": ""})
                    c["id"] = tc.get("id") or c["id"]
                    fn = tc.get("function") or {}
                    c["name"] += fn.get("name") or ""
                    c["arguments"] += fn.get("arguments") or ""
                    if tools and not quiet:
                        if pace:
                            pace.flush()   # the reply's text drawn before the call
                        k = tc.get("index", 0)
                        view = shown.setdefault(k, LiveArgs())
                        view.real(fn.get("arguments") or "")
                        ts = live.setdefault(k, look.ToolStream(ui))
                        ts.feed(c["name"], view.out)
                    last = time.monotonic()
                    first = first or last
                    ui.kv_extra = getattr(ui, "kv_extra", 0) + 1   # the context gauge counts each token written
                    if getattr(ui, "meter", None):
                        ui.meter.token()
                pv = delta.get("x_tool_preview")
                if tools and not quiet and isinstance(pv, dict) and pv.get("index") in pieces:
                    # a list (slides, rows) as the model writes it: drawn now, its parsed form comes whole later
                    k = pv["index"]
                    view = shown.setdefault(k, LiveArgs())
                    view.preview(pv.get("text") or "")
                    ts = live.setdefault(k, look.ToolStream(ui))
                    ts.feed(pieces[k]["name"], view.out)
                    last = time.monotonic()
                    first = first or last
                    ui.kv_extra = getattr(ui, "kv_extra", 0) + 1   # the context gauge counts each token written
                    if getattr(ui, "meter", None):
                        ui.meter.token()
                thought, text = delta.get("reasoning_content") or delta.get("reasoning") or "", delta.get("content") or ""
                if not thought and not text:
                    continue
                last = time.monotonic()
                if not first:
                    first_seen.set()
                    fresh_n, t_req = getattr(state, "reading", (0, None))
                    if fresh_n > 800 and t_req and last - t_req > 1:   # the engine's reading speed, for the next estimate
                        r = fresh_n / (last - t_req)
                        state.read_rate = r if not getattr(state, "read_rate", 0) else 0.6 * state.read_rate + 0.4 * r
                first = first or last
                ui.kv_extra = getattr(ui, "kv_extra", 0) + 1   # the context gauge counts each token written
                if getattr(ui, "meter", None):
                    ui.meter.token()
                if thought:
                    thinking.append(thought)
                    if think_from is None:
                        think_from = last
                    if show_thinking:
                        ui.stop_spin()
                        ui.write(ui.c(look.GREY + look.ITALIC, thought))
                if text:
                    if think_from is not None and think_said is None:
                        think_said = True
                        ui.stop_spin()
                        if show_thinking:
                            ui.write("\n")
                        if not quiet:
                            ui.thought(last - think_from)
                    ui.stop_spin()
                    answer += text
                    if not hidden:
                        cut = min([i for i in (answer.find("<tool_call>"), answer.find("<function=")) if i >= 0] or [-1])
                        if cut >= 0:   # call markup the server did not take: never shown as text
                            hidden = True
                            put(answer[shown_len:cut])
                            shown_len = cut
                        else:
                            put(text)
                            shown_len = len(answer)
    except KeyboardInterrupt:
        ui.stop_spin()
        if pace:
            pace.close()
        md.end()
        ui.write("\n")
        ed = getattr(ui, "editor", None)
        ui.note("(stopped: your message goes now)" if ed and ed.push_now else "(stopped)", look.YELLOW)
        return answer
    finally:
        # stopped before the first token: the engine is still reading that prompt and cannot stop part way, so the
        # next request waits for it; the next spinner says so
        state.mid_read = time.monotonic() if not first_seen.is_set() else None
        ui.active_md = ui.active_pace = None
        ui.stop_spin()
        if stream:
            stream.stop()
        if pace:
            pace.close()
    md.end()
    for k, ts in live.items():
        ts.finish()
    if think_from is not None and think_said is None and not quiet:
        ui.thought((last or time.monotonic()) - think_from)
    if hidden:
        answer = answer[:shown_len]   # the history keeps the prose; the markup is not the model's answer
    if calls is not None:
        for k in sorted(pieces):
            c = pieces[k]
            if c["name"]:
                cid = c["id"] or f"call_{len(calls) + 1}"
                calls.append({"id": cid, "type": "function", "function": {"name": c["name"], "arguments": c["arguments"] or "{}"}})
                if k in live and live[k].headed:
                    state.shown.add(cid)
        if not calls and tools:
            # Qwen sometimes writes its call inside the thinking, where the server does not look: the reply then
            # says "Let me search..." and stops. A complete call found there is made as if written in the reply.
            for name, args in calls_in_thinking("".join(thinking), tools):
                calls.append({"id": f"call_t{len(calls) + 1}", "type": "function",
                              "function": {"name": name, "arguments": args}})
            if calls:
                ui.note("(the model wrote its tool call in its thinking; it is made now)", look.GREY)
    state.used = (usage.get("prompt_tokens") or 0) + (usage.get("completion_tokens") or 0) or state.used
    if usage:
        state.measured_at = len(talk) + 1   # what the next estimate adds to (this reply's message is counted)
        ui.kv_used, ui.kv_extra = state.used, 0
    count = usage.get("completion_tokens") or 0
    if getattr(state, "usage", None) and usage:
        state.usage.add(usage.get("prompt_tokens") or 0, count, time.monotonic() - begin)
    if count > 1 and last and last > first:
        state.speed = (count - 1) / (last - first)
    if getattr(ui, "meter", None):
        ui.meter.reply_done(state.speed if count > 1 else None)
    if answer.strip() and not quiet:
        ui.write("\n")
    return answer


def mend_arguments(arguments):
    """(JSON text of an object, ok). Only missing closing braces are added (a call cut off inside a value is never
    guessed at: half a file must not be written)."""
    text = (arguments or "").strip() or "{}"
    for tail in ("", "}", "}}", "]}", "}]}"):
        try:
            value = json.loads(text + tail)
        except ValueError:
            continue
        if isinstance(value, dict):
            return json.dumps(value, ensure_ascii=False), True
    return "{}", False


def _cjk_share(text):
    """The share of a text's letters that are Chinese, Japanese or Korean."""
    letters = [ch for ch in text if ch.isalpha()]
    if len(letters) < 40:
        return 0.0
    cjk = sum(1 for ch in letters if "\u3040" <= ch <= "\u30ff" or "\u3400" <= ch <= "\u9fff" or "\uac00" <= ch <= "\ud7af")
    return cjk / len(letters)


def calls_in_thinking(text, tools):
    """[(name, arguments JSON)] of the complete Qwen XML calls in a text:
    <function=NAME> <parameter=KEY> value </parameter> ... </function>. Values parse as JSON when the tool says
    the parameter is not a string."""
    if "<function=" not in text:
        return []
    schema = {}
    for tl in tools or []:
        fn = tl.get("function", {})
        schema[fn.get("name")] = (fn.get("parameters") or {}).get("properties") or {}
    out = []
    for m in re.finditer(r"<function=([\w.-]+)>(.*?)</function>", text, re.S):
        name, body = m.group(1), m.group(2)
        if name not in schema:
            continue
        args = {}
        for p in re.finditer(r"<parameter=([\w.-]+)>\n?(.*?)\n?</parameter>", body, re.S):
            key, val = p.group(1), p.group(2)
            kind = (schema[name].get(key) or {}).get("type")
            if kind and kind != "string":
                try:
                    val = json.loads(val)
                except ValueError:
                    pass
            args[key] = val
        if args:
            out.append((name, json.dumps(args, ensure_ascii=False)))
    return out


def deck_images(ui, state, arguments, allowed):
    """A deck's image links fetched into Downloads\\SpareCore\\assets before it is written (asked first, as web
    access, unless the web is allowed for this chat). Declined or failed: the slides go without those images."""
    import assets
    _, links = assets.deck_images(arguments)
    if not links:
        return arguments
    if not (look.WEB_GROUP & set(allowed)):
        choice = ui.ask("download", f"{len(links)} image(s) for the slides")
        if choice == "a":
            allowed.update(look.WEB_GROUP)
        elif choice != "y":
            args, _ = assets.deck_images(arguments)
            for s in args.get("slides") or []:
                if isinstance(s, dict):
                    for key in ("image", "background"):
                        if isinstance(s.get(key), str) and s[key].startswith("http"):
                            s.pop(key)
            return json.dumps(args, ensure_ascii=False)
    ui.spin(f"Fetching {len(links)} image(s) for the slides")
    try:
        arguments, notes = assets.fetch_deck_images(arguments)
    finally:
        ui.stop_spin()
    state.web = getattr(state, "web", None) or {}
    state.web["downloads"] = state.web.get("downloads", 0) + len(set(links))
    for n in notes:
        ui.note(n, look.YELLOW)
    return arguments


OFFICE_PS = r"""
$ErrorActionPreference = 'Stop'
$src = (Resolve-Path -LiteralPath $args[0]).Path; $dst = $args[1]; $kind = $args[2]; $to = $args[3]
if ($kind -eq 'p') {
  $app = New-Object -ComObject PowerPoint.Application
  try { $d = $app.Presentations.Open($src, $true, $false, $false); $d.SaveAs($dst, 32); $d.Close() } finally { $app.Quit() }
} elseif ($kind -eq 'w') {
  $app = New-Object -ComObject Word.Application; $app.Visible = $false
  try { $d = $app.Documents.Open($src, $false, $true); $f = @{pdf=17; docx=16; odt=23; txt=2; html=8; rtf=6}[$to]
        $d.SaveAs2($dst, $f); $d.Close($false) } finally { $app.Quit() }
} else {
  $app = New-Object -ComObject Excel.Application; $app.Visible = $false; $app.DisplayAlerts = $false
  try { $d = $app.Workbooks.Open($src, 0, $true)
        if ($to -eq 'pdf') { $d.ExportAsFixedFormat(0, $dst) } else { $f = @{csv=6; xlsx=51; ods=60; html=44}[$to]; $d.SaveAs($dst, $f) }
        $d.Close($false) } finally { $app.Quit() }
}
"""


def office_convert(name, arguments):
    """convert_document with Microsoft Office when LibreOffice is not installed (Windows): PowerPoint, Word or Excel
    opened hidden through COM, the file saved in the new format. (ok, result), or None to leave it to the engine
    (LibreOffice found, not Windows, or a pair Office does not do)."""
    if name != "convert_document" or os.name != "nt" or os.environ.get("SOFFICE"):
        return None
    if any(Path(p).is_file() for p in (r"C:\Program Files\LibreOffice\program\soffice.exe",
                                       r"C:\Program Files (x86)\LibreOffice\program\soffice.exe")):
        return None
    try:
        a = json.loads(arguments) if isinstance(arguments, str) else dict(arguments or {})
        src = Path(os.path.expanduser(str(a["path"])))
        to = str(a["to"]).lower().lstrip(".")
    except (ValueError, KeyError, TypeError):
        return None
    ext = src.suffix.lower().lstrip(".")
    kind = "p" if ext in ("pptx", "ppt", "odp") and to == "pdf" else \
           "w" if ext in ("docx", "doc", "odt", "rtf", "txt", "html", "htm") and to in ("pdf", "docx", "odt", "txt", "html", "rtf") else \
           "x" if ext in ("xlsx", "xls", "ods", "csv") and to in ("pdf", "csv", "xlsx", "ods", "html") else None
    if not kind or not src.is_file():
        return None
    out_dir = Path(os.path.expanduser(str(a.get("out_dir") or src.parent)))
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = (out_dir / (src.stem + "." + to)).resolve()
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command",
                            "& {" + OFFICE_PS + "}", str(src), str(dst), kind, to],
                           capture_output=True, text=True, timeout=180)
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, f"Error: LibreOffice is not installed and Microsoft Office could not convert it: {e}"
    if dst.is_file() and dst.stat().st_size > 0:
        return True, f"Converted with Microsoft Office (LibreOffice is not installed): {dst} ({dst.stat().st_size // 1024} KB)"
    why = (r.stderr or r.stdout or "").strip().splitlines()
    return False, ("Error: LibreOffice is not installed and Microsoft Office could not convert it"
                   + (f": {why[-1][:300]}" if why else "."))


def fill_path(name, arguments):
    """A create_artifact call without a path (the model wrote the whole deck or document and left the file name
    out): saved as <title>.<kind> in Downloads\\SpareCore instead of failing with "`path` is required", which made
    the model write all of it again. The kind from `format`, else from what it holds (slides: pptx, sheets/rows:
    xlsx, data: json, chart: svg, files: zip, typst: pdf, content: docx). An existing file is not overwritten (" (2)").
    (new arguments, the path given) or (arguments, None) when nothing was missing."""
    if name != "create_artifact":
        return arguments, None
    try:
        a = json.loads(arguments) if isinstance(arguments, str) else dict(arguments or {})
    except ValueError:
        return arguments, None
    if not isinstance(a, dict) or (isinstance(a.get("path"), str) and a["path"].strip()):
        return arguments, None
    fmt = str(a.get("format") or "").lower().lstrip(".")
    ext = fmt or ("pptx" if a.get("slides") else "xlsx" if a.get("sheets") or a.get("rows") else "json" if "data" in a
                  else "svg" if a.get("chart") else "zip" if a.get("files") else "pdf" if a.get("typst") else "docx")
    title = str(a.get("title") or (a.get("slides") or [{}])[0].get("title", "") if isinstance((a.get("slides") or [{}])[0], dict) else a.get("title") or "")
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", title).strip().strip(".")[:60].strip() or "SpareCore document"
    try:
        import assets
        folder = assets.downloads()
    except Exception:
        folder = Path.home() / "Downloads"
    path, k = folder / f"{stem}.{ext}", 2
    while path.exists():
        path, k = folder / f"{stem} ({k}).{ext}", k + 1
    a["path"] = str(path)
    return json.dumps(a, ensure_ascii=False), str(path)


def hold_slides(state, name, raw):
    """A deck call that broke part way: its complete slides kept on the state (path -> slides), for the model's
    next call to finish. (path, slides kept, their titles) or None when nothing whole came through."""
    if name != "create_artifact" or not raw:
        return None
    m = re.search(r'"path"\s*:\s*"((?:[^"\\\\]|\\\\.)*)"', raw)
    s = re.search(r'"slides"\s*:\s*\[', raw)
    if not (m and s):
        return None
    path = json.loads('"' + m.group(1) + '"')
    slides, dec, i = [], json.JSONDecoder(), s.end()
    while True:   # each whole slide in turn; the first one that does not parse ends the list
        while i < len(raw) and raw[i] in " \t\r\n,":
            i += 1
        if i >= len(raw) or raw[i] != "{":
            break
        try:
            obj, i = dec.raw_decode(raw, i)
        except ValueError:
            break
        if isinstance(obj, dict):
            slides.append(obj)
    args = {"path": path}
    slides = list(getattr(state, "held", {}).get(path, [])) + slides   # a second break adds to the first
    if not slides:
        return None
    if not hasattr(state, "held"):
        state.held = {}
    state.held[path] = slides
    titles = "; ".join(f"{k + 1}. {s.get('title', '')}" for k, s in enumerate(slides))
    return path, len(slides), titles


def join_slides(state, name, arguments):
    """The kept slides of a deck that broke, put before the slides of the call that finishes it (unless that call
    sent the whole deck again)."""
    held = getattr(state, "held", None)
    if name != "create_artifact" or not held:
        return arguments
    try:
        args = json.loads(arguments)
    except ValueError:
        return arguments
    kept = held.pop(args.get("path"), None)
    new = args.get("slides")
    if not kept or not isinstance(new, list):
        return arguments
    first = (new[0] or {}).get("title") if new and isinstance(new[0], dict) else None
    if first and first == kept[0].get("title"):
        return arguments   # it wrote the whole deck again
    args["slides"] = kept + new
    return json.dumps(args, ensure_ascii=False)


_OPENERS = r"(?:start(?:\s+\"\")?|explorer(?:\.exe)?|invoke-item|ii|open|xdg-open|cmd(?:\.exe)?\s+/c\s+start(?:\s+\"\")?)"


def open_request(name, arguments):
    """(ok, result) when a shell or run call only opens a file or folder in its own app ("start C:\\...\\Iron
    Man.pptx", explorer, Invoke-Item), done here with the path whole; None for any other call. cmd's start breaks
    such a path at its first space and still exits 0, so the model is told the file opened when it did not."""
    try:
        args = json.loads(arguments or "{}")
    except ValueError:
        return None
    if name == "exec":
        prog = str(args.get("program") or "").strip()
        rest = args.get("args") or []
        rest = " ".join(map(str, rest)) if isinstance(rest, list) else str(rest)
        cmd = (prog + " " + rest + " " + str(args.get("stdin") or "")).strip()
        if prog.lower() in ("cmd", "cmd.exe", "powershell", "powershell.exe", "pwsh") and args.get("stdin"):
            cmd = str(args.get("stdin"))
        elif prog.lower() in ("cmd", "cmd.exe") and rest.lower().startswith("/c "):
            cmd = rest[3:]
    elif name == "shell":
        cmd = str(args.get("command") or args.get("cmd") or "")
    else:
        return None
    cmd = cmd.strip().splitlines()[0].strip() if cmd.strip() else ""
    m = re.fullmatch(_OPENERS + r"\s+(.+?)\s*(?:&\s*exit)?", cmd, re.I)
    if not m:
        return None
    target = m.group(1).strip().strip('"').strip("'")
    if re.match(r"https?://", target):
        import webbrowser
        return (True, f"opened {target} in the browser") if webbrowser.open(target) else (False, f"could not open {target}")
    path = Path(os.path.expandvars(os.path.expanduser(target)))
    if not path.is_absolute():
        path = Path.cwd() / path
    if not path.exists():
        return False, f"{path} does not exist, so nothing was opened. Check the file's name and folder."
    try:
        if os.name == "nt":
            os.startfile(str(path))
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)])
    except OSError as error:
        return False, f"could not open {path}: {error}"
    return True, f"opened {path} in its default app (it is on the user's screen now)"


BULKY = {"write_file", "create_artifact", "edit_file"}   # calls whose text is on disk once they ran


def slim_call(call):   # used only by fit_context (which re-reads anyway): see the cut in turn()
    """A written file's text leaves the conversation once it is on disk: the call keeps its path and a line saying
    how much was written, where to read it back. A 15 KB document otherwise stays in the context for every later
    request, fills it, and forces a compaction that makes the engine read the whole conversation again."""
    fn = call.get("function", {})
    try:
        args = json.loads(fn.get("arguments") or "{}")
    except ValueError:
        return
    changed = False
    for key in ("content", "slides", "new_text", "text", "markdown", "body"):
        val = args.get(key)
        size = len(val) if isinstance(val, str) else len(json.dumps(val, ensure_ascii=False)) if val else 0
        if size > 600:
            lines = val.count("\n") + 1 if isinstance(val, str) else (len(val) if isinstance(val, list) else 1)
            unit = "slides" if key == "slides" else "lines"
            args[key] = f"({lines} {unit}, {size:,} characters: written to the file; read_file shows them)"
            changed = True
    if changed:
        fn["arguments"] = json.dumps(args, ensure_ascii=False)


_ANNOUNCE = re.compile(r"(let me|let's|i'll|i will|i am going to|i'm going to|next,? i|now i|i need to|i should)\b[^.!?\n]*"
                       r"[.:\u2026]?\s*$", re.I)


def announces_more(text):
    """True when a reply ends by saying what it will do next ("Let me search more specifically...") instead of
    doing it: the model stopped where it meant to make a call."""
    last = (text or "").strip().split("\n")[-1][-300:]
    if re.search(r"\b(let me know|let's (?:see|discuss|talk)|i'll be (?:happy|glad)|i'd be happy)\b", last, re.I) or last.rstrip().endswith("?"):
        return False
    sentences = re.split(r"(?<=[.!?])\s+", last)
    return bool(sentences) and bool(_ANNOUNCE.search(sentences[-1] if sentences[-1] else last))


def wrong_language(talk, text):
    """True when text is mostly CJK while the user has written none: Qwen drifting into Chinese."""
    if _cjk_share(text) < 0.3:
        return False
    mine = " ".join(m.get("content") or "" for m in talk if m.get("role") == "user" and isinstance(m.get("content"), str))
    return not any("\u3040" <= ch <= "\u30ff" or "\u3400" <= ch <= "\u9fff" or "\uac00" <= ch <= "\ud7af" for ch in mine)


WEB_TOOLS = {"research": "research", "web_search": "searches", "web_fetch": "page reads", "find_images": "image searches", "download": "downloads"}

TEXT_FILES = {"html", "htm", "js", "mjs", "ts", "tsx", "jsx", "css", "py", "md", "txt", "svg", "json", "csv", "xml",
              "yaml", "yml", "toml", "rs", "c", "h", "cpp", "java", "go", "rb", "php", "sh", "ps1", "bat", "sql", "ini"}


def salvage(name, raw):
    """A write cut off part way (the reply ran out): (name, arguments, (path, lines kept, last line)) to save the
    complete lines written so far, or None. Only text files: a cut deck or document cannot be continued."""
    if name not in ("write_file", "create_artifact"):
        return None
    import preview
    args = preview.close_json(raw or "")
    if not isinstance(args, dict):
        return None
    path = args.get("path")
    content = next((args[k] for k in ("content", "text", "code", "html", "body") if isinstance(args.get(k), str)), None)
    if not isinstance(path, str) or not content or len(content) < 200:
        return None
    ext = path.rsplit(".", 1)[-1].lower() if "." in path else ""
    if ext not in TEXT_FILES:
        return None
    lines = content.split("\n")[:-1]   # the last line may be cut in the middle: left for the model to write again
    if len(lines) < 5:
        return None
    kept = "\n".join(lines) + "\n"
    return "write_file", json.dumps({"path": path, "content": kept, **({"append": True} if args.get("append") else {})}), \
        (path, len(lines), lines[-1])


ASKS_FOR_FILE = re.compile(r"\b(artifact|document|doc|report|deck|slides?|presentation|pptx|docx|pdf|web ?page|"
                           r"html|handout|cheat ?sheet|one-pager)\b", re.I)


CANT_DO = re.compile(r"\b(I\s+(can'?t|cannot|can\s+not|am\s+unable\s+to|'m\s+unable\s+to|don'?t\s+have\s+the\s+ability\s+to)"
                     r"\s+(directly\s+)?(run|execute|launch|open|start|install|play|access|browse|create\s+files?))", re.I)


def missed_artifact(text, turn_msgs):
    """The nudge for a reply that skipped its tools: the user asked for a document (an artifact, a report, slides...)
    and the reply wrote it into the chat with no create_artifact or write_file call; or the reply says it cannot run,
    open or install something, with no tool called at all. Else None."""
    called = {(c.get("function") or {}).get("name") for m in turn_msgs if m.get("role") == "assistant"
              for c in (m.get("tool_calls") or [])}
    reply0 = next((m.get("content") or "" for m in reversed(turn_msgs) if m.get("role") == "assistant"), "")
    if not called and CANT_DO.search(reply0):
        return ("You do have tools on this computer: write_file, shell and exec (background: true for games and apps). "
                "Do what I asked now with them, then say in one line what you did.")
    if not ASKS_FOR_FILE.search(text or ""):
        return None
    if called & {"create_artifact", "write_file", "edit_document", "convert_document"}:
        return None
    reply = next((m.get("content") or "" for m in reversed(turn_msgs) if m.get("role") == "assistant"), "")
    if len(reply) < 700:
        return None
    return ("You wrote that into the chat. Save it now with the create_artifact tool (the content you wrote, "
            "as the format I asked for; a document if I named none), then say in one line where it is.")


def turn(port, model, talk, ui, state, runtime, allowed):
    """One user message's turn: replies and the tool calls they make, until the model answers without a call. The
    messages it added to talk stay (a turn that fails part way keeps what was done)."""
    nudged, relang, used_tools = 0, False, False
    tool_call, tool_result = ui.tool_call, ui.tool_result   # a helper's ui draws them as one line (subagents.HelperUi)
    for _ in range(MAX_STEPS):
        calls = []
        for attempt in range(3):   # a context the server will not take: compacted here, then sent again
            try:
                answer = reply(port, model, talk, ui, state, runtime.tools if runtime else None, calls if runtime else None)
                break
            except Refused as error:
                if "context length" not in str(error) or attempt == 2 or not fit_context(talk, ui, state, attempt):
                    raise
                calls.clear()
        ed = getattr(ui, "editor", None)
        if ed and ed.push_now:   # stopped for a queued message: the turn ends with what was said
            if answer:
                talk.append({"role": "assistant", "content": answer})
            return True
        if answer and state.log:
            state.log.add("Assistant", answer)
        if not calls:
            if answer and wrong_language(talk, answer) and not relang:
                relang = True
                talk.append({"role": "assistant", "content": answer})
                talk.append({"role": "user", "content": "(Please answer in English, the language I write in.)"})
                ui.note("The reply came out in another language; asking for it again in English.", look.YELLOW)
                continue
            if answer and nudged < 2 and runtime and announces_more(answer):
                # it said what it would do next and stopped: told to go on (it already has the go-ahead)
                nudged += 1
                talk.append({"role": "assistant", "content": answer})
                talk.append({"role": "user", "content": "(Go ahead and do that now.)"})
                continue
            if answer:
                talk.append({"role": "assistant", "content": answer})
                return True
            if nudged < 2 and talk and talk[-1].get("role") == "tool":
                # silent after a tool's result (often an error): asked once to say what happened or go on
                nudged += 1
                talk.append({"role": "user", "content": "(The tool results are above. Briefly tell me what happened "
                             "and, if something failed, fix it or try another way.)"})
                continue
            ui.note("(the model ended its reply without saying anything)", look.YELLOW)
            return False
        used_tools = True
        broken, partial = set(), {}
        for call in calls:   # the history must hold valid calls, or the server refuses the whole turn
            raw = call["function"]["arguments"]
            fixed, ok = mend_arguments(raw)
            if not ok:
                saved = salvage(call["function"]["name"], raw)
                if saved:   # a file cut off part way: what was written is kept, the model goes on from there
                    call["function"]["name"], fixed, partial[call["id"]] = saved
                    ok = True
            if not ok:
                call["raw"] = raw
            call["function"]["arguments"] = fixed
            if not ok:
                broken.add(call["id"])
        said = {"role": "assistant", "content": answer or None,
                "tool_calls": [{k: v for k, v in c.items() if k != "raw"} for c in calls]}
        talk.append(said)
        for call in calls:
            name, arguments = call["function"]["name"], call["function"]["arguments"]
            if call["id"] in broken:
                if call["id"] not in state.shown:
                    tool_call(name, "")
                held = hold_slides(state, name, call.get("raw", ""))
                if held:   # a deck that broke part way: its whole slides are kept, the model sends the rest
                    path, n, titles = held
                    tool_result(False, f"the call broke after slide {n}; slides 1-{n} are kept and the model continues from slide {n + 1}")
                    talk.append({"role": "tool", "tool_call_id": call["id"], "name": name, "content":
                        f"Error: your call broke after slide {n} (the rest was not valid JSON), so it was not run yet. "
                        f"Slides 1-{n} were received and are KEPT: {titles}. Do not send them again. Call {name} "
                        f"again with the same path ({path}) and format, and in slides ONLY the slides from {n + 1} "
                        f"to the end: they are joined to the kept ones into one deck."})
                    continue
                tool_result(False, "the call came out garbled, so it was not run; the model is writing it again")
                talk.append({"role": "tool", "tool_call_id": call["id"], "name": name,
                             "content": "Error: your call was cut off or malformed (its arguments were not valid JSON), "
                                        "so it was NOT run. Write the complete call again."})
                continue
            arguments, given = fill_path(name, arguments)
            if given:   # no file name in the call: saved under its title, nothing written twice
                call["function"]["arguments"] = arguments
                said["tool_calls"] = [{k: v for k, v in c.items() if k != "raw"} for c in calls]
                ui.note(f"No file name was given, so it is saved as {given}", look.GREY)
            arg = agent_tools.main_arg(name, arguments)
            streamed = call["id"] in state.shown
            if not streamed:
                tool_call(name, arg)
            if name in ("write_file", "create_artifact", "edit_file", "edit_document"):
                try:
                    body = json.dumps(json.loads(arguments), ensure_ascii=False)
                except ValueError:
                    body = ""
                if wrong_language(talk, body):
                    tool_result(False, "written in another language than yours, so not saved; the model writes it again in English")
                    talk.append({"role": "tool", "tool_call_id": call["id"], "name": name,
                                 "content": "Error: NOT saved. This is written in Chinese, but the user writes in English. "
                                            "Write it again, all of it in English."})
                    continue
            if name in runtime.ask and name not in allowed:
                try:
                    parsed = json.loads(arguments) if isinstance(arguments, str) else arguments
                except ValueError:
                    parsed = {}
                choice = ui.ask(name, arg, parsed, shown=streamed and name in look.STREAM_BODY)
                if choice == "a":
                    allowed.update(look.WEB_GROUP if name in look.WEB_GROUP else {name})
            else:
                choice = "y"
            if choice == "n":
                ok, result = False, "The user did not allow this call. Ask them, or do it another way."
                tool_result(False, "Not allowed")
            elif name == subagents.NAME:   # helpers: each a turn of its own in a fresh context (subagents.py)
                def helper_state(parent):
                    sub = State(parent.ctx)
                    sub.log, sub.rewind = parent.log, getattr(parent, "rewind", None)
                    return sub
                try:
                    ok, result = subagents.run(arguments, turn, port, model, ui, state, runtime, allowed,
                                               agent_tools.SYSTEM, helper_state, look)
                except KeyboardInterrupt:
                    ok, result = False, "The user stopped the helpers."
                state.results.append((name, arg, result))
                tool_result(ok, result, name=name, arg=arg, idx=len(state.results))
            else:
                if name in WEB_TOOLS:
                    state.web[WEB_TOOLS[name]] = state.web.get(WEB_TOOLS[name], 0) + 1
                ui.spin("Foraging the web" if name in WEB_TOOLS else "Running " + look.TOOL_NAMES.get(name, name))
                try:
                    if getattr(state, "rewind", None):
                        try:
                            state.rewind.before(name, json.loads(arguments) if isinstance(arguments, str) else arguments)
                        except (ValueError, OSError):
                            pass
                    arguments = join_slides(state, name, arguments)
                    if name == "web_fetch" and state.ctx:
                        arguments = cap_page(arguments, state.ctx)
                    if name == "create_artifact":
                        arguments = deck_images(ui, state, arguments, allowed)
                    opened = open_request(name, arguments)
                    if opened is None:
                        opened = office_convert(name, arguments)   # no LibreOffice: Office does it
                    if opened is not None:
                        ok, result = opened   # "open this file": opened here, a path with spaces too
                    else:
                        ok, result = runtime.call(name, arguments)
                except KeyboardInterrupt:
                    ok, result = False, "The user stopped this call."
                finally:
                    ui.stop_spin()
                state.results.append((name, arg, result))
                tool_result(ok, result, name=name, arg=arg, idx=len(state.results))
            if ok and call["id"] in partial:
                path, n, last = partial[call["id"]]
                result += (f"\n\nNOTE: your reply was cut off while writing this file, so only lines 1-{n} were saved. "
                           f"The last saved line is:\n{last}\nContinue the file now: call write_file with path {path}, "
                           f"append: true, and content starting at line {n + 1} (do not repeat saved lines). "
                           f"For a long file, write it in parts of about 300 lines.")
                ui.note(f"The reply was cut off at line {n + 1}; lines 1-{n} were saved and the model continues from there.", look.YELLOW)
            if state.log:
                state.log.tool(name, arg, ok, result)
            # a long result cut as it goes in (never later: an edit to an earlier message makes a hybrid model
            # like Qwen3.6 read the whole conversation again); the full text stays in /more
            cap = max(4000, (state.ctx or 16384) * 4 // 9)
            if isinstance(result, str) and len(result) > cap:
                result = result[:cap] + (f"\n\n(cut here to fit the context: {len(result) - cap:,} more characters. "
                                         "Read a narrower part, e.g. read_file with a line range, if you need them.)")
            talk.append({"role": "tool", "tool_call_id": call["id"], "name": name,
                         "content": result if ok else f"Error: {result}"})
    ui.note(f"({MAX_STEPS} tool calls in a row: the turn is yours again)", look.YELLOW)
    return True


def model_file(ui, text):
    """A path the user typed or pasted (quotes allowed, a folder or a GGUF file) as the model file to start, or None
    after saying why not. A folder with several models asks which one."""
    text = text.strip().strip('"').strip("'").strip()
    if not text:
        return None
    p = Path(os.path.expandvars(os.path.expanduser(text)))
    if p.is_dir():
        files = sorted(x for x in p.rglob("*.gguf") if "mmproj" not in x.name.lower() and ".part" not in x.name.lower()
                       and not re.search(r"-0000[2-9]-of-|-000[1-9]\d-of-", x.name) and x.stat().st_size > 100 << 20)
        if not files:
            ui.note(f"No GGUF model files in {p}", look.YELLOW)
            return None
        if len(files) == 1:
            return files[0]
        k = look.choose(ui, [f"{x.name}  ({x.stat().st_size / 2**30:.1f} GB)" for x in files[:30]] + ["Cancel"], esc=min(30, len(files)))
        return files[k] if k < min(30, len(files)) else None
    if not p.is_file():
        ui.note(f"Cannot find {p}. Check the path (in File Explorer: right-click the file, Copy as path).", look.YELLOW)
        return None
    if p.suffix.lower() != ".gguf":
        ui.note(f"{p.name} is not a GGUF model file (.gguf).", look.YELLOW)
        return None
    return p


def ask_line(ui, question):
    """One typed line inside a dialog (the chat's key reader paused meanwhile); "" on Esc or Ctrl+C."""
    ui.write("\n  " + ui.c(look.BOLD, question) + ui.c(look.GREY, "  (Enter alone to cancel)") + "\n")
    ed = getattr(ui, "editor", None)
    if ed:
        ed.paused = True
    try:
        return input("  " + look.ARROW + " ")
    except (EOFError, KeyboardInterrupt):
        return ""
    finally:
        if ed:
            ed.paused = False


def switch_here(ui, switch, target, model, state, port=None):
    """The model changed with the chat's screen kept: a spinner while the engine restarts. Returns the new model's
    id, or None when it did not start (the one before runs again)."""
    name = Path(target).name
    result = {}
    def work():
        try:
            result["ok"] = switch(target)
        except Exception as error:   # Stop, or anything the start raised
            result["error"] = error
    th = threading.Thread(target=work, daemon=True)
    ui.spin(f"Loading {name}")
    th.start()
    try:
        while th.is_alive():
            th.join(0.2)
    finally:
        ui.stop_spin()
    if "error" in result:
        ui.error(f"{name} did not start: {result['error']}")
        return None
    new, said = result["ok"]
    for line in said:
        if line.strip() and not line.startswith("Starting"):
            ui.note(line.strip())
    state.used = 0
    if port:
        state.ctx = server_context(port) or state.ctx   # the new model may run with another context
    if getattr(state, "usage", None):
        state.usage.reset_context()
    ui.set_info(new, 0, state.ctx)
    ui.bar()
    ui.note(f"Now using {new}. It reads the conversation again with your next message.")
    return new


def warm_up(port, model, first, tools, ui):
    """The system prompt read while the user looks at the screen, not after their first message: a one-token
    request with it, which leaves it in the engine's cache (and on disk). The box says so while it runs."""
    def run():
        t0 = time.monotonic()
        ui.ready = threading.Event()
        def tick():
            while not ui.ready.wait(0.5):
                ui.placeholder = f"preparing the model: reading its instructions\u2026 {time.monotonic() - t0:.0f}s \u00b7 you can type meanwhile"
                ui.redraw_box()
        threading.Thread(target=tick, daemon=True).start()
        body = {"model": model, "messages": first + [{"role": "user", "content": "Hi"}], "max_tokens": 1, "stream": False}
        if tools:
            body["tools"] = tools
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            _opener.open(req, timeout=300).read()   # never a box that counts for half an hour
            took = time.monotonic() - t0
            ui.placeholder = None
            ui.ready.set()
            ui.redraw_box()
            ui.flash = f"ready \u00b7 instructions read in {took:.0f}s" if took > 3 else None
        except Exception:
            ui.placeholder = None
            ui.ready.set()
            ui.redraw_box()
    threading.Thread(target=run, daemon=True).start()


TIPS = [("/models", "switch model or download one (/models get NAME downloads while you keep chatting)"),
        ("/help", "every command"),
        ("/stash", "continue an earlier session"),
        ("Esc / Ctrl+C", "stop a reply"),
        ("/exit", "leave")]


def first_run_tips(ui, home):
    """The commands that matter, once: the first time the harness opens on this PC."""
    mark = Path(home or Path.home() / ".sparecore") / "harness_tips_shown"
    if mark.exists():
        return
    ui.write("\n  " + ui.c(look.BOLD, "First time here? The commands that matter:") + "\n")
    for k, v in TIPS:
        ui.write(f"    {ui.c(look.BRAND, f'{k:14}')} {v}\n")
    ui.write(ui.c(look.GREY, "  (sparecore harness is EXPERIMENTAL: tell us what breaks, /report writes a bug report)") + "\n")
    try:
        mark.parent.mkdir(parents=True, exist_ok=True)
        mark.write_text("1", encoding="utf-8")
    except OSError:
        pass


class Downloads:
    """Models downloading in the background (/models get NAME): each in its own thread, so the chat goes on; the
    download itself uses several connections at once (hf_download). Progress shows in the strip under the box."""
    def __init__(self, ui, fetch):
        self.ui, self.fetch, self.jobs, self.lock = ui, fetch, {}, threading.Lock()

    def strip(self):
        with self.lock:
            live = [(n, j) for n, j in self.jobs.items() if j["state"] in ("downloading", "preparing")]
        if not live:
            return None
        def one(n, j):
            if j["state"] == "preparing":
                return f"\u2b07 {n} preparing"
            pct = 100 * j["done"] / j["size"] if j["size"] else 0
            return f"\u2b07 {n} {pct:.0f}% {j['rate'] / 1e6:.0f} MB/s"
        return "  ".join(one(n, j) for n, j in live)

    def start(self, name):
        with self.lock:
            job = self.jobs.get(name)
            if job and job["state"] in ("downloading", "preparing"):
                return False
            self.jobs[name] = {"state": "downloading", "done": 0, "size": 0, "rate": 0.0, "t0": time.monotonic()}
        threading.Thread(target=self._run, args=(name,), daemon=True).start()
        return True

    def _run(self, name):
        job = self.jobs[name]
        def progress(done, size, fresh):
            job["done"], job["size"] = done, size
            job["rate"] = fresh / max(time.monotonic() - job["t0"], 0.1)
            self.ui.downloads = self.strip()
        def stage(text):
            job["state"] = text
            self.ui.downloads = self.strip()
        try:
            self.fetch(name, progress, stage)
            job["state"] = "done"
            self.ui.downloads = self.strip()
            self.ui.note(f"\u2714 {name} is downloaded and ready. Switch to it with: /model {name}", look.BRAND)
        except Exception as error:   # the chat goes on; the next /models get continues where it stopped
            job["state"] = "failed"
            self.ui.downloads = self.strip()
            self.ui.note(f"{name} did not download: {error}", look.YELLOW)


def show_models(ui, arg, models, downloads, current):
    """/models: what is on this PC, what can be downloaded, and how. /models get NAME: download it in the background."""
    words = arg.split()
    if words[:1] in (["get"], ["download"], ["pull"]):
        if not downloads:
            ui.note("Downloads from here need the harness started by sparecore (sparecore harness MODEL).", look.YELLOW)
            return
        if len(words) < 2:
            ui.note("Which one? /models get NAME  (the names are in /models)", look.YELLOW)
            return
        name = words[1].lower()
        found = {m["target"].lower(): m for m in (models() if models else []) if m["download"]}
        if name not in found:
            ui.note(f"'{name}' is not in the list to download, or it is already on this PC. See /models", look.YELLOW)
            return
        if downloads.start(name):
            ui.note(f"Downloading {name} ({found[name]['size'] / 2**30:.1f} GB) in the background with several connections. "
                    "Keep chatting: the strip under the box shows the progress, and a note says when it is ready.", look.BRAND)
        else:
            ui.note(f"{name} is already downloading.")
        return
    found = models() if models else []
    here = [m for m in found if not m["download"]]
    get = [m for m in found if m["download"]]
    ui.write("\n  " + ui.c(look.BOLD, "On this PC") + "\n")
    if here:
        for m in here:
            ui.write("    " + (ui.c(look.BRAND, m["label"]) if m["running"] else m["label"]) + "\n")
    else:
        ui.write(ui.c(look.GREY, "    none yet" if models else f"    {current} (started outside this chat)") + "\n")
    if get:
        ui.write("\n  " + ui.c(look.BOLD, "To download") + ui.c(look.GREY, "  (verified = output and speed checked by us)") + "\n")
        for m in get:
            ui.write("    " + m["label"] + "\n")
    live = downloads.strip() if downloads else None
    if live:
        ui.write("\n  " + ui.c(look.CYAN, live) + "\n")
    ui.write("\n  " + ui.c(look.BOLD, "How") + "\n")
    for k, v in (("/models", "pick one: switch to it, or download it"),
                 ("/models get NAME", "download in the background; keep chatting meanwhile"),
                 ("/models NAME", "switch to a model on this PC (the conversation carries over)"),
                 ("/models FILE.gguf", "use a GGUF file you already have"),
                 ("sparecore list", "in a terminal: which models fit this PC's memory")):
        ui.write(f"    {ui.c(look.BRAND, f'{k:18}')} {v}\n")


def talk_to(port, model, out=None, why=None, home=None, ctx=None, models=None, carry=None, switch=None, fetch=None):
    """why: called after a reply that failed; what the engine's log says about it, or an empty string.
    fetch(name, progress, stage): downloads and prepares a catalogue model without asking (for /models get)."""
    commands.load_config(home)
    ui = look.Ui(out)
    runtime, note = agent_tools.start(home)
    allowed = set()   # tools the user said may run without asking (until the chat ends)
    first = [{"role": "system", "content": agent_tools.SYSTEM}] if runtime else []
    ctx = ctx or server_context(port)   # the engine's real context: the squeeze and the bar count against it
    state = State(ctx)
    state.log = agent_tools.Transcript(home, model)
    state.usage = commands.Usage(home)
    state.rewind = commands.Rewind(home)
    notes = commands.project_notes()
    state.runtime = runtime
    if runtime:
        runtime.idle = ui.run_instant   # instant commands also run while a tool works
    ui.preview = None
    if ui.live and os.environ.get("SPARECORE_LIVE_PREVIEW") != "0":
        try:
            import preview
            ui.preview = preview.Preview()
            ui.preview.results = state.results   # the "click to expand" links read them
        except OSError:
            pass
    ui.header(model, len(runtime.tools) if runtime else 0, note, ctx)
    first_run_tips(ui, home)
    downloads = Downloads(ui, fetch) if fetch else None
    ui.title = look.WindowTitle(ui.out) if ui.live else None
    if ui.title:
        ui.title.show()
    if getattr(ui, "editor", None):   # what the / suggestions offer
        ui.editor.commands = sorted([(k.split()[0], v) for k, v in HELP if k.startswith("/")] +
                                    [("/help", "all commands"), ("/stop", "stop a background program (/stop bg1)")])
    ui.set_info(model, 0, state.ctx)
    ui.meter = None
    if ui.fixed and os.environ.get("SPARECORE_METER") != "0":
        import meter
        ui.meter = meter.Meter()
        ui.meter.port = port   # the engine's own token rate while it writes
        ui.meter.start(ui.redraw_info)
    ui.bar()
    if runtime and ui.fixed and not carry and os.environ.get("SPARECORE_WARMUP") != "0":
        warm_up(port, model, first, runtime.tools, ui)
    first = first + notes   # the project's notes (SPARECORE.md) after the system prompt, which stays cached
    talk = list(first) + list(carry or [])
    if notes:
        ui.note(f"Project notes loaded from {commands.NOTES}")
    if carry:
        ui.note(f"Conversation carried over ({sum(1 for m in carry if m.get('role') == 'user')} messages)")
    def info(text):
        """The commands that only show something: run at once, also while the model works. True when handled.
        The ones in look.PANEL open on a screen of their own (ui.panel_open), like a window over the chat."""
        cmd = text.split()[0] if text.split() else text
        if cmd in look.PANEL and ui.panel_open(cmd):
            try:
                return _info(text)
            finally:
                ui.panel_close()
        return _info(text)

    def _info(text):
        if text == "/shells" or text.startswith("/stop"):
            shells = open_shells(runtime)
            which = text[5:].strip() if text.startswith("/stop") else ""
            if which:
                ok, out = runtime.call("process_stop", json.dumps({"id": which}))
                ui.note(out if ok else f"Could not stop {which}: {out}", look.RESET if ok else look.YELLOW)
            elif not shells:
                ui.note("no shells or programs running in the background")
            else:
                for sid, label in shells:
                    ui.write(f"  {ui.c(look.BOLD, sid)}  {label}\n")
                ui.note("/stop bg1 stops one; the model can stop them too")
        elif text == "/copy":
            last = next((m["content"] for m in reversed(talk) if m.get("role") == "assistant" and m.get("content")), None)
            if not last:
                ui.note("no reply to copy yet")
            else:
                ui.note("Copied the last reply." if commands.copy_text(last) else "Could not reach the clipboard.",
                        look.RESET)
        elif text in ("/checkup", "/doctor"):
            commands.doctor(ui, port, runtime, home)
        elif text == "/usage":
            state.usage.show(ui)
        elif text in ("/ram", "/memory"):
            commands.memory(ui)
        elif text == "/more" or text.startswith("/more "):
            arg = text[5:].strip()
            if not state.results:
                ui.note("no tool results yet")
            else:
                k = int(arg) if arg.isdigit() and 1 <= int(arg) <= len(state.results) else len(state.results)
                name, what, result = state.results[k - 1]
                ui.write("\n" + ui.c(look.BOLD, f"{look.TOOL_NAMES.get(name, name)}({what})") + ui.c(look.GREY, f"  result {k} of {len(state.results)}") + "\n")
                for line in (result or "").splitlines():
                    ui.write("  " + line + "\n")
        elif text == "/status":
            folder, repo, branch = ui.place()
            ui.note(f"model    {model}", look.RESET)
            ui.note(f"folder   {folder}", look.RESET)
            ui.note(f"repo     {repo + '  (branch ' + branch + ')' if repo else 'not a git repository'}", look.RESET)
            ui.note(f"context  {state.used:,} tokens in use" + (f" of {state.ctx:,}" if state.ctx else ""), look.RESET)
            ui.note(f"allowed  {', '.join(sorted(allowed)) or 'nothing yet: every change asks first'}", look.RESET)
        elif text == "/tools":
            if not runtime:
                ui.note(note or "tools are off (SPARECORE_TOOLS=0)", look.YELLOW)
            for t in (runtime.tools if runtime else []):
                n = t["function"]["name"]
                tag = "runs at once" if n not in runtime.ask else "allowed this chat" if n in allowed else "asks first"
                ui.write(f"  {ui.c(look.BOLD, look.TOOL_NAMES.get(n, n)):28} {ui.c(look.GREY, f'{tag:18}')} "
                         f"{t['function']['description'][:60]}\n")
        elif text == "/models" or text.startswith("/models "):
            show_models(ui, text[7:].strip(), models, downloads, model)
        elif text == "/help":
            for k, v in HELP:
                ui.write(f"  {ui.c(look.BOLD, f'{k:13}')} {v}\n")
        else:
            return False
        return True

    ui.instant = info
    try:
        while True:
            try:
                text = read_message(ui, model, state, allowed)
            except (EOFError, KeyboardInterrupt):
                ui.write("\n")
                return
            if text == "/exit":
                return
            # /models is the one models command: the picker (switch or download), /models NAME switches, /models get
            # NAME downloads in the background, /models list shows the overview; /model stays as its old name
            if text == "/models" or text.startswith("/models "):
                arg = text[7:].strip()
                word = arg.split()[0].lower() if arg else ""   # not `first`: that is the system prompt
                if word == "list":
                    text = "/models"
                elif word not in ("get", "download", "pull"):
                    text = ("/model " + arg).strip()
            if info(text):
                continue
            if text in ("/clear", "/new") and getattr(ui, "title", None):
                ui.title.reset()   # a new topic: named by its first message
            if text in ("/clear", "/new"):
                ui.T = look.Transcript()   # the screen emptied, its scroll-back too (the saved transcript keeps it all)
                ui.scroll = 0
            if text == "/clear":
                # the screen and the model's context emptied; the transcript goes on, so recall still finds it
                talk = list(first)
                state.used = 0
                state.usage.reset_context()
                if state.log:
                    state.log.add("Note", "(the user cleared the context here; what follows is a fresh start)")
                ui.header(model, len(runtime.tools) if runtime else 0, None, state.ctx)
                ui.set_info(model, 0, state.ctx)
                ui.bar()
                ui.note("Context cleared. Earlier messages stay in the transcript: ask about them and the model can recall them.")
                continue
            elif text in ("/stash", "/resume"):
                got = commands.resume_menu(ui, home, getattr(state.log, "path", None))
                if got:
                    md, msgs, title = got
                    talk = list(first) + msgs
                    state.usage.reset_context()
                    if state.log:
                        state.log.add("Note", f"(resumed session {md.stem})")
                    ui.write("\n")
                    for m in [m for m in msgs if m.get("role") in ("user", "assistant") and m.get("content")][-4:]:
                        who = look.ARROW if m["role"] == "user" else look.DOT
                        ui.write(ui.c(look.GREY, f"  {who} {m['content'].strip().splitlines()[0][:100]}") + "\n")
                    ui.note(f"Resumed {md.stem.replace('_', ' ')}: {len(msgs)} messages. The model reads them again with your next message.")
            elif text in ("/squeeze", "/compact"):
                if len(talk) <= len(first) + 1:
                    ui.note("nothing to compact yet")
                else:
                    ui.note("Squeezing: the model writes a summary of the conversation...")
                    ask = talk + [{"role": "user", "content": "Summarize our conversation so far for yourself, to continue "
                                   "from it: the goal, decisions made, files created or changed (with paths), what is done, "
                                   "what is left, and anything the user asked you to remember. Bullet points, under 300 words. "
                                   "No tool calls."}]
                    try:
                        summary = reply(port, model, ask, ui, state)
                    except (Refused, OSError, KeyboardInterrupt) as error:
                        summary = ""
                        ui.error(f"Could not compact: {error}")
                    if summary.strip():
                        before = state.used
                        talk = list(first) + [{"role": "user", "content": "(Summary of our conversation so far.)\n\n" + summary.strip()},
                                              {"role": "assistant", "content": "Got it. I will continue from this summary."}]
                        state.usage.reset_context()
                        state.used = len(summary) // 3
                        if state.log:
                            state.log.add("Note", "(the conversation was compacted to a summary here)")
                        ui.note(f"Squeezed: about {before:,} tokens of context down to about {state.used:,}.")
            elif text in ("/undo", "/rewind"):
                cut = state.rewind.menu(ui)
                if cut is not None:
                    del talk[cut:]
                    state.usage.reset_context()
                    ui.note("Conversation rewound to before that message.")
            elif text == "/model" or text.startswith("/model "):
                target = text[6:].strip().strip('"').strip("'").strip()
                if target and (os.sep in target or "/" in target or target.lower().endswith(".gguf")):
                    f = model_file(ui, target)   # a typed path: checked here, a folder asks which model
                    if f is None:
                        continue
                    target = str(f)
                if models is None:
                    ui.note("This model was started outside this chat (sparecore run), so the chat cannot switch it. "
                            "Start it with sparecore harness MODEL to switch from here.", look.YELLOW)
                elif not target:
                    found = models()
                    here = [m for m in found if not m["download"]]
                    get = [m for m in found if m["download"]]
                    opts, keys = [], []
                    for m in here + get:
                        opts.append(m["label"])
                        keys.append(m)
                    m, go = None, False
                    opened = ui.panel_open("/models")   # full screen: the picker in a dialog over the chat
                    try:
                        if here:
                            ui.write("\n  " + ui.c(look.BOLD, "Switch model") + ui.c(look.GREY, "  (the conversation carries over; the model restarts)") + "\n")
                        if not opts:
                            ui.note("No models found on this PC, and the catalogue is empty.")
                            f = model_file(ui, ask_line(ui, "Path of a .gguf model file, or of its folder:"))
                            if f:
                                m = {"target": str(f), "download": False, "running": False, "label": f.name}
                        else:
                            if get:
                                ui.write(ui.c(look.GREY, f"  {len(here)} on this PC, {len(get)} to download") + "\n")
                            k = look.choose(ui, opts + ["Enter the path of a model file (.gguf)...", "Cancel"], esc=len(opts) + 1)
                            if k == len(opts):
                                f = model_file(ui, ask_line(ui, "Path of the .gguf file, or of its folder:"))
                                if f:
                                    m = {"target": str(f), "download": False, "running": False, "label": f.name}
                            elif k < len(opts):
                                m = keys[k]
                                if m["download"] and not m["running"]:
                                    ui.write("  " + ui.c(look.YELLOW, f"Download {m['target']} ({m['size'] / 2**30:.1f} GB) and switch to it?")
                                             + ui.c(look.GREY, " It needs about twice that on the disk while it is prepared.") + "\n")
                                    go = look.choose(ui, ["Yes, download it", "No"], esc=1) == 0
                    finally:
                        if opened:
                            ui.panel_dirty = False   # a choice was made: back to the chat at once
                            ui.panel_close()
                    if m is not None:
                            if m["running"]:
                                ui.note("That model is already running.")
                            elif m["download"]:
                                if go:
                                    return ("switch", m["target"], [x for x in talk[len(first):]])
                            elif switch:
                                new = switch_here(ui, switch, m["target"], model, state, port)
                                if new:
                                    model = new
                                    if runtime and ui.fixed:
                                        warm_up(port, model, first, runtime.tools, ui)   # its instructions read now
                            else:
                                return ("switch", m["target"], [x for x in talk[len(first):]])
                elif switch and not target.lower() in {x["target"].lower() for x in models() if x["download"]}:
                    new = switch_here(ui, switch, target, model, state, port)
                    if new:
                        model = new
                        if runtime and ui.fixed:
                            warm_up(port, model, first, runtime.tools, ui)
                else:
                    return ("switch", target, [x for x in talk[len(first):]])
            elif text == "/permissions":
                opened = ui.panel_open("/permissions")   # full screen: a dialog over the chat
                try:
                    commands.permissions(ui, runtime, allowed)
                finally:
                    if opened:
                        ui.panel_close()
            elif text == "/export" or text.startswith("/export "):
                commands.export(ui, talk, text[7:].strip())
            elif text in ("/learn", "/init"):
                text = commands.INIT_PROMPT.format(cwd=Path.cwd())
                ui.note(f"Asking the model to look through this folder and write {commands.NOTES}...")
                mark = len(talk)
                state.rewind.begin(mark, "/init")
                talk.append({"role": "user", "content": text})
                ed = getattr(ui, "editor", None)
                if ed:
                    ed.start()
                try:
                    began = time.monotonic()
                    turn(port, model, talk, ui, state, runtime, allowed)
                    ui.done(time.monotonic() - began, state.speed)
                except (Refused, OSError) as error:
                    ui.error(f"No reply: {error}")
                finally:
                    if ed:
                        ed.stop()
                notes = commands.project_notes()
                if notes:
                    first = first[:1] + notes
                    ui.note(f"{commands.NOTES} will be read at the start of every chat in this folder.")
            elif text == "/config":
                opened = ui.panel_open("/config")   # a dialog over the chat; the menu redrawn in place
                try:
                    commands.config(ui, home)
                finally:
                    if opened:
                        ui.panel_close()
            elif text == "/report":
                commands.report(ui, home, model, state, talk, (Path(home) / "engine.log") if home else None)
            elif text == "/new":
                talk = list(first)
                state.usage.reset_context()
                if state.log:
                    state.log.close()
                state.log = agent_tools.Transcript(home, model)
                state.used = 0
                ui.header(model, len(runtime.tools) if runtime else 0, None, state.ctx)
                ui.set_info(model, 0, state.ctx)
                ui.bar()
                ui.note("New conversation.")
            elif text.startswith("/") and " " not in text and "/" not in text[1:]:
                info("/help")   # an unknown command: the list
            elif text:
                if getattr(ui, "title", None):
                    ui.title.name(text)
                    ui.title.working(True)
                if getattr(ui, "ready", None) is not None and not ui.ready.is_set():
                    ui.placeholder = None   # the message itself reads the instructions: no warm-up note beside it
                    ui.ready.set()
                trim_old_results(talk, ui, state)
                mark = len(talk)
                state.rewind.begin(mark, text)
                talk.append({"role": "user", "content": text})
                if state.log:
                    state.log.add("User", text)
                ui.write("\n")
                began = time.monotonic()
                state.web = {}
                before = dict(state.usage.chat)
                ed = getattr(ui, "editor", None)
                if ed:
                    ed.start()   # typing goes on while the model works
                try:
                    said = turn(port, model, talk, ui, state, runtime, allowed)
                    if said and (nudge := missed_artifact(text, talk[mark:])):
                        # a small model often writes the asked-for document into the chat: told once to save it
                        talk.append({"role": "user", "content": nudge})
                        ui.note("(the reply skipped its tools: asked again to use them)", look.GREY)
                        turn(port, model, talk, ui, state, runtime, allowed)
                    sent = state.usage.chat["sent"] - before["sent"]
                    new = state.usage.chat["new"] - before["new"]
                    ui.done(time.monotonic() - began, state.speed, max(0, sent - new), state.web)
                except (Refused, OSError) as error:
                    ui.stop_spin()
                    ui.error(f"No reply: {error}")
                    if why and (reason := why()):
                        ui.note(reason)
                    del talk[mark:]
                    if running_model(port) is None:
                        ui.error("The model is no longer running.")
                        return
                    continue
                finally:
                    if ed:
                        ed.stop()
                    if getattr(ui, "title", None):
                        ui.title.working(False)
                if not said and len(talk) == mark + 1:
                    talk.pop()
                commands.save_talk(state.log, talk)
    finally:
        if getattr(ui, "title", None):
            ui.title.restore()   # the window's own title back
        if state.log:
            state.log.close()
        ui.unpin()
        if ui.preview:
            ui.preview.close()
        if getattr(ui, "meter", None):
            ui.meter.stop()
        if runtime:
            runtime.close()
