"""The conversation behind `sparecore chat`: reads lines, streams the model's replies from the local endpoint."""
import http.client
import json
import queue
import socket
import sys
import threading
import time
import urllib.request

HELP = '''  /new    start a new conversation
  /exit   leave (Ctrl+C at the prompt does the same; during a reply it stops the reply)
  """     begins and ends a message of several lines, for example pasted code'''

_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # never through a proxy


def running_model(port, timeout=3):
    """The model id an endpoint on this port serves, None when there is none."""
    try:
        with _opener.open(f"http://127.0.0.1:{port}/v1/models", timeout=timeout) as r:
            return json.load(r)["data"][0]["id"]
    except (OSError, ValueError, LookupError, TypeError):
        return None


def read_message():
    line = input("\n> ").strip()
    if not line.startswith('"""'):
        return line
    lines = [line[3:]]
    while not lines[-1].rstrip().endswith('"""'):
        lines.append(input("... "))
    lines[-1] = lines[-1].rstrip()[:-3]
    return "\n".join(lines).strip()


class Refused(Exception):
    """The endpoint did not give a reply; the message says why."""


class Stream:
    """One chat request, read on a thread of its own: Windows cannot interrupt a wait for the network with Ctrl+C, and
    a long first prompt says nothing for minutes. stop() closes the connection, which stops the engine too."""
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


def reply(port, model, talk, out):
    """Streams one reply to out. Returns the answer, or what there was of it when the user stopped it."""
    body = {"model": model, "messages": talk, "max_tokens": 4096, "stream": True, "context_compaction": "auto",
            "stream_options": {"include_usage": True}}
    answer, usage, thinking, begin, first, last = "", {}, False, time.monotonic(), None, None
    stream = None
    try:
        stream = Stream(port, body)
        for event in stream:
            usage = event.get("usage") or usage
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                thought, text = delta.get("reasoning_content") or delta.get("reasoning") or "", delta.get("content") or ""
                if not thought and not text:
                    continue
                last = time.monotonic()
                first = first or last
                if thought and not thinking:
                    out.write("(thinking) ")
                if text and thinking:
                    out.write("\n\n")
                thinking = bool(thought) and not text
                answer += text
                out.write(thought + text)
                out.flush()
    except KeyboardInterrupt:
        out.write("\n  (stopped)\n")
        return answer
    finally:
        if stream:
            stream.stop()
    if not answer.strip() and not thinking:
        out.write("(the model ended its reply without saying anything)")
    count = usage.get("completion_tokens") or 0
    if count > 1 and last > first:
        out.write(f"\n  ({count} tokens, {(count - 1) / (last - first):.1f} a second, {first - begin:.1f} s to the first)\n")
    else:
        out.write("\n")
    return answer


def talk_to(port, model, out=None, why=None):
    """why: called after a reply that failed; what the engine's log says about it, or an empty string."""
    out = out or sys.stdout
    out.write(f"\nTalking to {model}, on this PC only. /help shows the commands, /exit leaves.\n")
    talk = []
    while True:
        try:
            text = read_message()
        except (EOFError, KeyboardInterrupt):
            out.write("\n")
            return
        if text == "/exit":
            return
        if text == "/new":
            talk = []
            out.write("  (new conversation)\n")
        elif text == "/help" or (text.startswith("/") and " " not in text and "/" not in text[1:]):
            out.write(HELP + "\n")
        elif text:
            talk.append({"role": "user", "content": text})
            try:
                answer = reply(port, model, talk, out)
            except (Refused, OSError) as error:
                out.write(f"\n  No reply: {error}\n")
                if why and (reason := why()):
                    out.write(f"  {reason}\n")
                talk.pop()
                if running_model(port) is None:
                    out.write("  The model is no longer running.\n")
                    return
                continue
            if answer:
                talk.append({"role": "assistant", "content": answer})
            else:
                talk.pop()
