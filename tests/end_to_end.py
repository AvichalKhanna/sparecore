"""What a user does, on a small random model this writes: prepare a GGUF, start it, chat, stop it.

    python tests/end_to_end.py [--want TEXT] [OPTIONS of sparecore run, such as --cpu]

Uses the engine in build/ or SPARECORE_ENGINE_EXE. --want TEXT must be in the engine's log ("graph ready", "[VK] ready").
Python's standard library only.
"""
import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import test_metal_graph as fixture

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
import profiler   # noqa: E402

ENGINE = "qwen36.exe" if os.name == "nt" else "qwen36"


def engines():
    return {p["pid"] for p in profiler.processes() if p["name"].lower() == ENGINE}


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def ask(port, body):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=60) as answer:
        body["model"] = json.load(answer)["data"][0]["id"]
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=60) as answer:
        return json.load(answer)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--want", action="append", default=[])
    args, options = ap.parse_known_args()
    problems, before = [], engines()
    with tempfile.TemporaryDirectory(prefix="sparecore-e2e-", ignore_cleanup_errors=True) as tmp:
        source = Path(tmp) / "source"
        source.mkdir()
        fixture.write_gguf_fixture(str(source), fixture.G_XL, scales={}, tokenizer=True)
        model = str((source / "model.gguf").rename(source / "small-test.gguf"))
        env = dict(os.environ, SPARECORE_ENGINE_HOME=str(Path(tmp) / "home"), PYTHONUNBUFFERED="1")
        port = free_port()
        cli = [sys.executable, str(ROOT / "app" / "cli.py"), "run", model, "--yes", "--ctx", "2048", "--port"]
        group = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
        with open(Path(tmp) / "log", "w+", encoding="utf-8", errors="replace") as log:
            server = subprocess.Popen([*cli, str(port), *options], env=env, stdout=log, stderr=subprocess.STDOUT, **group)
            try:
                body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 12, "temperature": 0}
                replies, end = [], time.monotonic() + 90
                while len(replies) < 2 and time.monotonic() < end and server.poll() is None:
                    try:
                        replies.append(ask(port, body)["choices"][0]["message"]["content"])
                    except urllib.error.HTTPError as error:
                        problems.append(f"HTTP {error.code}: {error.read()[:300]}")
                        break
                    except OSError:
                        time.sleep(0.5)   # it is still starting
                print("replies:", replies)
                if len(replies) != 2 or replies[0] != replies[1] or not replies[0]:
                    problems.append("not the same reply twice")
                if len(engines() - before) != 1:
                    problems.append(f"{len(engines() - before)} engines running, not 1")
                other = subprocess.run([*cli, str(free_port()), *options], env=env, capture_output=True, text=True, timeout=60)
                if "already running" not in other.stdout:
                    problems.append("a second start was not refused: " + (other.stdout + other.stderr)[-300:])
            finally:
                if server.poll() is None:
                    server.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
                    try:
                        server.wait(30)
                    except subprocess.TimeoutExpired:
                        problems.append("Ctrl+C did not stop it")
                        server.kill()
            time.sleep(1)
            if engines() - before:
                problems.append("the engine is still running after its server stopped")
            log.seek(0)
            text = log.read()
        problems += [f"not in the log: {w}" for w in args.want if w not in text]
        shown = ("Starting", "RAM:", "Note:", "is ready", "[VK] ready", "graph ready", "graph is off", "[CUDA] device", "[chain]")
        print("\n".join("    " + line[:180] for line in text.splitlines() if any(k in line for k in shown)))
        if problems:
            print(text[-3000:])
    print("FAIL: " + "; ".join(problems) if problems else "PASS")
    return int(bool(problems))


if __name__ == "__main__":
    sys.exit(main())
