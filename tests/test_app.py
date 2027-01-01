"""The launcher's tests: no GPU, no network, no model. python -m unittest discover tests"""
import contextlib
import hashlib
import http.server
import io
import json
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
for folder in ("app", "server", "server/tools"):
    sys.path.insert(0, str(ROOT / folder))
import chat           # noqa: E402
import cli            # noqa: E402
import hf_download    # noqa: E402
import planner        # noqa: E402
import profiler       # noqa: E402
import programs       # noqa: E402

GB, GIB = planner.GB, planner.GIB
FACTS = {m["id"]: m["facts"] for m in cli.catalog()}
# a small dense Qwen3 (no longer offered in the list: too small for the tools), for the planner tests
FACTS["qwen3-0.6b"] = {"arch": "qwen3", "name": "Qwen3-0.6B (4-bit)", "layers": 28, "experts": 0, "topk": 0,
                       "expert_bytes": 0, "embed_bytes": 127626240, "dense_bytes": 263127040}


def pc(free, total=7.9, vram_free=4.0, compute=7.5, avx2=True, battery=False):
    cards = [] if vram_free is None else [{"name": "card", "total": 4 * GIB, "free": int(vram_free * GIB),
                                           "compute": compute, "driver": "1"}]
    return {"cpu": {"name": "cpu", "cores": 12, "avx2": avx2}, "gpus": cards,
            "ram": {"total": int(total * GB), "free": int(free * GB), "commit_free": 0},
            "power": {"on_battery": battery, "percent": None}}


class Planner(unittest.TestCase):
    def test_measured_laptop(self):
        """2700 MB free on the 4 GB card: between the two settings measured there (RAM_GB 2.5 and 3.2)."""
        plan = planner.make_plan(FACTS["qwen3.6"], pc(2700 * (1 << 20) / GB))
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["env"]["CUDA_EXPERT_GB"], "2.5")
        self.assertTrue(2.5 <= float(plan["env"]["RAM_GB"]) <= 3.2, plan)
        self.assertGreaterEqual(plan["slots"], 19)

    def test_more_free_ram_never_shrinks_the_cache(self):
        for name, facts in FACTS.items():
            sizes = [planner.make_plan(facts, pc(free / 4, total=64))["cache_gb"] for free in range(1, 200)]
            self.assertEqual(sizes, sorted(sizes), name)

    def test_never_plans_more_than_is_free(self):
        for name, facts in FACTS.items():
            for free in range(4, 240):
                for vram in (None, 0.5, 2.0, 4.0, 24.0):
                    plan = planner.make_plan(facts, pc(free / 4, total=64, vram_free=vram))
                    if plan["ok"]:
                        self.assertLessEqual(plan["cache_gb"] + planner.ENGINE_GB, free / 4 - planner.TIGHT_GB + 0.01,
                                             (name, free / 4, vram))

    def test_cache_holds_one_tokens_experts(self):
        for name in ("qwen3.6", "qwen3-coder", "qwen3-coder-next"):
            for free in range(4, 80):
                plan = planner.make_plan(FACTS[name], pc(free / 4))
                self.assertGreaterEqual(plan["slots"], FACTS[name]["topk"], (name, free / 4))

    def test_small_pc_is_told_why(self):
        plan = planner.make_plan(FACTS["qwen3.6"], pc(0.8))
        self.assertFalse(plan["ok"])
        self.assertIn("free RAM", plan["problems"][0])

    def test_no_card_old_card_busy_card(self):
        for snap in (pc(8, vram_free=None), pc(8, compute=6.1), pc(8, vram_free=1.0)):
            plan = planner.make_plan(FACTS["qwen3.6"], snap)
            self.assertEqual(plan["env"]["COLI_CUDA"], "0")
            self.assertNotIn("CUDA_EXPERT_GB", plan["env"])

    def test_second_card(self):
        snap = pc(16, compute=6.1)
        snap["gpus"].append({"name": "b", "total": 12 * GIB, "free": 11 * GIB, "compute": 8.9, "driver": "1"})
        self.assertEqual(planner.make_plan(FACTS["qwen3.6"], snap)["env"]["COLI_GPUS"], "1")

    def test_warns_when_windows_cannot_promise_enough(self):
        """29 December 2026: 3.3 GB left to give, 2.3 GB of it for the GPU, and the engine stopped at every message."""
        snap = pc(2.6)
        for left, warned in ((0, False), (3.3, True), (9, False)):   # 0: not known
            snap["ram"]["commit_free"] = int(left * GB)
            plan = planner.make_plan(FACTS["qwen3-coder"], snap)
            self.assertEqual(any("left to give" in w for w in plan["warnings"]), warned, left)

    def test_unknown_family_and_old_processor(self):
        self.assertFalse(planner.make_plan({**FACTS["qwen3.6"], "arch": "llama"}, pc(8))["ok"])
        self.assertFalse(planner.make_plan(FACTS["qwen3.6"], pc(8, avx2=False))["ok"])


class OtherGpus(unittest.TestCase):
    """Vulkan (Intel, AMD, NVIDIA) and Metal (Apple Silicon) builds."""
    def plan(self, *cards, free=16, model="qwen3.6", backends=("vulkan",), **options):
        snap = pc(free, total=32, vram_free=None)
        snap["gpus"] = [{"name": "card", "id": f"8086:{i:04x}", "vendor": planner.INTEL, "total": 16 * GIB, "free": int(size * GIB),
                         "integrated": False, "api": "vulkan", **more} for i, (size, more) in enumerate(cards)]
        return planner.make_plan(FACTS[model], snap, backends=backends, **options)

    def test_discrete_card(self):
        plan = self.plan((4, {"integrated": True}), (12, {}), (8, {}))
        self.assertEqual((plan["env"]["COLI_VULKAN"], plan["env"]["COLI_VK_DEV"], plan["env"]["COLI_CUDA"]), ("1", "8086:0001", "0"))
        self.assertNotIn("CUDA_EXPERT_GB", plan["env"])
        self.assertTrue(plan["gpu"])

    def test_card_too_small_for_the_dense_part(self):
        plan = self.plan((2.2, {}))
        self.assertNotIn("COLI_VULKAN", plan["env"])
        self.assertFalse(plan["gpu"])

    def test_integrated_only_when_asked(self):
        plan = self.plan((8, {"integrated": True}))
        self.assertNotIn("COLI_VULKAN", plan["env"])
        self.assertTrue(any("--igpu" in w for w in plan["warnings"]))
        asked = self.plan((8, {"integrated": True}), igpu=True)
        self.assertEqual((asked["env"]["COLI_VULKAN"], asked["env"]["COLI_VK_CHAIN"]), ("1", "0"))
        self.assertEqual((asked["cache_gb"], asked["need_ram_gb"]), (plan["cache_gb"], plan["need_ram_gb"]))   # the same RAM

    def test_nvidia_first(self):
        snap = pc(8)
        snap["gpus"].append({"name": "arc", "id": "8086:0001", "vendor": planner.INTEL, "total": 16 * GIB, "free": 15 * GIB,
                             "integrated": False, "api": "vulkan"})
        plan = planner.make_plan(FACTS["qwen3.6"], snap, backends=("cuda", "vulkan"))
        self.assertIn("CUDA_EXPERT_GB", plan["env"])
        self.assertNotIn("COLI_VULKAN", plan["env"])

    def test_lines_at_start(self):
        """What is free, and where the model goes: the whole model in a 24 GB Mac's memory, and on a 4 GB card the
        GPU, RAM and SSD each with their part, in GB as the system counts them."""
        mac = (24, {"api": "metal", "integrated": True})
        whole = cli.where_it_goes(self.plan(mac, free=20 * GIB / GB, model="qwen3-coder", backends=("metal",)))
        self.assertIn("RAM 20.0 GB free of", whole[0])
        self.assertIn("the same memory as the RAM", whole[0])
        self.assertIn("(all of it, read in place)", whole[1])
        self.assertIn("from the SSD: nothing", whole[1])
        tight = cli.where_it_goes(planner.make_plan(FACTS["qwen3.6"], pc(3), backends=("cuda",)))
        self.assertIn("free of 4.0 GB", tight[0])
        self.assertIn("on the GPU:", tight[1])
        self.assertIn("in RAM:", tight[1])
        self.assertIn("read when a word needs them", tight[1])
        self.assertEqual(cli.where_it_goes({}), [])

    def test_mac(self):
        mac = (12, {"api": "metal", "integrated": True})
        plan = self.plan(mac, free=12, backends=("metal",))
        self.assertTrue(plan["gpu"])
        self.assertAlmostEqual(int(plan["env"]["QWEN_EXPERT_CACHE_BYTES"]) / GB, plan["cache_gb"], delta=0.01)
        self.assertNotIn("COLI_METAL", plan["env"])
        dense = FACTS["qwen3.6"]["dense_bytes"] / GB
        self.assertLessEqual(plan["cache_gb"] + dense + planner.ENGINE_GB, 12 - planner.RESERVE_GB + 0.01)   # one memory
        coder = self.plan(mac, free=12, model="qwen3-coder", backends=("metal",))   # Qwen3 (qwen3moe) runs on Metal too
        self.assertTrue(coder["gpu"])
        self.assertNotIn("COLI_METAL", coder["env"])
        for other in (self.plan(mac, backends=("metal",), use_gpu=False), self.plan(mac, model="qwen3-0.6b", backends=("metal",))):
            self.assertEqual(other["env"]["COLI_METAL"], "0")
            self.assertFalse(other["gpu"])

    def test_never_plans_more_than_is_free(self):
        for name, facts in FACTS.items():
            for free in range(4, 200, 3):
                for card, backend in (((12, {}), "vulkan"), ((9, {"integrated": True}), "vulkan"), ((9, {"api": "metal"}), "metal")):
                    plan = self.plan(card, free=free / 4, model=name, backends=(backend,), igpu=True)
                    held = 0 if plan["vram_gb"] else facts["dense_bytes"] / GB
                    if plan["ok"]:
                        self.assertLessEqual(plan["cache_gb"] + held + planner.ENGINE_GB, free / 4 - planner.TIGHT_GB + 0.01,
                                             (name, free / 4, card))


class Profiler(unittest.TestCase):
    def test_mac_memory(self):
        text = ("Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free:                 1000.\n"
                "Pages active:               5000.\nPages inactive:             2000.\nPages speculative:           300.\n"
                "Pages wired down:           9000.\nPages purgeable:              20.\n")
        self.assertEqual(profiler.parse_vm_stat(text), 3320 * 16384)
        self.assertEqual(profiler.parse_vm_stat(""), 0)

    def test_mac_memory_counts_the_file_cache(self):
        """A 24 GB Mac just after llama.cpp read a 17 GB model: the file's pages on the active list are the system's to
        give back, as Activity Monitor counts them (its numbers, from a Mac's vm_stat in this shape)."""
        page, total = 16384, 24 * 2 ** 30
        text = (f"Mach Virtual Memory Statistics: (page size of {page} bytes)\n"
                "Pages free:                               40000.\nPages active:                            900000.\n"
                "Pages inactive:                          280000.\nPages speculative:                        10000.\n"
                "Pages throttled:                              0.\nPages wired down:                         150000.\n"
                "Pages purgeable:                          20000.\n\"Translation faults\":                 123456789.\n"
                "File-backed pages:                       1100000.\nAnonymous pages:                          330000.\n"
                "Pages stored in compressor:               90000.\nPages occupied by compressor:             40000.\n")
        free = profiler.parse_vm_stat(text, total)
        self.assertEqual(free, total - page * (330000 - 20000 + 150000 + 40000))
        self.assertGreater(free / 2 ** 30, 16)                                         # the model fits again
        self.assertEqual(profiler.parse_vm_stat(text), page * (40000 + 280000 + 10000 + 20000))   # no total: the least

    def test_gpu_rows(self):
        rows = profiler.parse_gpus("NVIDIA GeForce GTX 1650, 4096, 3950, 7.5, 610.88\n"
                                   "Old, [N/A], [N/A], [N/A], 1\nNVIDIA-SMI has failed\n")
        self.assertEqual([(r["name"], r["free"], r["compute"]) for r in rows],
                         [("NVIDIA GeForce GTX 1650", 3950 << 20, 7.5)])

    def test_this_pc(self):
        ram = profiler.memory()
        self.assertTrue(0 < ram["free"] < ram["total"])
        mine = [p for p in profiler.processes() if p["pid"] == os.getpid()]
        self.assertEqual(len(mine), 1)
        self.assertTrue((1 << 20) < mine[0]["ram"] < ram["total"])
        self.assertTrue(mine[0]["name"].lower().startswith("python"))

    def test_by_program(self):
        got = profiler.by_program([{"name": "A.exe", "ram": 1, "pid": 1}, {"name": "b.exe", "ram": 5, "pid": 2},
                                   {"name": "a.exe", "ram": 7, "pid": 3}])
        self.assertEqual([(g["name"], g["ram"], g["count"]) for g in got], [("A.exe", 8, 2), ("b.exe", 5, 1)])


class Programs(unittest.TestCase):
    """What is offered for closing when memory is short, and that closing keeps to it."""
    def offered(self, *rows, me=10):
        procs = [{"pid": pid, "name": path.rsplit("\\", 1)[-1], "ram": int(ram * GB), "session": session, "parent": parent}
                 for pid, path, ram, session, parent in rows]
        paths = {r[0]: r[1] for r in rows}
        return [(p["name"], len(p["pids"])) for p in
                programs.closable(procs, me, path_of=lambda pid: paths[pid] if paths[pid][1:2] == ":" else "", windows="C:\\Windows")]

    def test_only_big_programs_of_this_user(self):
        me = (10, "D:\\app\\python.exe", 0.5, 1, 9)
        self.assertEqual(self.offered(
            me, (9, "C:\\Tools\\editor.exe", 2, 1, 8), (8, "C:\\Windows\\explorer.exe", 1, 1, 0),   # started from these
            (11, "C:\\Tools\\editor.exe", 1, 1, 9),            # the same program as one of those
            (20, "C:\\Chrome\\chrome.exe", 0.2, 1, 8), (21, "C:\\Chrome\\chrome.exe", 0.2, 1, 20), (22, "C:\\big\\game.exe", 3, 1, 8),
            (23, "C:\\small\\tray.exe", 0.1, 1, 8), (24, "C:\\Windows\\System32\\big.exe", 2, 1, 8),
            (25, "C:\\svc\\service.exe", 2, 0, 8), (26, "C:\\other\\user.exe", 2, 2, 8), (27, "hidden.exe", 2, 1, 8),
            (28, "C:\\Apps\\WindowsTerminal.exe", 1, 1, 8), (29, "C:\\Program Files\\NVIDIA Corporation\\x.exe", 1, 1, 8)),
            [("game", 1), ("chrome", 2)])

    def test_unclear_answers_close_nothing(self):
        for answer in ("", "n", "no", "y", "yes", "0", "4", "1 x", "-1", "1 9", "chrome"):
            self.assertEqual(programs.picked(answer, 3), [], answer)
        self.assertEqual(programs.picked("3, 1 1", 3), [0, 2])
        self.assertEqual(programs.picked(" ALL ", 3), [0, 1, 2])

    @unittest.skipUnless(os.name == "nt", "Windows")
    def test_closes_that_program_only(self):
        kids = [subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"]) for _ in range(2)]
        try:
            path = programs.path_of(kids[0].pid)
            self.assertTrue(programs.close({"path": "C:\\not\\it.exe", "pids": [kids[0].pid]}))   # that number is another program now
            self.assertIsNone(kids[0].poll())
            self.assertTrue(programs.close({"path": path, "pids": [kids[0].pid]}))
            self.assertIsNotNone(kids[0].wait(5))
            self.assertIsNone(kids[1].poll())
        finally:
            for kid in kids:
                kid.kill()
                kid.wait()

    def test_asked_only_when_memory_is_short(self):
        self.assertFalse(planner.make_plan(FACTS["qwen3.6"], pc(8, total=16))["short"])
        self.assertTrue(planner.make_plan(FACTS["qwen3.6"], pc(1.0))["short"])


class Download(unittest.TestCase):
    """Against a server on this PC that drops the connection, ignores ranges, or sends wrong bytes."""
    BODY = os.urandom(3_500_000)

    def setUp(self):
        test = self
        self.drops, self.ranges, self.body = 0, True, self.BODY

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/missing":
                    return self.send_error(404)
                m = re.fullmatch(r"bytes=(\d+)-", self.headers.get("Range") or "")
                start = int(m[1]) if m and test.ranges else 0
                data = test.body[start:]
                self.send_response(206 if m and test.ranges else 200)
                self.send_header("Content-Length", str(len(data)))
                if m and test.ranges:
                    self.send_header("Content-Range", f"bytes {start}-{len(test.body) - 1}/{len(test.body)}")
                self.end_headers()
                if test.drops:
                    test.drops -= 1
                    data = data[:1_200_000]
                self.wfile.write(data)
                self.close_connection = True

            def log_message(self, *a):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.tmp = tempfile.TemporaryDirectory()
        self.dest = os.path.join(self.tmp.name, "sub", "m.gguf")

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.tmp.cleanup()

    def get(self, path="/m", **kw):
        return hf_download.download(f"http://127.0.0.1:{self.server.server_port}{path}", self.dest, len(self.BODY),
                                    hashlib.sha256(self.BODY).hexdigest(), backoff=(0,), **kw)

    def whole(self):
        self.assertEqual(Path(self.dest).read_bytes(), self.BODY)
        self.assertFalse(os.path.exists(self.dest + ".part"))

    def test_plain_then_present(self):
        self.assertEqual(self.get(), "downloaded")
        self.whole()
        self.assertEqual(self.get(), "present")

    def test_dropped_connections(self):
        self.drops = 2
        self.get()
        self.whole()

    def test_resume_from_part(self):
        os.makedirs(os.path.dirname(self.dest))
        Path(self.dest + ".part").write_bytes(self.BODY[:2_000_000])
        seen = []
        self.get(progress=lambda done, size, fresh: seen.append(fresh))
        self.whole()
        self.assertEqual(seen[-1], len(self.BODY) - 2_000_000)

    def test_server_without_ranges(self):
        os.makedirs(os.path.dirname(self.dest))
        Path(self.dest + ".part").write_bytes(b"x" * 1000)
        self.ranges = False
        self.get()
        self.whole()

    def test_wrong_bytes_are_not_kept(self):
        self.body = bytes(len(self.BODY))
        with self.assertRaises(hf_download.DownloadError):
            self.get()
        self.assertFalse(os.path.exists(self.dest) or os.path.exists(self.dest + ".part"))

    def test_missing_file(self):
        with self.assertRaises(hf_download.DownloadError):
            self.get("/missing")


def write_gguf(path, meta, tensors):
    """A small GGUF: meta values are str or int, tensors {name: (dims, F32 bytes)}."""
    text = lambda t: struct.pack("<Q", len(t.encode())) + t.encode()
    head = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(meta))
    for key, value in meta.items():
        head += text(key) + (struct.pack("<I", 8) + text(value) if isinstance(value, str) else struct.pack("<II", 4, value))
    data = b""
    for name, (dims, raw) in tensors.items():
        head += text(name) + struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, 0, len(data))
        data += raw + bytes(-len(raw) % 32)
    path.write_bytes(head + bytes(-len(head) % 32) + data)


class Chat(unittest.TestCase):
    """Against a server on this PC that answers like the engine's."""
    def setUp(self):
        test = self
        self.seen, self.fail, self.events, self.end = [], None, None, b"data: [DONE]\n\n"

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.answer(200, b'{"data": [{"id": "tiny"}]}')

            def do_POST(self):
                test.seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                if test.fail:
                    return self.answer(400, json.dumps({"error": {"message": test.fail}}).encode())
                events = test.events if test.events is not None else [{"choices": [{"delta": {"reasoning_content": "hmm"}}]}, {"choices": [{"delta": {"content": "caf"}}]},
                          {"choices": [{"delta": {"content": "\u00e9"}}]}, {"choices": [], "usage": {"completion_tokens": 3}}]
                self.answer(200, b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events) + test.end)

            def answer(self, code, body):
                self.send_response(code)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_port
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def type(self, *lines):
        out, real = io.StringIO(), sys.stdin
        sys.stdin = io.StringIO("".join(line + "\n" for line in lines))
        try:
            with contextlib.redirect_stdout(out):
                chat.talk_to(self.port, "tiny")
        finally:
            sys.stdin = real
        return out.getvalue()

    def test_conversation_is_kept_and_cleared(self):
        out = self.type("one", "two", "/new", "three", "/exit", "never sent")
        self.assertIn("(thinking) hmm\n\ncaf\u00e9", out)
        self.assertEqual([[m["content"] for m in r["messages"]] for r in self.seen],
                         [["one"], ["one", "caf\u00e9", "two"], ["three"]])

    def test_several_lines_and_paths(self):
        self.type('"""def f():', "    return 1", '"""', "/home/me/x.py is what?", "/oops")
        self.assertEqual([r["messages"][-1]["content"] for r in self.seen], ["def f():\n    return 1", "/home/me/x.py is what?"])

    def test_refused_message_is_dropped(self):
        self.fail = "prompt too long"
        self.assertIn("No reply: prompt too long", self.type("one"))
        self.type("two")
        self.assertEqual(len(self.seen[-1]["messages"]), 1)

    def test_engine_that_dies_is_not_an_empty_answer(self):
        started = {"choices": [{"delta": {"role": "assistant", "content": ""}}]}
        self.end = b""
        self.events = [started]                                         # the connection just closes
        self.assertIn("No reply: the engine stopped in the middle", self.type("one"))
        self.events = [started, {"error": {"message": "engine gone"}}]    # the server says why
        self.assertIn("No reply: engine gone", self.type("one"))

    def test_silent_model_is_said(self):
        self.events = [{"choices": [{"delta": {"content": ""}, "finish_reason": "stop"}]}]
        self.assertIn("without saying anything", self.type("one"))

    def test_reason_from_the_log(self):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "engine.log"
            log.write_text("Error: OOM allocating slot weights\n", encoding="utf-8")
            self.assertIn("ran out of memory", cli.why_it_stopped(log))
            self.assertEqual(cli.why_it_stopped(log, log.stat().st_size), "")
            self.assertEqual(cli.why_it_stopped(Path(folder) / "none"), "")

    def test_nothing_running(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.assertIsNone(chat.running_model(s.getsockname()[1], timeout=1))


class SplitModel(unittest.TestCase):
    """A model in three parts is the same model as in one file."""
    META = {"general.architecture": "qwen3moe", "general.name": "Tiny", "qwen3moe.block_count": 2,
            "qwen3moe.expert_count": 4, "qwen3moe.expert_used_count": 2}

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        os.environ["SPARECORE_ENGINE_HOME"] = str(Path(self.tmp.name) / "home")
        self.folder = Path(self.tmp.name).resolve() / "my models"
        self.folder.mkdir()
        tensors = {"token_embd.weight": ((8, 16), os.urandom(512)), "output.weight": ((8, 16), os.urandom(512))}
        for layer in range(2):
            for kind in ("gate", "up", "down"):
                tensors[f"blk.{layer}.ffn_{kind}_exps.weight"] = ((8, 8, 4), os.urandom(1024))
        self.whole = self.folder / "Tiny.gguf"
        write_gguf(self.whole, self.META, tensors)
        names = list(tensors)
        self.parts = [self.folder / f"Tiny-Q4-{i:05d}-of-00003.gguf" for i in (1, 2, 3)]
        for i, part in enumerate(self.parts):
            meta = {**(self.META if i == 0 else {}), "split.no": i, "split.count": 3}
            write_gguf(part, meta, {n: tensors[n] for n in names[i::3]})

    def tearDown(self):
        del os.environ["SPARECORE_ENGINE_HOME"]
        self.tmp.cleanup()

    def test_any_part_names_the_whole_model(self):
        for part in self.parts:
            self.assertEqual(cli.parts_of(part), self.parts)
            self.assertEqual(cli.read_facts(part), cli.read_facts(self.whole))
        self.assertEqual(cli.parts_of(self.whole), [self.whole])
        self.assertEqual(cli.total_size(self.parts[1]), sum(p.stat().st_size for p in self.parts))

    def test_added_once_from_the_first_part(self):
        made = []

        def prepare(source, folder, facts, extra, link=False):
            made.append(source)
            cli.write_json(folder / "gguf.json", {"gguf": str(source), "size": cli.total_size(source)})
            cli.write_json(folder / cli.MARK, {"facts": facts, **extra})
        real, cli.prepare = cli.prepare, prepare
        try:
            folders = {cli.add_file(part, yes=True) for part in (self.parts[2], self.parts[0], self.parts[1])}
        finally:
            cli.prepare = real
        self.assertEqual(made, [self.parts[0]])
        self.assertEqual([f.name for f in folders], ["tiny-q4"])
        self.assertEqual(cli.model_file(folders.pop()), self.parts[0])

    def test_missing_part_is_named(self):
        self.parts[1].unlink()
        with self.assertRaisesRegex(cli.Stop, "Tiny-Q4-00002-of-00003.gguf"):
            cli.add_file(self.parts[0], yes=True)

    def test_renamed_part_is_not_taken_for_a_model(self):
        lone = self.parts[0].rename(self.folder / "lone.gguf")
        with self.assertRaisesRegex(cli.Stop, "one of 3 parts"):
            cli.add_file(lone, yes=True)

    def fake_prepare(self):
        made = []

        def prepare(source, folder, facts, extra, link=False):
            made.append((source, link))
            folder.mkdir(parents=True, exist_ok=True)
            cli.write_json(folder / "gguf.json", {"gguf": str(source), "size": cli.total_size(source)})
            cli.write_json(folder / cli.MARK, {"facts": facts, "mode": "link" if link else "copy", **extra})
        real, cli.prepare = cli.prepare, prepare
        self.addCleanup(setattr, cli, "prepare", real)
        return made

    def test_prepared_once(self):
        """The same file moved elsewhere, or the prepared copy itself, is not prepared again; a linked file that moved
        is linked again (no copy)."""
        made = self.fake_prepare()
        first = cli.add_file(self.whole, yes=True)
        moved = self.folder / "elsewhere"
        moved.mkdir()
        again = self.whole.rename(moved / self.whole.name)
        self.assertEqual(cli.add_file(again, yes=True), first)
        packed = first / "model.colibri.gguf"
        shutil.copy(again, packed)
        self.assertEqual(cli.add_file(packed, yes=True), first)   # the copy in our folder
        self.assertEqual(len(made), 1)
        made.clear()
        other = self.folder / "Linked.gguf"
        shutil.copy(again, other)
        linked = cli.add_file(other, yes=True, link=True)
        self.assertEqual(cli.add_file(other, yes=True, link=True), linked)   # in place: nothing to do
        moved_link = other.rename(moved / other.name)
        self.assertEqual(cli.add_file(moved_link, yes=True, link=True), linked)
        self.assertEqual([link for _, link in made], [True, True])           # linked again where it is now
        self.assertEqual(cli.model_file(linked), moved_link)

    def test_packed_file_runs_in_place(self):
        made = self.fake_prepare()
        packed = self.folder / "copied.gguf"
        write_gguf(packed, {**self.META, "colibri.layout": cli.PACKED_LAYOUT},
                   {"token_embd.weight": ((8, 16), os.urandom(512)),
                    **{f"blk.{l}.ffn_{k}_exps.weight": ((8, 8, 4), os.urandom(1024)) for l in range(2)
                       for k in ("gate", "up", "down")}})
        cli.add_file(packed, yes=True)
        self.assertEqual(made, [(packed, True)])

    def test_impossible_numbers(self):
        for name in ("X-00000-of-00000.gguf", "X-00004-of-00003.gguf"):
            with self.assertRaises(cli.Stop):
                cli.parts_of(self.folder / name)


class Cli(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        os.environ["SPARECORE_ENGINE_HOME"] = self.tmp.name

    def tearDown(self):
        del os.environ["SPARECORE_ENGINE_HOME"]
        self.tmp.cleanup()

    def test_catalog_is_whole(self):
        for m in cli.catalog():
            self.assertRegex(m["sha256"], r"^[0-9a-f]{64}$")
            self.assertRegex(m["revision"], r"^[0-9a-f]{40}$")
            self.assertIn(m["status"], ("verified", "experimental"))
            self.assertIn(m["facts"]["arch"], planner.ENGINE_ARCHES)
            self.assertLess(sum(m["facts"][k] for k in ("expert_bytes", "embed_bytes", "dense_bytes")), m["size"])

    def test_engine_defaults(self):
        table = cli.engine_defaults()
        self.assertEqual(table["COLI_CUDA"], "1")
        self.assertGreater(len(table), 15)

    def test_remove_stays_inside_the_models_folder(self):
        outside = Path(self.tmp.name) / "outside"
        (outside / "download").mkdir(parents=True)
        self.assertEqual(cli.main(["remove", "..\\outside", "--yes"]), 1)
        self.assertEqual(cli.main(["remove", str(outside), "--yes"]), 1)
        self.assertTrue(outside.is_dir())

    def test_no_keyboard_means_no(self):
        folder = Path(self.tmp.name) / "models" / "m" / "download"
        folder.mkdir(parents=True)
        for command in (["remove", "m"], []):
            done = subprocess.run([sys.executable, str(ROOT / "app" / "cli.py"), *command], stdin=subprocess.DEVNULL,
                                  capture_output=True, text=True, timeout=60)
            self.assertNotIn("Traceback", done.stderr)
        self.assertTrue(folder.is_dir())

    @unittest.skipUnless(os.name == "nt", "Windows")
    def test_server_ends_with_a_killed_chat(self):
        """chat is killed: the server it started, and the engine that one started, must not stay behind."""
        engine = "import time; time.sleep(60)"
        server = f"import subprocess,sys,time; p=subprocess.Popen([sys.executable,'-c',{engine!r}]); print(p.pid,flush=True); time.sleep(60)"
        parent = (f"import sys,subprocess,time; sys.path.insert(0,{str(ROOT / 'app')!r}); import cli; "
                  f"p=subprocess.Popen([sys.executable,'-c',{server!r}]); job=cli.tie_to_this_program(p); "
                  "print(p.pid if job else 'no job',flush=True); time.sleep(60)")
        with subprocess.Popen([sys.executable, "-c", parent], stdout=subprocess.PIPE, text=True) as chat_program:
            pids = {int(chat_program.stdout.readline()) for _ in range(2)}
            alive = lambda: pids & {p["pid"] for p in profiler.processes()}
            self.assertEqual(alive(), pids)
            chat_program.kill()
            for _ in range(50):
                if not alive():
                    break
                time.sleep(0.1)
            self.assertFalse(alive())

    def test_unknown_model_and_option(self):
        self.assertEqual(cli.main(["run", "nothing-like-this"]), 1)
        with self.assertRaises(SystemExit):
            cli.main(["list", "--nope"])

    def test_not_a_gguf(self):
        bad = Path(self.tmp.name) / "bad.gguf"
        bad.write_bytes(b"hello")
        self.assertEqual(cli.main(["run", str(bad)]), 1)


class Updates(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        os.environ["SPARECORE_ENGINE_HOME"] = self.tmp.name
        self.addCleanup(os.environ.pop, "SPARECORE_ENGINE_HOME")
        self.addCleanup(self.tmp.cleanup)

    def test_version_order(self):
        self.assertGreater(cli.version_key("v0.1.10"), cli.version_key("0.1.9"))
        self.assertEqual(cli.version_key("0.2.0\n"), (0, 2, 0))
        self.assertIsNone(cli.version_key("development"))

    def test_notice_from_the_last_check(self):
        cli.write_json(Path(self.tmp.name) / "update.json", {"checked": time.time(), "newest": "99.0.0"})
        said, real = [], (cli.say, cli.install_kind)
        cli.say, cli.install_kind = said.append, lambda: "source"
        try:
            cli.update_notice()
        finally:
            cli.say, cli.install_kind = real
        self.assertTrue(said and "99.0.0 is out" in said[0] and "sparecore update" in said[0], said)

    def test_a_checkout_is_not_updated(self):
        real, cli.install_kind = cli.install_kind, lambda: None
        try:
            with self.assertRaisesRegex(cli.Stop, "git pull"):
                cli.update(SimpleNamespace())
        finally:
            cli.install_kind = real


class MetalFallback(unittest.TestCase):
    """An engine that does not start on the Mac's GPU is started again on the processor, with one line saying so."""

    def test_falls_back_to_the_processor(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        os.environ["SPARECORE_ENGINE_HOME"] = tmp.name
        self.addCleanup(os.environ.pop, "SPARECORE_ENGINE_HOME")
        commands, said, talked = [], [], []

        class Engine:
            def __init__(self, command, **kw):
                commands.append(command)
                self.failed = "--cpu" not in command   # the GPU's start fails, the processor's works
                self._handle = 0

            def poll(self):
                return 1 if self.failed else None

        def running(port, timeout=None):
            return "tiny" if commands and "--cpu" in commands[-1] else None
        patches = {(cli, "plan_start"): lambda args: (Path(tmp.name) / "tiny", "Tiny", None, {"gpu": True}),
                   (cli, "backends"): lambda: ("metal",), (cli, "say"): said.append,
                   (cli, "stop_server"): lambda server: None, (cli, "tie_to_this_program"): lambda server: None,
                   (cli.subprocess, "Popen"): Engine, (chat, "running_model"): running,
                   (chat, "talk_to"): lambda port, model, why=None: talked.append(why()), (cli.time, "sleep"): lambda s: None}
        for (owner, name), value in patches.items():
            self.addCleanup(setattr, owner, name, getattr(owner, name))
            setattr(owner, name, value)
        args = SimpleNamespace(model="tiny", port=8080, ctx=None, cpu=False, igpu=False, force=False, rest=[],
                               dry_run=False, yes=False, link=False)
        cli.chat_command(args)
        self.assertEqual(["--cpu" in c for c in commands], [False, True])
        self.assertTrue(any("did not start on the Mac's GPU" in line for line in said), said)
        self.assertEqual(talked, [""])   # on the processor now: no GPU hint after a failed reply


class Cleanup(unittest.TestCase):
    """macOS and Linux: what sparecore cleanup may offer, and closing one program."""
    GB = 1_000_000_000

    def test_what_is_offered(self):
        me, uid = 50, 501
        procs = [
            {"pid": 1, "parent": 0, "uid": 0, "name": "launchd", "path": "/sbin/launchd", "ram": 9 * self.GB},
            {"pid": 10, "parent": 1, "uid": uid, "name": "Terminal", "path": "/System/Applications/Utilities/Terminal.app/Contents/MacOS/Terminal", "ram": self.GB},
            {"pid": 11, "parent": 10, "uid": uid, "name": "zsh", "path": "/bin/zsh", "ram": self.GB},
            {"pid": me, "parent": 11, "uid": uid, "name": "python3", "path": "/opt/homebrew/bin/python3", "ram": self.GB},
            {"pid": 20, "parent": 1, "uid": uid, "name": "Google Chrome", "path": "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "ram": self.GB},
            {"pid": 21, "parent": 20, "uid": uid, "name": "Google Chrome Helper", "path": "/Applications/Google Chrome.app/Contents/Frameworks/x/Helpers/Google Chrome Helper.app/Contents/MacOS/Google Chrome Helper", "ram": 2 * self.GB},
            {"pid": 30, "parent": 1, "uid": uid, "name": "WindowServer", "path": "/System/Library/PrivateFrameworks/SkyLight.framework/Resources/WindowServer", "ram": 3 * self.GB},
            {"pid": 40, "parent": 1, "uid": uid, "name": "llama-server", "path": "/Users/a/llama.cpp/build/bin/llama-server", "ram": 5 * self.GB},
            {"pid": 41, "parent": 1, "uid": 502, "name": "other", "path": "/Users/b/other", "ram": 5 * self.GB},
            {"pid": 42, "parent": 1, "uid": uid, "name": "tiny", "path": "/Users/a/tiny", "ram": 1000},
        ]
        found = programs.closable_posix(procs, me, uid)
        self.assertEqual([(g["name"], round(g["ram"] / self.GB)) for g in found], [("llama-server", 5), ("Google Chrome", 3)])
        self.assertTrue(found[1]["app"])   # quit as Cmd+Q does

    @unittest.skipIf(os.name == "nt", "macOS and Linux")
    def test_close_asks_politely(self):
        kid = subprocess.Popen(["sleep", "60"])
        path = os.path.realpath(shutil.which("sleep"))
        try:
            self.assertTrue(programs.close({"name": "sleep", "path": path if sys.platform != "darwin" else "", "pids": [kid.pid]}))
        finally:
            if kid.poll() is None:
                kid.kill()
            kid.wait()


if __name__ == "__main__":
    unittest.main()
