"""Check an engine build against the reference logits of a tiny model.

    python tests/oracle.py ENGINE MODEL.gguf REF.json REF.f32 [--rel 1e-3] [--want TEXT ...] [NAME=VALUE ...]

Feeds the reference's tokens through ENGINE (teacher forcing) and compares every row of logits with REF.f32 (raw
float32, one row of V a token). NAME=VALUE sets the engine's environment (COLI_VULKAN=1). --want TEXT must appear in the
engine's own log: it is how a test knows that the graphics card did the work and not the processor in its place.
Exit 1 on a crash, a difference above --rel (relative to the row's spread), another first choice, or a missing --want.
Python's standard library only, so it runs on a bare Linux or macOS machine.
"""
import argparse
import array
import json
import os
import subprocess
import sys
import tempfile
import time


def rows(path, width):
    data = array.array("f")
    with open(path, "rb") as f:
        data.frombytes(f.read())
    if not data or len(data) % width:
        raise SystemExit(f"{path}: {len(data)} values are not rows of {width}")
    return [data[i:i + width] for i in range(0, len(data), width)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("engine"), ap.add_argument("model"), ap.add_argument("ref"), ap.add_argument("logits")
    ap.add_argument("env", nargs="*")
    ap.add_argument("--rel", type=float, default=1e-3)
    ap.add_argument("--other", type=int, default=0, help="first choices that may differ")
    ap.add_argument("--want", action="append", default=[])
    ap.add_argument("--cap", default="8")
    ap.add_argument("--timeout", type=int, default=100)
    ap.add_argument("--show", default="", help="print the log's lines that hold this text")
    a = ap.parse_intermixed_args()
    width = json.load(open(a.ref))["V"]
    fd, dump = tempfile.mkstemp(suffix=".f32")
    os.close(fd)
    env = dict(os.environ, TF="1", DUMP=dump, SNAP=a.model, **dict(e.split("=", 1) for e in a.env))
    t0 = time.time()
    try:
        r = subprocess.run([os.path.abspath(a.engine), a.cap, "8", a.ref], env=env, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, timeout=a.timeout)
        log = r.stdout.decode("utf-8", "replace")
        took = time.time() - t0
        if a.show:
            print("\n".join("    " + s[:220] for s in log.splitlines() if a.show in s))
        if not os.path.getsize(dump):
            print(log[-3000:])
            print(f"FAIL: exit {r.returncode}, no logits written")
            return 1
        ref, got = rows(a.logits, width), rows(dump, width)
    except subprocess.TimeoutExpired as late:
        print((late.stdout or b"").decode("utf-8", "replace")[-2000:])
        print(f"FAIL: still running after {a.timeout} s")
        return 1
    finally:
        os.unlink(dump)
    if len(ref) != len(got):
        print(f"FAIL: {len(got)} rows, the reference has {len(ref)}")
        return 1
    worst, other = 0.0, 0
    for x, y in zip(ref, got):
        d = max(abs(p - q) for p, q in zip(x, y))
        if d != d or any(q != q for q in y):
            print("FAIL: NaN in the logits")
            return 1
        worst = max(worst, d / (max(x) - min(x)))
        other += x.index(max(x)) != y.index(max(y))
    missing = [w for w in a.want if w not in log]
    ok = worst <= a.rel and other <= a.other and not missing
    for w in missing:
        print(f"    not in the engine's log: {w}")
    if missing:
        print(log[-2500:])
    print(f"{'PASS' if ok else 'FAIL'}: {len(got)} rows, worst relative difference {worst:.1e} (limit {a.rel:.0e}), "
          f"{other} other first choices, exit {r.returncode}, {took:.1f} s")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
