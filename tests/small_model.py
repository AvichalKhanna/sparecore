"""An engine build against known answers, on three small random models it writes itself (a few MB, no download).

    python tests/small_model.py ENGINE [NAME=VALUE ...] [--want TEXT ...] [--rel 1e-3]

First the processor alone, in the engine's exact mode, against the logits kept in tests/data: the same on every
processor and system. Then, when NAME=VALUE settings are given (COLI_VULKAN=1), the engine with those against the same
logits; --want TEXT must be in its log, which tells that the graphics card did the work. The models have the shape of
Qwen3.6 and the block formats of a Q4_K_M file ("q4") and of a UD-Q2_K_XL file ("xl"); in the third one ("scale") each
expert has a factor of its own, which a card gets folded into 8-bit weights: its limit is that rounding, magnified by
random weights. Python's standard library only.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import test_metal_graph as fixture

HERE = Path(__file__).resolve().parent
PROCESSOR = ("COLI_CUDA=0", "COLI_VULKAN=0", "COLI_METAL=0", "GQ_EXACT=1")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("engine"), ap.add_argument("env", nargs="*")
    ap.add_argument("--want", action="append", default=[])
    ap.add_argument("--show", default="")
    ap.add_argument("--rel", default="1e-3")
    ap.add_argument("--timeout", default="100")
    ap.add_argument("--write", action="store_true", help="write tests/data anew from this engine's exact mode")
    a = ap.parse_intermixed_args()
    failed = 0
    with tempfile.TemporaryDirectory(prefix="sparecore-small-") as tmp:
        ids = [3 + 7 * i % 120 for i in range(32)]
        ref = Path(tmp) / "ref.json"
        ref.write_text(json.dumps({"V": fixture.VOCAB, "prompt_ids": ids[:20], "full_ids": ids, "tf_pred": ids}))
        for name, types, scales, rel in (("q4", fixture.G_KM, {}, a.rel), ("xl", fixture.G_XL, {}, a.rel),
                                         ("scale", fixture.G_KM, fixture.G_SCALES, "0.15")):
            folder = Path(tmp) / name
            folder.mkdir()
            fixture.write_gguf_fixture(str(folder), types, scales=scales)
            model, logits = folder / "model.gguf", HERE / "data" / f"small_{name}.f32"
            if a.write:
                logits.parent.mkdir(exist_ok=True)
                env = dict(os.environ, TF="1", DUMP=str(logits), SNAP=str(model), **dict(e.split("=") for e in PROCESSOR))
                subprocess.run([os.path.abspath(a.engine), "8", "8", str(ref)], env=env, capture_output=True, timeout=100)
                print(f"{logits}: {logits.stat().st_size} bytes")
            for what, env, more in [("processor", PROCESSOR, [])] + (
                    [("  ".join(a.env), a.env, [x for w in a.want for x in ("--want", w)])] if a.env else []):
                print(f"{name:5} {what}: ", end="", flush=True)
                failed += subprocess.run([sys.executable, str(HERE / "oracle.py"), a.engine, str(model), str(ref), str(logits),
                                          *env, "--rel", a.rel if what == "processor" else rel,
                                          "--other", "2" if name == "scale" and what != "processor" else "0", *(["--show", a.show] if a.show else []), "--timeout", a.timeout, *more]).returncode != 0
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
