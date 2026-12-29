"""Start SpareCore engine: one OpenAI-compatible endpoint on this PC.

  python start.py MODEL_FOLDER [--port 8080] [--ctx TOKENS]

MODEL_FOLDER is a folder made by server/tools/gguf_import.py. Any other option goes to
server/openai_server.py as it is (--api-key, --model-id, ...). Ctrl+C stops the server and the engine.
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="the packed model folder")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--ctx", type=int, help="context length in tokens (default: chosen from RAM_GB)")
    args, rest = ap.parse_known_args()
    engine = ROOT / "build" / ("qwen36.exe" if os.name == "nt" else "qwen36")
    if not engine.is_file():
        sys.exit(f"{engine} is missing: run {'build.bat' if os.name == 'nt' else 'make'} first")
    try:
        packed = json.loads((Path(args.model) / "gguf.json").read_text(encoding="utf-8")).get("mode") == "copy"
    except (OSError, ValueError):
        sys.exit(f"{args.model} is not a model folder made by server/tools/gguf_import.py")
    if not packed:
        print("note: this model is not packed (--mode copy), so expert reads will be slower", file=sys.stderr)
    # the engine's own defaults, given to the server too: it reads some of them when it plans the context
    table = (ROOT / "src" / "sparecore_defaults.h").read_text(encoding="utf-8")
    for name, value in re.findall(r'^\s*\{"(\w+)", "([^"]*)"\}', table, re.M):
        os.environ.setdefault(name, value)
    if args.ctx:
        os.environ["Q36_MAXT"] = str(args.ctx)
    sys.path.insert(0, str(ROOT / "server"))
    # --cap 0: the engine sizes its expert cache itself, from RAM_GB. Without it the server would plan a size of its own.
    sys.argv = ["openai_server.py", "--model", args.model, "--engine", str(engine), "--host", "127.0.0.1",
                "--port", str(args.port), "--cap", "0", *rest]
    import openai_server
    openai_server.main()


if __name__ == "__main__":
    main()
