"""Builds the zip that install.ps1 downloads, from an explicit list of files. Nothing is uploaded.

  set ARCH=x86-64-v3 & set OUT=%CD%\\dist\\bin & build.bat
  cd exec-core && cargo build --release && cd ..
  python tools/make_release.py --python python-3.14.11-embed-amd64.zip [--bin dist/bin] [--cuda build]

--bin holds qwen36.exe, --cuda holds coli_cuda.dll and the CUDA runtime (default: --bin).
"""
import argparse
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
NAME = "sparecore-engine-windows-x64.zip"
# python.org's embeddable package; its python.exe carries the Python Software Foundation's signature
PYTHON_SHA256 = "52b9775fe08eb7344068fb2ea161482cd78fdccbbe921603271cd60aaaec5964"

FILES = """
sparecore.cmd uninstall.ps1 README.md LICENSE NOTICE THIRD_PARTY_NOTICES.md VERSION
app/cli.py app/chat.py app/harness.py app/ui.py app/commands.py app/meter.py app/preview.py app/agent_tools.py app/subagents.py
app/assets.py app/profiler.py app/planner.py app/programs.py app/vulkan_devices.py app/hf_download.py app/catalog.json
server/openai_server.py server/family_registry.py server/resource_plan.py server/compaction.py server/power.py
server/audio_dmel.py server/image_engine.py server/v4_dsml.py server/v41_dsml.py
server/tools/gguf_import.py server/tools/gguf_reader.py
""".split()
CUDA_SOURCES = ("*.cu", "*.cuh", "backend_cuda*.h", "cuda_chain.h")


def newest(patterns):
    return max(f.stat().st_mtime for p in patterns for f in (ROOT / "src").glob(p))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--python", type=Path, required=True)
    ap.add_argument("--bin", type=Path, default=ROOT / "dist" / "bin")
    ap.add_argument("--cuda", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "dist")
    ap.add_argument("--tools", type=Path, default=ROOT / "exec-core" / "target" / "release" / "exec-core.exe",
                    help="the harness tools (exec-core.exe), built with cargo build --release in exec-core")
    args = ap.parse_args()
    cuda = args.cuda or args.bin
    engine, dll, runtime = args.bin / "qwen36.exe", cuda / "coli_cuda.dll", sorted(cuda.glob("cudart64_*.dll"))
    if len(runtime) != 1:
        sys.exit(f"{cuda}: expected one cudart64_*.dll, found {len(runtime)}")
    if engine.stat().st_mtime < newest(("*.c", "*.h")):
        sys.exit(f"{engine} is older than the sources: run build.bat engine")
    if dll.stat().st_mtime < newest(CUDA_SOURCES):
        sys.exit(f"{dll} is older than its sources: run build.bat cuda")
    if not args.tools.is_file():
        sys.exit(f"{args.tools} is missing: run cargo build --release in exec-core (sparecore harness needs it)")
    if args.tools.stat().st_mtime < max(f.stat().st_mtime for f in (ROOT / "exec-core" / "src").glob("*.rs")):
        sys.exit(f"{args.tools} is older than its sources: run cargo build --release in exec-core")
    if hashlib.sha256(args.python.read_bytes()).hexdigest() != PYTHON_SHA256:
        sys.exit(f"{args.python} is not the Python this release was tested with")

    stage = args.out / "stage"
    if stage.exists():
        shutil.rmtree(stage)
    for name in FILES:
        (stage / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, stage / name)
    # the slide writer (the create tool's pptx): exec-core finds js/ beside build/; PptxGenJS as npm installed it
    js = ROOT / "exec-core" / "js"
    if not (js / "node_modules" / "pptxgenjs").is_dir():
        sys.exit(f"{js}: PptxGenJS is missing: run npm install --omit=dev there (slides need it)")
    shutil.copytree(js, stage / "js", ignore=shutil.ignore_patterns("@types", "undici-types"))
    (stage / "build").mkdir()
    for f in (engine, dll, runtime[0], args.tools):
        shutil.copy2(f, stage / "build" / f.name)
    extra = [args.bin / "backends"] if (args.bin / "backends").is_file() else []
    if extra and "vulkan" in extra[0].read_text(encoding="utf-8").split():
        extra += sorted((args.bin / "shaders").glob("*.spv"))
    for f in extra:   # what the engine was built with, and Vulkan's shaders
        (stage / "build" / f.relative_to(args.bin)).parent.mkdir(exist_ok=True)
        shutil.copy2(f, stage / "build" / f.relative_to(args.bin))
    import cli   # the engine's settings, which the launcher reads from the source in a checkout
    (stage / "app" / "defaults.json").write_text(json.dumps(cli.engine_defaults(), indent=1), encoding="utf-8")
    with zipfile.ZipFile(args.python) as z:
        z.extractall(stage / "python")

    args.out.mkdir(exist_ok=True)
    target = args.out / NAME
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in sorted(p for p in stage.rglob("*") if p.is_file()):
            z.write(f, f.relative_to(stage).as_posix())
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    target.with_name(NAME + ".sha256").write_text(f"{digest}  {NAME}\n", encoding="ascii", newline="\n")
    size = sum(f.stat().st_size for f in stage.rglob("*") if f.is_file())
    print(f"{target}  {target.stat().st_size / 1e6:.1f} MB, {size / 1e6:.1f} MB installed\nsha256 {digest}")


if __name__ == "__main__":
    main()
