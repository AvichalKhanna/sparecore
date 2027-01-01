"""sparecore: run big mixture-of-experts models on this PC.

  sparecore                    this list of commands
  sparecore chat [NAME]        talk to a model in this window; starts it if it is not running
  sparecore harness [NAME]     (experimental) a coding agent in this window: files, shell, web, memory
  sparecore list               the models it can download, and which fit this PC
  sparecore run NAME           download (it asks first), prepare and start a model
  sparecore run FILE.gguf      the same with a GGUF file you already have (any part of a split one)
  sparecore status             memory, GPU and disk now, and the programs using the most RAM
  sparecore remove NAME        delete a downloaded model
  sparecore models [FOLDER]    show or change the folder models are kept in
  sparecore update             install the newest version over this one (models and settings stay)
  sparecore cleanup            close programs that use a lot of RAM: you pick which, nothing closes without asking
  sparecore bench [MODEL]      the writing speed of the engine's kernel choices, one after the other
"""
import argparse
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
for _folder in (ROOT / "server" / "tools", ROOT / "server", ROOT / "app"):
    sys.path.insert(0, str(_folder))

import chat         # noqa: E402
import hf_download  # noqa: E402
import planner      # noqa: E402
import profiler
import programs     # noqa: E402

GB = profiler.GB
MARK = "sparecore.json"   # written into every model folder this program makes, last
ENGINE_NAME = "qwen36.exe" if os.name == "nt" else "qwen36"
BUILD = "build.bat" if os.name == "nt" else "make"


class Stop(Exception):
    """A message for the user; the program ends with it."""


# ------------------------------------------------------------------ small things
def say(text=""):
    print(text, flush=True)


def ask(question, yes=False):
    if yes:
        return True
    if not sys.stdin or not sys.stdin.isatty():
        raise Stop(f"{question} Run it again with --yes to agree.")
    try:
        return input(f"{question} [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:   # Windows calls its null device a terminal
        raise Stop("\nNo answer, so nothing was done. Run it again with --yes to agree.") from None


def gb(n):
    return f"{n / GB:.1f} GB"


def version():
    try:
        return (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    except OSError:
        return "development"


def home():
    base = os.environ.get("SPARECORE_ENGINE_HOME")
    if base:
        return Path(base)
    return Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".local" / "share") / "SpareCore Engine"


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def config():
    return read_json(home() / "config.json", {}) or {}


def set_config(**values):
    write_json(home() / "config.json", {**config(), **values})


def models_dir():
    return Path(config().get("models") or home() / "models")


def engine_path():
    return Path(os.environ.get("SPARECORE_ENGINE_EXE") or ROOT / "build" / ENGINE_NAME)


def backends():
    """What the engine was built with, from the file its build leaves beside it: "cuda", "vulkan", "metal"."""
    try:
        return tuple(engine_path().with_name("backends").read_text(encoding="utf-8").split())
    except OSError:
        return ("cuda",)   # the Windows build


def engine_defaults():
    """The engine's own table of settings: from its source, or the copy the release has instead."""
    source = ROOT / "src" / "sparecore_defaults.h"
    if source.is_file():
        return dict(re.findall(r'^\s*\{"(\w+)", "([^"]*)"\}', source.read_text(encoding="utf-8"), re.M))
    return read_json(ROOT / "app" / "defaults.json", {})


# ------------------------------------------------------------------ models
def catalog():
    return json.loads((ROOT / "app" / "catalog.json").read_text(encoding="utf-8"))["models"]


def installed():
    """{id: the folder's sparecore.json, with 'folder'}"""
    found = {}
    for mark in sorted(models_dir().glob(f"*/{MARK}")):
        info = read_json(mark)
        if info and (mark.parent / "gguf.json").is_file():
            found[mark.parent.name] = {**info, "folder": mark.parent}
    return found


def disk_needed(size, facts):
    """Bytes a download needs at its peak: a mixture-of-experts file is rewritten next to itself."""
    return int(size * (2.02 if facts["experts"] else 1.02))


def choose_models_dir(need, yes):
    """The models folder, asked for once when the default drive is too full."""
    here = models_dir()
    if profiler.disk_free(here) >= need:
        return here
    others = [(root, free) for root, free in profiler.drives() if free >= need]
    if not others:
        raise Stop(f"This needs {gb(need)} of free disk space while it prepares the model, and no drive has it "
                   f"({', '.join(f'{r} {gb(f)}' for r, f in profiler.drives())}).")
    new = Path(others[0][0]) / "SpareCore Models"
    say(f"{here} is on a drive with {gb(profiler.disk_free(here))} free; this needs {gb(need)}.")
    if not ask(f"Keep models in {new} instead ({gb(others[0][1])} free)?", yes):
        raise Stop("Choose a folder with: sparecore models FOLDER")
    set_config(models=str(new))
    return new


def progress_line():
    start, last = time.monotonic(), [0.0]

    def show(done, size, fresh):
        now = time.monotonic()
        if now - last[0] < 0.5 and done < size:
            return
        last[0] = now
        rate = fresh / max(now - start, 0.1)
        left = f", {(size - done) / rate / 60:.0f} min left" if rate > 1000 and done < size else ""
        print(f"\r  {gb(done)} of {gb(size)} ({100 * done / size:.0f}%), {rate / 1e6:.1f} MB/s{left}      ",
              end="" if done < size else "\n", flush=True)
    return show


def prepare(source, folder, facts, extra, link=False, log=None):
    """Make the model folder the engine reads; experts are rewritten one per disk read (--mode copy). log: a file
    for its output instead of the screen (a download in the background of a chat)."""
    mode = "copy" if facts["experts"] and not link else "link"
    if log is None:
        say("Preparing the model for fast reading from the SSD..." if mode == "copy" else "Preparing the model...")
    out = open(log, "ab") if log else None
    try:
        done = subprocess.run([sys.executable, str(ROOT / "server" / "tools" / "gguf_import.py"), str(source), str(folder),
                               "--mode", mode], stdout=out, stderr=subprocess.STDOUT if out else None,
                              stdin=subprocess.DEVNULL if out else None)
    finally:
        if out:
            out.close()
    if done.returncode:
        for stale in folder.glob("*.tmp"):   # its half-written copy
            stale.unlink()
        raise Stop(f"The model could not be prepared; the reason is {'in ' + str(log) if log else 'above'}.")
    write_json(folder / MARK, {"facts": facts, "mode": mode, "version": version(), **extra})


def install_model(entry, yes, link=False):
    need = disk_needed(entry["size"], entry["facts"])
    say(f"{entry['name']}: {entry['about']}. Licence {entry['license']}, from huggingface.co/{entry['repo']}")
    if entry["status"] != "verified":
        say("This model is EXPERIMENTAL: the engine supports it, but we have not checked its output and speed.")
    root = choose_models_dir(need, yes)
    folder = root / entry["id"]
    source = folder / "download" / entry["file"]
    started = source.exists() or source.with_name(source.name + ".part").exists()
    if not started and not ask(f"Download {gb(entry['size'])} into {folder}? It needs {gb(need)} free while it is "
                               f"prepared.", yes):
        raise Stop("Nothing was downloaded.")
    hf_download.download(hf_download.file_url(entry["repo"], entry["revision"], entry["file"]), str(source),
                         entry["size"], entry["sha256"], progress=progress_line(), notify=lambda t: say(f"  {t}"))
    prepare(source, folder, entry["facts"], {"id": entry["id"], "name": entry["name"], "status": entry["status"]}, link)
    if read_json(folder / "gguf.json", {}).get("mode") == "copy":
        shutil.rmtree(folder / "download")   # our own download; the prepared copy holds the same weights
    return folder


def fetch_model(name, progress, stage):
    """A catalogue model downloaded and prepared with no questions and nothing printed: /models get in the harness
    runs this in a thread while the chat goes on. stage(text) names the step; Stop says why it could not."""
    entry = next((m for m in catalog() if m["id"] == name.lower()), None)
    if not entry:
        raise Stop(f"no model called {name} in the catalogue")
    need = disk_needed(entry["size"], entry["facts"])
    root = models_dir()
    if profiler.disk_free(root) < need:
        raise Stop(f"it needs {gb(need)} free in {root} and has {gb(profiler.disk_free(root))}; "
                   f"free some space or choose another folder with sparecore models FOLDER")
    folder = root / entry["id"]
    source = folder / "download" / entry["file"]
    hf_download.download(hf_download.file_url(entry["repo"], entry["revision"], entry["file"]), str(source),
                         entry["size"], entry["sha256"], progress=progress)
    stage("preparing")
    prepare(source, folder, entry["facts"], {"id": entry["id"], "name": entry["name"], "status": entry["status"]},
            log=home() / "download.log")
    if read_json(folder / "gguf.json", {}).get("mode") == "copy":
        shutil.rmtree(folder / "download")
    return folder


# GGUF files already on this PC: the folders other apps keep them in, searched a few levels deep with a time limit
SKIP_DIRS = {"node_modules", ".git", "windows", "program files", "program files (x86)", "$recycle.bin", "appdata",
             "library", "site-packages", "__pycache__", ".venv", "venv", "system volume information", "proc", "sys"}


def remember_model_place(path):
    """A model the user pointed at by its path: its folder is searched from now on, so it is listed in /models."""
    folder = str(Path(path).resolve().parent)
    have = config().get("model_places") or []
    if folder.lower() not in {x.lower() for x in have}:
        set_config(model_places=(have + [folder])[-20:])


def model_places():
    h = Path.home()
    places = [Path(x) for x in (config().get("model_places") or [])] + [models_dir(), h / ".lmstudio" / "models", h / ".cache" / "lm-studio" / "models",
              h / ".cache" / "huggingface" / "hub", h / "jan" / "models", h / "models", h / "Models", h / "Downloads",
              h / "Desktop", h / "Documents", h / "AI", h / "llm", h / "LLM"]
    local = os.environ.get("LOCALAPPDATA")
    if local:
        places += [Path(local) / "nomic.ai" / "GPT4All", Path(local) / "llama.cpp"]
    if os.name == "nt":   # the other drives: their top folders named like model folders
        for root, _free in profiler.drives():
            for sub in ("models", "Models", "AI", "LLM", "llm", "gguf", "SpareCore Models"):
                places.append(Path(root) / sub)
    else:
        places += [Path("/opt/models"), Path("/mnt"), Path("/Volumes")] if sys.platform == "darwin" else [Path("/opt/models")]
    seen, out = set(), []
    for p in places:
        key = str(p).lower()
        if key not in seen and p.is_dir():
            seen.add(key)
            out.append(p)
    return out


def find_local_models(limit=2.5, depth=4):
    """[(path, bytes)] GGUF model files on this PC, the first part of split ones, in under `limit` seconds."""
    stop_at, found, seen = time.monotonic() + limit, [], set()
    def walk(d, level):
        if time.monotonic() > stop_at:
            return
        try:
            entries = list(os.scandir(d))
        except OSError:
            return
        for e in entries:
            try:
                if e.is_file(follow_symlinks=True) and e.name.lower().endswith(".gguf"):
                    low = e.name.lower()
                    if "mmproj" in low or low.startswith("ggml-vocab") or ".part" in low:
                        continue
                    split = SPLIT.fullmatch(e.name)
                    if split and split[2] != "00001":
                        continue
                    size = e.stat().st_size
                    real = os.path.realpath(e.path).lower()
                    if size > 100 << 20 and real not in seen:
                        seen.add(real)
                        found.append((Path(e.path), size))
                elif level < depth and e.is_dir(follow_symlinks=False) and e.name.lower() not in SKIP_DIRS \
                        and not e.name.startswith("."):
                    walk(e.path, level + 1)
            except OSError:
                pass
    for place in model_places():
        walk(place, 0)
    return found


def best_local_model(args):
    """The model to start with: the one used last, else the biggest of this PC's models the engine runs and that
    fits now (prepared ones first: they start at once). None when there is none."""
    have, last = installed(), config().get("last")
    if last in have:
        return last, f"{last} (used last time)"
    snap = profiler.snapshot(gpu=not args.cpu, backends=backends())
    def fits(facts):
        try:
            return planner.make_plan(facts, snap, use_gpu=not args.cpu, backends=backends(), igpu=args.igpu)["ok"]
        except Exception:
            return False
    ready = [(n, i) for n, i in have.items() if fits((i.get("facts") or {}))]
    if ready:
        name, _ = max(ready, key=lambda x: (x[1].get("facts") or {}).get("params", 0) or _size(Path(x[1]["folder"])))
        return name, f"{name} (on this PC, ready)"
    t0 = time.monotonic()
    files = find_local_models()
    took = time.monotonic() - t0
    good = []
    for path, size in sorted(files, key=lambda x: -x[1]):
        try:
            facts = read_facts(path)
        except Stop:
            continue
        if facts["arch"] in planner.ENGINE_ARCHES and fits(facts):
            good.append((path, size))
            break   # biggest first: the first that runs and fits is the one
    say(f"Looked for models on this PC: {len(files)} GGUF file(s) found in {took:.1f} s.")
    if good:
        return str(good[0][0]), f"{good[0][0].name} ({gb(good[0][1])}, found in {good[0][0].parent})"
    return None, None


def profile_summary(snap):
    """The device profile in a few lines (profiler.snapshot: read on this PC, nothing sent anywhere)."""
    ram = snap["ram"]
    say(f"  Processor  {snap['cpu']['name']}")
    say(f"  RAM        {gb(ram['total'])} ({gb(ram['free'])} free now)")
    for g in snap.get("gpus") or []:
        vram = g.get("total") or 0
        say(f"  GPU        {g.get('name', 'unknown')}" + (f", {gb(vram)}" if vram else ""))
    if not snap.get("gpus"):
        say("  GPU        none the engine can use (the processor runs the model)")
    free = max([profiler.disk_free(models_dir())] + [f for _, f in profiler.drives()])
    say(f"  Disk       {gb(free)} free on the roomiest drive")


def suggest_models(args, snap, limit=3):
    """Catalog models that run on this PC now and fit the disk: the biggest that fits first (the most capable),
    then smaller ones."""
    free = max([profiler.disk_free(models_dir())] + [f for _, f in profiler.drives()])
    good = []
    for m in catalog():
        try:
            plan = planner.make_plan(m["facts"], snap, use_gpu=not args.cpu, backends=backends(), igpu=args.igpu)
        except Exception:
            continue
        if plan["ok"] and disk_needed(m["size"], m["facts"]) <= free:
            good.append(m)
    good.sort(key=lambda m: -m["size"])
    return good[:limit]


def start_command(args):
    """sparecore start (the installer runs it) and a first plain `sparecore`: the device profile, then the
    harness with a model on this PC, or a choice of downloads that fit it."""
    if args.model:
        return harness_command(args)
    say("Checking this PC (read here, nothing is sent anywhere)...")
    snap = profiler.snapshot(gpu=not args.cpu, backends=backends())
    profile_summary(snap)
    name, why = best_local_model(args)
    if name:
        say(f"\nStarting {why} in sparecore harness. Ctrl+C or /exit leaves; /models shows more models.")
        args.model = name
        return harness_command(args)
    picks = suggest_models(args, snap)
    say("\nNo model the engine runs was found on this PC.")
    if not picks:
        say("None of the models in sparecore list fits this PC right now (free some RAM or disk and try again).")
        return None
    say("These fit this PC:")
    for i, m in enumerate(picks, 1):
        tag = "  (recommended)" if i == 1 else ""
        say(f"  {i}. {m['id']:18} {gb(m['size']):>8}  {m['name']}: {m['about']}{tag}")
    if not sys.stdin or not sys.stdin.isatty():
        say(f"Start with: sparecore harness {picks[0]['id']}")
        return None
    while True:
        try:
            got = input(f"Download which one? [1-{len(picks)}, Enter for 1, q to skip] ").strip().lower()
        except EOFError:
            got = "q"
        if got in ("q", "n", "no", "skip"):
            say(f"Later: sparecore harness {picks[0]['id']}   or sparecore list for every model.")
            return None
        if got == "" or (got.isdigit() and 1 <= int(got) <= len(picks)):
            choice = picks[int(got or 1) - 1]
            break
        say("Type a number from the list.")
    args.model, args.yes = choice["id"], True
    return harness_command(args)


def default_command(args):
    """A plain `sparecore`: the harness with the model used last; the first time, the setup (start_command)."""
    have, last = installed(), config().get("last")
    if last and last in have:
        say(f"Starting {last} (used last time). sparecore help lists every command.")
        args.model = last
        return harness_command(args)
    args.model = None
    return start_command(args)


SPLIT = re.compile(r"(.*)-(\d{5})-of-(\d{5})\.gguf")


def parts_of(path):
    """Every file of a model, in order: [path], or all of NAME-00001-of-000NN.gguf when path is any one of them."""
    split = SPLIT.fullmatch(path.name)
    if not split:
        return [path]
    count = int(split[3])
    parts = [path.with_name(f"{split[1]}-{i:05d}-of-{split[3]}.gguf") for i in range(1, count + 1)]
    missing = [p.name for p in parts if not p.is_file()]
    if missing or path not in parts:
        shown = ", ".join(missing[:5]) + (f" and {len(missing) - 5} more" if len(missing) > 5 else "")
        raise Stop(f"This model comes in {count} parts, which must all be in {path.parent}. Missing: "
                   f"{shown or 'the part numbers do not add up'}.")
    return parts


def total_size(path):
    return sum(p.stat().st_size for p in parts_of(path))


def read_facts(path):
    from gguf_reader import GGUFError, GGUFReader
    meta, tensors, parts = None, [], parts_of(path)
    for part in parts:   # the first one has the metadata, the tensors are spread over all
        try:
            with GGUFReader(str(part)) as reader:
                meta = meta or reader.metadata
                tensors += reader.tensors
        except (GGUFError, OSError) as error:
            raise Stop(f"{part} cannot be read as a GGUF model: {error}") from None
    count = int(meta.get("split.count") or 1)
    if count > 1 and count != len(parts):
        raise Stop(f"{path.name} is one of {count} parts of a model. Give the parts back the names they were "
                   f"downloaded with (NAME-00001-of-{count:05d}.gguf and so on), all in one folder.")
    return planner.facts_of(SimpleNamespace(metadata=meta, tensors=tensors))


PACKED_LAYOUT = "expert-packed-v1"   # gguf_import.py's copy, arranged for fast reading


def layout_of(path):
    from gguf_reader import GGUFError, GGUFReader
    try:
        with GGUFReader(str(path)) as reader:
            return reader.metadata.get("colibri.layout")
    except (GGUFError, OSError):
        return None


def prepared_already(path, size):
    """The model folder already made from this file, if there is one: the file is itself the prepared copy in one of
    our folders, or the same file (its name and size) was prepared before, from wherever it lay then. A folder that
    links to the file reads it where it was, so a moved file is linked again (seconds, nothing copied)."""
    if (path.parent / MARK).is_file() and (path.parent / "gguf.json").is_file():
        return path.parent
    for info in installed().values():
        source = info.get("source")
        if not source or info.get("source_size") != size or Path(source).name != path.name:
            continue
        if info.get("mode") == "link" and source != str(path):
            continue
        return info["folder"]
    return None


def add_file(path, yes, link=False):
    """A GGUF of the user's own: a prepared copy of it, never a change to the file. Prepared once: the same file, or
    the copy made of it, is run from the folder made the first time."""
    parts = parts_of(path)
    path, size = parts[0], total_size(path)
    done = prepared_already(path, size)
    if done:
        return done
    split = SPLIT.fullmatch(path.name)
    stem = split[1] if split else path.stem
    name = re.sub(r"[^a-z0-9._-]+", "-", stem.lower()).strip("-.") or "model"
    if not link and layout_of(path) == PACKED_LAYOUT:
        say("This file was already arranged for fast reading by SpareCore, so it runs where it is, with no new copy.")
        link = True
    facts = read_facts(path)
    if facts["arch"] not in planner.ENGINE_ARCHES:
        raise Stop(f"This engine does not run the '{facts['arch']}' model family. It runs: "
                   f"{', '.join(planner.ENGINE_ARCHES)}.")
    copy = facts["experts"] > 0 and not link
    say(f"{stem}: " + (f"{len(parts)} parts, " if split else "")
        + f"{facts['arch']}, {facts['layers']} layers, {facts['experts'] or 'no'} experts. "
        "Files of your own are EXPERIMENTAL here.")
    if copy:
        need = int(size * 1.02)
        root = choose_models_dir(need, yes)
        if not ask(f"Make a copy of {gb(size)} in {root / name}, arranged for fast reading? "
                   f"Your {'files stay as they are' if split else 'file stays as it is'}.", yes):
            raise Stop("Nothing was changed. --link runs the file in place, slower.")
    else:
        root = models_dir()
    folder = root / name
    if folder.is_dir() and any(folder.iterdir()) and not any((folder / f).exists() for f in (MARK, "config.json")):
        raise Stop(f"{folder} exists and is not a model folder of ours; rename the file or that folder.")
    prepare(path, folder, facts, {"id": name, "name": facts["name"] or stem, "status": "experimental",
                                   "source": str(path), "source_size": size}, link)
    return folder


def model_file(folder):
    link = read_json(folder / "gguf.json")
    if not link or not link.get("gguf"):
        raise Stop(f"{folder} is not a prepared model folder.")
    path = Path(link["gguf"])
    path = path if path.is_absolute() else folder / path
    if not path.is_file():
        raise Stop(f"The model's file is gone: {path}")
    if link.get("size") and total_size(path) != link["size"]:
        raise Stop(f"{path} is not the size it had when it was prepared; remove the model and add it again.")
    return path


def resolve(name, args):
    """The prepared folder of what the user named: a file, a prepared folder, an installed or a catalogue model."""
    path = Path(name).expanduser()
    if path.suffix.lower() == ".gguf":
        if not path.is_file():
            raise Stop(f"There is no file {path}")
        return add_file(path.resolve(), args.yes, args.link)
    have = installed()
    if name.lower() in have:
        return have[name.lower()]["folder"]
    entry = next((m for m in catalog() if m["id"] == name.lower()), None)
    if entry:
        plan = check_fit(entry["facts"], args)   # before a download that would be for nothing
        if args.dry_run:
            raise Stop(f"{entry['name']} is not downloaded yet. It would start with:\n{json.dumps(plan['env'], indent=1)}")
        return install_model(entry, args.yes, args.link)
    if (path / "gguf.json").is_file():
        return path.resolve()
    raise Stop(f"No model called '{name}'. See: sparecore list")


# ------------------------------------------------------------------ running
def check_fit(facts, args):
    def plan_now():
        return planner.make_plan(facts, profiler.snapshot(gpu=not args.cpu, backends=backends()), use_gpu=not args.cpu,
                                 backends=backends(), igpu=args.igpu, ctx=getattr(args, "ctx", None))
    plan = plan_now()
    if plan["short"] and not args.force and not args.dry_run and programs.offer(say):
        time.sleep(1)   # Windows takes a moment to hand the memory back
        plan = plan_now()
    if not plan["ok"] and not args.force:
        lines = ["This model will not run here right now:"] + [f"  - {p}" for p in plan["problems"]]
        if any("free RAM" in p for p in plan["problems"]):
            lines.append("sparecore status shows which programs use the most memory. --force tries anyway.")
        raise Stop("\n".join(lines))
    return plan


def port_free(port):
    """Whether a server could listen on the port. On macOS and Linux a port that a server just left stays in
    TIME_WAIT for a minute; the server binds it anyway (SO_REUSEADDR, as Python's servers do), so the check does too."""
    with socket.socket() as s:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def announce(port, name):
    """Says when the endpoint answers; the engine's own log goes on around it."""
    while not (model := chat.running_model(port)):
        time.sleep(1)
    here = "" if port == 8080 else f" --port {port}"
    say(f"\n  {name} is ready.\n  Address for your tools: http://127.0.0.1:{port}/v1   model: {model}   "
        f"API key: anything\n  To talk to it here: sparecore chat{here}   in a second window\n  Ctrl+C stops it.\n")


def plan_start(args):
    """Everything that is decided before a model starts, or the reason it cannot:
    (its folder, its name, the engine's program, the plan)"""
    folder = resolve(args.model, args)
    info = read_json(folder / MARK, {}) or {}
    source = model_file(folder)
    facts = info.get("facts") or {}
    if "kv_token_bytes" not in facts:   # facts saved before the planner sized the conversations by their KV cache
        facts = read_facts(source)
    engine = engine_path()
    if not engine.is_file():
        raise Stop(f"{engine} is missing: " + (f"run {BUILD} first." if (ROOT / "src").is_dir() else "install again."))
    others = [p for p in profiler.processes() if p["name"].lower() == ENGINE_NAME]
    if others and not args.force:
        raise Stop("A SpareCore model is already running on this PC, and two would fight over the memory. "
                   "Stop it first (Ctrl+C in its window). --force starts anyway.")
    if not port_free(args.port):
        raise Stop(f"Port {args.port} is in use. Choose another one, for example --port {args.port + 1}")
    plan = check_fit(facts, args)
    name = info.get("name") or folder.name
    say(f"Starting {name} ({info.get('status', 'experimental')}).")
    for line in where_it_goes(plan):
        say("  " + line)
    for w in plan["warnings"] + ([] if plan["ok"] else plan["problems"]):
        say(f"  Note: {w}.")
    if folder.parent == models_dir() and not args.dry_run:
        set_config(last=folder.name)
    return folder, name, engine, plan


def where_it_goes(plan):
    """Two lines: what this PC has free now, and where the model's parts go (GPU, RAM, SSD). In GB as Windows and
    macOS count memory (2^30 bytes), so a 24 GB Mac reads 24.0."""
    m = plan.get("machine")
    if not m:
        return []

    def g(n):
        return f"{n * GB / 2 ** 30:.1f} GB"
    card = m["gpu"]
    gpu = ("GPU: not used" if not card else f"GPU {card['name']}: the same memory as the RAM" if m["shared"]
           else f"GPU {card['name']}: {g(card['free_gb'])} free of {g(card['total_gb'])}")
    lines = [f"This computer: RAM {g(m['ram_free_gb'])} free of {g(m['ram_total_gb'])} | {gpu}"]
    parts, ssd = [], m["experts_from_ssd_gb"]
    if m["shared"]:
        parts.append(f"in memory, for the GPU: {g(m['dense_gb'] + plan['cache_gb'])}" + (
            " (all of it, read in place)" if m.get("resident") else
            " (all of it)" if ssd < 0.05 else f" (the dense part and {plan['slots']} experts a layer)"))
    else:
        if plan["vram_gb"]:
            on = (["the dense part"] if m["dense_on_gpu"] else []) + (
                [f"{g(m['experts_on_card_gb'])} of experts"] if m["experts_on_card_gb"] >= 0.05 else [])
            parts.append(f"on the GPU: {g(plan['vram_gb'] * 2 ** 30 / GB)} ({' and '.join(on) or 'experts'})")
        ram = plan["cache_gb"] + (0 if m["dense_on_gpu"] else m["dense_gb"])
        if ram:
            parts.append(f"in RAM: {g(ram)}" + (f" ({plan['slots']} experts a layer)" if plan["slots"] else ""))
    parts.append(f"from the SSD: {g(ssd)} of experts, read when a word needs them" if ssd >= 0.05
                 else "from the SSD: nothing, once it has loaded")
    lines.append(f"Model {g(m['model_gb'])}: " + " | ".join(parts))
    return lines


def run(args):
    folder, name, engine, plan = plan_start(args)
    if args.dry_run:
        say(json.dumps(plan["env"], indent=1))
        return
    # what sparecore bench measured fastest on this computer, unless the bench itself is running
    tuned = {} if os.environ.get("SPARECORE_NO_TUNE") else (config().get("tuned") or {})
    settings = {**engine_defaults(), **plan["env"], **tuned}
    if args.ctx:
        settings["Q36_MAXT"] = str(args.ctx)
    for key, value in settings.items():
        os.environ.setdefault(key, value)   # what the user set wins
    if plan.get("multi", 1) <= 1 and os.environ.get("COLI_KV_SLOTS", "1") not in ("", "0", "1"):
        say("One conversation at a time: the model does not fit the GPU whole (several at once need it there)")
        os.environ["COLI_KV_SLOTS"] = "1"
    threading.Thread(target=announce, args=(args.port, name), daemon=True).start()
    # --cap 0: the engine sizes its expert cache itself, from RAM_GB
    sys.argv = ["openai_server.py", "--model", str(folder), "--engine", str(engine), "--host", "127.0.0.1",
                "--port", str(args.port), "--cap", "0", *args.rest]
    import openai_server
    openai_server.main()


def log_tail(path, lines=12):
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])
    except OSError:
        return ""


def why_it_stopped(log, start=0):
    """What a person can do about an engine that stopped, from what its log says since the byte start."""
    try:
        with open(log, "rb") as f:
            f.seek(start)
            text = f.read().decode("utf-8", "replace")
    except OSError:
        return ""
    if re.search(r"\bOOM\b|out of memory|cannot allocate|paging file", text, re.I):
        return ("The engine ran out of memory. Close other programs" + (", or free space on the drive that holds the Windows "
                "page file," if os.name == "nt" else "") + " then start again.")
    return f"The engine's log is {log}" if "exited unexpectedly" in text else ""


def tie_to_this_program(server):
    """Windows: the server, and the engine it starts, end with this program even when it is killed. Returns a handle
    that has to stay open; None where it does not work, which only loses this safety net."""
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes
    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    job = kernel32.CreateJobObjectW(None, None)
    limits = (ctypes.c_uint64 * 18)()   # JOBOBJECT_EXTENDED_LIMIT_INFORMATION, 144 bytes on 64-bit Windows
    limits[2] = 0x2000                  # LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not job or not kernel32.SetInformationJobObject(job, 9, limits, ctypes.sizeof(limits)):
        return None
    return job if kernel32.AssignProcessToJobObject(job, int(server._handle)) else None


def stop_server(server):
    if server.poll() is None:
        server.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
        try:
            server.wait(20)
        except subprocess.TimeoutExpired:
            server.kill()


def chat_command(args, mod=None):
    """A chat; /model in it stops this model and starts another, and the conversation carries over. A model that
    does not start (it does not fit, it fails) gives way to the one before, with the conversation."""
    carry, before = None, None
    while True:
        try:
            result = chat_once(args, carry, mod or chat)
        except Stop as error:
            if before is None:
                raise
            say(f"{Path(args.model).name} did not start: {error}")
            say(f"Going back to {Path(before).name}...")
            args.model, before = before, None
            continue
        if not (isinstance(result, tuple) and result and result[0] == "switch"):
            return None
        _, target, carry = result
        before, args.model = args.model, target
        args.yes = True   # chosen and confirmed in the chat: no second question
        say(f"Switching to {Path(target).name}...")


def _size(p):
    try:
        if p.is_file():
            return p.stat().st_size
        return sum(e.stat().st_size for e in os.scandir(p) if e.is_file())
    except OSError:
        return 0


def switch_choices(current=None):
    """What /model offers: [{label, target, download}] the models on this PC (SpareCore's folder, and the folder
    the running model is in), then the catalogue's models not downloaded yet."""
    out, seen = [], set()
    def add(path, name=None):
        key = str(Path(path).resolve()).lower()
        if key in seen:
            return
        seen.add(key)
        running = current and key == str(Path(current).resolve()).lower()
        size = _size(Path(path))
        shown = gb(size) if size > 50 << 20 else "linked"   # a folder of links to the GGUF elsewhere
        out.append({"label": f"{name or Path(path).name:44} {shown:>8}" + ("   (running)" if running else ""),
                    "target": str(path), "download": False, "running": bool(running)})
    for name, info in installed().items():
        add(info["folder"], name)
    places = [models_dir()]
    if current:
        places.append(Path(current).expanduser().resolve().parent)
    for place in places:
        try:
            for d in sorted(place.iterdir()):
                if (d.is_dir() and (d / "gguf.json").is_file()) or (d.is_file() and d.suffix.lower() == ".gguf"):
                    add(d)
        except OSError:
            pass
    have = {k.lower() for k in installed()}
    for m in catalog():
        if m["id"] not in have:
            out.append({"label": f"{m['id']:44} {gb(m['size']):>8}   download \u00b7 {m['status']}: {m['name']}",
                        "target": m["id"], "download": True, "size": m["size"], "running": False})
    return out


def harness_command(args):
    """sparecore harness: the same start and stop as chat, with the coding agent (harness.py) in the window."""
    import harness   # its screen and tools load only when asked for
    return chat_command(args, harness)


def chat_once(args, carry=None, mod=chat):
    """Talks to the model already running on the port, or starts one, and stops it again at the end. `mod` is the
    conversation: chat (plain) or harness (the coding agent)."""
    model = mod.running_model(args.port)
    if model:
        if args.model and not carry:
            say(f"{model} is already running, so this chat uses it.")
        if mod is chat:
            return chat.talk_to(args.port, model)
        return mod.talk_to(args.port, model, home=home(), ctx=getattr(args, "ctx", None), carry=carry,
                           models=lambda: switch_choices(), fetch=fetch_model)
    if not args.model and not pick(args):
        return None
    folder, name, _, plan = plan_start(args)
    if args.dry_run:
        return None
    log = home() / "engine.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    # one line per tool-using request (the server's own trace): failures like a call written in the thinking
    # can then be counted on real replies, not guessed
    os.environ.setdefault("COLI_TOOL_TRACE", str(home() / "tool_trace.jsonl"))
    # Metal is new: an engine that fails on the Mac's GPU is started again on the processor
    metal = plan["gpu"] and "metal" in backends() and not args.cpu

    def start(cpu):
        command = [sys.executable, str(ROOT / "app" / "cli.py"), "run", str(folder), "--port", str(args.port),
                   *(["--ctx", str(args.ctx)] if args.ctx else []), *(["--cpu"] if cpu else []),
                   *(["--igpu"] if args.igpu else []),
                   *(["--force"] if args.force else []), *args.rest]
        # a process group of its own: Ctrl+C in the chat stops a reply, not the engine
        group = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
        with open(log, "ab" if cpu and metal else "wb") as out:
            return subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, **group)
    server = start(args.cpu)
    job = tie_to_this_program(server)   # noqa: F841 (held open while the chat runs)
    try:
        while not (model := mod.running_model(args.port)):
            if server.poll() is not None:
                if not metal:
                    raise Stop(f"{name} did not start. The end of {log}:\n{log_tail(log)}")
                say(f"{name} did not start on the Mac's GPU, so it starts on the processor instead (slower). "
                    f"The GPU's error is in {log}; please send it to us.")
                metal = False
                server = start(True)
                job = tie_to_this_program(server)   # noqa: F841
            time.sleep(0.5)
        seen = [log.stat().st_size]
        on_metal = metal

        def why():
            start_at, seen[0] = seen[0], log.stat().st_size
            reason = why_it_stopped(log, start_at)
            if on_metal:   # the engine may have stopped, or answered with an error
                reason = (reason + " " if reason else "") + (
                    f"It was running on the Mac's GPU, which is new: to use the processor instead, run "
                    f"sparecore {'chat' if mod is chat else 'harness'} {folder.name} --cpu, and please send us {log}.")
            return reason
        def switch(target):
            """/model inside the chat: this model stopped, `target` started, the chat's screen kept. Returns
            (the new model's id, what the launcher said); raises Stop when it did not start, after the model
            before was started again. What would print (the plan, notes) is collected for the chat to show."""
            nonlocal server, job, folder, metal, on_metal
            said, keep, offer = [], globals()["say"], programs.offer
            globals()["say"] = lambda text="": said.append(str(text))
            programs.offer = lambda *a, **k: False   # its typed question would hang inside the chat's screen
            before = args.model
            try:
                stop_server(server)
                try:
                    args.model, args.yes = target, True
                    folder, _, _, _ = plan_start(args)
                    metal = on_metal = False
                    server = start(args.cpu)
                    job = tie_to_this_program(server)   # noqa: F841
                    while not (new := chat.running_model(args.port)):
                        if server.poll() is not None:
                            raise Stop(f"it stopped while starting. The end of {log}:\n{log_tail(log)}")
                        time.sleep(0.5)
                    if Path(target).suffix.lower() == ".gguf" and Path(target).is_file():
                        try:
                            remember_model_place(target)
                        except OSError:
                            pass   # listed next time or not, the model runs
                    return new, said
                except Stop as error:
                    args.model = before
                    folder, _, _, _ = plan_start(args)
                    server = start(args.cpu)
                    job = tie_to_this_program(server)   # noqa: F841
                    while not chat.running_model(args.port):
                        if server.poll() is not None:
                            raise Stop(f"{error}. The model before did not start again either: {log_tail(log)}")
                        time.sleep(0.5)
                    raise Stop(f"{error} (the model before is running again)")
            finally:
                globals()["say"] = keep
                programs.offer = offer
        if mod is chat:
            return chat.talk_to(args.port, model, why=why)
        return mod.talk_to(args.port, model, why=why, home=home(), ctx=getattr(args, "ctx", None),
                           models=lambda: switch_choices(str(folder)), carry=carry, switch=switch, fetch=fetch_model)
    finally:
        say("Stopping the model...")
        stop_server(server)


# ------------------------------------------------------------------ the other commands
def show_list(args):
    snap, have = profiler.snapshot(backends=backends()), installed()
    here = max([profiler.disk_free(models_dir())] + [free for _, free in profiler.drives()])
    say(f"{'NAME':18} {'DOWNLOAD':>9}  {'CHECKED BY US':14} THIS PC, RIGHT NOW")
    for m in catalog():
        plan = planner.make_plan(m["facts"], snap, backends=backends())
        verdict = "ready to run" if plan["ok"] else "; ".join(plan["problems"])
        if m["id"] in have:
            verdict = "downloaded, " + verdict
        elif disk_needed(m["size"], m["facts"]) > here:
            verdict = f"needs {gb(disk_needed(m['size'], m['facts']))} of free disk"
        say(f"{m['id']:18} {gb(m['size']):>9}  {'yes' if m['status'] == 'verified' else 'experimental':14} {verdict}")
        say(f"{'':18} {m['name']}: {m['about']}")
    for name, info in have.items():
        if name not in {m["id"] for m in catalog()}:
            say(f"{name:18} {'yours':>9}  {'experimental':14} {info.get('source', '')}")
    say("\nStart one with: sparecore run NAME     Your own file: sparecore run FILE.gguf")


def show_status(args):
    while True:
        snap = profiler.snapshot(programs=True, backends=backends())
        if args.json:
            say(json.dumps(snap))
        else:
            if args.watch:
                say("\x1b[2J\x1b[H" if sys.stdout.isatty() else "")
            ram = snap["ram"]
            say(f"Processor  {snap['cpu']['name']}" + ("" if snap["cpu"]["avx2"] else "  (too old: not supported)"))
            say(f"RAM        {gb(ram['free'])} free of {gb(ram['total'])}")
            for g in snap["gpus"]:
                say(f"GPU        {g['name']}: {gb(g['free'])} free of {gb(g['total'])}, "
                    + (f"driver {g['driver']}" if "driver" in g else "shared with the processor" if g["integrated"] else "Vulkan"))
            if not snap["gpus"]:
                say("GPU        " + ("no NVIDIA card or driver found" if backends() == ("cuda",) else "none that this build can use"))
            say(f"Models     {models_dir()}  ({gb(profiler.disk_free(models_dir()))} free on that drive)")
            if snap["power"]["on_battery"]:
                say("Power      on battery: the engine is slower")
            say("\nPrograms using the most RAM:")
            for p in snap["programs"][:args.top]:
                say(f"  {gb(p['ram']):>8}  {p['name']}" + (f"  ({p['count']} processes)" if p["count"] > 1 else ""))
        if not args.watch:
            return
        time.sleep(args.interval)


def cleanup(args):
    """The programs using the most RAM that may be closed, and the ones the user picks closed. Nothing else."""
    memory = profiler.memory()
    before = memory["free"]
    say(f"RAM: {gb(before)} free of {gb(memory['total'])}.")
    found = programs.closable(profiler.processes(), os.getpid())
    if not found:
        say(f"No other program of yours uses more than {gb(programs.BIG)} that this could close. "
            "(The system's own programs and terminals are never offered.)")
        return
    if not (sys.stdin and sys.stdin.isatty()):
        say("These use the most RAM. Run sparecore cleanup in a terminal to choose which to close:")
        for p in found[:args.top]:
            say(f"  {gb(p['ram']):>8}  {p['name']}")
        return
    if programs.offer(say, intro="These programs use the most RAM. Choose which to close:", found=found, top=args.top):
        time.sleep(1)   # the system takes a moment to count the memory as free
        after = profiler.memory()["free"]
        say(f"RAM: {gb(after)} free now" + (f", {gb(after - before)} more than before." if after > before else "."))


BENCH = (("default", {}),
         ("attention in one pass", {"QWEN36_ATTN_ONE": "1"}),
         ("sum and norm merged", {"QWEN36_NORM_FUSE": "1"}),
         ("router in one step", {"QWEN36_ROUTER_ONE": "1"}),
         ("q, k and v in one step", {"QWEN36_QKV": "1"}),
         ("steps side by side", {"QWEN36_CONCURRENT": "1"}),
         ("gate and up together", {"QWEN36_GU_PAIR": "1"}),
         ("one wait a token", {"QWEN36_TAIL": "1"}),
         ("8 rows a group", {"QWEN36_KR": "8"}),
         ("4-row kernels for every type", {"QWEN36_KQ": "all"}),
         ("dense rows split in 2", {"QWEN36_KQ_SPLIT": "2"}),
         ("dense rows split in 4", {"QWEN36_KQ_SPLIT": "4"}),
         ("dense rows split in 8", {"QWEN36_KQ_SPLIT": "8"}),
         ("the earlier kernels", {"QWEN36_KQ": "0", "QWEN36_ROUTER4": "0", "QWEN36_ATTN_FUSE": "0", "QWEN36_FUSE": "0"}))
BENCH_TOGETHER = "the faster ones together"   # the choices that beat the default, in one run
BENCH_PROFILE = "each kernel timed (slow)"     # last, with the setting the bench keeps
BENCH_PROMPT = "Write a long, detailed story about a lighthouse keeper and a storm. At least 600 words."


def bench(args):
    """Each kernel choice in turn: the model started with it, one long answer, and the speed the engine measured
    while writing (its decode line in the log). The same model, prompt and settings for all of them. After all of
    them: the ones faster than the default together, then each kernel timed with the setting kept."""
    if not args.model and not pick(args):
        return
    folder, name, _, plan = plan_start(args)
    log = home() / "bench.log"
    log.write_bytes(b"")   # this bench's runs, one after another
    results, words, envs = [], {}, {}

    def run(label, env):
        envs[label] = env
        # the last run's engine has to be gone first: two would fight over the memory
        until = time.monotonic() + 60
        while time.monotonic() < until and (any(p["name"].lower() == ENGINE_NAME for p in profiler.processes())
                                            or not port_free(args.port)):
            time.sleep(1)
        say(f"\n{label}: starting {name}...")
        with open(log, "ab") as out:
            out.write(f"\n===== {label} =====\n".encode())
            out.flush()
            server = subprocess.Popen([sys.executable, str(ROOT / "app" / "cli.py"), "run", str(folder), "--port",
                                       str(args.port), *(["--force"] if args.force else [])],
                                      env={**os.environ, "SPARECORE_NO_UPDATE_CHECK": "1", "SPARECORE_NO_TUNE": "1",
                                           **env},
                                      stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                      **({"start_new_session": True} if os.name != "nt" else
                                         {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}))
        speed = None
        try:
            started = time.monotonic()
            while not (model := chat.running_model(args.port)):
                if server.poll() is not None or time.monotonic() - started > 900:
                    break
                time.sleep(0.5)
            if not model:
                say(f"  {name} did not start with this choice. The end of its log:\n{log_tail(log)}")
                results.append((label, None))
                return
            say("  writing...")
            body = json.dumps({"model": model, "max_tokens": args.tokens, "stream": False, "temperature": 0,
                               "messages": [{"role": "user", "content": BENCH_PROMPT}]}).encode()
            request = urllib.request.Request(f"http://127.0.0.1:{args.port}/v1/chat/completions", body,
                                             {"Content-Type": "application/json"})
            t0 = time.monotonic()
            with urllib.request.urlopen(request, timeout=1800) as r:
                answer = json.load(r)
            took = time.monotonic() - t0
            made = (answer.get("usage") or {}).get("completion_tokens") or 0
            text = ((answer.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            words[label] = text.split()[:12]   # the same start as the default's: the choice computes right
            mine = log.read_text(errors="replace").rsplit(f"===== {label} =====", 1)[-1]   # this run's part
            lines = re.findall(r"\[qwen36-metal\] decode: \d+ tokens, ([0-9.]+) tok/s: (.*)", mine)
            # the engine's own measure of writing; without it (not the Mac's GPU), the answer's tokens over its time
            speed = float(lines[-1][0]) if lines else (made / took if made and took > 0 else None)
            if lines:
                say(f"  {lines[-1][1]}")   # where a token's time goes: the GPU's busy time, the CPU's
            if "QWEN36_PROFILE" in env:   # the last report of each kernel's time; its speed is not the engine's
                report = mine.rsplit("QWEN36_PROFILE:", 1)
                if len(report) == 2:
                    say("  QWEN36_PROFILE:" + "\n".join(report[1].splitlines()[:21]))
                speed = None
        except OSError as error:   # the answer failed: the engine stopped, or the server refused
            say(f"  the answer failed ({error}). The end of the log:\n{log_tail(log)}")
        finally:
            stop_server(server)
        results.append((label, speed))
        if "QWEN36_PROFILE" not in env:
            say(f"  {label}: " + (f"{speed:.1f} words (tokens) a second" if speed else "no speed line in the log"))

    for label, env in BENCH[:args.runs]:
        run(label, env)
    first = words.get("default")
    same = lambda label: first is not None and words.get(label) == first
    speeds = {label: speed for label, speed in results if speed}
    base = speeds.get("default")
    full = args.runs >= len(BENCH)
    # the choices more than 1% faster than the default, with its answer, all at once
    faster = [label for label, _ in BENCH[1:] if label != "the earlier kernels" and base and
              speeds.get(label, 0) > base * 1.01 and same(label)]
    if full and len(faster) > 1:
        # slowest first, so where two set the same thing (the split's width) the faster one's value stays
        faster.sort(key=lambda label: speeds[label])
        run(BENCH_TOGETHER, {k: v for label in faster for k, v in envs[label].items()})
        speeds = {label: speed for label, speed in results if speed}
    kept, best = {}, "default"
    if full and base:
        # the fastest choice whose answer starts as the default's becomes this computer's setting for chat and run
        top, best = max((speed, label) for label, speed in speeds.items() if label == "default" or same(label))
        if best != "default" and top > base * 1.02:
            kept = envs[best]
            set_config(tuned=dict(kept), tuned_label=best)
        else:
            best = "default"
            set_config(tuned={}, tuned_label="default")
        run(BENCH_PROFILE, {**kept, "QWEN36_PROFILE": "1"})
    say("\nResults (the engine's own measure while writing; ms: the time of one token):")
    for label, speed in results:
        if label == BENCH_PROFILE:
            continue
        say(f"  {label:36} " + (f"{speed:6.1f} tok/s {1000 / speed:6.2f} ms" if speed else "     -") +
            ("" if label == "default" or not speed or same(label) else "   (its answer differs: not taken)"))
    if BENCH_TOGETHER in envs:
        say(f"  ({BENCH_TOGETHER}: " + ", ".join(faster) + ")")
    say(f"The log of every run: {log}")
    if full and base:
        if kept:
            say(f"\nFrom now on sparecore chat and run use '{best}' on this computer ({speeds[best]:.1f} tok/s "
                f"against {base:.1f}). sparecore bench again measures afresh.")
        else:
            say("\nThe default is the fastest here: it stays.")


def remove(args):
    info = installed().get(args.model.lower())
    folder = info["folder"] if info else models_dir() / args.model.lower()
    if not info and not (folder / "download").is_dir():
        raise Stop(f"'{args.model}' is not downloaded.")
    if folder.resolve().parent != models_dir().resolve():
        raise Stop(f"'{args.model}' is not a model name.")
    size = sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())
    if not ask(f"Delete {folder} ({gb(size)})?", args.yes):
        raise Stop("Nothing was deleted.")
    shutil.rmtree(folder)
    say(f"Deleted. {gb(profiler.disk_free(models_dir()))} free now.")


def models_folder(args):
    if args.folder:
        new = Path(args.folder).expanduser().resolve()
        new.mkdir(parents=True, exist_ok=True)
        old = models_dir()
        set_config(models=str(new))
        if old.is_dir() and old != new and any(old.iterdir()):
            say(f"Models already in {old} stay there; move their folders to {new} to keep using them.")
    say(f"Models are kept in {models_dir()}")


def pick(args):
    """Sets args.model to the last model used, or to the user's choice; False when there is none."""
    have, last = installed(), config().get("last")
    if last in have:
        args.model = last
        return True
    show_list(args)
    if not sys.stdin or not sys.stdin.isatty():
        return False
    first = next(iter(have), catalog()[0]["id"])
    try:
        args.model = input(f"\nWhich model? [{first}] ").strip() or first
    except EOFError:
        return False
    return True


COMMANDS = (
    ("Talk", (
        ("chat [MODEL]", "talk to a model in this window", ""),
        ("harness [MODEL]", "a coding agent: files, shell, web, memory", "EXPERIMENTAL"),
        ("run MODEL", "start a model as a local endpoint for other apps", ""))),
    ("Models", (
        ("list", "models it can download, and which fit this PC", ""),
        ("remove MODEL", "delete a downloaded model", ""),
        ("models [FOLDER]", "show or change the folder models are kept in", ""))),
    ("This PC", (
        ("status", "memory, GPU, disk, and the programs using the most RAM", ""),
        ("cleanup", "close programs that use a lot of RAM (you pick which)", ""),
        ("bench [MODEL]", "find the fastest engine settings for this PC", ""))),
    ("SpareCore", (
        ("update", "install the newest version (models and settings stay)", ""),
        ("help", "this list", ""))),
)


def show_commands(args=None):
    """sparecore on its own, and sparecore help: every command, grouped, one line each."""
    color = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
    if color and os.name == "nt":
        os.system("")   # turns on the console's colour codes (Windows 10 and newer)
    def c(code, text):
        return f"\033[{code}m{text}\033[0m" if color else text
    say("")
    say(f"  {c('1;32', 'SpareCore engine')} {c('2', version())}  {c('2', '|')}  big AI models on small PCs")
    for group, rows in COMMANDS:
        say("")
        say(f"  {c('1', group)}")
        for usage, about, tag in rows:
            say(f"    {c('32', 'sparecore')} {usage:<17} {c('2', about)}" + (f"  {c('1;33', tag)}" if tag else ""))
    last = config().get("last")
    say("")
    if last and last in installed():
        say(f"  {c('1', 'Last used')}   sparecore           {c('2', f'(starts the coding agent with {last})')}")
    else:
        say(f"  {c('1', 'First time?')} sparecore           {c('2', '(checks this PC, finds or downloads a model, starts the agent)')}")
    say(f"  {c('2', 'More on a command: sparecore COMMAND --help  |  github.com/AvichalKhanna/sparecore')}")
    say("")


# ------------------------------------------------------------------ updates
REPO = "AvichalKhanna/sparecore"
SOURCE_MARK = ".sparecore-install"   # install.sh writes it: the branch this folder was built from


def install_kind():
    """'windows' for the release zip, 'source' for a folder install.sh built, None for a checkout of the code."""
    if (ROOT / "python").is_dir() and os.name == "nt":
        return "windows"
    if (ROOT / SOURCE_MARK).is_file():
        return "source"
    return None


def source_branch():
    """The branch this install updates from: the one it was built from. (Moving ports installs to main waits until main
    has the Mac and Linux installer: before that, an update from main found no install.sh.)"""
    return (ROOT / SOURCE_MARK).read_text(encoding="utf-8").strip() or "main"


def version_key(text):
    numbers = re.findall(r"\d+", text or "")
    return tuple(int(n) for n in numbers[:3]) if numbers else None


def newest_version(timeout=5):
    """The newest version for this kind of install: the latest release for Windows, the branch's VERSION else."""
    import urllib.request
    kind = install_kind()
    if kind == "windows":
        url, key = f"https://api.github.com/repos/{REPO}/releases/latest", "tag_name"
    elif kind == "source":
        branch = source_branch()
        url, key = f"https://raw.githubusercontent.com/{REPO}/{branch}/VERSION", None
    else:
        return None
    request = urllib.request.Request(url, headers={"User-Agent": "sparecore-update-check"})
    with urllib.request.urlopen(request, timeout=timeout) as answer:
        body = answer.read(4096).decode("utf-8", "replace")
    return (json.loads(body).get(key) if key else body).strip().lstrip("v")


def update_notice():
    """One line when a newer version is out, from the last check; a new check at most once a day, in the background,
    so starting never waits for the network. SPARECORE_NO_UPDATE_CHECK=1 turns it off."""
    if os.environ.get("SPARECORE_NO_UPDATE_CHECK") or not install_kind():
        return
    path = home() / "update.json"
    seen = read_json(path, {}) or {}
    newer, mine = version_key(seen.get("newest")), version_key(version())
    if newer and mine and newer > mine:
        say(f"SpareCore engine {seen['newest']} is out (this is {version()}). To get it: sparecore update")
    if time.time() - seen.get("checked", 0) < 86400:
        return

    def check():
        try:
            write_json(path, {"checked": time.time(), "newest": newest_version()})
        except Exception:   # offline, or GitHub busy: the next start tries again
            pass
    threading.Thread(target=check, daemon=True).start()


def update(args):
    """Runs the installer again: it puts the newest version in place of this one only once it works."""
    kind = install_kind()
    if not kind:
        raise Stop(f"{ROOT} is a copy of the source code, not an installed SpareCore: update it with git pull, "
                   "then build it again.")
    say(f"This is SpareCore engine {version()}.")
    if kind == "windows":
        # the installer cannot replace the folder while this program runs from it: it starts in its own window
        # and waits for this one to end
        command = (f"Start-Sleep 2; $env:SPARECORE_NO_START='1'; irm https://raw.githubusercontent.com/{REPO}/main/install.ps1 | iex; "
                   "Read-Host 'Press Enter to close'")
        subprocess.Popen(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", command],
                         creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0))
        say("The update continues in a new window.")
        return
    branch = source_branch()
    env = {**os.environ, "SPARECORE_DIR": str(ROOT), "SPARECORE_BRANCH": branch, "SPARECORE_NO_START": "1"}
    # The source through git from github.com, and the installer from it: some networks block raw.githubusercontent.com
    # (seen 30 December 2026: `curl -fsSL ... | sh` then ran an empty script and said nothing)
    import tempfile
    with tempfile.TemporaryDirectory(prefix="sparecore-update-") as temp:
        source = os.path.join(temp, "source")
        say(f"Downloading the newest source ({branch}) from github.com")
        if subprocess.call(["git", "clone", "-q", "--depth", "1", "--branch", branch,
                            f"https://github.com/{REPO}.git", source]):
            raise Stop("The source could not be downloaded from github.com (the lines above say why). Check the "
                       "internet connection; the version you had still works.")
        code = subprocess.call(["sh", os.path.join(source, "install.sh")], env={**env, "SPARECORE_REPO": source})
    if code:
        raise Stop("The update did not finish; the version you had still works.")


def parser():
    ap = argparse.ArgumentParser(prog="sparecore", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=f"SpareCore engine {version()}")
    ap.set_defaults(call=default_command, model=None, yes=False, link=False, cpu=False, igpu=False, force=False, dry_run=False, port=8080, ctx=None,
                    rest=[])
    sub = ap.add_subparsers(metavar="COMMAND")
    for command, call, about in (("run", run, "start a model"),
                                 ("chat", chat_command, "talk to a model in this window"),
                                 ("harness", harness_command,
                                  "(experimental) a coding agent in this window: files, shell, web, memory"),
                                 ("start", start_command, "the commands, then the harness with the best model on this PC")):
        p = sub.add_parser(command, help=about)
        p.add_argument("model", nargs="?" if call in (chat_command, harness_command, start_command) else None,
                       help="a name from sparecore list, or a .gguf file")
        p.add_argument("--port", type=int, default=8080)
        p.add_argument("--ctx", type=int, help="context length in tokens; coding agents need 16384 or more")
        p.add_argument("--yes", action="store_true", help="agree to the download or copy without being asked")
        p.add_argument("--cpu", action="store_true", help="do not use the GPU")
        p.add_argument("--igpu", action="store_true", help="use the graphics inside the processor too (Vulkan builds)")
        p.add_argument("--link", action="store_true", help="read the GGUF in place: no second copy on disk, slower")
        p.add_argument("--force", action="store_true", help="start even when it does not seem to fit")
        p.add_argument("--dry-run", action="store_true", help="show the settings it would use, then stop")
        p.set_defaults(call=call)
    sub.add_parser("help", help="every command, one line each").set_defaults(call=show_commands)
    sub.add_parser("list", help="models and whether they fit this PC").set_defaults(call=show_list)
    p = sub.add_parser("status", help="memory, GPU, disk and the biggest programs")
    p.add_argument("--watch", action="store_true", help="refresh until Ctrl+C")
    p.add_argument("--interval", type=float, default=2.0)
    p.add_argument("--top", type=int, default=8)
    p.add_argument("--json", action="store_true")
    p.set_defaults(call=show_status)
    p = sub.add_parser("remove", help="delete a downloaded model")
    p.add_argument("model")
    p.add_argument("--yes", action="store_true")
    p.set_defaults(call=remove)
    p = sub.add_parser("models", help="show or change the models folder")
    p.add_argument("folder", nargs="?")
    p.set_defaults(call=models_folder)
    sub.add_parser("update", help="install the newest version over this one").set_defaults(call=update)
    p = sub.add_parser("bench", help="the writing speed of the engine's kernel choices")
    p.add_argument("model", nargs="?")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--tokens", type=int, default=400, help="how long an answer to time")
    p.add_argument("--runs", type=int, default=len(BENCH), help="how many of the choices to time, from the first")
    p.add_argument("--force", action="store_true")
    p.add_argument("--yes", action="store_true")
    p.set_defaults(call=bench, cpu=False, igpu=False, dry_run=False, link=False, ctx=None)
    p = sub.add_parser("cleanup", help="close programs that use a lot of RAM (you choose which)")
    p.add_argument("--top", type=int, default=12, help="how many programs to show")
    p.set_defaults(call=cleanup)
    return ap


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")   # a console that cannot print a character
    args, rest = parser().parse_known_args(argv)
    if rest and args.call not in (run, chat_command, harness_command, start_command, default_command):
        parser().error(f"unknown option {rest[0]}")
    args.rest = rest   # openai_server.py's own options (--api-key, --model-id, ...)
    try:
        if args.call in (run, chat_command, harness_command, start_command, show_commands, default_command):
            update_notice()
        args.call(args)
    except (Stop, hf_download.DownloadError) as stop:
        say(str(stop))
        return 1
    except KeyboardInterrupt:
        say("\nStopped.")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
