"""Chooses the engine's memory settings for this PC and model, from what is free at the moment it starts.

The engine keeps the model's dense part on the GPU, some experts in VRAM, a cache of experts in RAM, and reads the
rest from the SSD. Two numbers decide how much it takes: CUDA_EXPERT_GB (GiB of VRAM) and RAM_GB, the budget its RAM
cache is sized from: the engine takes the dense part's size off RAM_GB and fills the rest with experts.

Where the constants come from (27 December 2026, a GTX 1650 4 GB laptop with 8 GB of RAM, 2700 MB free at the start,
Qwen3.6-35B-A3B UD-Q2_K_XL):
  RAM_GB 2.5: 19 experts a layer (0.82 GB of cache), 1.36 GiB at most in use
  RAM_GB 3.2: 1.54 GB of cache, 1.98 GiB at most in use, and faster
so the engine used 0.6 GB beyond its cache, and leaving 0.7 GB free was still fine. Everything else is an ESTIMATE
from these two points: other cards and other models are not measured.
"""
import math

GB, GIB = 1_000_000_000, 1 << 30

ENGINE_GB = 0.62          # what the engine holds beyond its cache once the dense part is on the GPU
LOAD_GB = 0.2             # what its own count of the dense part has on top of the file's bytes
RESERVE_GB = 1.0          # left free for Windows and other programs, at least
RESERVE_SHARE = 0.08      # of all RAM, on bigger PCs
TIGHT_GB = 0.45           # below this Windows starts paging the cache out (measured)
VRAM_KEPT_GIB = 1.5       # of the free VRAM: the conversation, staging buffers and the display
COMMIT_SPARE_GB = 0.9     # beyond the cache and the GPU's part: the conversation, the CUDA context, and some room
VRAM_LEAST_GIB = 0.8      # below this the GPU is not worth starting
MIN_COMPUTE = 7.5         # GTX 16 series; the shipped GPU code has nothing older

ENGINE_ARCHES = ("qwen35moe", "qwen3moe", "qwen3next", "qwen35", "qwen3", "flint", "muse-spark", "lfm3")


class Plan(dict):
    """ok, problems (why it will not run), warnings, env (settings for the engine), cache_gb, slots, gpu,
    short (memory is so low that closing other programs would help)"""


def facts_of(reader):
    """What the planner needs to know about a model, from its GGUF header (packed or not)."""
    meta, arch = reader.metadata, reader.metadata.get("general.architecture") or "?"
    number = lambda key: int(meta.get(f"{arch}.{key}") or 0)
    layers = number("block_count") - number("nextn_predict_layers")
    experts = embed = head = total = 0
    for t in reader.tensors:
        name, size = t["name"], t["nbytes"]
        total += size
        if "_exps" in name:
            experts += size
        elif name == "token_embd.weight":
            embed = size
        elif layers > 0 and name.startswith(f"blk.{layers}."):
            head += size   # a drafting head, which stays unused
    return {"arch": arch, "name": meta.get("general.name") or "", "layers": layers, "experts": number("expert_count"),
            "topk": number("expert_used_count"), "expert_bytes": experts, "embed_bytes": embed,
            "dense_bytes": total - experts - embed - head}


def make_plan(facts, snap, use_gpu=True):
    """The settings for this model on this PC; never raises for a PC that is too small, it says so."""
    problems, warnings, env, short = [], [], {}, False   # short: closing other programs would help
    if facts["arch"] not in ENGINE_ARCHES:
        problems.append(f"this engine does not run the '{facts['arch']}' model family")
    if not snap["cpu"]["avx2"]:
        problems.append("the processor has no AVX2, which the engine needs")
    free, total = snap["ram"]["free"] / GB, snap["ram"]["total"] / GB
    dense, embed = facts["dense_bytes"] / GB, facts["embed_bytes"] / GB
    moe = facts["experts"] > 0 and facts["expert_bytes"] > 0

    vram = 0.0
    cards = [(i, g) for i, g in enumerate(snap["gpus"]) if g["compute"] >= MIN_COMPUTE]
    if use_gpu and cards:
        index, card = max(cards, key=lambda c: c[1]["free"])
        vram = math.floor((card["free"] / GIB - VRAM_KEPT_GIB) * 10) / 10
        if vram < VRAM_LEAST_GIB:
            warnings.append(f"only {card['free'] / GIB:.1f} GB of GPU memory is free, so the GPU is not used")
            vram = 0.0
        elif index:
            env.update(COLI_GPUS=str(index), CUDA_DEVICE_ORDER="PCI_BUS_ID")   # nvidia-smi's numbering
    elif use_gpu:
        warnings.append("the NVIDIA card is older than the GTX 16 series, so it is not used" if snap["gpus"]
                        else "no NVIDIA card found")
    if vram:
        env["CUDA_EXPERT_GB"] = f"{vram:.1f}"
    else:
        env["COLI_CUDA"] = "0"
        warnings.append("running on the processor only, which is much slower")
    on_gpu = bool(vram) and dense <= vram * GIB / GB
    if vram and not on_gpu:
        warnings.append("the model's dense part does not fit the GPU, so part of it runs on the processor")

    in_ram = ENGINE_GB + (0 if on_gpu else dense)
    reserve = max(RESERVE_GB, RESERVE_SHARE * total)
    slots = cache = 0
    if moe:
        slot = facts["expert_bytes"] / GB / (facts["layers"] * facts["experts"])
        least = min(facts["topk"] or 1, facts["experts"]) * facts["layers"] * slot   # one token's experts
        cache = min(facts["expert_bytes"] / GB, max(least, free - in_ram - reserve))
        need = in_ram + least + TIGHT_GB
        env["RAM_GB"] = f"{dense + embed + LOAD_GB + cache:.2f}"
        slots = min(facts["experts"], int(cache / (facts["layers"] * slot) + 1e-6))
        if free >= need and free - in_ram - cache < min(reserve, RESERVE_GB) - 0.05:
            warnings.append("memory is tight: closing other programs will make it faster")
            short = True
    else:
        need = in_ram + TIGHT_GB
    need = max(need, dense + embed + 0.3)   # the dense part passes through RAM while the model loads
    if free < need:
        problems.append(f"about {need:.1f} GB of free RAM is needed and {free:.1f} GB is free")
        short = True
    # Windows promises memory only up to RAM plus page file, and what is on the GPU counts too (measured 29 December
    # 2026: 0.54 GB on the card took 0.54 GB). A page file can grow, so this warns; it does not refuse.
    promised = in_ram + cache + vram * GIB / GB + COMMIT_SPARE_GB
    left = snap["ram"].get("commit_free", 0) / GB
    if 0 < left < promised:
        short = True
        warnings.append(f"Windows has {left:.1f} GB left to give (RAM plus page file) and this may need {promised:.1f} GB. "
                        "If the model stops, close programs, or free space on the drive that holds the page file")
    if snap["power"]["on_battery"]:
        warnings.append("on battery: plug in for full speed")
    return Plan(ok=not problems, problems=problems, warnings=warnings, env=env, cache_gb=round(cache, 2),
                slots=slots, gpu=bool(vram), need_ram_gb=round(need, 2), vram_gb=vram, short=short)
