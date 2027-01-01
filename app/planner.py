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

Vulkan (Intel, AMD) and Metal (Apple Silicon) plans use the same constants and are ESTIMATES throughout. An integrated
GPU is left out unless the user asks: it reads the same RAM as the processor, and Qwen3.6 on an Intel Iris Xe decoded
2.1 tokens a second on the processor and 1.7 to 2.1 with Vulkan (measured by the Colibri project).
"""
import math
import os

GB, GIB = 1_000_000_000, 1 << 30

ENGINE_GB = 0.62          # what the engine holds beyond its cache once the dense part is on the GPU
LOAD_GB = 0.2             # what its own count of the dense part has on top of the file's bytes
RESERVE_GB = float(os.environ.get("SPARECORE_RESERVE_GB") or 1.0)   # left free for the system and other programs, at least
RESERVE_SHARE = 0.08      # of all RAM, on bigger PCs
METAL_ROOM_GB = 0.25      # a Mac reading the whole model in place: left free beyond the model and the engine
TIGHT_GB = 0.45           # below this Windows starts paging the cache out (measured)
WDDM_KEPT_GIB = 0.8       # Windows: of a card's VRAM, what CUDA does not get (GTX 1650 4 GB: 3.3 GB to CUDA)
KV_SCRATCH_GIB = 0.15     # beside the weights and the KV cache: the chain's buffers at 256-row prompt chunks
VRAM_KEPT_GIB = 1.5       # of the free VRAM: the conversation, staging buffers and the display
COMMIT_SPARE_GB = 0.9     # beyond the cache and the GPU's part: the conversation, the CUDA context, and some room
VRAM_WHOLE_KEPT_GIB = 0.6 # a model with no experts that fits whole: the KV cache, the chain's buffers and the display
DEFAULT_CTX = 8192        # the engine's context where none is given (Q36_MAXT)
CONTEXTS = (32768, 16384)  # tried in turn when the user gives no --ctx: the largest whose KV cache fits (else DEFAULT_CTX)
KV_SHARE = 0.5            # of the memory left after the model, the engine and the reserve: what the KV cache may take
MULTI_CHATS = 4           # conversations at once where the whole model is on the card (the engine runs as many as its
                          # memory holds, the others wait; a model split across memory takes one)
VRAM_LEAST_GIB = 0.8      # below this the GPU is not worth starting
MIN_COMPUTE = 7.5         # GTX 16 series; the shipped GPU code has nothing older
VULKAN_KEPT_GIB = 1.3     # of a Vulkan card's free memory: the engine keeps 1 GiB back itself, and the conversation
INTEL = 0x8086            # its PCI vendor number
METAL_ARCHES = ("qwen35moe", "qwen3next", "qwen3moe")   # what the Metal engine runs; the others use the processor on a Mac

ENGINE_ARCHES = ("qwen35moe", "qwen3moe", "qwen3next", "qwen35", "qwen3", "flint", "muse-spark", "lfm3")


class Plan(dict):
    """ok, problems (why it will not run), warnings, env (settings for the engine), cache_gb, slots, gpu,
    short (memory is so low that closing other programs would help), machine (what this PC has free and where the
    model's parts go, for the lines at start)"""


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
    heads, kv_heads = number("attention.head_count"), number("attention.head_count_kv")
    key = number("attention.key_length") or (number("embedding_length") // heads if heads else 0)
    value = number("attention.value_length") or key
    every = number("full_attention_interval")   # hybrid models (Qwen3.6): one attention layer in `every`, the rest keep no KV
    kv_layers = layers // every if every > 1 else layers
    kv_token = kv_layers * (kv_heads or heads) * (key + value) * 2   # bytes a position of a float16 KV cache, all layers
    return {"arch": arch, "name": meta.get("general.name") or "", "layers": layers, "experts": number("expert_count"),
            "kv_token_bytes": kv_token,
            "topk": number("expert_used_count"), "expert_bytes": experts, "embed_bytes": embed,
            "dense_bytes": total - experts - embed - head}


def _vulkan(facts, cards, igpu, env, warnings):
    """Settings for the best Vulkan card: (GiB of its memory in use, whether that memory is the computer's RAM)."""
    usable = [g for g in cards if igpu or not g["integrated"]]
    if not usable:
        if cards:
            warnings.append(f"{cards[0]['name']} is part of the processor and shares its memory, so it is not used: it is "
                            "rarely faster (--igpu tries it)")
        return 0.0, False
    card = max(usable, key=lambda g: (not g["integrated"], g["free"]))
    settings = {"COLI_CUDA": "0", "COLI_VULKAN": "1", "COLI_VK_DEV": card["id"]}
    if card["integrated"]:
        if card["vendor"] == INTEL:
            settings["COLI_VK_CHAIN"] = "0"   # the dense part on the processor: faster on the Iris Xe
        env.update(settings)
        warnings.append(f"{card['name']} shares the computer's RAM; without --igpu it may be faster")
        return 0.1, True
    vram = math.floor((card["free"] / GIB - VULKAN_KEPT_GIB) * 10) / 10
    if vram < VRAM_LEAST_GIB or facts["dense_bytes"] > vram * GIB:
        warnings.append(f"{card['name']} has {card['free'] / GIB:.1f} GB of free memory, too little for this model, so it is "
                        "not used")
        return 0.0, False
    env.update(settings)
    return vram, False


def pick_context(facts, free, total, dense, embed, on_gpu, moe, used, vram):
    """The context for a start with no --ctx: 32768, else 16384, else DEFAULT_CTX, the first whose KV cache (float16,
    kv_token_bytes a position) beyond DEFAULT_CTX's takes at most KV_SHARE of the RAM left after the engine, the
    model's part in RAM, one token's experts and the reserve; and, for a model held whole on the card, whose cache in
    int8 (the paged KV) fits the card beside it. The engine allocates KV rows as a conversation grows, so a larger
    ceiling costs nothing until a conversation is that long; the squeeze starts before it is full."""
    kv = facts.get("kv_token_bytes") or 0
    if not kv:
        return DEFAULT_CTX
    room = free - ENGINE_GB - (0 if on_gpu else dense) - max(RESERVE_GB, RESERVE_SHARE * total)
    if moe:
        slot = facts["expert_bytes"] / GB / max(1, facts["layers"] * facts["experts"])
        room -= min(facts["topk"] or 1, facts["experts"]) * facts["layers"] * slot
    card = None
    if used and vram and not moe and on_gpu:
        card = used.get("free", 0) / GIB - (WDDM_KEPT_GIB if os.name == "nt" else 0) - (dense + embed) * GB / GIB - KV_SCRATCH_GIB
    for c in CONTEXTS:
        if kv * (c - DEFAULT_CTX) / GB <= KV_SHARE * max(0.0, room) and (card is None or kv * c / 2 / GIB <= card):
            return c
    return DEFAULT_CTX


def make_plan(facts, snap, use_gpu=True, backends=("cuda",), igpu=False, ctx=None):
    """The settings for this model on this PC; never raises for a PC that is too small, it says so.
    backends: what the engine was built with ("cuda", "vulkan", "metal"); igpu: use a GPU inside the processor too."""
    problems, warnings, env, short = [], [], {}, False   # short: closing other programs would help
    if facts["arch"] not in ENGINE_ARCHES:
        problems.append(f"this engine does not run the '{facts['arch']}' model family")
    if not snap["cpu"]["avx2"]:
        problems.append("the processor is too old: it lacks AVX2 (on ARM: the dot product instructions), which the engine needs")
    free, total = snap["ram"]["free"] / GB, snap["ram"]["total"] / GB
    dense, embed = facts["dense_bytes"] / GB, facts["embed_bytes"] / GB
    moe = facts["experts"] > 0 and facts["expert_bytes"] > 0

    vram, shared, metal = 0.0, False, False   # shared: the GPU's memory is the computer's RAM
    used = None                                # the GPU the plan uses
    nvidia = [g for g in snap["gpus"] if g.get("api", "cuda") == "cuda"]
    vulkan = [g for g in snap["gpus"] if g.get("api") == "vulkan"]
    cards = [(i, g) for i, g in enumerate(nvidia) if g["compute"] >= MIN_COMPUTE]
    if use_gpu and any(g.get("api") == "metal" for g in snap["gpus"]):
        metal = shared = facts["arch"] in METAL_ARCHES and moe
        used = next(g for g in snap["gpus"] if g.get("api") == "metal") if metal else None
        if not metal:
            warnings.append("this model family does not run on the Mac's GPU yet")
    elif use_gpu and cards:
        index, card = max(cards, key=lambda c: c[1]["free"])
        vram = math.floor((card["free"] / GIB - VRAM_KEPT_GIB) * 10) / 10
        # a model with no experts whose dense part and output layer fit whole: the budget is that, not the free VRAM less
        # 1.5 GiB. One matrix left on the CPU keeps the CUDA chain off for every layer (measured, Qwen3-4B on a
        # GTX 1650: the 1.5 GiB kept back left 2.3 GiB, three matrices short; 13 tok/s, with the budget 47 tok/s)
        whole = math.ceil(((dense + embed) * GB / GIB + 0.15) * 10) / 10
        if not moe and vram < whole <= card["free"] / GIB - VRAM_WHOLE_KEPT_GIB:
            vram = whole
        if vram < VRAM_LEAST_GIB:
            warnings.append(f"only {card['free'] / GIB:.1f} GB of GPU memory is free, so the GPU is not used")
            vram = 0.0
        elif index:
            env.update(COLI_GPUS=str(index), CUDA_DEVICE_ORDER="PCI_BUS_ID")   # nvidia-smi's numbering
        used = card if vram else None
    elif use_gpu and vulkan:
        vram, shared = _vulkan(facts, vulkan, igpu, env, warnings)
        used = next((g for g in vulkan if g.get("id") == env.get("COLI_VK_DEV")), None)
    elif use_gpu:
        warnings.append("the NVIDIA card is older than the GTX 16 series, so it is not used" if nvidia
                        else "no NVIDIA card found" if tuple(backends) == ("cuda",)
                        else "no graphics card found that this build can use")
    gpu = bool(vram) or metal
    if vram and "COLI_VULKAN" not in env:
        env["CUDA_EXPERT_GB"] = f"{vram:.1f}"
    if not vram:
        env["COLI_CUDA"] = "0"
    if not gpu:
        if "metal" in backends:
            env["COLI_METAL"] = "0"
        warnings.append("running on the processor only, which is much slower" if not vulkan or igpu
                        else "running on the processor only")
    if shared:
        vram = 0.0   # counted as RAM below
    on_gpu = bool(vram) and dense <= vram * GIB / GB
    # several conversations at once share each read of the weights: where the whole model is on the card (measured
    # 31 December 2026, Qwen3-4B Q4_K_M on a GTX 1650: 52 tok/s for one, 63 in all for two). The engine keeps each one's
    # KV cache on the card while there is room and holds a prompt's chunks to 256 rows so a long one fits beside them
    # (the same prompt time: 6.83 s against 6.87 for 1000 tokens). A model split across memory takes one: there the
    # others' state went through the host and the engine ran out of memory. "multi" in the plan: the server's slots.
    if ctx is None:   # no --ctx: the largest context whose float16 KV cache fits beside the model, else the engine's 8192
        ctx = pick_context(facts, free, total, dense, embed, on_gpu, moe, used, vram)
        if ctx != DEFAULT_CTX:
            env["Q36_MAXT"] = str(ctx)
    kv_extra = max(0, (facts.get("kv_token_bytes") or 0) * ((ctx or DEFAULT_CTX) - DEFAULT_CTX) / GB)   # kept out of the expert cache
    whole_on_card = bool(vram) and not moe and not shared and "COLI_VULKAN" not in env and dense + embed <= vram * GIB / GB
    multi = MULTI_CHATS if whole_on_card else 1
    # each conversation's KV cache is also held in RAM at the full context (the engine allocates them at start and
    # stops if it cannot: 4 x 1.12 GiB at 8192 positions on a laptop with 2.4 GB free). As many as RAM holds
    per_chat = facts.get("kv_token_bytes", 0) * (ctx or DEFAULT_CTX) / GB
    if multi > 1 and per_chat > 0:
        room = free - ENGINE_GB - max(RESERVE_GB, RESERVE_SHARE * total)
        multi = max(1, min(multi, int(room / per_chat)))
    env["COLI_KV_SLOTS"] = str(multi)
    if multi > 1:
        env.update(COLI_CUDA_CHAIN_ROWS="256", SC_CONV_SPARE_MB="160")
    elif moe and vram and facts["arch"] == "qwen35moe" and "COLI_VULKAN" not in env:
        # Qwen3.6 (ten attention layers, a small KV cache) on an NVIDIA card: each prompt chunk streams every used expert
        # from the disk once, so fewer, larger chunks read less. Measured 1 January 2027 on a 4 GB GTX 1650, Qwen3.6-35B-A3B
        # UD-Q2_K_XL: the harness's 4372-token prompt 24.5 / 26.6 s at 2048 rows a chunk, 20.1 / 19.8 s at 3072; a
        # 7492-token one 36.3 s against 32.5. Not for qwen3moe: Qwen3-Coder-30B at 3072 ran out of memory for its KV
        # cache on the second request; 4608 rows ran out of device memory on Qwen3.6 too
        env["COLI_CUDA_CHAIN_ROWS"] = "3072"
    # one conversation whose float16 KV cache at the context does not fit beside the weights: the cache as int8 on the
    # card (the paged KV, every position read: MINE_QUEST_TOK = the context, so no position is skipped), prompts in
    # 256-row chunks and no prompt store. Measured 1 January 2027, Qwen3-4B Q4_K_M on a 4 GB GTX 1650 under Windows:
    # CUDA sees 3.3 of the 4 GB (WDDM keeps the rest), 1.06 GB free after the weights; the harness's 4218-token
    # prompt at 8192 positions (1.13 GB of float16 cache) stopped the engine every time, with int8 (0.56 GB) it ran.
    kv_paged = False
    if whole_on_card and multi == 1 and used and facts.get("kv_token_bytes"):
        positions = ctx or DEFAULT_CTX
        kv16 = facts["kv_token_bytes"] * positions / GIB
        room = (used or {}).get("free", 0) / GIB - (WDDM_KEPT_GIB if os.name == "nt" else 0) - (dense + embed) * GB / GIB - KV_SCRATCH_GIB
        if kv16 > room:
            kv_paged = True
            env.update(SPARECORE_KV_PAGED="1", MINE_QUEST_TOK=str(positions), COLI_CUDA_CHAIN_ROWS="256")
            # the prompt store (a new conversation, a helper, reuses the system prompt's rows) with a budget RAM
            # holds: half of what is left after the engine and the reserve, at most 768 MiB (the harness's 4K-token
            # system prompt takes 589); under 256 MiB it stays off
            store_mb = int((free - ENGINE_GB - max(RESERVE_GB, RESERVE_SHARE * total)) * GB / 2 ** 20 / 2)
            store_mb = min(768, store_mb)
            env["COLI_PREFIX_STORE_MB"] = str(store_mb) if store_mb >= 256 else "0"
            if store_mb < 256:
                env["COLI_PREFIX_STORE"] = "0"
            if kv16 / 2 > room:
                warnings.append(f"the context of {positions} positions barely fits the GPU beside the model; "
                                f"a smaller --ctx is safer")
    if vram and not on_gpu:
        warnings.append("the model's dense part does not fit the GPU, so part of it runs on the processor")

    in_ram = ENGINE_GB + (0 if on_gpu else dense)
    reserve = max(RESERVE_GB, RESERVE_SHARE * total)
    slots = cache = 0
    if moe:
        slot = facts["expert_bytes"] / GB / (facts["layers"] * facts["experts"])
        least = min(facts["topk"] or 1, facts["experts"]) * facts["layers"] * slot   # one token's experts
        cache = min(facts["expert_bytes"] / GB, max(least, free - in_ram - reserve - kv_extra))
        need = in_ram + least + TIGHT_GB
        env["RAM_GB"] = f"{dense + embed + LOAD_GB + cache:.2f}"
        slots = min(facts["experts"], int(cache / (facts["layers"] * slot) + 1e-6))
        # The Mac's GPU reads the experts in place from the model file when all of it fits in memory: nothing is copied,
        # and the file's pages count as free already (macOS counts cached files as free), so it needs the model, the
        # engine and a little room, not the cache's 1 GB or more on top. The pages are the file's, unchanged: short of
        # memory, macOS drops some and reads them again, where the cache's copies would be compressed or swapped. So
        # in place is the lighter of the two whenever the model fits, and it waits for the GPU once a word, not each
        # layer. (30 December 2026: a 24 GB Mac, 17.4 GB free, a 16.4 GB model kept 1.5 GB on the SSD with 1 GB.)
        resident = metal and dense + embed + facts["expert_bytes"] / GB + ENGINE_GB + METAL_ROOM_GB <= free
        if resident:
            cache = facts["expert_bytes"] / GB
            env["QWEN36_RESIDENT"] = "1"
        if metal:
            env["QWEN_EXPERT_CACHE_BYTES"] = str(int(cache * GB))   # the Metal engine's own cache, for all layers
        if not resident and free >= need and free - in_ram - cache < min(reserve, RESERVE_GB) - 0.05:
            warnings.append("memory is tight: closing other programs will make it faster")
            short = True
    else:
        need, resident = in_ram + TIGHT_GB, False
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
    experts = facts["expert_bytes"] / GB if moe else 0.0
    on_card = max(0.0, vram * GIB / GB - dense) if vram and on_gpu else 0.0   # experts in the card's own memory
    # in GB of 10^9 bytes, as the rest of the plan; the lines at start show them as the system does (cli.where_it_goes)
    machine = {"ram_free_gb": free, "ram_total_gb": total, "shared": shared,
               "gpu": used and {"name": used["name"], "free_gb": used.get("free", 0) / GB, "total_gb": used.get("total", 0) / GB},
               "model_gb": dense + embed + experts, "dense_gb": dense, "experts_gb": experts,
               "dense_on_gpu": on_gpu or metal, "experts_on_card_gb": min(on_card, experts),
               "experts_from_ssd_gb": max(0.0, experts - cache - on_card), "resident": resident}
    return Plan(ok=not problems, problems=problems, warnings=warnings, env=env, cache_gb=round(cache, 2), multi=multi,
                slots=slots, gpu=gpu, need_ram_gb=round(need, 2), vram_gb=vram, short=short, machine=machine)
