# SpareCore engine

Runs a mixture-of-experts model that is bigger than your graphics card and your free RAM, on a laptop. The dense
part and some of the experts sit in VRAM, more experts sit in a small RAM cache, and the rest are read from the SSD
as they are needed. Chat with it in the terminal, or connect your tools to its OpenAI-compatible endpoint.

**It writes about 2.6 times as fast as llama.cpp** with Qwen3.6-35B-A3B (2-bit) on a laptop with a 4 GB GTX 1650 and
2.7 GB of free RAM: 11.5 tokens a second against 4.3. That is one PC, one model and two runs; see
[Measured speed](#measured-speed) for how. Reading long prompts is still slow, see [Working on](#working-on).

It is a modified version of [Colibri](https://github.com/JustVugg/colibri) (Apache 2.0). See `NOTICE`.

Created by Avichal Khanna, based on Colibri.

Tested so far: Windows 11, a 4 GB NVIDIA GTX 1650, and one model, Qwen3.6-35B-A3B (UD-Q2_K_XL). Text only.

## Install

You need 64-bit Windows 10 or 11, a processor with AVX2, and an NVIDIA card (GTX 16 series or newer) with its driver.
Nothing else: Python and the CUDA runtime come with it. In PowerShell:

    irm https://raw.githubusercontent.com/AvichalKhanna/sparecore/main/install.ps1 | iex

It installs for your user only, without admin rights, and checks the download's SHA-256. If you would rather not run
a script from the internet, take the zip from the Releases page, unpack it, and use `sparecore.cmd` in it. The
programs are not signed, so Windows may warn you about them.

Then open a new terminal and start with `sparecore chat qwen3.6`. It downloads 12.6 GB and needs 25.4 GB of free disk
space while it prepares the model. To only check that everything works, `sparecore chat qwen3-0.6b` is 0.4 GB.

## Use

    sparecore list                    the models it can download, and whether they fit this PC right now
    sparecore chat qwen3.6            download (it asks first), prepare, start, and talk to it in this window
    sparecore run qwen3.6             the same without the chat: an address for your tools
    sparecore run D:\my-model.gguf    a GGUF file you already have (for a split model, any one of its parts)
    sparecore status                  free RAM and GPU memory, and the programs using the most RAM
    sparecore remove qwen3.6          delete a downloaded model
    sparecore models E:\models        keep models in another folder

Before it starts, it looks at the RAM and GPU memory that are free and picks the engine's memory settings from them.
If the model does not fit, it says what is missing. `--dry-run` shows the settings without starting.

A mixture-of-experts model is rewritten once so that each expert is one read from the SSD instead of three. The
weights are copied as they are. While that happens it needs about twice the model's size in free disk space
(Qwen3.6: 25.4 GB), and afterwards once. A large part of the speed comes from this step; `--link` skips it.

`sparecore chat` stops the model when you leave, unless `sparecore run` had started it in another window. When a
conversation outgrows the context, the model summarizes the oldest messages.

The endpoint is `http://127.0.0.1:8080/v1`. Any tool that takes an OpenAI-compatible base URL can use it. If the tool
insists on an API key, type anything. The model name is shown when it is ready.

- `--port 9000` uses another port.
- `--ctx 16384` sets the context length in tokens. The default is 8192 on the tested PC, which is too short for most
  coding agents, so use 16384 or more for them.
- A long first prompt is slow, about 75 tokens a second on the tested PC. The coding agent opencode opens every new
  session with about 7,400 tokens of instructions, so its first reply took about 100 seconds. After that the replies
  in the same session began within 2 to 7 seconds, because the engine keeps what it has already read.
- The endpoint answers this PC only. Ctrl+C stops it.

## Models

| Family | Status |
|---|---|
| Qwen3.6 and Qwen3.5 MoE | Qwen3.6-35B-A3B checked by us; others experimental |
| Qwen3 MoE, Qwen3-Coder, Qwen3-Next, Qwen3-Coder-Next | experimental |
| Dense Qwen3, Qwen3.5 and Qwen3.8-27B, Flint, Muse Spark, LFM3 (text) | experimental |

Experimental means that the engine supports it and we have not checked its output and speed on a full model. The
speedups are for mixture-of-experts models; a dense model has to fit in your memory and gains little here.

opencode, in `opencode.json`:

    {
      "provider": {
        "sparecore": {
          "npm": "@ai-sdk/openai-compatible",
          "options": { "baseURL": "http://127.0.0.1:8080/v1", "apiKey": "local" },
          "models": { "MODEL_NAME": { "tool_call": true } }
        }
      },
      "model": "sparecore/MODEL_NAME"
    }

## Working on

- **Reading prompts faster.**
- **A better KV cache**: smaller, and kept between sessions, so that a new session does not start over.
- **Linux.**
- **Apple Silicon**, with Metal.
- **Intel and AMD graphics cards**, with Vulkan.
- Checking more models, and more PCs.

None of these work yet. This version is for Windows and NVIDIA cards.

## Build it yourself

You need MSYS2 with mingw-w64 GCC, the NVIDIA CUDA Toolkit 12.x, Visual Studio 2022 with the C++ tools, and
Python 3.10 or newer (no extra packages). `build.bat` puts the programs in `build\`, compiled for this PC's processor;
`sparecore.cmd` then runs from the source folder. If GCC is not on your PATH, set `MSYS2_ROOT` to your MSYS2 folder
first. `tools\make_release.py` makes the release zip, and `python tests\test_app.py` runs the launcher's tests.

## Settings

The settings below are built in. To change one, set an environment variable with the same name before you start;
yours wins. The engine prints the settings it uses on its first line, with `(changed)` after the ones you changed.
They all live in `src/sparecore_defaults.h`. The `sparecore` command chooses `RAM_GB` and
`CUDA_EXPERT_GB` itself, from what is free, unless you set them.

| Setting | Default | What it does |
|---|---|---|
| `COLI_CUDA` | 1 | use the NVIDIA card |
| `CUDA_EXPERT_GB` | 2.5 | VRAM the engine may use for the model, in GB |
| `COLI_CUDA_CHAIN_ROWS` | 2048 | prompt tokens processed per chunk |
| `COLI_CUDA_CHAIN_MOE` | 1 | runs the experts inside the GPU's step |
| `MINE_FRAME_TRIM` | 1 | fewer GPU launches per token |
| `Q36_GREEDY_CARD` | 1 | picks the token on the GPU when temperature is 0 |
| `MINE_GPU_AWAKE` | 0 | no keep-alive work on the GPU |
| `MINE_OFFER` | 3 | cheaper swaps of experts into VRAM |
| `RAM_GB` | 2.5 | the RAM budget the expert cache is sized from, in GB |
| `MINE_EMBED_DISK` | 1 | reads the embedding table from disk, so the RAM holds more experts |
| `MINE_EVICT` | want | the rule for which expert leaves the RAM cache |
| `MINE_AUTOCAP` | 0 | 1 lets the RAM cache grow and shrink with free RAM |
| `MINE_CAP_LAYERS` | 0 | every layer gets the same number of cache slots |
| `MINE_HEAT_AUTO` | 0 | no warm start from earlier runs, because that changes the text |
| `COLI_KV_PLAN` | 0 | conversation memory grows as needed |
| `MINE_DIRECT` | 1 | direct SSD reads that skip the Windows file cache |
| `MINE_PF` | 1 | reads experts for the next layer ahead of time |
| `MINE_OVL` | 1 | computes the experts already in RAM while the others are being read |
| `GQ_Q8K` | 1 | the faster CPU code for the experts |
| `COLI_HIGH_QOS` | 1 | stops Windows from slowing the engine down in the background |

These values were tuned for a PC with 4 GB of VRAM and 8 GB of RAM. The sizes `sparecore` picks for other PCs are
estimates from that one.

With `MINE_AUTOCAP=0` the RAM cache never gives memory back. If long conversations make your PC run short of RAM, set
`MINE_AUTOCAP=1`, or use a smaller `RAM_GB` or `--ctx`.

## Measured speed

Milliseconds per generated token, lower is better:

| Engine | First run | Second run |
|---|---|---|
| SpareCore engine | 84.5 | 90.0 |
| llama.cpp | 221.7 | 243.3 |
| Colibri | 257.3 | 309.3 |

How it was measured:

- One laptop: 4 GB GTX 1650, 6-core CPU, 8 GB of RAM with exactly 2700 MB free at the start of every run.
- Qwen3.6-35B-A3B UD-Q2_K_XL, one 48-token prompt, 128 tokens at temperature 0. The time to read the prompt is not included.
- SpareCore engine read the packed model. llama.cpp and Colibri read the original GGUF file.
- llama.cpp kept all experts on the CPU (`-ngl 99 -ncmoe 40 -fa on -ctk q8_0 -ctv q8_0 -t 6 -c 1024`).
- Versions: llama.cpp commit a4e4ef8 (9 December 2026) and Colibri commit 3f367b9 (6 December 2026). Newer versions may be faster.
- In this comparison SpareCore engine was compiled for that PC's processor, with `RAM_GB` 2.5. The download is compiled
  for any AVX2 processor. Timed on 29 December 2026 on the same PC, with 2000 MB of RAM free, it took 84.7 and
  85.7 ms, and wrote the same text. The other engines were not run again that day.
- Two runs per engine, one model and one PC. Other PCs and models will give other numbers.
- SpareCore engine's most RAM in use was 1.36 to 1.37 GB.

The text was identical, character for character, to our own earlier build of this engine. It was not compared with
the text llama.cpp writes.
