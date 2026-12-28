<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img src="assets/logo-light.svg" width="430" alt="SpareCore engine">
  </picture>
</p>

<h3 align="center">Run a 35B model on a laptop with a 4 GB graphics card.</h3>

<p align="center">
  <a href="#install"><b>Install</b></a> · <a href="#use-it">Use it</a> · <a href="#models">Models</a> ·
  <a href="#connect-your-tools">Tools</a> · <a href="#working-on">Working on</a> · <a href="#questions">Questions</a>
</p>

<p align="center">
  <a href="https://github.com/AvichalKhanna/sparecore/releases/latest"><img src="https://img.shields.io/github/v/release/AvichalKhanna/sparecore?label=download&color=b4470f" alt="Download"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/AvichalKhanna/sparecore" alt="Apache 2.0 license"></a>
  <img src="https://img.shields.io/badge/Windows-NVIDIA-555" alt="For Windows and NVIDIA cards">
  <a href="https://avichalkhanna.github.io/sparecore/"><img src="https://img.shields.io/badge/website-avichalkhanna.github.io%2Fsparecore-1f6feb" alt="Website"></a>
</p>

SpareCore is an open source engine for AI models that are bigger than your graphics card and your free RAM together. A
mixture-of-experts model uses only a few of its parts for each word. SpareCore keeps the busiest ones on the graphics
card and in RAM, and reads the others from the SSD when they are needed.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/speed-dark.svg">
    <img src="assets/speed-light.svg" width="740" alt="Tokens written per second on the same laptop: SpareCore 11.5, llama.cpp 4.3, Colibri 3.5">
  </picture>
</p>

**About 2.6 times as fast as llama.cpp at writing**, on the one laptop we tested. [How it was measured](docs/benchmarks.md)

## Install

In PowerShell:

```powershell
irm https://raw.githubusercontent.com/AvichalKhanna/sparecore/main/install.ps1 | iex
```

Then open a new terminal and start talking:

```powershell
sparecore chat qwen3.6
```

It asks before it downloads the model (12.6 GB). To try the install with something small first, use
`sparecore chat qwen3-0.6b` (0.4 GB).

No admin rights, and no Python or CUDA to set up. Prefer a file? **[Download the zip](https://github.com/AvichalKhanna/sparecore/releases/latest)**, unpack it
and run `sparecore.cmd`. The programs are not signed yet, so Windows may warn you.

### What you need

| | |
|---|---|
| **System** | 64-bit Windows 10 or 11 |
| **Graphics card** | NVIDIA, GTX 16 series or newer |
| **Processor** | with AVX2 |
| **Free RAM** | about 2.1 GB when it starts. On an 8 GB PC, close your browser first |
| **SSD** | for Qwen3.6, 25.4 GB free during setup and about half of that afterwards |

## Why SpareCore

- **Made for small PCs.** Built and tuned on a laptop with 4 GB of video memory and 8 GB of RAM.
- **Sets itself up.** It looks at the memory that is free and picks the settings. If a model does not fit, it says what is missing.
- **Arranged for your SSD.** It rewrites a model once, so each expert is one read instead of three. The weights stay the same.
- **Works with your tools.** It has an OpenAI-compatible address, so opencode and similar apps can use it.
- **Private and free.** The model runs on your PC and answers only your PC. Apache 2.0.

## Use it

| Command | What it does |
|---|---|
| `sparecore chat qwen3.6` | talk to the model in this window |
| `sparecore run qwen3.6` | start it for your tools |
| `sparecore run D:\my-model.gguf` | use a GGUF file you already have |
| `sparecore list` | show the models, and whether they fit this PC right now |
| `sparecore status` | show free memory and what is using it |
| `sparecore remove qwen3.6` | delete a downloaded model |
| `sparecore models E:\models` | keep models on another drive |

<details>
<summary><b>More options</b></summary>

- `--ctx 16384` sets the context length in tokens. The default is 8192 on the tested PC.
- `--port 9000` uses another port.
- `--dry-run` shows the settings without starting.
- `--link` skips the rewriting step. It saves disk space, but a large part of the speed comes from that step.
- For a model split into several files, give any one of them.
- Ctrl+C stops a reply in the chat, and stops the model in `sparecore run`.

Every engine setting is in [docs/settings.md](docs/settings.md).

</details>

## Models

| Name | Model | Download | Good for | Status |
|---|---|---|---|---|
| `qwen3.6` | Qwen3.6-35B-A3B, 2-bit | 12.6 GB | chat, thinking and tools | **tested** |
| `qwen3-coder` | Qwen3-Coder-30B-A3B, 3-bit | 14.7 GB | code and tools | experimental |
| `qwen3-30b` | Qwen3-30B-A3B, 3-bit | 14.7 GB | chat | experimental |
| `qwen3-coder-next` | Qwen3-Coder-Next-80B-A3B, 2-bit | 26.8 GB | code and tools | experimental |
| `qwen3-0.6b` | Qwen3-0.6B, 4-bit | 0.4 GB | checking that the install works | experimental |

Experimental means that the engine supports it, but we have not checked its answers and speed.

<details>
<summary><b>Your own GGUF files</b></summary>

These families should load. Only Qwen3.6-35B-A3B has been checked at full size.

- **Mixture of experts:** Qwen3.6, Qwen3.5, Qwen3, Qwen3-Coder, Qwen3-Next, Qwen3-Coder-Next
- **Dense:** Qwen3, Qwen3.5, Qwen3.8-27B, Flint, Muse Spark, LFM3 (text)

A dense model has to fit in your memory, and gains little here.

</details>

## Connect your tools

`sparecore run qwen3.6` shows an address and the model's name. Give both to any app that accepts an OpenAI-compatible
address. If it insists on an API key, type anything.

<details>
<summary><b>opencode</b></summary>

Start the model with `sparecore run qwen3.6 --ctx 16384`, then put this in `opencode.json`, with the model name it shows:

```json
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
```

opencode opens each session with about 7,400 tokens of instructions, so the first reply took about 100 seconds on the
tested laptop. Later replies in the same session began within 2 to 7 seconds.

</details>

## Working on

- [ ] **Reading long prompts faster.** It reads about 75 tokens a second today.
- [ ] **A better KV cache**, smaller and kept between sessions
- [ ] **Linux**
- [ ] **Apple Silicon**, with Metal
- [ ] **Intel and AMD graphics cards**, with Vulkan
- [ ] **More tested models and PCs**

## Questions

### How can it run a model that doesn't fit in my memory?

Qwen3.6-35B-A3B is made of thousands of small parts called experts, and each word uses only a few of them. SpareCore spreads
them over three places:

| Where | What it holds |
|---|---|
| **Graphics card** | the layers every word needs, and some of the most used experts |
| **RAM** | other experts that were used recently |
| **SSD** | all of them, read when they are needed |

### Will it be 2.6 times as fast on my PC?

We don't know yet. That number comes from one laptop and one model. The gain should be largest when the model is much
bigger than your memory. [Tell us what you get](https://github.com/AvichalKhanna/sparecore/issues), good or bad.

### Will it wear out my SSD?

SSDs wear from writing, and while the model answers, SpareCore only reads it. The large writes happen once per model: the
download, and the rewritten copy.

### Are the answers as good as with other engines?

Rewriting the file does not change the weights. We have not yet compared the answers with llama.cpp's. The default Qwen3.6
is a 2-bit version, which is less accurate than larger ones.

### How do I remove it?

Run `uninstall.ps1` in its folder, `%LOCALAPPDATA%\Programs\SpareCore Engine`. Your models are kept, and it shows you where.

## Help

[Report a problem](https://github.com/AvichalKhanna/sparecore/issues) · [Settings](docs/settings.md) · [Benchmarks](docs/benchmarks.md) · [Build it yourself](docs/building.md)

If SpareCore runs on your PC, a star helps other people find it, and your speed numbers help us even more.

## Credits

Created by Avichal Khanna. SpareCore engine is a modified version of [Colibri](https://github.com/JustVugg/colibri) by
Vincenzo Fornaro, and would not exist without it. It is not made or endorsed by the Colibri authors. Thanks also to
[llama.cpp](https://github.com/ggml-org/llama.cpp) for the GGUF format, to the Qwen team for its open models, and to Unsloth
for the small versions of them.

## License

Apache 2.0. See [LICENSE](LICENSE), [NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Each model keeps its
own license.
