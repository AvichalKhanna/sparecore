<p align="center">
  <img src="assets/logo.svg" width="520" alt="SpareCore">
</p>

---

<h3 align="center">You don't need a bigger GPU. You need a better engine.</h3>

<p align="center">
  <a href="https://github.com/AvichalKhanna/sparecore/releases/latest"><img src="https://img.shields.io/github/v/release/AvichalKhanna/sparecore?label=download&color=22a06b" alt="Download"></a>
  <a href="https://avichalkhanna.github.io/sparecore/"><img src="https://img.shields.io/badge/website-visit-22a06b" alt="Website"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/AvichalKhanna/sparecore?color=555" alt="Apache 2.0 license"></a>
  <a href="https://github.com/AvichalKhanna/sparecore/stargazers"><img src="https://img.shields.io/github/stars/AvichalKhanna/sparecore" alt="GitHub stars"></a>
</p>

SpareCore is a free, open source engine that runs large AI models on ordinary laptops. It is built for small PCs. It shares the model between your graphics card, RAM and SSD, so a model can run even when it is too big for your memory. It works on your own computer, so your chats stay there.

⭐ **Good AI shouldn't need an expensive PC. If you agree, star this repo** and help more people find SpareCore.

## Install

**Windows:** open PowerShell and paste this:

```powershell
irm https://raw.githubusercontent.com/AvichalKhanna/sparecore/main/install.ps1 | iex
```

**Mac with Apple Silicon, or Linux (new, experimental):** open a terminal and paste this. It builds SpareCore on your computer, which takes a minute or two:

```sh
curl -fsSL https://raw.githubusercontent.com/AvichalKhanna/sparecore/ports/install.sh | sh
```

When the install finishes, SpareCore shows its commands and starts at once with the best model already on your PC (it looks in the usual folders, such as LM Studio's and Downloads, in about a second). With none, it offers a small one. Later, type `sparecore` to see every command, or start chatting:

```
sparecore chat qwen3.6
```

It asks before it downloads the model (12.6 GB). To try something small first, use `sparecore chat qwen3-0.6b` (0.4 GB).

**You need** about 2.1 GB of free RAM and an SSD with 25.4 GB free for the setup of Qwen3.6, and one of these:

- **Windows** 10 or 11 (64-bit) with an NVIDIA card (GTX 16 series or newer)
- **Mac** with Apple Silicon (M1 or newer), Apple's command line tools and [Homebrew](https://brew.sh)
- **Linux** on a 64-bit PC, with GCC, make, git and Python 3.10 or newer. It uses your graphics card through Vulkan (Intel, AMD, NVIDIA) or CUDA when their tools are installed, and tells you what to add.

On a Mac, we measured it on one MacBook Pro with an M5 Pro and 24 GB: Qwen3-30B-A3B at IQ4_XS writes 87.5 tokens a second, on battery, with every expert in memory (`sparecore bench`, the speed while writing; the time to read the question is not counted). `sparecore bench` also finds the fastest settings for your Mac and keeps them. Other Macs, Linux speeds and Intel graphics cards are not measured yet. [Tell us what you get](https://github.com/AvichalKhanna/sparecore/issues).

Prefer a file? [Download the zip](https://github.com/AvichalKhanna/sparecore/releases/latest) and run `sparecore.cmd` in it. The programs are not signed yet, so Windows may warn you.

## Benchmarks

**A 35B model at 12 to 16 tokens a second, on a laptop with a 4 GB GTX 1650 and 8 GB of RAM.** That is 2.8 times as fast as llama.cpp with both held to 2.5 GB of RAM, and 2.0 times with no limit. Both ran on their default settings.

<p align="center">
  <img src="assets/speed.svg" width="700" alt="Tokens written per second, both on default settings. Held to 2.5 GB of RAM: SpareCore 12.1, llama.cpp 4.4. No RAM limit: SpareCore 15.8, llama.cpp 7.8">
</p>

This is one laptop and one model, so yours will give other numbers. [How we measured it](docs/benchmarks.md)

## How it works

A large model like Qwen3.6-35B is made of thousands of small parts called experts, and each word needs only a few of them. SpareCore keeps the right ones close:

- **Graphics card:** the parts every word needs, and some of the most used experts
- **RAM:** other experts that were used recently
- **SSD:** the whole model, read only when a part is needed

It also rearranges the model file once, so each expert takes one read from the SSD instead of three. The model itself does not change.

## Use it

| Command | What it does |
|---|---|
| `sparecore` | every command, one line each |
| `sparecore chat qwen3.6` | chat in this window |
| `sparecore harness qwen3.6` | **experimental:** a coding agent in this window: it reads and writes files, runs commands, searches the web and remembers past sessions. `/models` in it shows your models and downloads more in the background while you keep chatting |
| `sparecore run qwen3.6` | start it for other apps |
| `sparecore list` | show the models, and whether they fit your PC |
| `sparecore status` | show your free memory |
| `sparecore remove qwen3.6` | delete a model |

<details>
<summary><b>More options</b></summary>

- `sparecore run D:\my-model.gguf` uses a GGUF file you already have. For a model split into several files, give any one of them.
- `sparecore models E:\models` keeps models on another drive.
- `--ctx 16384` sets the context length in tokens. The default is 8192 on the tested PC.
- `--port 9000` uses another port.
- `--dry-run` shows the settings without starting.
- `--link` skips rearranging the file. It saves disk space, but a large part of the speed comes from that step.

Every engine setting is in [docs/settings.md](docs/settings.md).

</details>

<details>
<summary><b>Connect opencode and other apps</b></summary>

`sparecore run qwen3.6 --ctx 16384` shows an address and the model's name. Any app that accepts an OpenAI-compatible address can use them. If it asks for an API key, type anything.

For opencode, put this in `opencode.json`:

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

opencode starts each session with about 7,400 tokens of instructions, so its first reply took about 100 seconds on the tested laptop. Later replies in the same session began within 2 to 7 seconds.

</details>

## Models

| Name | Good for | Download | Status |
|---|---|---|---|
| `qwen3.6` | chat, thinking and tools | 12.6 GB | **tested** |
| `qwen3-coder` | code | 14.7 GB | experimental |
| `qwen3-30b` | chat | 14.7 GB | experimental |
| `qwen3-coder-next` | code, needs a lot of disk space | 26.8 GB | experimental |
| `qwen3-0.6b` | checking that the install works | 0.4 GB | experimental |

Experimental means it should run, but we have not checked its answers and speed.

<details>
<summary><b>Exact versions, and other models you can bring</b></summary>

- **In the list:** Qwen3.6-35B-A3B (2-bit), Qwen3-Coder-30B-A3B (3-bit), Qwen3-30B-A3B (3-bit), Qwen3-Coder-Next-80B-A3B (2-bit), Qwen3-0.6B (4-bit)
- **Your own GGUF files, mixture of experts:** Qwen3.6, Qwen3.5, Qwen3, Qwen3-Coder, Qwen3-Next, Qwen3-Coder-Next
- **Your own GGUF files, dense:** Qwen3, Qwen3.5, Qwen3.8-27B, Flint, Muse Spark, LFM3 (text). These have to fit in your memory, and gain little here.

</details>

## Coming next

- Faster reading of long prompts (about 75 tokens a second today)
- A better KV cache, kept between sessions
- Speeds measured on more Macs, on Linux and on Intel graphics cards
- Intel and AMD graphics cards on Windows, through Vulkan, in the next release

## Questions

<details>
<summary><b>Will it be 2.8 times as fast on my PC?</b></summary>

We don't know yet. The gain should be largest when the model is much bigger than your memory. [Tell us what you get](https://github.com/AvichalKhanna/sparecore/issues), good or bad.

</details>

<details>
<summary><b>Will it wear out my SSD?</b></summary>

SSDs wear from writing, and while the model answers, SpareCore only reads it. The large writes happen once per model: the download, and the rearranged copy.

</details>

<details>
<summary><b>Are the answers as good as with other engines?</b></summary>

Rearranging the file does not change the model. We have not yet compared the answers with llama.cpp's. The default Qwen3.6 is a 2-bit version, which is less accurate than larger ones.

</details>

<details>
<summary><b>How do I remove it?</b></summary>

On Windows, run `uninstall.ps1` in its folder, `%LOCALAPPDATA%\Programs\SpareCore Engine`. Your models are kept, and it shows you where.

On Mac and Linux, run `rm -rf ~/.sparecore ~/.local/bin/sparecore`. Your models stay in `~/.local/share/SpareCore Engine`.

</details>

Something else? [Ask or report a problem](https://github.com/AvichalKhanna/sparecore/issues). You can also [build it yourself](docs/building.md).

## Credits and license

Created by Avichal Khanna. SpareCore is a modified version of [Colibri](https://github.com/JustVugg/colibri) by Vincenzo Fornaro, and would not exist without it. It is not made or endorsed by the Colibri authors. Thanks also to [llama.cpp](https://github.com/ggml-org/llama.cpp) for the GGUF format, to the Qwen team for its open models, and to Unsloth for the small versions of them.

Apache 2.0: see [LICENSE](LICENSE), [NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Each model keeps its own license.
