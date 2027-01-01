<p align="center">
  <img src="assets/logo.svg" width="520" alt="SpareCore">
</p>

---

<h3 align="center">You don't need a bigger GPU. You need a better engine.</h3>

<p align="center">
  <a href="https://github.com/AvichalKhanna/sparecore/releases/latest"><img src="https://img.shields.io/github/v/release/AvichalKhanna/sparecore?label=download&color=22a06b" alt="Download"></a>
  <a href="https://avichalkhanna.github.io/sparecore/"><img src="https://img.shields.io/badge/website-visit-22a06b" alt="Website"></a>
  <a href="https://www.youtube.com/@SpareCore-Dev"><img src="https://img.shields.io/badge/YouTube-SpareCore--Dev-red?logo=youtube" alt="YouTube"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/AvichalKhanna/sparecore?color=555" alt="Apache 2.0 license"></a>
  <a href="https://github.com/AvichalKhanna/sparecore/stargazers"><img src="https://img.shields.io/github/stars/AvichalKhanna/sparecore" alt="GitHub stars"></a>
</p>

SpareCore is a free, open source engine that runs large AI models on ordinary laptops. It is built for small PCs. It shares the model between your graphics card, RAM and SSD, so a model can run even when it is too big for your memory. It works on your own computer, so your chats stay there.

⭐ **Good AI shouldn't need an expensive PC. If you agree, star this repo** and help more people find SpareCore.

## New in 0.1.28 (1 January 2027, Windows + NVIDIA)

- **Reads long prompts 3.8× as fast as llama.cpp.** Qwen3.6-35B read a 4,372-token prompt in 19.9 s on a 4 GB laptop GPU. llama.cpp at its best setting took 76.0 s. Writing speed is unchanged.
- **The context takes up to 3.37× less memory** on the 30B models, with the same answers and speed in our tests, so long chats stay on the graphics card.
- **A new coding agent screen.** It is full screen, with the input box pinned at the bottom and commands that open in a box over the chat. It also has helpers (sub-agents) for big jobs, a live `/memory` view, and one switch to allow every tool.
- **One build for GTX 10 to RTX 40 series cards.**
- **Mac (Apple Silicon): coming on 7 January 2027.** [What's coming, with dates](#whats-coming)

## Install

**Windows:** open PowerShell and paste this:

```powershell
irm https://raw.githubusercontent.com/AvichalKhanna/sparecore/main/install.ps1 | iex
```

**Mac (Apple Silicon):** comes on **7 January 2027**, with everything in 0.1.28.

**Linux (experimental):** open a terminal and paste this. It builds SpareCore on your computer, which takes a minute or two. It is still the previous version, without the faster prompt reading or the smaller context; the Linux build with them follows the Mac one.

```sh
curl -fsSL https://raw.githubusercontent.com/AvichalKhanna/sparecore/ports/install.sh | sh
```

**What happens next, by itself:**

1. **It checks your PC:** graphics card, RAM and free disk space. This takes about a second, and nothing is sent anywhere.
2. **It looks for models you already have**, in the usual folders such as LM Studio's and Downloads. If it finds one the engine runs, it starts the coding agent with it at once.
3. **If you have none**, it lists the models that fit your PC, with one recommended. Press Enter, and it downloads that one and starts the coding agent.

**After that, just type `sparecore`.** It opens the coding agent with the model you used last. Inside it, `/models` switches model or downloads another.

**You need** about 2.1 GB of free RAM and an SSD with 25.4 GB free for the setup of Qwen3.6, and one of these:

- **Windows** 10 or 11 (64-bit) with an NVIDIA card, GTX 10 series to RTX 40 series, and a recent NVIDIA driver. We tested on a GTX 1650 only; [tell us](https://github.com/AvichalKhanna/sparecore/issues) how other cards do. RTX 50 cards should work through the driver, but we have not tested them.
- **Linux** on a 64-bit PC, with GCC, make, git and Python 3.10 or newer. It uses your graphics card through Vulkan (Intel, AMD, NVIDIA) or CUDA when their tools are installed, and tells you what to add.

Linux speeds and graphics cards other than the GTX 1650 are not measured yet. [Tell us what you get](https://github.com/AvichalKhanna/sparecore/issues).

Prefer a file? [Download the zip](https://github.com/AvichalKhanna/sparecore/releases/latest) and run `sparecore.cmd` in it. The programs are not signed yet, so Windows may warn you.

## Benchmarks

All on one laptop: a 4 GB GTX 1650, 8 GB of RAM, Windows 11, a cold start and no saved prompt.

**Reading a prompt (new in 0.1.28).** This is how long you wait before the answer starts. It matters most for coding agents, which send thousands of tokens of instructions and files.

<p align="center">
  <img src="assets/prompt.svg" width="700" alt="Seconds to read a long prompt. Qwen3.6-35B, 4,372 tokens: llama.cpp 76.0, SpareCore 19.9. Qwen3-4B, 4,068 tokens: llama.cpp 32.5, SpareCore 12.2">
</p>

| Model | Prompt | llama.cpp, best setting | SpareCore 0.1.28 | Faster |
|---|---|---|---|---|
| Qwen3.6-35B-A3B (2-bit) | 4,372 tokens | 76.0 s (`-b 4096 -ub 4096`) | **19.9 s** | **3.8×** |
| Qwen3-4B (4-bit, fits the GPU) | 4,068 tokens | 32.5 s | **12.2 s** | **2.7×** |
| Qwen3-Coder-30B-A3B (3-bit) | – | – | – | – |

**Context memory (new in 0.1.28).** The context holds the conversation so far, and it has to fit next to the model in graphics memory.

<p align="center">
  <img src="assets/context.svg" width="700" alt="Context memory at 8,900 tokens on Qwen3-Coder-30B: llama.cpp default 875 MB (computed), SpareCore 296 MB (measured)">
</p>

| Model | Conversation | llama.cpp, default 16-bit | SpareCore 0.1.28 | Smaller |
|---|---|---|---|---|
| Qwen3-Coder-30B-A3B | 8,900 tokens | 875 MB (computed from the model) | **296 MB** (measured) | **3.0×** |
| Qwen3-30B-A3B | 8,900 tokens | 875 MB (computed from the model) | – | – |

A dash means we have not measured it yet.

For Qwen3.6, the answers match the previous version's closely: 98.4% of next-word choices are the same.

**Writing.** This is how fast the answer appears once it starts. 0.1.28 writes Qwen3.6 at the same speed as the previous version (10.4 and 10.2 tokens a second in alternating runs after the same long prompt).

**A 35B model at 12 to 16 tokens a second.** That is 2.8 times as fast as llama.cpp with both held to 2.5 GB of RAM, and 2.0 times with no limit. Both ran on their default settings.

<p align="center">
  <img src="assets/speed.svg" width="700" alt="Tokens written per second, both on default settings. Held to 2.5 GB of RAM: SpareCore 12.1, llama.cpp 4.4. No RAM limit: SpareCore 15.8, llama.cpp 7.8">
</p>

This is one laptop, so yours will give other numbers. [How we measured all of this](docs/benchmarks.md)

## How it works

A large model like Qwen3.6-35B is made of thousands of small parts called experts, and each word needs only a few of them. SpareCore keeps the right ones close:

- **Graphics card:** the parts every word needs, and some of the most used experts
- **RAM:** other experts that were used recently
- **SSD:** the whole model, read only when a part is needed

It also rearranges the model file once, so each expert takes one read from the SSD instead of three. The model itself does not change.

In 0.1.28, a long prompt is read in large pieces:
- The experts a piece needs are multiplied together on the graphics card, in groups.
- The next layer's experts are read from the SSD while the current layer runs.

**The context (KV cache)** holds the conversation so far. It is kept in 8-bit when 16-bit does not fit. On the 30B models, once a chat passes 4,096 tokens, it switches to 4-bit, which is 3.37× smaller than 16-bit. The newest 128 tokens stay in full 16-bit. At 8,900 tokens on Qwen3-Coder-30B, the context took 296 MB of graphics memory; a 16-bit cache would take 875 MB. `SPARECORE_KV4_DEFAULT=0` turns this off, and `SPARECORE_KV_PAGED_Q=4` turns it on for other models.

## Use it

| Command | What it does |
|---|---|
| `sparecore` | the coding agent with the model you used last (the first time: the setup above) |
| `sparecore help` | every command, one line each |
| `sparecore chat qwen3.6` | a plain chat in this window, without the tools |
| `sparecore harness qwen3.6` | **experimental:** a coding agent in this window. It reads and writes files, runs commands, searches the web and remembers past sessions ([guide below](#the-coding-agent)) |
| `sparecore run qwen3.6` | start it for other apps |
| `sparecore list` | show the models, and whether they fit your PC |
| `sparecore status` | show your free memory |
| `sparecore remove qwen3.6` | delete a model |
| `sparecore update` | install the newest version (your models and settings stay) |

### The coding agent

`sparecore harness qwen3-coder` (or any model) opens it in the folder you are in. Ask in plain words, such as *"fix the error in main.tsx"*, and it reads the files, makes the change and shows you what it did. It asks before it changes files or runs commands, unless you allow that.

- **Full screen.** The input box stays at the bottom. The mouse wheel and PgUp/PgDn scroll back. `SPARECORE_FULLSCREEN=0` gives the old layout.
- **Type `/`** to see the commands. Most open in a box over the chat, and Esc closes it.
- **Big jobs** are split between helpers (sub-agents), shown together on one live board.
- **Undo:** `/undo` takes the model's file changes back to any earlier message.

| Command | What it does |
|---|---|
| `/models` | switch model (the conversation carries over) or download one while you keep chatting |
| `/permissions` | which tools run without asking. **All tools** allows every tool for this chat at once |
| `/memory` | what is using your RAM, live. Programs marked ✕ can be closed with Enter or X. Windows and SpareCore itself are kept |
| `/usage` · `/status` | tokens used, speed, model, folder and context |
| `/config` | settings: live preview, smooth text, show thinking, RAM kept free |
| `/stash` · `/new` · `/clear` | continue an earlier session, start a new one, clear the context |
| `/squeeze` | summarise the conversation to free context |
| `/learn` | read this folder and write `SPARECORE.md`, which is read at the start of every chat here |
| `/shells` · `/stop bg1` | programs it started in the background, and stopping one |
| `/checkup` | check the engine, GPU, tools and disk, and say what is wrong |
| `/export` · `/copy` · `/report` | save the chat as Markdown, copy the last reply, write a bug report file |

Nothing is sent anywhere, except web searches when you allow the web tools.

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
| `qwen3-4b` | fast chat and tools, fits a 4 GB graphics card | 2.5 GB | experimental |

Experimental means it should run, but we have not checked its answers and speed.

<details>
<summary><b>Exact versions, and other models you can bring</b></summary>

- **In the list:** Qwen3.6-35B-A3B (2-bit), Qwen3-Coder-30B-A3B (3-bit), Qwen3-30B-A3B (3-bit), Qwen3-Coder-Next-80B-A3B (2-bit), Qwen3-4B-Instruct-2507 (4-bit)
- **Your own GGUF files, mixture of experts:** Qwen3.6, Qwen3.5, Qwen3, Qwen3-Coder, Qwen3-Next, Qwen3-Coder-Next
- **Your own GGUF files, dense:** Qwen3, Qwen3.5, Qwen3.8-27B, Flint, Muse Spark, LFM3 (text). These have to fit in your memory, and gain little here.

</details>

## What's coming

| When | What |
|---|---|
| **1 January 2027** | **0.1.28 for Windows + NVIDIA:** faster prompt reading, smaller context, the new coding agent screen (this release) |
| **7 January 2027** | **0.1.28 for Mac** (Apple Silicon): the same changes on the Mac's graphics chip, with its speeds measured |
| After the Mac build | Linux with the same changes. Until then, Linux installs the previous version |
| Next | Qwen4-35B-A3B, a new model family the engine cannot run yet |
| Next | Intel and AMD graphics cards on Windows, through Vulkan |
| Next | Prompts read even faster (less waiting on the SSD), and the context kept between sessions |

We will update this table if a date moves.

## Questions

<details>
<summary><b>Will it be 2.8 times as fast on my PC?</b></summary>

We don't know yet. The gain should be largest when the model is much bigger than your memory. [Tell us what you get](https://github.com/AvichalKhanna/sparecore/issues), good or bad.

</details>

<details>
<summary><b>When is the Mac version coming?</b></summary>

On 7 January 2027, with everything in 0.1.28. This page will have the install command for it that day.

</details>

<details>
<summary><b>Does it send anything to the internet?</b></summary>

No. There is no account, no sign-in and no usage tracking. The internet is used only to download a model you pick, to check GitHub once a day for a newer version (`SPARECORE_NO_UPDATE_CHECK=1` turns that off), and for web searches when you let the coding agent use its web tools.

</details>

<details>
<summary><b>Something is not working</b></summary>

In the coding agent, type `/checkup`: it checks the engine, the graphics card, the tools and the disk, and says what is wrong. `/report` writes a file with the last messages and the engine's log that you can attach to an [issue](https://github.com/AvichalKhanna/sparecore/issues). Nothing is sent by itself.

</details>

<details>
<summary><b>Does it run on Android (Termux)?</b></summary>

We have not tested it. Inside proot-distro (Ubuntu or Debian on a 64-bit phone) the Linux install may work, without the phone's GPU. If you try it, [tell us](https://github.com/AvichalKhanna/sparecore/issues).

</details>

<details>
<summary><b>Will it wear out my SSD?</b></summary>

SSDs wear from writing, and while the model answers, SpareCore only reads it. The large writes happen once per model: the download, and the rearranged copy.

</details>

<details>
<summary><b>Are the answers as good as with other engines?</b></summary>

Rearranging the file does not change the model. The faster prompt reading in 0.1.28 gives the same next word as the previous version 98.4% of the time. Compared with the exact 16-bit context on Qwen3-Coder-30B, the new 4-bit one gives the same next word 96.9% of the time, the same as the 8-bit context. We have not yet compared the answers with llama.cpp's. The default Qwen3.6 is a 2-bit version, which is less accurate than larger ones.

</details>

<details>
<summary><b>How do I remove it?</b></summary>

On Windows, run `uninstall.ps1` in its folder, `%LOCALAPPDATA%\Programs\SpareCore Engine`. Your models are kept, and it shows you where.

On Linux, run `rm -rf ~/.sparecore ~/.local/bin/sparecore`. Your models stay in `~/.local/share/SpareCore Engine`.

</details>

Videos and updates: [youtube.com/@SpareCore-Dev](https://www.youtube.com/@SpareCore-Dev).

Something else? [Ask or report a problem](https://github.com/AvichalKhanna/sparecore/issues). You can also [build it yourself](docs/building.md).

## Credits and license

Created by Avichal Khanna. SpareCore is a modified version of [Colibri](https://github.com/JustVugg/colibri) by Vincenzo Fornaro, and would not exist without it. It is not made or endorsed by the Colibri authors. Thanks also to [llama.cpp](https://github.com/ggml-org/llama.cpp) for the GGUF format, to the Qwen team for its open models, and to Unsloth for the small versions of them.

Apache 2.0: see [LICENSE](LICENSE), [NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Each model keeps its own license.
