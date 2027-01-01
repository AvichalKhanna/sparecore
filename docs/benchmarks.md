# Benchmarks

Qwen3.6-35B-A3B on one laptop, 29 December 2026. Both engines on their default settings: they were given the model and a port, nothing else.

Tokens written per second, higher is better:

| | SpareCore 0.1.1 | llama.cpp | |
|---|---|---|---|
| Both held to 2.5 GB of RAM | 12.1 | 4.4 | 2.8 times |
| No RAM limit | 15.8 | 7.8 | 2.0 times |

Every run, in milliseconds per token (first prompt / second prompt), lower is better:

| | SpareCore 0.1.1 | llama.cpp |
|---|---|---|
| Held to 2.5 GB | 78.2 / 84.7, 78.9 / 83.7, 81.4 / 88.0 | 216.0 / 218.1, 236.8 / 239.4 |
| No limit | 61.1 / 64.4, 61.4 / 65.5 | 119.0 / 127.1, 125.4 / 139.4 |

One more llama.cpp run is in neither row: 193.6 / 135.1. It started with 2.5 GB free, but almost nothing was locked, so it
could push other programs out of memory and use more.

How it was measured:

- One laptop: 4 GB GTX 1650, 6-core CPU, 8 GB of RAM, Chrome closed.
- Held to 2.5 GB: a script locked RAM until 2.5 GB was free, and kept it locked during the run. No limit: nothing was locked, and
  4.7 to 5.0 GB was free at the start.
- Qwen3.6-35B-A3B UD-Q2_K_XL. Two chat prompts, 128 tokens each at temperature 0, timed from the first token to the last. The
  time to read the prompt is not included.
- SpareCore: `sparecore run` with the packed model. llama.cpp: `llama-server -m` with the original GGUF file, so its automatic
  fitting to the GPU was on. Commit a4e4ef8 (9 December 2026); newer versions may be faster.
- llama.cpp also has an expert cache in GPU memory (`--moe-cache-mib`), off by default. We have not tested it.
- The engines wrote different text: by default llama.cpp's server let the model think first, and SpareCore did not.
- One PC and one model. Other PCs and models will give other numbers.

## Reading prompts (0.1.28, 1 January 2027)

The time from sending a long prompt to the first word of the answer. Same laptop (GTX 1650 4 GB, 8 GB RAM, Windows 11),
cold start, no saved prompt, temperature 0. The prompt is the coding agent's real first request (its instructions, tool
list and a question).

| Model | Prompt | llama.cpp | SpareCore 0.1.28 | Faster |
|---|---|---|---|---|
| Qwen3.6-35B-A3B UD-Q2_K_XL | 4,372 tokens | 76.0 s | 19.9 s | 3.8x |
| Qwen3-4B-Instruct-2507 Q4_K_M | 4,068 tokens | 32.5 s | 12.2 s | 2.7x |

- llama.cpp for Qwen3.6: `-ngl 99 --n-cpu-moe 40 -fa on -b 4096 -ub 4096`, the fastest of the settings we tried. With its
  default batch (`-ub 512`) it took 237.9 s, and with `-b 2048 -ub 2048` 96.1 s.
- SpareCore on its default settings. For Qwen3.6 it reads the prompt in 3,072-token pieces; each piece's experts are
  multiplied together on the GPU, and the next layer's experts are read from the SSD while the current one runs.
- After the 4B prompt, SpareCore wrote 46.7 tokens a second and llama.cpp 33.2.
- Quality: on Qwen3.6, 0.1.28 picks the same next word as 0.1.27 98.4% of the time (perplexity 2.336 against 2.315).
- Writing speed is unchanged for Qwen3.6: 10.4 and 10.2 tokens a second (0.1.28 and 0.1.27) in alternating runs after the
  same long prompt.
- Qwen3-Coder-30B is not in the table: its prompt reading is about twice as fast as in 0.1.27, but its writing is slower in
  this version, and we will publish its numbers when that is fixed.

## Context memory (0.1.28)

Qwen3-Coder-30B-A3B, a conversation of 8,900 tokens, through the coding agent: the context took 296 MB of graphics memory
(measured). llama.cpp's default 16-bit cache would take 875 MB: 48 layers x 4 KV heads x 128 values x key and value x 2
bytes = 96 KiB a token (computed, not run). The new 4-bit cache starts once a chat passes 4,096 tokens and keeps the newest
128 tokens in 16-bit. Against the exact 16-bit cache it picks the same next word 96.9% of the time, the same as the 8-bit
cache.

## Earlier test, 27 December 2026

With settings chosen by hand, and a version of SpareCore compiled for that PC. llama.cpp's automatic fitting was off here, so it was
slower than it is by default. The numbers above replace these.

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
