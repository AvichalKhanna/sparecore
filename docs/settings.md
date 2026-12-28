# Settings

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
