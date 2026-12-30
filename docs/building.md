# Build it yourself

## Windows

You need MSYS2 with mingw-w64 GCC, the NVIDIA CUDA Toolkit 12.x, Visual Studio 2022 with the C++ tools, and
Python 3.10 or newer (no extra packages). `build.bat` puts the programs in `build\`, compiled for this PC's processor;
`sparecore.cmd` then runs from the source folder. If GCC is not on your PATH, set `MSYS2_ROOT` to your MSYS2 folder
first. `tools\make_release.py` makes the release zip, and `python tests\test_app.py` runs the launcher's tests.

`set VK=1` before `build.bat` adds Vulkan, for Intel and AMD cards. It needs the Vulkan SDK.

## Linux and macOS (experimental)

`curl -fsSL https://raw.githubusercontent.com/AvichalKhanna/sparecore/ports/install.sh | sh` builds it for you: it
checks what the computer needs, picks the parts below whose tools are installed, runs `make test`, and puts a
`sparecore` command in `~/.local/bin`. `SPARECORE_CHECK=1` before `sh` also runs `make check` (and the Metal tests on a
Mac). To build it yourself instead, then run `./sparecore chat MODEL` in the folder:

| Computer | Install first | Build |
|---|---|---|
| Linux, Intel or AMD card | GCC, make, Python 3.10+, the Vulkan headers, `glslc` | `make VK=1` |
| Linux, NVIDIA card | GCC, make, Python 3.10+, the CUDA Toolkit 12.x | `make CUDA=1` |
| Linux, no card | GCC, make, Python 3.10+ | `make` |
| Mac with Apple Silicon | Xcode command line tools, Python 3.10+, `brew install libomp` | `make` |

On Ubuntu 25.04 or newer the Vulkan parts are `sudo apt install libvulkan-dev glslc mesa-vulkan-drivers`. Older
releases ship a `glslc` too old for the shaders: use the one in the Vulkan SDK (`make VK=1 GLSLC=/path/to/glslc`).

What has been tested, all on small models made for the tests:

- **Linux:** the processor, Vulkan on a software device, and CUDA on a GTX 1650 (under WSL).
- **Vulkan on Windows:** a GTX 1650 and an integrated AMD Radeon.
- **Intel graphics:** not tested on real hardware yet.
- **Metal:** not tested on real hardware yet. It runs Qwen3.6, Qwen3.5, Qwen3-Next and Qwen3 (such as Qwen3-Coder-30B) models; others use the processor.

Graphics built into the processor are left off, because they are often no faster than the processor itself.
`--igpu` turns them on.

`make test` runs the checks that need no model, and `make check` tries the engine you built on small models. On a Mac,
also run `make test-metal-kernels` and `make test-metal-graph`. Please [tell us](https://github.com/AvichalKhanna/sparecore/issues)
what you get.
