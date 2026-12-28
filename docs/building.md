# Build it yourself

You need MSYS2 with mingw-w64 GCC, the NVIDIA CUDA Toolkit 12.x, Visual Studio 2022 with the C++ tools, and
Python 3.10 or newer (no extra packages). `build.bat` puts the programs in `build\`, compiled for this PC's processor;
`sparecore.cmd` then runs from the source folder. If GCC is not on your PATH, set `MSYS2_ROOT` to your MSYS2 folder
first. `tools\make_release.py` makes the release zip, and `python tests\test_app.py` runs the launcher's tests.
