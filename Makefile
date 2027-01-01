# SpareCore engine on Linux and macOS. Windows: build.bat.
#
#   make                 processor only (on a Mac: with Metal)
#   make VK=1            + Vulkan: Intel, AMD and NVIDIA cards (needs the Vulkan headers and glslc)
#   make CUDA=1          + CUDA: NVIDIA cards (needs the CUDA Toolkit 12.x)
#   make METAL=1         + Metal: Apple Silicon (the default on macOS)
#   make test            the checks that need no model
#
# ARCH=native compiles for this computer's processor only. OUT is the folder it builds into
# (build, where sparecore and start.py look for the engine).
UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)
OUT     ?= build
OBJ     := $(OUT)/obj
WARN    := -Wall -Wextra -Wno-unused-parameter -Wno-misleading-indentation -Wno-unused-function
CUDA    ?= 0
VK      ?= 0
GLSLC   ?= glslc

ifeq ($(UNAME_S),Darwin)
METAL   ?= 1
CC      := clang
OMPDIR  ?= $(firstword $(wildcard /opt/homebrew/opt/libomp /usr/local/opt/libomp))
ifeq ($(OMPDIR),)
$(error libomp not found, and without it the engine runs on one core: brew install libomp)
endif
CFLAGS  := -O3 -Xclang -fopenmp -I$(OMPDIR)/include $(WARN) $(EXTRA_CFLAGS)
# libomp.a: the program then needs nothing installed on the Mac it runs on
OMPA    := $(wildcard $(OMPDIR)/lib/libomp.a)
LDLIBS  := -lm $(if $(OMPA),$(OMPA),-L$(OMPDIR)/lib -lomp)
ifneq ($(ARCH),)
CFLAGS  += -mcpu=$(ARCH)
endif
else
METAL   ?= 0
CC      ?= gcc
ifeq ($(UNAME_M),x86_64)
ARCH    ?= x86-64-v3
else
# ARM: with the dot product instructions
ARCH    ?= armv8.2-a+dotprod
endif
CFLAGS  := -march=$(ARCH) -D_FILE_OFFSET_BITS=64 -O3 -fopenmp -pthread $(WARN) $(EXTRA_CFLAGS)
LDLIBS  := -lm -ldl -fopenmp -pthread
endif

OBJS    := $(OBJ)/qwen36.o
SPV     :=
ifeq ($(METAL),1)
ifneq ($(UNAME_S),Darwin)
$(error METAL=1 is for macOS)
endif
CFLAGS  += -DCOLI_METAL -DQWEN36_METAL
OBJS    += $(OBJ)/backend_metal.o $(OBJ)/qwen36_metal.o
LDLIBS  += -framework Metal -framework Foundation -framework Accelerate -lc++
endif
ifeq ($(VK),1)
CFLAGS  += -DCOLI_VULKAN $(if $(VULKAN_SDK),-I$(VULKAN_SDK)/include)
OBJS    += $(OBJ)/backend_vulkan.o $(OBJ)/vk_tier.o $(OBJ)/vk_chain.o
SPV     := $(shell grep -v '^\#' src/shaders/list.txt | cut -d' ' -f1)
SPV     := $(SPV:%=$(OUT)/shaders/%.spv)
endif
ifeq ($(CUDA),1)
CUDA_HOME ?= /usr/local/cuda
NVCC      ?= $(CUDA_HOME)/bin/nvcc
CUDA_GENCODE ?= -gencode arch=compute_61,code=sm_61 -gencode arch=compute_75,code=sm_75 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_89,code=compute_89
CFLAGS    += -DCOLI_CUDA
# glibc 2.41 and newer declare functions nvcc's own headers declare too. A g++ newer than nvcc accepts (14 for CUDA
# 12.9): NVCCFLAGS="-ccbin g++-14"
NVCCFLAGS += -Xcompiler=-include,$(CURDIR)/src/glibc_c23_math_compat.h
CUOBJS    := $(OBJ)/backend_cuda.cu.o $(OBJ)/cuda_chain.cu.o $(OBJ)/cu_xb.cu.o $(OBJ)/backend_cuda_ink.cu.o
OBJS      += $(OBJ)/qwen36_tier.o $(OBJ)/cu_tier.o $(CUOBJS)
# the CUDA runtime goes into the program: a computer without the toolkit needs only NVIDIA's driver
LDLIBS    += -L$(CUDA_HOME)/lib64 -L$(CUDA_HOME)/lib -lcudart_static -lstdc++ -lrt
endif

.PHONY: all shaders check test test-aio test-metal-decoders test-metal-compile test-metal-kernels test-metal-graph
all: $(OUT)/qwen36 $(SPV) $(OUT)/backends
shaders: $(SPV)

# other flags make another build: the objects of the last one are not reused
CONFIG := $(CC)|$(CFLAGS)|$(LDLIBS)|$(CUDA_GENCODE)
$(shell mkdir -p $(OBJ) $(OUT)/shaders; echo '$(CONFIG)' | cmp -s - $(OBJ)/config || echo '$(CONFIG)' > $(OBJ)/config)

# what the launcher may plan with
$(OUT)/backends: $(OBJ)/config
	echo "$(strip $(if $(filter 1,$(CUDA)),cuda) $(if $(filter 1,$(VK)),vulkan) $(if $(filter 1,$(METAL)),metal))" > $@
$(OUT)/qwen36: $(OBJS)
	$(CC) $(OBJS) -o $@ $(LDLIBS)
$(OBJ)/%.o: src/%.c $(OBJ)/config
	$(CC) $(CFLAGS) -MMD -c $< -o $@
$(OBJ)/backend_metal.o: src/backend_metal.mm $(OBJ)/config
	clang++ -x objective-c++ -std=gnu++17 -fobjc-arc -O3 -MMD -c $< -o $@
$(OBJ)/qwen36_metal.o: src/qwen36_metal.m src/metal/qwen36.metal $(OBJ)/config
	clang -x objective-c -std=gnu2x -fobjc-arc -O2 $(WARN) -MMD -c $< -o $@
$(OBJ)/%.cu.o: src/%.cu $(OBJ)/config
	$(NVCC) -O3 -std=c++17 -ftz=false $(CUDA_GENCODE) $(NVCCFLAGS) -c $< -o $@

# list.txt: NAME SOURCE [-DFLAG], since one source can give a shader in two forms
$(OUT)/shaders/%.spv: src/shaders/list.txt $(wildcard src/shaders/*.comp src/shaders/*.glsl src/shaders/*.h)
	@set -- $$(grep '^$* ' src/shaders/list.txt | tr -d '\r'); $(GLSLC) --target-env=vulkan1.2 $$3 src/shaders/$$2.comp -o $@ && echo "    $*.spv"

PYTHON ?= python3
test: test-aio test-metal-decoders $(if $(filter 1,$(METAL)),test-metal-compile)
test-aio: $(OBJ)/test_aio_posix
	$(OBJ)/test_aio_posix $(OBJ)/aio_test.bin
$(OBJ)/test_aio_posix: tests/test_aio_posix.c src/mine_aio.h
	$(CC) -O2 $(WARN) $< -o $@ -pthread

# the Metal decoders' arithmetic against the processor's, on any computer
# (-fsigned-char: char is signed in Metal, and unsigned on Linux for ARM)
test-metal-decoders: $(OBJ)/test_metal_decoders
	$(OBJ)/test_metal_decoders
$(OBJ)/test_metal_decoders: tests/test_metal_decoders.cpp tests/metal_decoders_ref.c tests/metal_decoders.py src/metal/qwen36.metal src/ggml_quants.h
	$(PYTHON) tests/metal_decoders.py $(OBJ)/metal_decoders.inc
	$(CC) -w -O2 -c tests/metal_decoders_ref.c -o $(OBJ)/metal_decoders_ref.o
	$(CXX) -w -std=c++20 -O2 -ffp-contract=off -fsigned-char -DMETAL_DECODERS='"$(abspath $(OBJ))/metal_decoders.inc"' tests/test_metal_decoders.cpp $(OBJ)/metal_decoders_ref.o -o $@ -lm
# the Metal kernels compile on this Mac (part of make test, so an install with kernels that do not compile keeps the
# version it had)
test-metal-compile: $(OBJ)/test_qwen36_kernels
	Q36_COMPILE_ONLY=1 $(OBJ)/test_qwen36_kernels
# the Metal kernels on this Mac's GPU
test-metal-kernels: $(OBJ)/test_qwen36_kernels
	$(OBJ)/test_qwen36_kernels
	QWEN36_IDS_ROWS=4 QWEN36_DENSE_ROWS=4 $(OBJ)/test_qwen36_kernels
	QWEN36_IDS_TABLES=1 $(OBJ)/test_qwen36_kernels
	QWEN36_KQ=all $(OBJ)/test_qwen36_kernels
	QWEN36_KQ_SPLIT=2 $(OBJ)/test_qwen36_kernels
	QWEN36_KQ_SPLIT=4 QWEN36_KQ=all $(OBJ)/test_qwen36_kernels
	QWEN36_KQ_SPLIT=8 $(OBJ)/test_qwen36_kernels
	QWEN36_SG=4 $(OBJ)/test_qwen36_kernels
	QWEN36_KR=8 $(OBJ)/test_qwen36_kernels
	QWEN36_KQ=0 $(OBJ)/test_qwen36_kernels
$(OBJ)/test_qwen36_kernels: tests/test_qwen36_kernels.c $(OBJ)/qwen36_metal.o
	$(CC) $(CFLAGS) -std=gnu2x $^ -o $@ $(LDLIBS)

# the Metal engine against the processor's on models the test writes. Where Metal cannot run (GitHub's virtual Macs) it
# checks that the processor takes over
test-metal-graph: $(OUT)/qwen36
	QWEN36_GRAPH_ENGINE=$(abspath $(OUT))/qwen36 $(PYTHON) tests/test_metal_graph.py -v
# an engine that is built, on small models: its numbers, then launcher, server and chat
check: $(OUT)/qwen36 $(OUT)/backends
	$(PYTHON) tests/small_model.py $(OUT)/qwen36
	SPARECORE_ENGINE_EXE=$(abspath $(OUT))/qwen36 $(PYTHON) tests/end_to_end.py

-include $(wildcard $(OBJ)/*.d)
