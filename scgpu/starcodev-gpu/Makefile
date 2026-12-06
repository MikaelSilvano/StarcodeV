# Makefile -- StarcodeV, GPU build.
#
#   make gpu      ./starcodev_gpu    CUDA kernels (needs nvcc)
#   make shim     ./starcodev_shim   same kernels on CPU threads (g++ only, no GPU)
#   make seq      ./starcodev_seq    the sequential C reference build
#   make check    run tests/equiv.sh: every built binary against starcodev_seq
#   make clean
#
# Variables you may override:
#   NVCC=/usr/local/cuda/bin/nvcc
#   GENCODE="..."   default: SASS for sm_61 (Pascal, e.g. GTX 1080 Ti) and
#                   sm_70, plus sm_61 PTX so newer cards can JIT it.
#
# Use a fatbin, not a single -arch: a binary built only for sm_70 launches
# nothing on a sm_61 card, and the failure only shows in cudaGetLastError()
# (every launch here is checked for that).

NVCC     ?= nvcc
CC       ?= gcc
CXX      ?= g++
GENCODE  ?= -gencode arch=compute_61,code=sm_61 \
            -gencode arch=compute_70,code=sm_70 \
            -gencode arch=compute_61,code=compute_61

CFLAGS    ?= -O2 -std=gnu99 -Wall -Wextra
NVFLAGS   ?= -O3 -std=c++17 $(GENCODE) -Wno-deprecated-gpu-targets -Xcompiler -Wall
SHIMFLAGS ?= -O2 -std=c++17 -DSV_CPU_SHIM -Wall -Wextra -Wno-unused-function -pthread

C_SRC   := pairgen.c starcodev.c autocal.c exactcons.c output_writer.c
CU_SRC  := gs_search.cu gs_s2.cu gs_exact.cu
HDRS    := sv_gpu.cuh gs_api.h starcodev.h pairgen.h autocal.h exactcons.h output_writer.h

C_OBJ    := $(C_SRC:%.c=build/c/%.o)
GPU_OBJ  := $(CU_SRC:%.cu=build/gpu/%.o)
SHIM_OBJ := $(CU_SRC:%.cu=build/shim/%.o)

.PHONY: all gpu shim seq check clean

all: gpu

gpu:  starcodev_gpu
shim: starcodev_shim
seq:  starcodev_seq

build/c/%.o: %.c $(HDRS)
	@mkdir -p build/c
	$(CC) $(CFLAGS) -c $< -o $@

build/gpu/%.o: %.cu $(HDRS)
	@mkdir -p build/gpu
	$(NVCC) $(NVFLAGS) -c $< -o $@

build/shim/%.o: %.cu $(HDRS)
	@mkdir -p build/shim
	$(CXX) $(SHIMFLAGS) -x c++ -c $< -o $@

starcodev_gpu: $(C_OBJ) $(GPU_OBJ) build/c/main-starcodev-gpu.o
	$(NVCC) $(GENCODE) -Wno-deprecated-gpu-targets $^ -lm -o $@

starcodev_shim: $(C_OBJ) $(SHIM_OBJ) build/c/main-starcodev-gpu.o
	$(CXX) -pthread $^ -lm -o $@

starcodev_seq: $(C_OBJ) build/c/main-starcodev.o
	$(CC) $^ -lm -o $@

check: starcodev_seq
	sh tests/equiv.sh

clean:
	rm -rf build starcodev_gpu starcodev_shim starcodev_seq
