# ============================================================================
#  Makefile -- Starcode-GPU, single trie
#
#  Two targets built from ONE device source:
#
#    make gpu     -> starcode_gpu      (nvcc, real CUDA kernels)
#    make shim    -> starcode_shim     (g++ -DSTARCODE_CPU_SHIM, no GPU needed)
#    make test    -> CPU shim vs Starcode CPU check (needs tools/verify.sh)
#    make clean
#
#  Variables you can override:
#    GENCODE="..."  the -gencode list (default: fatbin sm_61+sm_70+PTX)
#    NVCC=/usr/local/cuda/bin/nvcc
# ============================================================================

NVCC     ?= nvcc
CXX      ?= g++

#  Target architectures. Not a single -arch.
#
#  -arch=sm_XX only produces code for sm_XX. On any other GPU the launch fails
#  with cudaErrorNoKernelImageForDevice, and since that error doesn't show up
#  in cudaDeviceSynchronize(), the failure is silent: every kernel "launches"
#  and does nothing. It happened here: the sm_70 default on a GTX 1080 Ti
#  (sm_61) gave p1_count 0 entries.
#
#  So build a fatbin: SASS for Pascal (GTX 1080 Ti) and Volta, plus sm_61 PTX
#  as a fallback the driver can JIT for newer cards (Turing/Ampere/Ada).
GENCODE  ?= -gencode arch=compute_61,code=sm_61 \
            -gencode arch=compute_70,code=sm_70 \
            -gencode arch=compute_61,code=compute_61

SRC      := k1_filtration.cu k2_search.cu k3_cluster.cu p1_pairgen.cu host_pipeline.cu
HDR      := starcode_gpu.cuh cuda_shim.h

# -std=c++14 is required on the nvcc path, it's not a style choice: the nvcc
# 11.5 front end can't parse GCC 11's <bits/std_function.h> in c++17 mode
# ("parameter packs not expanded with '...'"). That's a toolkit bug, not a
# device-code problem. The shim stays on c++17 because g++ compiles it directly.
NVCCFLAGS := -O3 -std=c++14 $(GENCODE) -lineinfo \
             -Xptxas -v --expt-relaxed-constexpr
CXXFLAGS  := -O2 -std=c++17 -DSTARCODE_CPU_SHIM -Wall -Wno-unused-function \
             -x c++ -pthread

.PHONY: all gpu shim test clean

all: shim

# ------------------------------------------------------------------ CUDA ----
gpu: starcode_gpu

starcode_gpu: $(SRC) $(HDR)
	$(NVCC) $(NVCCFLAGS) $(SRC) -o $@

# -------------------------------------------------------------- CPU-shim ----
shim: starcode_shim

starcode_shim: $(SRC) $(HDR)
	$(CXX) $(CXXFLAGS) $(SRC) -o $@ -pthread

# ------------------------------------------------------------------ check ----
test: starcode_shim
	bash tools/verify.sh

clean:
	rm -f starcode_gpu starcode_shim *.o
