# ============================================================================
#  Makefile -- Starcode-GPU multi-trie (SC-GPU-MT)
#
#    make gpu   -> starcode_gpu_mt   (nvcc, CUDA kernels)
#    make shim  -> starcode_mt_shim  (g++ -DSTARCODE_CPU_SHIM, no GPU needed)
#    make clean
#
#  The default GENCODE targets the RTX 5070 (Blackwell, sm_120) and adds PTX
#  so the driver can JIT for other architectures. Override it when needed,
#  e.g. GENCODE="-gencode arch=compute_61,code=sm_61" for a GTX 1080 Ti.
# ============================================================================
NVCC     ?= nvcc
CXX      ?= g++
GENCODE  ?= -gencode arch=compute_120,code=sm_120 \
            -gencode arch=compute_120,code=compute_120

SRC      := mt_lut.cu mt_search.cu mt_cluster.cu mt_host.cu
HDR      := scmt.cuh cuda_shim.h

KM_MINB  ?= 4
NVCCFLAGS := -O3 -std=c++17 $(GENCODE) -lineinfo -Xptxas -v -DKM_MINB=$(KM_MINB)
CXXFLAGS  := -O2 -std=c++17 -DSTARCODE_CPU_SHIM -Wall -Wno-unused-function \
             -x c++ -pthread

.PHONY: all gpu shim clean
all: gpu

gpu: starcode_gpu_mt
starcode_gpu_mt: $(SRC) $(HDR)
	$(NVCC) $(NVCCFLAGS) $(SRC) -o $@

shim: starcode_mt_shim
starcode_mt_shim: $(SRC) $(HDR)
	$(CXX) $(CXXFLAGS) $(SRC) -o $@ -pthread

clean:
	rm -f starcode_gpu_mt starcode_mt_shim *.o
