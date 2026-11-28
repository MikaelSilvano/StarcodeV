/* ============================================================================
 *  cuda_shim.h -- CUDA emulation layer for GPU-less verification
 *
 *  Purpose: run the EXACT SAME DEVICE CODE (k1/k2/k3) on the CPU so the
 *  kernel logic can be verified end-to-end on a machine without an NVIDIA
 *  GPU. What gets emulated:
 *     - grid/block/thread indices (blockIdx, threadIdx, blockDim, gridDim)
 *     - atomic primitives         (atomicOr/Add/CAS/Min)
 *     - runtime                   (cudaMalloc/Memcpy/Free/Event/MemGetInfo)
 *     - cross-lane exchange       (see warpreg_t in starcode_gpu.cuh:
 *                                  32 real lanes simulated per warp)
 *
 *  Needs C++17 (inline thread_local variable). Compile with:
 *     g++ -std=c++17 -O2 -DSTARCODE_CPU_SHIM ...
 * ========================================================================== */
#ifndef CUDA_SHIM_H
#define CUDA_SHIM_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <chrono>
#include <thread>
#include <vector>
#include <algorithm>

/* --------------------------------------------------- grid & block indices --- */
struct sc_uint3 { unsigned x = 0, y = 0, z = 0; };
inline thread_local sc_uint3 threadIdx;
inline thread_local sc_uint3 blockIdx;
inline thread_local sc_uint3 blockDim;
inline thread_local sc_uint3 gridDim;

inline void __syncthreads(void) { }

/* --------------------------------------------------------------- atomics --- */
static inline uint32_t atomicOr(uint32_t *p, uint32_t v)
    { return __atomic_fetch_or(p, v, __ATOMIC_RELAXED); }
static inline int32_t  atomicAdd(int32_t *p, int32_t v)
    { return __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
static inline unsigned long long atomicAdd(unsigned long long *p, unsigned long long v)
    { return __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
static inline int32_t  atomicCAS(int32_t *p, int32_t cmp, int32_t val)
    { __atomic_compare_exchange_n(p, &cmp, val, false,
                                  __ATOMIC_RELAXED, __ATOMIC_RELAXED); return cmp; }
/*  64-bit variant; needed by the K1' open hash table (64-bit k-mer keys
 *  are inserted with CAS). CUDA provides this equivalent natively. */
static inline unsigned long long atomicCAS(unsigned long long *p,
                                           unsigned long long cmp,
                                           unsigned long long val)
    { __atomic_compare_exchange_n(p, &cmp, val, false,
                                  __ATOMIC_RELAXED, __ATOMIC_RELAXED); return cmp; }
static inline int32_t  atomicMin(int32_t *p, int32_t v) {
  int32_t old = __atomic_load_n(p, __ATOMIC_RELAXED);
  while (v < old && !__atomic_compare_exchange_n(p, &old, v, false,
                                                 __ATOMIC_RELAXED, __ATOMIC_RELAXED)) { }
  return old;
}
static inline int32_t atomicMax(int32_t *p, int32_t v) {
  int32_t old = __atomic_load_n(p, __ATOMIC_RELAXED);
  while (v > old && !__atomic_compare_exchange_n(p, &old, v, false,
                                                 __ATOMIC_RELAXED, __ATOMIC_RELAXED)) { }
  return old;
}
static inline int32_t atomicExch(int32_t *p, int32_t v)
    { return __atomic_exchange_n(p, v, __ATOMIC_RELAXED); }

/* -------------------------------------------------------------- runtime --- */
typedef int cudaError_t;
enum { cudaSuccess = 0 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost,
                      cudaMemcpyDeviceToDevice };

static inline cudaError_t cudaMalloc(void **p, size_t n) {
  *p = calloc(1, n ? n : 1);
  return *p ? cudaSuccess : 1;
}
static inline cudaError_t cudaFree(void *p) { free(p); return cudaSuccess; }
static inline cudaError_t cudaMemcpy(void *d, const void *s, size_t n, cudaMemcpyKind)
    { memcpy(d, s, n); return cudaSuccess; }
static inline cudaError_t cudaMemset(void *p, int v, size_t n)
    { memset(p, v, n); return cudaSuccess; }
static inline cudaError_t cudaDeviceSynchronize(void) { return cudaSuccess; }
static inline cudaError_t cudaGetLastError(void)      { return cudaSuccess; }
static inline cudaError_t cudaSetDevice(int)          { return cudaSuccess; }
static inline const char *cudaGetErrorString(cudaError_t) { return "cpu-shim"; }
static inline cudaError_t cudaMemGetInfo(size_t *free_bytes, size_t *total_bytes)
    { *free_bytes = 0; *total_bytes = 0; return cudaSuccess; }

struct cudaDeviceProp { char name[64]; int major, minor, multiProcessorCount;
                        size_t totalGlobalMem; };
static inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp *p, int) {
  snprintf(p->name, sizeof p->name, "CPU-shim (no GPU)");
  p->major = 0; p->minor = 0; p->multiProcessorCount = 0; p->totalGlobalMem = 0;
  return cudaSuccess;
}

/* Event -> std::chrono */
typedef struct sc_event_s { std::chrono::high_resolution_clock::time_point t; } *cudaEvent_t;
static inline cudaError_t cudaEventCreate(cudaEvent_t *e)
    { *e = new sc_event_s(); return cudaSuccess; }
static inline cudaError_t cudaEventRecord(cudaEvent_t e, int = 0)
    { e->t = std::chrono::high_resolution_clock::now(); return cudaSuccess; }
static inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
static inline cudaError_t cudaEventDestroy(cudaEvent_t e)   { delete e; return cudaSuccess; }
static inline cudaError_t cudaEventElapsedTime(float *ms, cudaEvent_t a, cudaEvent_t b) {
  *ms = std::chrono::duration<float, std::milli>(b->t - a->t).count();
  return cudaSuccess;
}

/* ------------------------------------------------------ kernel launcher --- */
/*  Runs a range of blocks in parallel with std::thread. Since each OS
 *  thread holds its own thread_local copy of blockIdx/threadIdx, each
 *  "block" sees its own index -- just like on the GPU.
 *  bdim = 1        : one shim thread represents one CUDA thread.
 *  bdim = WARP_SZ  : one shim thread represents one full WARP; the 32
 *                    lanes run inside WARP_FOR (see starcode_gpu.cuh).  */
inline int sc_shim_nthreads(void) {
  const char *e = getenv("SC_SHIM_THREADS");
  int n = e ? atoi(e) : 0;
  if (n <= 0) n = (int)std::thread::hardware_concurrency();
  return n > 0 ? n : 1;
}

template <typename F>
inline void sc_launch(int nblk, int bdim, F body) {
  if (nblk <= 0) return;
  int nthr = std::min(sc_shim_nthreads(), nblk);
  auto worker = [&](int lo, int hi) {
    blockDim.x  = (unsigned)bdim;
    gridDim.x   = (unsigned)nblk;
    threadIdx.x = 0;
    for (int b = lo; b < hi; ++b) { blockIdx.x = (unsigned)b; body(); }
  };
  if (nthr <= 1) { worker(0, nblk); return; }
  std::vector<std::thread> pool;
  int chunk = (nblk + nthr - 1) / nthr;
  for (int t = 0; t < nthr; ++t) {
    int lo = t * chunk, hi = std::min(nblk, lo + chunk);
    if (lo >= hi) break;
    pool.emplace_back(worker, lo, hi);
  }
  for (auto &th : pool) th.join();
}

/*  LAUNCH(n, kernel, args...)       : n CUDA threads (1 item / thread)
 *  LAUNCH_WARP(nw, kernel, args...) : nw warps      (1 item / warp)            */
#define LAUNCH(n, kernel, ...)       sc_launch((int)(n), 1,  [&]{ kernel(__VA_ARGS__); })
#define LAUNCH_WARP(nw, kernel, ...) sc_launch((int)(nw), 32, [&]{ kernel(__VA_ARGS__); })

#endif /* CUDA_SHIM_H */
