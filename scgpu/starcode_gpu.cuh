/* ============================================================================
 *  starcode_gpu.cuh -- Shared header for Starcode-GPU
 *
 *  One device source, two ways to build it:
 *    (1) nvcc                     -> real CUDA kernels
 *    (2) g++ -DSTARCODE_CPU_SHIM  -> CPU shim (cuda_shim.h), verify without a GPU
 *
 *  File layout:
 *    host-device flow   -> host_pipeline.cu
 *    Kernel 1            -> k1_filtration.cu
 *    Kernel 2            -> k2_search.cu
 *    Kernel 3            -> k3_cluster.cu
 *    memory optimization  -> SoA layout + DP band in register/shared memory
 * ========================================================================== */
#ifndef STARCODE_GPU_CUH
#define STARCODE_GPU_CUH

#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---------------------------------------------------------------- mode ---- */
#if defined(STARCODE_CPU_SHIM)
#  include "cuda_shim.h"
#  define SC_DEV
#  define SC_HOSTDEV
#  define SC_KERNEL              void
#  define SC_DEVCONST  static const
#else
#  include <cuda_runtime.h>
#  define SC_DEV       __device__
#  define SC_HOSTDEV   __host__ __device__
#  define SC_KERNEL    __global__ void
#  define SC_DEVCONST  __device__ static const
#endif

/* ----------------------------------------------------------- constants ---- */
#define TAU_MAX           8          /* trie.c: #define TAU 8                */
#define BAND              (2 * TAU_MAX + 1)   /* 17 DP band cells              */
#define NCHILD            6          /* 6 children per trie node                 */
#define PAD               5          /* padding character                     */
#define EOS_CODE          (-1)       /* trie.c: #define EOS -1               */
#define MAX_K_FOR_LOOKUP  14         /* starcode.c                           */
#define WARP_SZ           32
#define MAX_HEIGHT        192        /* string length limit (padded)       */
#define SC_INF            100        /* always > tau                         */

/* Translation table (written once, instantiated for host & device).
 *   translate   : insert a string into the trie   (non-DNA -> 0)
 *   altranslate : translate a query            (non-DNA -> 6, never matches) */
#define SC_TRANSLATE_INIT                                                      \
  { 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,   0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,        \
    PAD,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,        \
    0,1,0,2,0,0,0,3,0,0,0,0,0,0,0,0,   0,0,0,0,4,0,0,0,0,0,0,0,0,0,0,0,        \
    0,1,0,2,0,0,0,3,0,0,0,0,0,0,0,0,   0,0,0,0,4,0,0,0,0,0,0,0,0,0,0,0 }
#define SC_ALTRANSLATE_INIT                                                    \
  { 6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,   6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,        \
    PAD,6,6,6,6,6,6,6,6,6,6,6,6,0,6,6, 6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,        \
    6,1,6,2,6,6,6,3,6,6,6,6,6,6,6,6,   6,6,6,6,4,6,6,6,6,6,6,6,6,6,6,6,        \
    6,1,6,2,6,6,6,3,6,6,6,6,6,6,6,6,   6,6,6,6,4,6,6,6,6,6,6,6,6,6,6,6 }

static const int8_t h_translate[128]   = SC_TRANSLATE_INIT;
static const int8_t h_altranslate[128] = SC_ALTRANSLATE_INIT;

/* -------------------------------------------------------- data structures --- */

/* Flat trie (Figure 3.4).
 *   child[n*NCHILD + c] > 0 : index of child node
 *                       < 0 : LEAF (depth == height), seqid = -child-1
 *                      == 0 : no child
 *   path[n] : trace of the last 8 nodes, 4 bits per level (trie.c: node->path)   */
typedef struct {
  int32_t        nnodes;
  int32_t        height;
  const int32_t *child;
  const int32_t *path;
} TrieSoA;

/* Lookup table geometry (mirrors new_lookup(), starcode.c) */
typedef struct {
  int32_t slen;                     /* = height                              */
  int32_t kmers;                    /* = tau + 1                             */
  int32_t klen [TAU_MAX + 1];
  int64_t word_off [TAU_MAX + 2];       /* 32-bit word offset per bitmap table    */
} LutGeom;

typedef struct { int32_t u, v; } Edge;   /* similarity graph edge */

/* Per-warp scratch for Kernel 2 DFS (DP band spread across lanes,
 * DFS stack in global memory so 32 lanes read consecutive addresses).
 *   band  : [wslot][depth][2*WARP_SZ]  slots 0..31 = node band,
 *                                      slots 32..63 = upper arm ("common")
 *   stack_node : [wslot][depth]  node at each DFS level
 *   stack_child : [wslot][depth]  index of the next child to visit     */
typedef struct {
  int32_t *band;
  int32_t *stack_node;
  int32_t *stack_child;
  int32_t  height1;      /* height + 1 */
} K2Scratch;

#define K2_BAND(s, w, d)  ((s).band + (((int64_t)(w) * (s).height1 + (d)) * 2 * WARP_SZ))
#define K2_CTRL(s, w, d)  ((int64_t)(w) * (s).height1 + (d))

/* ------------------------------------------------ warp/lane abstraction ----- */
/*  One query = one warp. DFS control flow is warp-uniform;
 *  the only thing spread across lanes is the 17 DP band cells -- lane l holds
 *  offset a = l - tau.  warpreg_t is a "lane register": 1 int on the GPU,
 *  a 32-int array in the shim (one shim thread stands in for a full warp).  */
#if defined(STARCODE_CPU_SHIM)
typedef struct { int32_t v[WARP_SZ]; } warpreg_t;
#  define WREG(r, lane)  ((r).v[lane])
#  define WARP_FOR(lane) for (int lane = 0; lane < WARP_SZ; ++lane)
#  define WREG_ANY(r)    ((r).v[0])
#  define SC_LEADER      1
static inline int32_t wshfl_up (const warpreg_t*s,int l,int d){return l-d>=0     ?s->v[l-d]:s->v[l];}
static inline int32_t wshfl_dn (const warpreg_t*s,int l,int d){return l+d<WARP_SZ?s->v[l+d]:s->v[l];}
static inline int32_t wshfl_xor(const warpreg_t*s,int l,int m){return s->v[l^m];}
static inline int32_t wshfl_idx(const warpreg_t*s,int l,int i){(void)l;return s->v[i];}
#else
typedef struct { int32_t v; } warpreg_t;
#  define WREG(r, lane)  ((void)(lane), (r).v)
#  define WARP_FOR(lane) for (int lane = (int)(threadIdx.x & (WARP_SZ-1)), _o = 0; !_o; ++_o)
#  define WREG_ANY(r)    ((r).v)
#  define SC_LEADER      ((threadIdx.x & (WARP_SZ-1)) == 0)
__device__ static inline int32_t wshfl_up (const warpreg_t*s,int l,int d){(void)l;return __shfl_up_sync  (0xffffffffu,s->v,d);}
__device__ static inline int32_t wshfl_dn (const warpreg_t*s,int l,int d){(void)l;return __shfl_down_sync(0xffffffffu,s->v,d);}
__device__ static inline int32_t wshfl_xor(const warpreg_t*s,int l,int m){(void)l;return __shfl_xor_sync (0xffffffffu,s->v,m);}
__device__ static inline int32_t wshfl_idx(const warpreg_t*s,int l,int i){(void)l;return __shfl_sync     (0xffffffffu,s->v,i);}
#endif

/*  Broadcast a single scalar value from lane 0 to the whole warp.
 *  Used for DFS control flow: the DFS stack lives in global memory and
 *  its only writer must be lane 0, otherwise 32 lanes would write the
 *  same address non-atomically. In the shim one thread stands in for a
 *  full warp so the value can just be returned as-is. */
#if defined(STARCODE_CPU_SHIM)
static inline int32_t sc_bcast(int32_t v) { return v; }
#  define SC_SYNCWARP()  ((void)0)
#else
__device__ static inline int32_t sc_bcast(int32_t v)
    { return __shfl_sync(0xffffffffu, v, 0); }
/*  Explicit convergence after lane 0's write to the DFS stack in global
 *  memory. On Pascal the warp runs lockstep so this isn't required, but
 *  since Volta thread scheduling is independent and without this other
 *  lanes could read the stack slot before lane 0 writes it. */
#  define SC_SYNCWARP()  __syncwarp(0xffffffffu)
#endif

/* Cross-lane minimum reduction (5-step butterfly); result is the same on all lanes */
SC_DEV static inline int32_t wreg_min(const warpreg_t *r) {
  warpreg_t cur = *r;
  for (int m = WARP_SZ >> 1; m > 0; m >>= 1) {
    warpreg_t snap = cur;
    WARP_FOR(lane) {
      int32_t o = wshfl_xor(&snap, lane, m);
      int32_t s = WREG(snap, lane);
      WREG(cur, lane) = (o < s) ? o : s;
    }
  }
  return WREG_ANY(cur);
}

/* Min-plus prefix scan  y[l] = min_{j<=l} (m[j] + (l-j))   -- lower arm   */
SC_DEV static inline void wscan_up(warpreg_t *v) {
  for (int d = 1; d < WARP_SZ; d <<= 1) {
    warpreg_t snap = *v;
    WARP_FOR(lane) {
      int32_t o = wshfl_up(&snap, lane, d) + d;
      if (lane >= d && o < WREG(snap, lane)) WREG(*v, lane) = o;
    }
  }
}
/* Min-plus suffix scan  y[l] = min_{j>=l} (m[j] + (j-l))   -- upper arm    */
SC_DEV static inline void wscan_dn(warpreg_t *v) {
  for (int d = 1; d < WARP_SZ; d <<= 1) {
    warpreg_t snap = *v;
    WARP_FOR(lane) {
      int32_t o = wshfl_dn(&snap, lane, d) + d;
      if (lane + d < WARP_SZ && o < WREG(snap, lane)) WREG(*v, lane) = o;
    }
  }
}

/* --------------------------------------------------------- thread index -- */
#define SC_TID()     ((int32_t)(blockIdx.x * blockDim.x + threadIdx.x))
#define SC_NTHREAD() ((int32_t)(gridDim.x  * blockDim.x))
#define SC_WARPID()  (SC_TID() / WARP_SZ)
#define SC_NWARP()   (SC_NTHREAD() / WARP_SZ)

SC_HOSTDEV static inline int32_t sc_min(int32_t a, int32_t b) { return a < b ? a : b; }
SC_HOSTDEV static inline int32_t sc_max(int32_t a, int32_t b) { return a > b ? a : b; }

#if !defined(STARCODE_CPU_SHIM)
#  define CUDA_CHECK(call) do {                                                \
     cudaError_t _e = (call);                                                  \
     if (_e != cudaSuccess) {                                                  \
       fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,           \
               cudaGetErrorString(_e));                                        \
       exit(EXIT_FAILURE);                                                     \
     } } while (0)
#else
#  define CUDA_CHECK(call) (call)
#endif

/*  Sync + LAUNCH error check.
 *
 *  This isn't a luxury. cudaDeviceSynchronize() does NOT return launch
 *  errors like cudaErrorNoKernelImageForDevice ("no kernel image is
 *  available for execution on the device") -- that error only shows up via
 *  cudaGetLastError(). As a result, a binary built for the wrong
 *  architecture (e.g. -arch=sm_70 run on a GTX 1080 Ti, which is sm_61) will
 *  launch EVERY kernel with no effect, return cudaSuccess from the sync,
 *  and silently produce zero entries. That's what happened on the first
 *  run on the GPU host: p1_count reported 0 entries, then the pipeline
 *  segfaulted much further downstream.
 *
 *  Checking cudaGetLastError() first makes that failure show up right at
 *  the kernel that failed.                                             */
#if defined(STARCODE_CPU_SHIM)
#  define CUDA_SYNC(what) do { } while (0)
#else
#  define CUDA_SYNC(what) do {                                                \
     cudaError_t _l = cudaGetLastError();                                     \
     if (_l != cudaSuccess) {                                                 \
       fprintf(stderr, "CUDA launch error at %s (%s:%d): %s\n",             \
               (what), __FILE__, __LINE__, cudaGetErrorString(_l));           \
       exit(EXIT_FAILURE);                                                    \
     }                                                                        \
     CUDA_CHECK(cudaDeviceSynchronize());                                     \
   } while (0)
#endif

/* ------------------------------------------------------------- kernels ----- */
/* Kernel 1 -- Lossless Filtration */
SC_KERNEL k1_build_lut(const int8_t *basesT, int32_t nseq, LutGeom geom,
                       uint32_t *bm1, uint32_t *bm2);
SC_KERNEL k1_filter   (const int8_t *basesT, int32_t nseq, LutGeom geom,
                       const uint32_t *bm1, const uint32_t *bm2,
                       int32_t *cand, int32_t *ncand);
/* Kernel 2 -- Trie traversal + Poucet + banded NW, 1 query / warp */
SC_KERNEL k2_search   (TrieSoA trie, const int8_t *query, int32_t qstride,
                       const int32_t *cand, int32_t ncand, int32_t tau,
                       Edge *edges, int32_t *nedges, int32_t edge_cap,
                       int32_t *degree, unsigned long long *nvisit,
                       K2Scratch scr);
/* Kernel 3 -- Clustering connected components */
/* ---- pair path (p1_pairgen.cu) -------------------------------------
 *  Replaces k1_filter + k2_search: instead of one "has candidate" bit
 *  then walking the trie, this path stores a LIST OF OWNERS for each
 *  k-mer and verifies pairs directly. The resulting edge set is identical. */
SC_KERNEL p1_count  (const int8_t *seqbuf, int32_t nseq, int32_t slen,
                     int32_t klen, int32_t tau, int32_t nwin,
                     uint64_t *hkey, int32_t *hcnt, uint32_t hmask);
SC_KERNEL p1_fill   (const int8_t *seqbuf, int32_t nseq, int32_t slen,
                     int32_t klen, int32_t tau, int32_t nwin,
                     const uint64_t *hkey, const int32_t *hoff, int32_t *hfill,
                     int32_t *owner, uint32_t hmask);
SC_KERNEL p2_pairs  (const int32_t *hcnt, const int32_t *hoff,
                     const int32_t *owner, uint32_t nslot,
                     uint64_t *pkey, uint32_t pmask,
                     Edge *pairs, int32_t *npair, int32_t pair_cap,
                     int32_t *povf);
/*  slens[]: the ORIGINAL length of each string (without PAD). Required:
 *  DP must run on raw coordinates, since counting PAD as a regular symbol
 *  inflates the distance by the length difference -- see the "PAD exception"
 *  in Starcode's trie.c. On uniform-length datasets (Jeong, 152 nt) this bug
 *  never shows up because all slens[] are equal. */
SC_KERNEL p3_verify (const int8_t *seqbuf, int32_t slen,
                     const int32_t *slens,
                     const Edge *pairs, int32_t npair, int32_t tau,
                     Edge *edges, int32_t *nedges, int32_t edge_cap,
                     int32_t *degree, unsigned long long *nband);

SC_KERNEL k3_init_parent(int32_t *parent, int32_t nseq);
SC_KERNEL k3_union_edges(const Edge *edges, int32_t nedges, int32_t *parent);
SC_KERNEL k3_flatten    (int32_t *parent, int32_t nseq);
SC_KERNEL k3_sum_count  (const int32_t *parent, const int32_t *count,
                         int32_t nseq, int32_t *csum);
SC_KERNEL k3_max_count  (const int32_t *parent, const int32_t *count,
                         int32_t nseq, int32_t *best_count);
SC_KERNEL k3_max_degree (const int32_t *parent, const int32_t *count,
                         const int32_t *degree, int32_t nseq,
                         const int32_t *bcount, int32_t *bdeg);
SC_KERNEL k3_pick       (const int32_t *parent, const int32_t *count,
                         const int32_t *degree, int32_t nseq,
                         const int32_t *best_count, const int32_t *best_degree,
                         int32_t *centroid);

/* Host helper (k1_filtration.cu) */
LutGeom lut_geometry(int32_t slen, int32_t maxlen, int32_t tau);

#endif /* STARCODE_GPU_CUH */
