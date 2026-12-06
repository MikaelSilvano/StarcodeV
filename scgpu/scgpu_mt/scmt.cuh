/* ============================================================================
 *  scmt.cuh -- Shared header for Starcode-GPU multi-trie (SC-GPU-MT)
 *
 *  SC-GPU-MT produces the same connected-component clusters as
 *  Starcode v1.4 (`starcode -d TAU -c`), splitting the work as follows:
 *
 *    1. Unique strings are sorted like Starcode's seqsort() then split into
 *       T sequential blocks. Each block has its own trie (multi-trie),
 *       exactly like Starcode's plan_mt().
 *    2. Each trie has a k-mer index (the equivalent of Starcode's lookup
 *       table). A query only walks tries that pass the k-mer filter, and
 *       only tries with a block number <= the query's block (so each pair
 *       of strings is checked exactly once).
 *    3. One TASK = (query, trie). One GPU THREAD runs one RUN, i.e. several
 *       consecutive tasks on the same trie. Queries in a run share a prefix,
 *       so trie nodes above that shared prefix depth only need to be
 *       computed once (prefix reuse).
 *    4. The Needleman-Wunsch DP band (17 cells, tau <= 8) is kept in thread
 *       registers. The DFS stack only stores nodes that still have unvisited
 *       children.
 *    5. Each hit is merged immediately through an atomic union-find in
 *       global memory, so the edge list is never stored.
 *
 *  One device source, two ways to compile it:
 *    nvcc                     -> CUDA kernel
 *    g++ -DSTARCODE_CPU_SHIM  -> CPU shim (cuda_shim.h), verify without a GPU
 * ========================================================================== */
#ifndef SCMT_CUH
#define SCMT_CUH

#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(STARCODE_CPU_SHIM)
#  include "cuda_shim.h"
#  define SC_DEV
#  define SC_HOSTDEV
#  define SC_KERNEL    void
#  define SC_RESTRICT  __restrict__
static inline int      __popc(uint32_t x) { return __builtin_popcount(x); }
static inline int      __ffs (uint32_t x) { return __builtin_ffs((int)x); }
#  define SC_LDG(p)    (*(p))
#else
#  include <cuda_runtime.h>
#  define SC_DEV       __device__
#  define SC_HOSTDEV   __host__ __device__
#  define SC_KERNEL    __global__ void
#  define SC_RESTRICT  __restrict__
#  define SC_LDG(p)    __ldg(p)
#endif

/* ------------------------------------------------------------ constants --- */
#define TAU_MAX           8              /* trie.c: #define TAU 8            */
#define BAND              (2 * TAU_MAX + 1)
#define NCHILD            6              /* children 0..5 per trie node      */
#define PAD               5              /* padding character code (space)   */
#define MAX_K_FOR_LOOKUP  14             /* starcode.c                       */
#define MAX_HEIGHT        192            /* maximum string length            */
#define MAX_TRIES         32768          /* limit on number of tries (bitmask) */
#define NODE_BASE_BITS    26             /* index of first child, relative   */
#define NODE_MASK_BITS    6              /* bits for children present        */

/* Starcode's translation tables.
 *   translate   : string inserted into the trie (non-DNA -> 0)
 *   altranslate : query string (non-DNA -> 6, never matches)             */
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

/* --------------------------------------------------------- data structures --- */

/*  Flat collection of tries (one array for all tries).
 *
 *  Trie t's nodes live in nw[toff[t] .. toff[t+1]). Within a trie, nodes
 *  are laid out level by level (breadth-first) and a node's children are
 *  always adjacent, in increasing order of character code. So one 32-bit
 *  word is enough for a node:
 *
 *      internal node : nw = (base << 6) | mask
 *                      mask  = bit c is set if a child with character c exists
 *                      base  = index (relative to toff[t]) of the first child
 *                      child c is at base + popc(mask & ((1 << c) - 1))
 *      leaf          : nw = seqid of the string (depth == height)
 *
 *  The trailing 8-character trail (Starcode's node->path) is not stored;
 *  it's built up in registers during the walk.                        */
typedef struct {
  const uint32_t *nw;
  const int64_t  *toff;      /* T + 1 offsets                                */
  int32_t         ntries;
  int32_t         height;
} TrieSet;

/*  K-mer index geometry, the equivalent of Starcode's new_lookup().
 *  Table i uses k-mers of length klen[i] at a fixed position from the
 *  end of the padded string.                                              */
typedef struct {
  int32_t slen;                        /* = height                          */
  int32_t kmers;                       /* = tau + 1                         */
  int32_t klen  [TAU_MAX + 1];
  int32_t koff  [TAU_MAX + 1];         /* start position of table i's k-mer  */
  int32_t dir_bits [TAU_MAX + 1];         /* directory bits per table           */
  int64_t dir_start[TAU_MAX + 2];         /* directory offset for table i       */
} LutGeom;

/*  Inverted k-mer index for all tries.
 *    key[e]  = (table << 56) | (kmer << 24) | trie     (sorted ascending)
 *    msid[e] = smallest seqid in that trie containing this k-mer
 *    dir[]   = per-table directory: first entry whose k-mer's top bits >= b */
typedef struct {
  const uint64_t *key;
  const int32_t  *msid;
  const int64_t  *dir;
  int64_t         n_entries;
} KmerIndex;

#define KEY_TABLE_SHIFT 56
#define KEY_KMER_SHIFT  24
#define KEY_TRIE_MASK   0xFFFFFFull

/*  One task = (trie, query), packed as (trie << 32) | seqid so that
 *  sorting ascending groups by trie then by query.                     */
#define TASK_TRIE(x)   ((int32_t)((x) >> 32))
#define TASK_SID(x)    ((int32_t)((x) & 0xFFFFFFFFull))

/*  Work counters (instrumentation only, doesn't affect the result).       */
typedef struct {
  unsigned long long nodes;      /* child band cells computed                */
  unsigned long long shared;     /* shared portion of 'nodes' used           */
  unsigned long long dash;       /* dash steps                               */
  unsigned long long hits;       /* hits accepted (= number of edges)        */
  unsigned long long tasks;      /* (query, trie) tasks walked               */
  unsigned long long runs;       /* runs executed                            */
} WorkCount;

/* --------------------------------------------------------------- thread indexing -- */
#define SC_TID()     ((int64_t)blockIdx.x * blockDim.x + threadIdx.x)
#define SC_NTHREAD() ((int64_t)gridDim.x * blockDim.x)

SC_HOSTDEV static inline int32_t sc_min(int32_t a, int32_t b) { return a < b ? a : b; }
SC_HOSTDEV static inline int32_t sc_max(int32_t a, int32_t b) { return a > b ? a : b; }

/* Block (= trie number) of a seqid; block bounds follow plan_mt():
 * bounds[i] = Q*i + min(i, R), with Q = n / T and R = n % T.              */
SC_HOSTDEV static inline int32_t block_of(int32_t s, int32_t n, int32_t T) {
  const int32_t Q = n / T, R = n % T;
  const int32_t big = (Q + 1) * R;            /* the first R blocks have size Q+1 */
  if (s < big) return s / (Q + 1);
  return R + (s - big) / Q;
}
SC_HOSTDEV static inline int32_t block_lo(int32_t b, int32_t n, int32_t T) {
  const int32_t Q = n / T, R = n % T;
  return Q * b + sc_min(b, R);
}

#if !defined(STARCODE_CPU_SHIM)
#  define CUDA_CHECK(call) do {                                                \
     cudaError_t _e = (call);                                                  \
     if (_e != cudaSuccess) {                                                  \
       fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,           \
               cudaGetErrorString(_e));                                        \
       exit(EXIT_FAILURE);                                                     \
     } } while (0)
/*  cudaDeviceSynchronize() doesn't report launch errors (e.g. a binary
 *  without code for the GPU architecture in use). cudaGetLastError() is
 *  read first so the failure shows up right at the kernel that caused it. */
#  define CUDA_SYNC(what) do {                                                \
     cudaError_t _l = cudaGetLastError();                                     \
     if (_l != cudaSuccess) {                                                 \
       fprintf(stderr, "CUDA launch error at %s (%s:%d): %s\n",             \
               (what), __FILE__, __LINE__, cudaGetErrorString(_l));           \
       exit(EXIT_FAILURE);                                                    \
     }                                                                        \
     CUDA_CHECK(cudaDeviceSynchronize());                                     \
   } while (0)
#else
#  define CUDA_CHECK(call) (call)
#  define CUDA_SYNC(what)  do { } while (0)
#endif

/* ---------------------------------------------------------------- kernels ----- */
/* mt_lut.cu : k-mer index and task generation */
SC_KERNEL kl_emit_keys (const int8_t *code, int32_t n, int32_t h, LutGeom g,
                        int32_t T, uint64_t *key, int32_t *val);
SC_KERNEL kl_build_dir (KmerIndex ix, LutGeom g, int64_t *dir);
SC_KERNEL kl_count     (const int8_t *code, int32_t n, int32_t h, LutGeom g,
                        int32_t T, KmerIndex ix, int32_t qlo, int32_t qhi,
                        int32_t *ntask);
SC_KERNEL kl_fill      (const int8_t *code, int32_t n, int32_t h, LutGeom g,
                        int32_t T, KmerIndex kmer_idx, int32_t qlo, int32_t qhi,
                        const int64_t *toff_q, uint64_t *task);
SC_KERNEL kl_lcp       (const uint64_t *task, int64_t ntask, const int8_t *qcode,
                        int32_t h, int32_t *lcp);
SC_KERNEL kl_head      (const int32_t *lcp, int64_t ntask, int32_t dmin, int64_t *seg);
SC_KERNEL kl_runs      (const int32_t *lcp, const int64_t *seg, int64_t ntask,
                        int32_t dmin, int32_t R, int32_t *is_start);

/* mt_search.cu : trie walk */
SC_KERNEL km_search    (TrieSet ts, const int8_t * SC_RESTRICT qcode, int32_t tau,
                        const uint64_t *task, const int64_t *run_start,
                        int64_t nrun, unsigned long long *next_run,
                        int32_t *parent, int32_t *degree, WorkCount *wc);

/* mt_cluster.cu : connected components and centroid */
SC_KERNEL kc_init_parent(int32_t *parent, int32_t n);
SC_KERNEL kc_flatten    (int32_t *parent, int32_t n);
SC_KERNEL kc_sum_count  (const int32_t *parent, const int32_t *count,
                         int32_t n, int32_t *csum);
SC_KERNEL kc_max_count  (const int32_t *parent, const int32_t *count,
                         int32_t n, int32_t *best_count);
SC_KERNEL kc_max_degree (const int32_t *parent, const int32_t *count,
                         const int32_t *degree, int32_t n,
                         const int32_t *root_val_count, int32_t *root_max_deg);
SC_KERNEL kc_pick       (const int32_t *parent, const int32_t *count,
                         const int32_t *degree, int32_t n,
                         const int32_t *bcount, const int32_t *bdeg,
                         int32_t *centroid);

/* --------------------------------------------------------------------------
 *  Parallel union-find (root = smallest index) with path halving via
 *  atomicCAS. The smallest root makes the final result deterministic
 *  regardless of the order edges are processed.
 * ------------------------------------------------------------------------ */
/*  parent[] is modified by other threads while the kernel runs, so it's
 *  read past L1 (__ldcg) to avoid reading a stale copy from this SM.      */
#if defined(STARCODE_CPU_SHIM)
static inline int32_t uf_ld(const int32_t *p) { return __atomic_load_n(p, __ATOMIC_RELAXED); }
#else
__device__ static inline int32_t uf_ld(const int32_t *p) { return __ldcg(p); }
#endif

SC_DEV static inline int32_t uf_find(int32_t *parent, int32_t x)
{
  int32_t p = uf_ld(&parent[x]);
  while (p != x) {
    int32_t g = uf_ld(&parent[p]);
    if (p != g) atomicCAS(&parent[x], p, g);
    x = g;
    p = uf_ld(&parent[x]);
  }
  return x;
}

SC_DEV static inline void uf_union(int32_t *parent, int32_t a, int32_t b)
{
  for (;;) {
    a = uf_find(parent, a);
    b = uf_find(parent, b);
    if (a == b) return;
    if (a > b) { int32_t t = a; a = b; b = t; }
    if (atomicCAS(&parent[b], b, a) == b) return;
  }
}

/* Host helper */
LutGeom lut_geometry(int32_t medianlen, int32_t height, int32_t tau);

#endif /* SCMT_CUH */
