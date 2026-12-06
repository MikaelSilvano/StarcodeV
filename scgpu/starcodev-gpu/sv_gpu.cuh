/*
** sv_gpu.cuh -- shared pieces of the StarcodeV GPU port.
**
** The same device code is compiled two ways:
**
**   nvcc                      real CUDA kernels
**   g++ -DSV_CPU_SHIM         a plain C++ build where every "kernel" runs on
**                             a pool of std::threads. There is no GPU on the
**                             development laptop, so this is how the kernels
**                             were checked against the sequential C build
**                             before they ever touched the GPU.
**
** Kernels are written as grid-stride loops (SV_FOR). On the GPU the loop
** index starts at the global thread id and steps by the grid size; in the
** shim it starts at the std::thread number and steps by the pool size. The
** body is identical in both cases, which is the point.
**
** What lives here:
**   - launch / memory / atomic wrappers for both builds
**   - Myers' bit-parallel edit distance (exact, same recurrence as
**     ec_dist() in exactcons.c)
**   - q-gram signature Hamming distance
**   - lock-free union-find whose root is always the smallest index, so the
**     labels match sv_uf_*() in starcodev.c no matter in which order the
**     unions land.
*/
#ifndef SV_GPU_CUH
#define SV_GPU_CUH

#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "sv_alloc.h"

/* Longest string the device distance code handles: 64 * SV_MAXW bases.
** The C build has no such limit; the host checks lengths before launching
** anything and refuses inputs that are too long. */
#define SV_MAXW 8
#define SV_MAXLEN (64 * SV_MAXW)

#if defined(SV_CPU_SHIM)
/* ======================================================= CPU shim build */
#include <algorithm>
#include <thread>
#include <vector>

#define SV_GLOBAL static void
#define SV_DEV    static inline
#define SV_HD     static inline

static thread_local int64_t sv_tid_ = 0;
static thread_local int64_t sv_nth_ = 1;
#define SV_TID()      (sv_tid_)
#define SV_NTHREADS() (sv_nth_)

static inline int sv_shim_threads(void) {
    const char *e = getenv("SV_SHIM_THREADS");
    int t = e ? atoi(e) : 0;
    if (t <= 0) t = (int)std::thread::hardware_concurrency();
    return t > 0 ? t : 1;
}

template <typename F>
static inline void sv_shim_run(int64_t nitems, F body) {
    int64_t t = sv_shim_threads();
    if (t > nitems) t = nitems;
    if (t <= 1) { sv_tid_ = 0; sv_nth_ = 1; body(); return; }
    std::vector<std::thread> pool;
    for (int64_t k = 0; k < t; k++)
        pool.emplace_back([&, k] { sv_tid_ = k; sv_nth_ = t; body(); });
    for (auto &th : pool) th.join();
}

#define SV_LAUNCH(n, kern, ...) do {                                      \
        int64_t n_ = (int64_t)(n);                                        \
        if (n_ > 0) sv_shim_run(n_, [&] { kern(__VA_ARGS__); });          \
    } while (0)
#define SV_SYNC() do { } while (0)

/* plain loads/stores on data that other threads write concurrently */
#define SV_LD(p)     __atomic_load_n((p), __ATOMIC_RELAXED)
#define SV_ST(p, v)  __atomic_store_n((p), (v), __ATOMIC_RELAXED)

SV_DEV int32_t sv_cas32(int32_t *p, int32_t cmp, int32_t val) {
    __atomic_compare_exchange_n(p, &cmp, val, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
    return cmp;
}
SV_DEV int32_t sv_add32(int32_t *p, int32_t v) { return __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
SV_DEV unsigned long long sv_add64(unsigned long long *p, unsigned long long v) {
    return __atomic_fetch_add(p, v, __ATOMIC_RELAXED);
}
SV_DEV void sv_min64(unsigned long long *p, unsigned long long v) {
    unsigned long long old = __atomic_load_n(p, __ATOMIC_RELAXED);
    while (v < old &&
           !__atomic_compare_exchange_n(p, &old, v, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) { }
}
SV_DEV void sv_min32(int32_t *p, int32_t v) {
    int32_t old = __atomic_load_n(p, __ATOMIC_RELAXED);
    while (v < old &&
           !__atomic_compare_exchange_n(p, &old, v, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) { }
}
SV_DEV int sv_popc64(uint64_t x) { return __builtin_popcountll(x); }

/* "device" memory is ordinary heap memory in the shim */
static inline void *sv_dmalloc_bytes(size_t bytes) {
    void *p = sv_calloc(bytes ? bytes : 1, 1);
    if (!p) { fprintf(stderr, "starcodev-gpu: out of memory (%zu bytes)\n", bytes); exit(1); }
    return p;
}
static inline void sv_dfree(void *p) { free(p); }
static inline void sv_h2d(void *d, const void *h, size_t bytes) { if (bytes) memcpy(d, h, bytes); }
static inline void sv_d2h(void *h, const void *d, size_t bytes) { if (bytes) memcpy(h, d, bytes); }
static inline void sv_dzero(void *d, size_t bytes) { if (bytes) memset(d, 0, bytes); }
static inline void sv_dfill_bytes(void *d, int v, size_t bytes) { if (bytes) memset(d, v, bytes); }

#else
/* ============================================================ CUDA build */
#include <cuda_runtime.h>

#define SV_GLOBAL static __global__ void
#define SV_DEV    static __device__ inline
#define SV_HD     static __host__ __device__ inline

#define SV_TID()      ((int64_t)blockIdx.x * blockDim.x + threadIdx.x)
#define SV_NTHREADS() ((int64_t)gridDim.x * blockDim.x)

static inline void sv_cuda_check(cudaError_t e, const char *what) {
    if (e != cudaSuccess) {
        fprintf(stderr, "starcodev-gpu: CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        exit(1);
    }
}

#define SV_TPB 256
/* Kernel launch errors (a missing sm_XX image, bad config) do not show up in
** cudaDeviceSynchronize(), only in cudaGetLastError(). Checking it after
** every launch is what turns a silent "kernel did nothing" into an error. */
#define SV_LAUNCH(n, kern, ...) do {                                      \
        int64_t n_ = (int64_t)(n);                                        \
        if (n_ > 0) {                                                     \
            int64_t b_ = (n_ + SV_TPB - 1) / SV_TPB;                      \
            if (b_ > (1 << 20)) b_ = (1 << 20);                           \
            kern<<<(unsigned)b_, SV_TPB>>>(__VA_ARGS__);                  \
            sv_cuda_check(cudaGetLastError(), #kern);                     \
        }                                                                 \
    } while (0)
#define SV_SYNC() sv_cuda_check(cudaDeviceSynchronize(), "synchronize")

#define SV_LD(p)     (*(volatile __typeof__(*(p)) *)(p))
#define SV_ST(p, v)  (*(volatile __typeof__(*(p)) *)(p) = (v))

SV_DEV int32_t sv_cas32(int32_t *p, int32_t cmp, int32_t val) {
    return (int32_t)atomicCAS((int *)p, (int)cmp, (int)val);
}
SV_DEV int32_t sv_add32(int32_t *p, int32_t v) { return (int32_t)atomicAdd((int *)p, (int)v); }
SV_DEV unsigned long long sv_add64(unsigned long long *p, unsigned long long v) { return atomicAdd(p, v); }
SV_DEV void sv_min64(unsigned long long *p, unsigned long long v) { atomicMin(p, v); }
SV_DEV void sv_min32(int32_t *p, int32_t v) { atomicMin((int *)p, (int)v); }
SV_DEV int sv_popc64(uint64_t x) { return __popcll((unsigned long long)x); }

static inline void *sv_dmalloc_bytes(size_t bytes) {
    void *p = NULL;
    sv_cuda_check(cudaMalloc(&p, bytes ? bytes : 1), "cudaMalloc");
    sv_cuda_check(cudaMemset(p, 0, bytes ? bytes : 1), "cudaMemset");
    return p;
}
static inline void sv_dfree(void *p) { if (p) cudaFree(p); }
static inline void sv_h2d(void *d, const void *h, size_t bytes) {
    if (bytes) sv_cuda_check(cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice), "copy to device");
}
static inline void sv_d2h(void *h, const void *d, size_t bytes) {
    if (bytes) sv_cuda_check(cudaMemcpy(h, d, bytes, cudaMemcpyDeviceToHost), "copy to host");
}
static inline void sv_dzero(void *d, size_t bytes) {
    if (bytes) sv_cuda_check(cudaMemset(d, 0, bytes), "cudaMemset");
}
static inline void sv_dfill_bytes(void *d, int v, size_t bytes) {
    if (bytes) sv_cuda_check(cudaMemset(d, v, bytes), "cudaMemset");
}
#endif

#define SV_FOR(i, n) for (int64_t i = SV_TID(); i < (int64_t)(n); i += SV_NTHREADS())

template <typename T> static inline T *sv_dalloc(size_t count) {
    return (T *)sv_dmalloc_bytes(count * sizeof(T));
}
template <typename T> static inline T *sv_dupload(const T *h, size_t count) {
    T *d = sv_dalloc<T>(count);
    sv_h2d(d, h, count * sizeof(T));
    return d;
}

/* ------------------------------------------------------------- strings */
/* All strings of one set packed back to back: chars + offset + length. */
typedef struct {
    char    *chars;   /* device */
    int64_t *off;     /* device */
    int32_t *len;     /* device */
    int32_t  n;
    int32_t  maxlen;
} sv_dstrings_t;

static inline void sv_dstrings_upload(const char *const *seqs, const int32_t *lens, int32_t n,
                                      sv_dstrings_t *out) {
    int64_t total_len = 0;
    int32_t max_len = 0;
    int64_t *off = (int64_t *)sv_malloc(((size_t)n + 1) * sizeof(int64_t));
    for (int32_t i = 0; i < n; i++) { off[i] = total_len; total_len += lens[i]; if (lens[i] > max_len) max_len = lens[i]; }
    off[n] = total_len;
    char *buf = (char *)sv_malloc((size_t)(total_len > 0 ? total_len : 1));
    for (int32_t i = 0; i < n; i++) memcpy(buf + off[i], seqs[i], (size_t)lens[i]);
    out->chars = sv_dupload(buf, (size_t)(total_len > 0 ? total_len : 1));
    out->off = sv_dupload(off, (size_t)n + 1);
    out->len = sv_dupload(lens, (size_t)(n > 0 ? n : 1));
    out->n = n;
    out->maxlen = max_len;
    free(buf); free(off);
}
static inline void sv_dstrings_free(sv_dstrings_t *s) {
    sv_dfree(s->chars); sv_dfree(s->off); sv_dfree(s->len);
    s->chars = NULL; s->off = NULL; s->len = NULL;
}

/* ------------------------------------------------------- edit distance */
SV_HD int sv_base_code(char c) {
    switch (c) {
        case 'A': return 0;
        case 'C': return 1;
        case 'G': return 2;
        case 'T': return 3;
        default:  return -1;
    }
}

/* Myers / Hyyro block recurrence, column by column over the text. eq holds
** 4 rows of W words (A, C, G, T) for the pattern pat[0..m). A text
** character outside ACGT gets its mask built on the spot from the pattern,
** exactly like ec_dist(), so 'N' only matches 'N'. Returns the exact
** Levenshtein distance. */
SV_DEV int32_t sv_myers(const uint64_t *eq, int32_t W, const char *pat, int32_t m,
                        const char *t, int32_t n) {
    if (m == 0) return n;
    if (n == 0) return m;
    uint64_t Pv[SV_MAXW], Mv[SV_MAXW], tmp[SV_MAXW];
    for (int32_t w = 0; w < W; w++) { Pv[w] = ~0ULL; Mv[w] = 0; }
    const uint64_t last = 1ULL << ((m - 1) % 64);
    int32_t score = m;
    for (int32_t j = 0; j < n; j++) {
        const uint64_t *row;
        int b = sv_base_code(t[j]);
        if (b >= 0) {
            row = eq + b * W;
        } else {
            for (int32_t w = 0; w < W; w++) tmp[w] = 0;
            for (int32_t i = 0; i < m; i++)
                if (pat[i] == t[j]) tmp[i / 64] |= 1ULL << (i % 64);
            row = tmp;
        }
        int hin = 1;
        for (int32_t w = 0; w < W; w++) {
            uint64_t Eq = row[w], P = Pv[w], M = Mv[w];
            uint64_t Xv = Eq | M;
            if (hin < 0) Eq |= 1;
            uint64_t Xh = (((Eq & P) + P) ^ P) | Eq;
            uint64_t Ph = M | ~(Xh | P);
            uint64_t Mh = P & Xh;
            uint64_t high = (w == W - 1) ? last : (1ULL << 63);
            int hout = 0;
            if (Ph & high) hout = 1;
            else if (Mh & high) hout = -1;
            Ph <<= 1;
            Mh <<= 1;
            if (hin < 0) Mh |= 1;
            else if (hin > 0) Ph |= 1;
            Pv[w] = Mh | ~(Xv | Ph);
            Mv[w] = Ph & Xv;
            hin = hout;
        }
        score += hin;
    }
    return score;
}

/* Build the 4 x W pattern masks into eq (caller-provided, 4*SV_MAXW words). */
SV_DEV int32_t sv_peq_fill(const char *pat, int32_t m, uint64_t *eq) {
    int32_t W = m > 0 ? (m + 63) / 64 : 1;
    for (int32_t k = 0; k < 4 * W; k++) eq[k] = 0;
    for (int32_t i = 0; i < m; i++) {
        int b = sv_base_code(pat[i]);
        if (b >= 0) eq[b * W + i / 64] |= 1ULL << (i % 64);
    }
    return W;
}

/* Distance between two raw strings; the first one is the pattern. */
SV_DEV int32_t sv_dist(const char *a, int32_t len_a, const char *b, int32_t len_b) {
    if (len_a == 0) return len_b;
    if (len_b == 0) return len_a;
    uint64_t eq[4 * SV_MAXW];
    int32_t W = sv_peq_fill(a, len_a, eq);
    return sv_myers(eq, W, a, len_a, b, len_b);
}

/* ------------------------------------------------------ signatures */
/* PG_SIG_BYTES = 48 = 6 words. Rows are 48-byte aligned, so 8-byte loads are fine. */
SV_DEV int sv_sig_hamming(const uint8_t *S, int64_t a, int64_t b) {
    const uint64_t *sa = (const uint64_t *)(S + a * 48);
    const uint64_t *sb = (const uint64_t *)(S + b * 48);
    int d = 0;
    for (int k = 0; k < 6; k++) d += sv_popc64(sa[k] ^ sb[k]);
    return d;
}

/* ------------------------------------------------------ union-find */
/* Parents only ever point to a smaller index (hooks put the larger root
** under the smaller one, and path halving only jumps to an ancestor), so the
** root of every tree is its smallest member, the same labels as the
** sequential sv_uf_*() regardless of how the unions interleave. */
SV_DEV int32_t sv_uf_find_d(int32_t *p, int32_t x) {
    int32_t parent_x = SV_LD(&p[x]);
    while (parent_x != x) {
        int32_t grandparent = SV_LD(&p[parent_x]);
        if (grandparent != parent_x) SV_ST(&p[x], grandparent);
        x = parent_x;
        parent_x = grandparent;
    }
    return x;
}

/* Returns 1 if this call joined two different components. */
SV_DEV int sv_uf_union_d(int32_t *p, int32_t a, int32_t b) {
    while (1) {
        a = sv_uf_find_d(p, a);
        b = sv_uf_find_d(p, b);
        if (a == b) return 0;
        if (a > b) { int32_t t = a; a = b; b = t; }
        if (sv_cas32(&p[b], b, a) == b) return 1;
        /* b got hooked by someone else in the meantime: start over */
    }
}

SV_GLOBAL k_uf_init(int32_t *p, int32_t n) {
    SV_FOR(i, n) p[i] = (int32_t)i;
}
SV_GLOBAL k_uf_labels(int32_t *p, int32_t n, int32_t *lab) {
    SV_FOR(i, n) lab[i] = sv_uf_find_d(p, (int32_t)i);
}

#endif /* SV_GPU_CUH */
