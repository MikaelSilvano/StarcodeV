/*
** sv_parallel.h -- thread pool and atomic helpers of StarcodeV.
**
** StarcodeV runs on POSIX threads. A pool of worker threads is created once
** (sv_set_threads) and reused by every parallel loop. Work is split into
** independent items (one read, one candidate pair, one core, one orphan);
** the threads take chunks of items from a shared atomic counter, so a slow
** chunk never holds the others back.
**
** Threads write to shared memory in only two ways:
**
**   - union-find parent pointers      compare-and-swap (sv_cas32)
**   - best absorption key per orphan  atomic minimum   (sv_min64)
**
** Both operations are commutative, so the final result is the same for
** every thread count and every interleaving. Counters are kept in one slot
** per thread (sv_acc_t) and added up after the loop.
**
** A parallel loop started from inside another parallel loop runs on the
** calling thread only.
*/
#ifndef SV_PARALLEL_HEADER
#define SV_PARALLEL_HEADER

#include <stdint.h>

/* Number of threads used by the next parallel loops (default: the number of
** CPUs this process may run on). */
void sv_set_threads(int t);
int  sv_max_threads(void);
/* Index of the calling thread, 0 .. sv_max_threads()-1; 0 outside a loop. */
int  sv_thread_num(void);

/* Calls fn(lo, hi, tid, ctx) for consecutive chunks [lo, hi) that together
** cover [0, n). chunk <= 0 picks a chunk size from n and the thread count.
** Returns when every chunk is done. */
typedef void (*sv_range_fn)(int64_t lo, int64_t hi, int tid, void *ctx);
void sv_parallel_for(int64_t n, int64_t chunk, sv_range_fn fn, void *ctx);

/* One block of 16 counters per thread, each block on its own cache lines. */
typedef struct { int64_t c[16]; } sv_acc_t;
sv_acc_t *sv_acc_new(void);                       /* sv_max_threads() blocks, zeroed */
int64_t   sv_acc_sum(const sv_acc_t *a, int k);   /* sum of counter k over all threads */

static inline int32_t sv_load32(const int32_t *p) {
    return __atomic_load_n(p, __ATOMIC_RELAXED);
}
static inline void sv_store32(int32_t *p, int32_t v) {
    __atomic_store_n(p, v, __ATOMIC_RELAXED);
}
/* Returns 1 when *p held `expect` and now holds `desired`. */
static inline int sv_cas32(int32_t *p, int32_t expect, int32_t desired) {
    return __atomic_compare_exchange_n(p, &expect, desired, 0,
                                       __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
}
static inline int64_t sv_load64(const int64_t *p) {
    return __atomic_load_n(p, __ATOMIC_RELAXED);
}
/* *p = min(*p, v), atomically. */
static inline void sv_min64(int64_t *p, int64_t v) {
    int64_t cur = __atomic_load_n(p, __ATOMIC_RELAXED);
    while (v < cur &&
           !__atomic_compare_exchange_n(p, &cur, v, 1, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
    }
}

#endif /* SV_PARALLEL_HEADER */
