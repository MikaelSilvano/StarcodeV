/*
** sv_parallel.c -- thread pool behind sv_parallel_for. See sv_parallel.h.
**
** The calling thread is thread 0 and takes part in every loop; the pool
** holds the other threads-1 workers. A loop publishes its description
** (function, context, size, chunk) under the pool mutex, wakes the workers,
** works on chunks itself, and waits until every worker has reported back.
*/
#define _GNU_SOURCE
#include "sv_parallel.h"

#include <pthread.h>
#include <stdlib.h>
#include <unistd.h>
#include "sv_alloc.h"
#ifdef __linux__
#include <sched.h>
#endif

#define SV_MAX_THREADS 256

static __thread int g_tid = 0;         /* index of this thread */
static __thread int g_in_loop = 0;     /* 1 inside a parallel loop */

typedef struct {
    pthread_mutex_t mutex;
    pthread_cond_t  wake;              /* workers wait here for a new loop */
    pthread_cond_t  idle;              /* the caller waits here for the workers */
    pthread_t      *th;
    int             nworkers;
    uint64_t        gen;               /* counts the loops started so far */
    int             running;           /* workers still busy in the current loop */
    int             stop;
    sv_range_fn     fn;
    void           *ctx;
    int64_t         n, chunk, next;    /* next: first item not yet handed out */
} sv_pool_t;

static sv_pool_t P = { PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER,
                       PTHREAD_COND_INITIALIZER, NULL, 0, 0, 0, 0, NULL, NULL, 0, 0, 0 };
static int g_nthreads = 0;             /* requested thread count, 0 = not set yet */

static int default_threads(void) {
    int n = 0;
#ifdef __linux__
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set) == 0) n = CPU_COUNT(&set);
#endif
    if (n < 1) n = (int)sysconf(_SC_NPROCESSORS_ONLN);
    if (n < 1) n = 1;
    return n;
}

static void run_chunks(int tid) {
    for (;;) {
        int64_t lo = __atomic_fetch_add(&P.next, P.chunk, __ATOMIC_RELAXED);
        if (lo >= P.n) break;
        int64_t hi = lo + P.chunk;
        if (hi > P.n) hi = P.n;
        P.fn(lo, hi, tid, P.ctx);
    }
}

static void *worker_main(void *arg) {
    const int tid = (int)(intptr_t)arg;
    g_tid = tid;
    g_in_loop = 1;
    uint64_t seen = 0;
    pthread_mutex_lock(&P.mutex);
    for (;;) {
        while (P.gen == seen && !P.stop) pthread_cond_wait(&P.wake, &P.mutex);
        if (P.stop) break;
        seen = P.gen;
        pthread_mutex_unlock(&P.mutex);
        run_chunks(tid);
        pthread_mutex_lock(&P.mutex);
        if (--P.running == 0) pthread_cond_signal(&P.idle);
    }
    pthread_mutex_unlock(&P.mutex);
    return NULL;
}

static void pool_stop(void) {
    if (!P.th) return;
    pthread_mutex_lock(&P.mutex);
    P.stop = 1;
    pthread_cond_broadcast(&P.wake);
    pthread_mutex_unlock(&P.mutex);
    for (int i = 0; i < P.nworkers; i++) pthread_join(P.th[i], NULL);
    free(P.th);
    P.th = NULL;
    P.nworkers = 0;
    P.stop = 0;
}

static void pool_start(int nthreads) {
    P.th = (pthread_t *)sv_malloc((size_t)(nthreads > 1 ? nthreads - 1 : 1) * sizeof(pthread_t));
    P.nworkers = 0;
    P.gen = 0;
    for (int i = 1; i < nthreads; i++) {
        if (pthread_create(&P.th[P.nworkers], NULL, worker_main, (void *)(intptr_t)i) != 0) break;
        P.nworkers++;
    }
    /* if a thread could not be created, the loop still runs on those that exist */
}

void sv_set_threads(int t) {
    if (t < 1) return;
    if (t > SV_MAX_THREADS) t = SV_MAX_THREADS;
    if (t == g_nthreads) return;
    pool_stop();
    g_nthreads = t;
}

int sv_max_threads(void) {
    if (g_nthreads == 0) g_nthreads = default_threads() > SV_MAX_THREADS ? SV_MAX_THREADS : default_threads();
    return g_nthreads;
}

int sv_thread_num(void) { return g_tid; }

void sv_parallel_for(int64_t n, int64_t chunk, sv_range_fn fn, void *ctx) {
    if (n <= 0) return;
    const int T = sv_max_threads();
    if (chunk <= 0) {
        chunk = n / ((int64_t)T * 8);
        if (chunk < 1) chunk = 1;
    }
    if (T <= 1 || g_in_loop || n <= chunk) {   /* one chunk or one thread: no hand-off */
        fn(0, n, g_tid, ctx);
        return;
    }
    if (!P.th) pool_start(T);

    pthread_mutex_lock(&P.mutex);
    P.fn = fn; P.ctx = ctx; P.n = n; P.chunk = chunk;
    __atomic_store_n(&P.next, 0, __ATOMIC_RELAXED);
    P.running = P.nworkers;
    P.gen++;
    pthread_cond_broadcast(&P.wake);
    pthread_mutex_unlock(&P.mutex);

    g_in_loop = 1;
    run_chunks(0);
    g_in_loop = 0;

    pthread_mutex_lock(&P.mutex);
    while (P.running > 0) pthread_cond_wait(&P.idle, &P.mutex);
    pthread_mutex_unlock(&P.mutex);
}

sv_acc_t *sv_acc_new(void) {
    return (sv_acc_t *)sv_calloc((size_t)sv_max_threads(), sizeof(sv_acc_t));
}

int64_t sv_acc_sum(const sv_acc_t *a, int k) {
    int64_t s = 0;
    for (int t = 0; t < sv_max_threads(); t++) s += a[t].c[k];
    return s;
}
