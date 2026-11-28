/*
** exactcons.c -- see exactcons.h.
**
** Parallel structure (sv_parallel_for, see sv_parallel.h):
**   H        one work item per row i of the pair triangle; each thread keeps
**            its own histogram and edge list, merged at the end in (i, j) order
**   S4       one work item per orphan
**   audit    one work item per sampled read
*/
#include "exactcons.h"
#include "starcodev.h"
#include "sv_parallel.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "sv_alloc.h"

static inline int base_code(char c) {
    switch (c) {
        case 'A': return 0;
        case 'C': return 1;
        case 'G': return 2;
        case 'T': return 3;
        default:  return -1;
    }
}

/* ================================================================ distance */

void ec_peq_build(const char *s, int32_t len, ec_peq_t *p) {
    p->len = len;
    p->words = len > 0 ? (len + 63) / 64 : 1;
    p->seq = s;
    p->eq = (uint64_t *)sv_calloc((size_t)4 * p->words, sizeof(uint64_t));
    for (int32_t i = 0; i < len; i++) {
        int b = base_code(s[i]);
        if (b >= 0) p->eq[b * p->words + i / 64] |= 1ULL << (i % 64);
    }
}

void ec_peq_free(ec_peq_t *p) {
    free(p->eq);
    p->eq = NULL;
}

/* Block version of the bit-vector algorithm, run over every block for each
** text character. hin/hout are the horizontal deltas entering and leaving a
** block; the top row of the table is 0,1,2,... so block 0 always receives
** +1. The score follows the bottom-right cell and starts at m (empty text
** against the whole pattern). */
int32_t ec_dist(const ec_peq_t *p, const char *t, int32_t n) {
    int32_t m = p->len;
    if (m == 0) return n;
    if (n == 0) return m;
    int32_t W = p->words;

    uint64_t pv_stack[16], mv_stack[16], tmp_stack[16];
    uint64_t *Pv = pv_stack, *Mv = mv_stack, *tmp = tmp_stack;
    if (W > 16) {
        Pv = (uint64_t *)sv_malloc((size_t)W * sizeof(uint64_t));
        Mv = (uint64_t *)sv_malloc((size_t)W * sizeof(uint64_t));
        tmp = (uint64_t *)sv_malloc((size_t)W * sizeof(uint64_t));
    }
    for (int32_t w = 0; w < W; w++) { Pv[w] = ~0ULL; Mv[w] = 0; }
    const uint64_t last = 1ULL << ((m - 1) % 64);
    int32_t score = m;

    for (int32_t j = 0; j < n; j++) {
        const uint64_t *eq;
        int b = base_code(t[j]);
        if (b >= 0) {
            eq = p->eq + (size_t)b * W;
        } else {
            /* not A/C/G/T: build the mask by hand (rare, keeps the result exact) */
            memset(tmp, 0, (size_t)W * sizeof(uint64_t));
            for (int32_t i = 0; i < m; i++)
                if (p->seq[i] == t[j]) tmp[i / 64] |= 1ULL << (i % 64);
            eq = tmp;
        }
        int hin = 1;
        for (int32_t w = 0; w < W; w++) {
            uint64_t Eq = eq[w], P = Pv[w], M = Mv[w];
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
    if (W > 16) { free(Pv); free(Mv); free(tmp); }
    return score;
}

/* ================================================================ edges */

static void edges_push(ec_edges_t *e, int32_t a, int32_t b, int32_t d) {
    if (e->count == e->cap) {
        e->cap = e->cap ? e->cap * 2 : 1024;
        e->a = (int32_t *)sv_realloc(e->a, (size_t)e->cap * sizeof(int32_t));
        e->b = (int32_t *)sv_realloc(e->b, (size_t)e->cap * sizeof(int32_t));
        e->d = (int32_t *)sv_realloc(e->d, (size_t)e->cap * sizeof(int32_t));
    }
    e->a[e->count] = a; e->b[e->count] = b; e->d[e->count] = d;
    e->count++;
}

static void edges_reserve(ec_edges_t *e, int64_t need) {
    if (need <= e->cap) return;
    e->cap = need;
    e->a = (int32_t *)sv_realloc(e->a, (size_t)e->cap * sizeof(int32_t));
    e->b = (int32_t *)sv_realloc(e->b, (size_t)e->cap * sizeof(int32_t));
    e->d = (int32_t *)sv_realloc(e->d, (size_t)e->cap * sizeof(int32_t));
}

void ec_edges_free(ec_edges_t *e) {
    free(e->a); free(e->b); free(e->d);
    e->a = e->b = e->d = NULL;
    e->count = e->cap = 0;
}

typedef struct {
    const ec_peq_t *peq; const char *const *cons; const int32_t *lens;
    int32_t k, dmax, keep;
    int64_t *th;                   /* histogram of every thread, (dmax+1) cells each */
    ec_edges_t *thread_edges;                /* edge list of every thread */
    int want_edges;
} allpairs_ctx_t;

static void allpairs_body(int64_t lo, int64_t hi, int tid, void *c) {
    allpairs_ctx_t *q = (allpairs_ctx_t *)c;
    int64_t *h = q->th + (size_t)tid * (size_t)(q->dmax + 1);
    ec_edges_t *e = &q->thread_edges[tid];
    for (int64_t i = lo; i < hi; i++) {
        for (int32_t j = (int32_t)i + 1; j < q->k; j++) {
            int32_t len_diff = q->lens[i] - q->lens[j];
            if (len_diff < 0) len_diff = -len_diff;
            if (len_diff > q->dmax) continue;           /* distance >= length gap */
            int32_t d = ec_dist(&q->peq[i], q->cons[j], q->lens[j]);
            if (d > q->dmax) continue;
            h[d]++;
            if (q->want_edges && d <= q->keep) edges_push(e, (int32_t)i, j, d);
        }
    }
}

void ec_all_pairs(const ec_peq_t *peq, const char *const *cons, const int32_t *lens,
                  int32_t k, int32_t dmax, int32_t keep,
                  int64_t *hist, ec_edges_t *edges) {
    memset(hist, 0, (size_t)(dmax + 1) * sizeof(int64_t));
    const int T = sv_max_threads();
    int64_t *thread_hist = (int64_t *)sv_calloc((size_t)T * (size_t)(dmax + 1), sizeof(int64_t));
    ec_edges_t *thread_edges = (ec_edges_t *)sv_calloc((size_t)T, sizeof(ec_edges_t));

    allpairs_ctx_t allpairs_ctx = { peq, cons, lens, k, dmax, keep, thread_hist, thread_edges, edges != NULL };
    sv_parallel_for(k, 4, allpairs_body, &allpairs_ctx);
    for (int t = 0; t < T; t++)
        for (int32_t d = 0; d <= dmax; d++) hist[d] += thread_hist[(size_t)t * (size_t)(dmax + 1) + d];

    if (edges) {
        /* Every row i was handled by one thread, in increasing j, so placing
        ** the rows by i gives the edges in (i, j) order. */
        int64_t *row_start = (int64_t *)sv_calloc((size_t)k + 1, sizeof(int64_t));
        int64_t edge_total = 0;
        for (int t = 0; t < T; t++) {
            edge_total += thread_edges[t].count;
            for (int64_t x = 0; x < thread_edges[t].count; x++) row_start[thread_edges[t].a[x] + 1]++;
        }
        for (int32_t i = 0; i < k; i++) row_start[i + 1] += row_start[i];
        const int64_t base = edges->count;
        edges_reserve(edges, base + edge_total);
        for (int t = 0; t < T; t++)
            for (int64_t x = 0; x < thread_edges[t].count; x++) {
                int64_t pos = base + row_start[thread_edges[t].a[x]]++;
                edges->a[pos] = thread_edges[t].a[x]; edges->b[pos] = thread_edges[t].b[x]; edges->d[pos] = thread_edges[t].d[x];
            }
        edges->count = base + edge_total;
        free(row_start);
    }
    for (int t = 0; t < T; t++) ec_edges_free(&thread_edges[t]);
    free(thread_edges); free(thread_hist);
}

/* ================================================================ S3 */

int64_t ec_s3_merge(const ec_edges_t *e, int32_t k, int32_t tau, int32_t keep,
                    int32_t *lab_out, int32_t *c_post_out) {
    sv_uf_t uf;
    sv_uf_init(&uf, k);
    int64_t unions = 0;
    for (int64_t x = 0; x < e->count; x++)
        if (e->d[x] <= tau && sv_uf_union(&uf, e->a[x], e->b[x])) unions++;

    int32_t c_post = keep + 1;
    for (int64_t x = 0; x < e->count; x++)
        if (e->d[x] < c_post && sv_uf_find(&uf, e->a[x]) != sv_uf_find(&uf, e->b[x]))
            c_post = e->d[x];

    sv_uf_labels(&uf, lab_out);
    sv_uf_free(&uf);
    *c_post_out = c_post;
    return unions;
}

/* ================================================================ S4 */

/* neighbour lists in CSR form, built from the undirected edge list */
typedef struct { int64_t *start; int32_t *nb; int32_t *d; } csr_t;

static void csr_build(const ec_edges_t *e, int32_t k, csr_t *g) {
    g->start = (int64_t *)sv_calloc((size_t)k + 1, sizeof(int64_t));
    for (int64_t x = 0; x < e->count; x++) { g->start[e->a[x] + 1]++; g->start[e->b[x] + 1]++; }
    for (int32_t i = 0; i < k; i++) g->start[i + 1] += g->start[i];
    int64_t total_deg = g->start[k];
    g->nb = (int32_t *)sv_malloc((size_t)(total_deg > 0 ? total_deg : 1) * sizeof(int32_t));
    g->d  = (int32_t *)sv_malloc((size_t)(total_deg > 0 ? total_deg : 1) * sizeof(int32_t));
    int64_t *fill = (int64_t *)sv_malloc((size_t)(k > 0 ? k : 1) * sizeof(int64_t));
    memcpy(fill, g->start, (size_t)k * sizeof(int64_t));
    for (int64_t x = 0; x < e->count; x++) {
        int32_t a = e->a[x], b = e->b[x];
        g->nb[fill[a]] = b; g->d[fill[a]++] = e->d[x];
        g->nb[fill[b]] = a; g->d[fill[b]++] = e->d[x];
    }
    free(fill);
}

static void csr_free(csr_t *g) { free(g->start); free(g->nb); free(g->d); }

typedef struct {
    const char *const *orph; const int32_t *orph_lens;
    const ec_peq_t *peq; const int32_t *cons_lens; int32_t k;
    const int32_t *s3_label; const csr_t *csr; int32_t keep;
    int32_t c_post, tau_abs;
    const int32_t *best_dist_in, *best_idx_in;
    int32_t *best_idx_out; uint8_t *absorbed_out;
    int32_t **cand, **cand_dist;          /* per thread: candidate list and its distances */
    sv_acc_t *acc;                 /* per thread: fast, local, full, moved, added, tie, dist calls */
} s4r_ctx_t;

static void s4r_body(int64_t lo, int64_t hi, int tid, void *c) {
    s4r_ctx_t *q = (s4r_ctx_t *)c;
    const csr_t *g = q->csr;
    int32_t *cand = q->cand[tid], *cd = q->cand_dist[tid];
    int64_t n_fast = 0, n_local = 0, n_full = 0, n_moved = 0, n_added = 0, n_tie = 0, n_dist = 0;
    for (int64_t o = lo; o < hi; o++) {
        int32_t bi = q->best_idx_in[o], a = q->best_dist_in[o];
        q->best_idx_out[o] = -1;
        q->absorbed_out[o] = 0;

        if (bi >= 0 && 2 * a < q->c_post) {
            q->best_idx_out[o] = bi;
            q->absorbed_out[o] = 1;
            n_fast++;
            continue;
        }

        /* collect the candidates whose exact distance is needed */
        int32_t n_cand = 0;
        int32_t len = q->orph_lens[o];
        if (bi >= 0 && a + q->tau_abs <= q->keep) {
            n_local++;
            cand[n_cand] = bi; cd[n_cand] = a; n_cand++;
            for (int64_t x = g->start[bi]; x < g->start[bi + 1]; x++) {
                if (g->d[x] > a + q->tau_abs) continue;
                int32_t cons_idx = g->nb[x];
                int32_t len_diff = q->cons_lens[cons_idx] - len; if (len_diff < 0) len_diff = -len_diff;
                if (len_diff > q->tau_abs) continue;
                cand[n_cand] = cons_idx; cd[n_cand] = ec_dist(&q->peq[cons_idx], q->orph[o], len); n_cand++;
                n_dist++;
            }
        } else {
            n_full++;
            for (int32_t cons_idx = 0; cons_idx < q->k; cons_idx++) {
                int32_t len_diff = q->cons_lens[cons_idx] - len; if (len_diff < 0) len_diff = -len_diff;
                if (len_diff > q->tau_abs) continue;
                cand[n_cand] = cons_idx; cd[n_cand] = ec_dist(&q->peq[cons_idx], q->orph[o], len); n_cand++;
                n_dist++;
            }
        }

        /* nearest consensus, ties to the smaller index */
        int32_t best = -1, best_d = INT_MAX;
        for (int32_t x = 0; x < n_cand; x++)
            if (cd[x] < best_d || (cd[x] == best_d && cand[x] < best)) { best_d = cd[x]; best = cand[x]; }
        if (best < 0 || best_d > q->tau_abs) continue;

        /* a consensus from another component just as close: do not pick a side */
        int tie = 0;
        for (int32_t x = 0; x < n_cand; x++)
            if (cd[x] == best_d && q->s3_label[cand[x]] != q->s3_label[best]) { tie = 1; break; }
        if (tie) { n_tie++; continue; }

        q->best_idx_out[o] = best;
        q->absorbed_out[o] = 1;
        if (bi < 0) n_added++;
        else if (q->s3_label[bi] != q->s3_label[best]) n_moved++;
    }
    sv_acc_t *r = &q->acc[tid];
    r->c[0] += n_fast; r->c[1] += n_local; r->c[2] += n_full; r->c[3] += n_moved;
    r->c[4] += n_added; r->c[5] += n_tie; r->c[6] += n_dist;
}

void ec_s4_resolve(const char *const *orph, const int32_t *orph_lens, int32_t n_orphans,
                   const ec_peq_t *peq, const char *const *cons, const int32_t *cons_lens, int32_t k,
                   const int32_t *s3_label, const ec_edges_t *edges, int32_t keep,
                   int32_t c_post, int32_t tau_abs,
                   const int32_t *best_dist_in, const int32_t *best_idx_in,
                   int32_t *best_idx_out, uint8_t *absorbed_out, ec_s4_stats_t *st) {
    (void)cons;
    memset(st, 0, sizeof(*st));
    csr_t csr;
    csr_build(edges, k, &csr);

    const int T = sv_max_threads();
    int32_t **cand = (int32_t **)sv_calloc((size_t)T, sizeof(int32_t *));
    int32_t **cd = (int32_t **)sv_calloc((size_t)T, sizeof(int32_t *));
    for (int t = 0; t < T; t++) {
        cand[t] = (int32_t *)sv_malloc((size_t)(k > 0 ? k : 1) * sizeof(int32_t));
        cd[t] = (int32_t *)sv_malloc((size_t)(k > 0 ? k : 1) * sizeof(int32_t));
    }
    s4r_ctx_t s4_ctx = { orph, orph_lens, peq, cons_lens, k, s3_label, &csr, keep, c_post, tau_abs,
                     best_dist_in, best_idx_in, best_idx_out, absorbed_out, cand, cd, sv_acc_new() };
    sv_parallel_for(n_orphans, 16, s4r_body, &s4_ctx);

    int64_t n_fast = sv_acc_sum(s4_ctx.acc, 0), n_local = sv_acc_sum(s4_ctx.acc, 1), n_full = sv_acc_sum(s4_ctx.acc, 2);
    int64_t n_moved = sv_acc_sum(s4_ctx.acc, 3), n_added = sv_acc_sum(s4_ctx.acc, 4), n_tie = sv_acc_sum(s4_ctx.acc, 5);
    int64_t n_dist = sv_acc_sum(s4_ctx.acc, 6);
    for (int t = 0; t < T; t++) { free(cand[t]); free(cd[t]); }
    free(cand); free(cd); free(s4_ctx.acc);
    st->fast = n_fast; st->local = n_local; st->full = n_full; st->moved = n_moved;
    st->added = n_added; st->tie_rejected = n_tie; st->dist_calls = n_dist;
    csr_free(&csr);
}

/* ================================================================ S1 audit */

/* With at most tau edits, cutting a into tau+1 pieces leaves at least one
** piece untouched, and that piece shows up in b shifted by at most tau.
** So if no piece matches, d(a,b) > tau for sure. */
static int pigeonhole_pass(const char *a, int32_t la, const char *b, int32_t lb, int32_t tau) {
    int32_t pieces = tau + 1;
    if (la < pieces) return 1;
    for (int32_t t = 0; t < pieces; t++) {
        int32_t s = (int32_t)((int64_t)t * la / pieces);
        int32_t e = (int32_t)((int64_t)(t + 1) * la / pieces);
        int32_t L = e - s;
        for (int32_t delta = -tau; delta <= tau; delta++) {
            int32_t q = s + delta;
            if (q < 0 || q + L > lb) continue;
            if (a[s] == b[q] && memcmp(a + s, b + q, (size_t)L) == 0) return 1;
        }
    }
    return 0;
}

typedef struct {
    const char *const *seqs; const int32_t *lens; int32_t n;
    const int32_t *lab1; int32_t tau_core, sample;
    sv_acc_t *acc;                 /* per thread: neighbours, cross-component, reads affected */
} audit_ctx_t;

static void audit_body(int64_t lo, int64_t hi, int tid, void *c) {
    audit_ctx_t *q = (audit_ctx_t *)c;
    int64_t neighbor_cnt = 0, cross = 0, affected = 0;
    for (int64_t s = lo; s < hi; s++) {
        int32_t i = (int32_t)(s * q->n / q->sample);
        ec_peq_t p;
        ec_peq_build(q->seqs[i], q->lens[i], &p);
        int flagged = 0;
        for (int32_t j = 0; j < q->n; j++) {
            if (j == i) continue;
            int32_t len_diff = q->lens[i] - q->lens[j]; if (len_diff < 0) len_diff = -len_diff;
            if (len_diff > q->tau_core) continue;
            if (!pigeonhole_pass(q->seqs[i], q->lens[i], q->seqs[j], q->lens[j], q->tau_core)) continue;
            if (ec_dist(&p, q->seqs[j], q->lens[j]) > q->tau_core) continue;
            neighbor_cnt++;
            if (q->lab1[i] != q->lab1[j]) { cross++; flagged = 1; }
        }
        if (flagged) affected++;
        ec_peq_free(&p);
    }
    q->acc[tid].c[0] += neighbor_cnt; q->acc[tid].c[1] += cross; q->acc[tid].c[2] += affected;
}

void ec_s1_audit(const char *const *seqs, const int32_t *lens, int32_t n,
                 const int32_t *lab1, int32_t tau_core, int32_t sample, ec_audit_t *out) {
    memset(out, 0, sizeof(*out));
    if (sample <= 0 || n < 2) return;
    if (sample > n) sample = n;
    out->sampled = sample;
    audit_ctx_t cx = { seqs, lens, n, lab1, tau_core, sample, sv_acc_new() };
    sv_parallel_for(sample, 1, audit_body, &cx);
    int64_t neighbor_cnt = sv_acc_sum(cx.acc, 0), cross = sv_acc_sum(cx.acc, 1);
    int32_t affected = (int32_t)sv_acc_sum(cx.acc, 2);
    free(cx.acc);
    out->neighbours = neighbor_cnt; out->cross = cross; out->reads_with_cross = affected;
}
