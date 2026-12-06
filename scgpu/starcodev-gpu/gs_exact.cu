/*
** gs_exact.cu -- the exact part of StarcodeV on the GPU: the all-pairs
** consensus histogram (H), S3 on those exact distances, and the S4 check.
** Port of ec_all_pairs(), ec_s3_merge() and ec_s4_resolve() in exactcons.c.
**
** H   one thread per consensus pair (i < j), flattened over the upper
**     triangle so neighbouring threads share row i (its bit masks stay in
**     cache) and read consecutive j. Each thread runs Myers with the
**     precomputed masks of c_i, bumps hist[d] when d <= dmax and appends
**     (i, j, d) to the edge buffer when d <= keep. The append order depends
**     on scheduling, but nothing downstream depends on that order: S3 is a
**     union-find, c_post is a minimum, and S4 takes minima over neighbour
**     sets.
**
** S3  one thread per stored edge with d <= tau_cons doing a lock-free
**     union (smallest index stays root, same labels as sv_uf_*), then one
**     thread per edge for c_post = min d over edges that still cross two
**     components.
**
** S4  k_s4_local: one thread per orphan. Applies the 2a < c_post rule, or
**     checks the filter's pick against its stored neighbours, or puts the
**     orphan on the full-scan list. Full scans run as orphan x consensus
**     grids: one pass takes the minimum (d << 32 | c), a second pass looks
**     for an equally close consensus in another S3 component, a last one
**     writes the decision.
*/
#include <math.h>
#include "sv_gpu.cuh"
#include "gs_api.h"
#include "sv_alloc.h"

struct gs_exact {
    int32_t   k;
    sv_dstrings_t cons;   /* device consensus strings */
    int32_t  *h_lens;     /* host copy of the lengths */
    uint64_t *peq;        /* k x 4*SV_MAXW masks */
    int32_t  *W;          /* words per consensus */
    /* stored edges (d <= keep) */
    int32_t  *edge_a, *edge_b, *edge_dist;
    int64_t   edge_cap, edge_count;
    int32_t   keep;
    /* S3 output kept for S4 */
    int32_t  *s3_label;
    /* CSR over the stored edges */
    int64_t  *csr_start;
    int32_t  *csr_nbr, *csr_dist;
};

SV_GLOBAL k_build_peq(int32_t k, const char *chars, const int64_t *off, const int32_t *len,
                      uint64_t *peq, int32_t *W) {
    SV_FOR(i, k) W[i] = sv_peq_fill(chars + off[i], len[i], peq + i * (4 * SV_MAXW));
}

extern "C" gs_exact_t *gs_exact_create(const char *const *cons, const int32_t *lens, int32_t k) {
    gs_exact_t *x = (gs_exact_t *)sv_calloc(1, sizeof(gs_exact_t));
    x->k = k;
    sv_dstrings_upload(cons, lens, k, &x->cons);
    x->h_lens = (int32_t *)sv_malloc((size_t)(k > 0 ? k : 1) * sizeof(int32_t));
    memcpy(x->h_lens, lens, (size_t)k * sizeof(int32_t));
    x->peq = sv_dalloc<uint64_t>((size_t)k * 4 * SV_MAXW);
    x->W = sv_dalloc<int32_t>((size_t)(k > 0 ? k : 1));
    SV_LAUNCH(k, k_build_peq, k, x->cons.chars, x->cons.off, x->cons.len, x->peq, x->W);
    SV_SYNC();
    x->keep = -1;
    return x;
}

static void free_edges(gs_exact_t *x) {
    sv_dfree(x->edge_a); sv_dfree(x->edge_b); sv_dfree(x->edge_dist);
    x->edge_a = x->edge_b = x->edge_dist = NULL;
    x->edge_cap = x->edge_count = 0;
}

static void free_csr(gs_exact_t *x) {
    sv_dfree(x->csr_start); sv_dfree(x->csr_nbr); sv_dfree(x->csr_dist);
    x->csr_start = NULL; x->csr_nbr = NULL; x->csr_dist = NULL;
}

extern "C" void gs_exact_free(gs_exact_t *x) {
    if (!x) return;
    free_edges(x);
    free_csr(x);
    sv_dfree(x->s3_label);
    sv_dfree(x->peq); sv_dfree(x->W);
    sv_dstrings_free(&x->cons);
    free(x->h_lens);
    free(x);
}

/* ===================================================================== H */
/* first flat pair index of row i in the upper triangle of a k x k matrix */
SV_HD int64_t tri_row_start(int64_t i, int64_t k) { return i * (2 * k - i - 1) / 2; }

SV_GLOBAL k_all_pairs(int64_t npairs, int32_t k, const char *chars, const int64_t *off,
                      const int32_t *len, const uint64_t *peq, const int32_t *W,
                      int32_t dmax, int32_t keep,
                      unsigned long long *hist, int32_t *edge_a, int32_t *edge_b, int32_t *edge_dist,
                      unsigned long long *edge_count, int64_t edge_cap) {
    SV_FOR(p, npairs) {
        /* invert p -> (i, j); the float estimate is corrected in both directions */
        double kk = (double)k;
        double disc = (2.0 * kk - 1.0) * (2.0 * kk - 1.0) - 8.0 * (double)p;
        if (disc < 0) disc = 0;
        int64_t i = (int64_t)((2.0 * kk - 1.0 - sqrt(disc)) / 2.0);
        if (i < 0) i = 0;
        if (i > k - 2) i = k - 2;
        while (i > 0 && tri_row_start(i, k) > p) i--;
        while (i < k - 2 && tri_row_start(i + 1, k) <= p) i++;
        int64_t j = i + 1 + (p - tri_row_start(i, k));
        int32_t len_diff = len[i] - len[j]; if (len_diff < 0) len_diff = -len_diff;
        if (len_diff > dmax) continue;
        int32_t d = sv_myers(peq + i * (4 * SV_MAXW), W[i], chars + off[i], len[i],
                             chars + off[j], len[j]);
        if (d > dmax) continue;
        sv_add64(&hist[d], 1ULL);
        if (keep >= 0 && d <= keep) {
            unsigned long long slot = sv_add64(edge_count, 1ULL);
            if ((int64_t)slot < edge_cap) { edge_a[slot] = (int32_t)i; edge_b[slot] = (int32_t)j; edge_dist[slot] = d; }
        }
    }
}

extern "C" void gs_exact_all_pairs(gs_exact_t *x, int32_t dmax, int32_t keep, int64_t *hist) {
    int32_t k = x->k;
    int64_t npairs = (int64_t)k * (k - 1) / 2;
    unsigned long long *d_hist = sv_dalloc<unsigned long long>((size_t)dmax + 1);
    unsigned long long *d_cnt = sv_dalloc<unsigned long long>(1);
    free_edges(x);
    free_csr(x);
    x->keep = keep;
    /* first guess for the edge buffer; if it overflows the pass is simply
    ** repeated with the exact size (the histogram comes out the same) */
    int64_t cap = keep >= 0 ? (int64_t)k * 64 + 1024 : 0;
    for (int attempt = 0; attempt < 2; attempt++) {
        if (keep >= 0) {
            x->edge_a = sv_dalloc<int32_t>((size_t)cap);
            x->edge_b = sv_dalloc<int32_t>((size_t)cap);
            x->edge_dist = sv_dalloc<int32_t>((size_t)cap);
            x->edge_cap = cap;
        }
        sv_dzero(d_hist, ((size_t)dmax + 1) * sizeof(unsigned long long));
        sv_dzero(d_cnt, sizeof(unsigned long long));
        SV_LAUNCH(npairs, k_all_pairs, npairs, k, x->cons.chars, x->cons.off, x->cons.len,
                  x->peq, x->W, dmax, keep, d_hist, x->edge_a, x->edge_b, x->edge_dist, d_cnt, cap);
        SV_SYNC();
        unsigned long long cnt = 0;
        sv_d2h(&cnt, d_cnt, sizeof cnt);
        if (keep < 0 || (int64_t)cnt <= cap) { x->edge_count = (int64_t)cnt; break; }
        free_edges(x);
        cap = (int64_t)cnt;
    }
    unsigned long long *host_hist = (unsigned long long *)sv_malloc(((size_t)dmax + 1) * sizeof(*host_hist));
    sv_d2h(host_hist, d_hist, ((size_t)dmax + 1) * sizeof(*host_hist));
    for (int32_t d = 0; d <= dmax; d++) hist[d] = (int64_t)host_hist[d];
    free(host_hist);
    sv_dfree(d_hist); sv_dfree(d_cnt);
}

/* ==================================================================== S3 */
SV_GLOBAL k_s3_union(int64_t num_edges, const int32_t *edge_a, const int32_t *edge_b, const int32_t *edge_dist,
                     int32_t tau, int32_t *parent, unsigned long long *union_count) {
    SV_FOR(e, num_edges) {
        if (edge_dist[e] <= tau && sv_uf_union_d(parent, edge_a[e], edge_b[e])) sv_add64(union_count, 1ULL);
    }
}

SV_GLOBAL k_s3_cpost(int64_t num_edges, const int32_t *edge_a, const int32_t *edge_b, const int32_t *edge_dist,
                     const int32_t *lab, int32_t *c_post) {
    SV_FOR(e, num_edges) {
        if (edge_dist[e] < SV_LD(c_post) && lab[edge_a[e]] != lab[edge_b[e]]) sv_min32(c_post, edge_dist[e]);
    }
}

SV_GLOBAL k_csr_degree(int64_t num_edges, const int32_t *edge_a, const int32_t *edge_b, int32_t *deg) {
    SV_FOR(e, num_edges) { sv_add32(&deg[edge_a[e]], 1); sv_add32(&deg[edge_b[e]], 1); }
}

SV_GLOBAL k_csr_fill(int64_t num_edges, const int32_t *edge_a, const int32_t *edge_b, const int32_t *edge_dist,
                     const int64_t *start, int32_t *fill, int32_t *csr_nbr, int32_t *csr_dist) {
    SV_FOR(e, num_edges) {
        int32_t a = edge_a[e], b = edge_b[e];
        int64_t pos_a_row = start[a] + sv_add32(&fill[a], 1);
        csr_nbr[pos_a_row] = b; csr_dist[pos_a_row] = edge_dist[e];
        int64_t pos_b_row = start[b] + sv_add32(&fill[b], 1);
        csr_nbr[pos_b_row] = a; csr_dist[pos_b_row] = edge_dist[e];
    }
}

extern "C" int64_t gs_exact_merge(gs_exact_t *x, int32_t tau, int32_t keep,
                                  int32_t *lab_out, int32_t *c_post_out) {
    int32_t k = x->k;
    int64_t ne = x->edge_count;
    int32_t *parent = sv_dalloc<int32_t>((size_t)k);
    unsigned long long *d_new_unions = sv_dalloc<unsigned long long>(1);
    SV_LAUNCH(k, k_uf_init, parent, k);
    SV_LAUNCH(ne, k_s3_union, ne, x->edge_a, x->edge_b, x->edge_dist, tau, parent, d_new_unions);
    SV_SYNC();
    sv_dfree(x->s3_label);
    x->s3_label = sv_dalloc<int32_t>((size_t)k);
    SV_LAUNCH(k, k_uf_labels, parent, k, x->s3_label);
    SV_SYNC();
    int32_t cpost_host = keep + 1;
    int32_t *d_cpost = sv_dupload(&cpost_host, 1);
    SV_LAUNCH(ne, k_s3_cpost, ne, x->edge_a, x->edge_b, x->edge_dist, x->s3_label, d_cpost);
    SV_SYNC();
    sv_d2h(&cpost_host, d_cpost, sizeof cpost_host);
    sv_d2h(lab_out, x->s3_label, (size_t)k * sizeof(int32_t));
    unsigned long long new_unions = 0;
    sv_d2h(&new_unions, d_new_unions, sizeof new_unions);
    *c_post_out = cpost_host;

    /* neighbour lists for S4 */
    free_csr(x);
    int32_t *deg = sv_dalloc<int32_t>((size_t)k);
    SV_LAUNCH(ne, k_csr_degree, ne, x->edge_a, x->edge_b, deg);
    SV_SYNC();
    int32_t *h_degree = (int32_t *)sv_malloc((size_t)k * sizeof(int32_t));
    sv_d2h(h_degree, deg, (size_t)k * sizeof(int32_t));
    int64_t *h_offsets = (int64_t *)sv_malloc(((size_t)k + 1) * sizeof(int64_t));
    h_offsets[0] = 0;
    for (int32_t i = 0; i < k; i++) h_offsets[i + 1] = h_offsets[i] + h_degree[i];
    x->csr_start = sv_dupload(h_offsets, (size_t)k + 1);
    x->csr_nbr = sv_dalloc<int32_t>((size_t)(h_offsets[k] > 0 ? h_offsets[k] : 1));
    x->csr_dist = sv_dalloc<int32_t>((size_t)(h_offsets[k] > 0 ? h_offsets[k] : 1));
    sv_dzero(deg, (size_t)k * sizeof(int32_t));
    SV_LAUNCH(ne, k_csr_fill, ne, x->edge_a, x->edge_b, x->edge_dist, x->csr_start, deg, x->csr_nbr, x->csr_dist);
    SV_SYNC();
    free(h_degree); free(h_offsets);
    sv_dfree(deg); sv_dfree(d_cpost); sv_dfree(d_new_unions); sv_dfree(parent);
    return (int64_t)new_unions;
}

/* ==================================================================== S4 */
enum { ST_FAST, ST_LOCAL, ST_FULL, ST_MOVED, ST_ADDED, ST_TIE, ST_CALLS, ST_N };

SV_GLOBAL k_s4_local(int32_t n_orphans, const char *ochars, const int64_t *ooff, const int32_t *olen,
                     const int32_t *best_dist_in, const int32_t *best_idx_in,
                     const char *cchars, const int64_t *coff, const int32_t *clen,
                     const uint64_t *peq, const int32_t *W, const int32_t *s3_label,
                     const int64_t *csr_start, const int32_t *csr_nbr, const int32_t *csr_dist,
                     int32_t keep, int32_t c_post, int32_t tau,
                     int32_t *best_idx_out, uint8_t *out_absorbed, int32_t *full_list, int32_t *nfull,
                     unsigned long long *st) {
    SV_FOR(o, n_orphans) {
        int32_t bi = best_idx_in[o], a = best_dist_in[o];
        best_idx_out[o] = -1;
        out_absorbed[o] = 0;
        if (bi >= 0 && 2 * a < c_post) {
            best_idx_out[o] = bi; out_absorbed[o] = 1;
            sv_add64(&st[ST_FAST], 1ULL);
            continue;
        }
        if (!(bi >= 0 && a + tau <= keep)) {
            int32_t slot = sv_add32(nfull, 1);
            full_list[slot] = (int32_t)o;
            sv_add64(&st[ST_FULL], 1ULL);
            continue;
        }
        sv_add64(&st[ST_LOCAL], 1ULL);
        const char *s = ochars + ooff[o];
        int32_t len = olen[o];
        /* pass 1: nearest among {bi} + bi's neighbours, ties to the smaller index */
        int32_t best = bi, best_d = a;
        unsigned long long calls = 0;
        for (int64_t e = csr_start[bi]; e < csr_start[bi + 1]; e++) {
            if (csr_dist[e] > a + tau) continue;
            int32_t c = csr_nbr[e];
            int32_t dl = clen[c] - len; if (dl < 0) dl = -dl;
            if (dl > tau) continue;
            int32_t d = sv_myers(peq + (int64_t)c * (4 * SV_MAXW), W[c], cchars + coff[c], clen[c], s, len);
            calls++;
            if (d < best_d || (d == best_d && c < best)) { best_d = d; best = c; }
        }
        if (best_d > tau) { sv_add64(&st[ST_CALLS], calls); continue; }
        /* pass 2: an equally close candidate in another component? */
        int tie = (a == best_d && s3_label[bi] != s3_label[best]);
        for (int64_t e = csr_start[bi]; e < csr_start[bi + 1] && !tie; e++) {
            if (csr_dist[e] > a + tau) continue;
            int32_t c = csr_nbr[e];
            if (s3_label[c] == s3_label[best]) continue;
            int32_t dl = clen[c] - len; if (dl < 0) dl = -dl;
            if (dl > tau || dl > best_d) continue;
            int32_t d = sv_myers(peq + (int64_t)c * (4 * SV_MAXW), W[c], cchars + coff[c], clen[c], s, len);
            if (d == best_d) tie = 1;
        }
        sv_add64(&st[ST_CALLS], calls);
        if (tie) { sv_add64(&st[ST_TIE], 1ULL); continue; }
        best_idx_out[o] = best; out_absorbed[o] = 1;
        if (s3_label[bi] != s3_label[best]) sv_add64(&st[ST_MOVED], 1ULL);
    }
}

SV_GLOBAL k_s4_full_min(int64_t ncell, int32_t k, const int32_t *full_list,
                        const char *ochars, const int64_t *ooff, const int32_t *olen,
                        const char *cchars, const int64_t *coff, const int32_t *clen,
                        const uint64_t *peq, const int32_t *W, int32_t tau,
                        unsigned long long *fbest, unsigned long long *st) {
    SV_FOR(p, ncell) {
        int32_t f = (int32_t)(p / k), c = (int32_t)(p % k);
        int32_t o = full_list[f];
        int32_t len = olen[o];
        int32_t len_diff = clen[c] - len; if (len_diff < 0) len_diff = -len_diff;
        if (len_diff > tau) continue;
        int32_t d = sv_myers(peq + (int64_t)c * (4 * SV_MAXW), W[c], cchars + coff[c], clen[c],
                             ochars + ooff[o], len);
        sv_add64(&st[ST_CALLS], 1ULL);
        if (d <= tau) {
            unsigned long long key = ((unsigned long long)d << 32) | (unsigned long long)(uint32_t)c;
            if (key < SV_LD(&fbest[f])) sv_min64(&fbest[f], key);
        }
    }
}

SV_GLOBAL k_s4_full_tie(int64_t ncell, int32_t k, const int32_t *full_list,
                        const char *ochars, const int64_t *ooff, const int32_t *olen,
                        const char *cchars, const int64_t *coff, const int32_t *clen,
                        const uint64_t *peq, const int32_t *W, const int32_t *s3_label, int32_t tau,
                        const unsigned long long *fbest, int32_t *ftie) {
    SV_FOR(p, ncell) {
        int32_t f = (int32_t)(p / k), c = (int32_t)(p % k);
        unsigned long long best_packed = fbest[f];
        if (best_packed == ~0ULL || SV_LD(&ftie[f])) continue;
        int32_t best_dist = (int32_t)(best_packed >> 32), b = (int32_t)(best_packed & 0xFFFFFFFFULL);
        if (c == b || s3_label[c] == s3_label[b]) continue;
        int32_t o = full_list[f];
        int32_t len = olen[o];
        int32_t len_diff = clen[c] - len; if (len_diff < 0) len_diff = -len_diff;
        if (len_diff > tau || len_diff > best_dist) continue;
        int32_t d = sv_myers(peq + (int64_t)c * (4 * SV_MAXW), W[c], cchars + coff[c], clen[c],
                             ochars + ooff[o], len);
        if (d == best_dist) SV_ST(&ftie[f], 1);
    }
}

SV_GLOBAL k_s4_full_final(int32_t nfull, const int32_t *full_list, const int32_t *best_idx_in,
                          const int32_t *s3_label, const unsigned long long *fbest, const int32_t *ftie,
                          int32_t *best_idx_out, uint8_t *out_absorbed, unsigned long long *st) {
    SV_FOR(f, nfull) {
        unsigned long long fb = fbest[f];
        if (fb == ~0ULL) continue;
        if (ftie[f]) { sv_add64(&st[ST_TIE], 1ULL); continue; }
        int32_t o = full_list[f], b = (int32_t)(fb & 0xFFFFFFFFULL);
        best_idx_out[o] = b; out_absorbed[o] = 1;
        int32_t prev_best = best_idx_in[o];
        if (prev_best < 0) sv_add64(&st[ST_ADDED], 1ULL);
        else if (s3_label[prev_best] != s3_label[b]) sv_add64(&st[ST_MOVED], 1ULL);
    }
}

extern "C" void gs_exact_s4_resolve(gs_exact_t *x, const char *const *orph, const int32_t *orph_lens,
                                    int32_t n_orphans, int32_t keep, int32_t c_post, int32_t tau_abs,
                                    const int32_t *best_dist_in, const int32_t *best_idx_in,
                                    int32_t *best_idx_out, uint8_t *absorbed_out, ec_s4_stats_t *st) {
    memset(st, 0, sizeof(*st));
    if (n_orphans <= 0) return;
    int32_t k = x->k;
    sv_dstrings_t os;
    sv_dstrings_upload(orph, orph_lens, n_orphans, &os);
    int32_t *d_best_dist = sv_dupload(best_dist_in, (size_t)n_orphans);
    int32_t *d_best_idx = sv_dupload(best_idx_in, (size_t)n_orphans);
    int32_t *d_best_idx_out = sv_dalloc<int32_t>((size_t)n_orphans);
    uint8_t *d_absorbed = sv_dalloc<uint8_t>((size_t)n_orphans);
    int32_t *d_full = sv_dalloc<int32_t>((size_t)n_orphans);
    int32_t *d_nfull = sv_dalloc<int32_t>(1);
    unsigned long long *d_stats = sv_dalloc<unsigned long long>(ST_N);

    SV_LAUNCH(n_orphans, k_s4_local, n_orphans, os.chars, os.off, os.len, d_best_dist, d_best_idx,
              x->cons.chars, x->cons.off, x->cons.len, x->peq, x->W, x->s3_label,
              x->csr_start, x->csr_nbr, x->csr_dist, keep, c_post, tau_abs,
              d_best_idx_out, d_absorbed, d_full, d_nfull, d_stats);
    SV_SYNC();
    int32_t nfull = 0;
    sv_d2h(&nfull, d_nfull, sizeof nfull);
    if (nfull > 0 && k > 0) {
        unsigned long long *full_best = sv_dalloc<unsigned long long>((size_t)nfull);
        int32_t *full_tie = sv_dalloc<int32_t>((size_t)nfull);
        sv_dfill_bytes(full_best, 0xFF, (size_t)nfull * sizeof(unsigned long long));
        int64_t ncells = (int64_t)nfull * k;
        SV_LAUNCH(ncells, k_s4_full_min, ncells, k, d_full, os.chars, os.off, os.len,
                  x->cons.chars, x->cons.off, x->cons.len, x->peq, x->W, tau_abs, full_best, d_stats);
        SV_SYNC();
        SV_LAUNCH(ncells, k_s4_full_tie, ncells, k, d_full, os.chars, os.off, os.len,
                  x->cons.chars, x->cons.off, x->cons.len, x->peq, x->W, x->s3_label, tau_abs, full_best, full_tie);
        SV_SYNC();
        SV_LAUNCH(nfull, k_s4_full_final, nfull, d_full, d_best_idx, x->s3_label, full_best, full_tie, d_best_idx_out, d_absorbed, d_stats);
        SV_SYNC();
        sv_dfree(full_best); sv_dfree(full_tie);
    }
    sv_d2h(best_idx_out, d_best_idx_out, (size_t)n_orphans * sizeof(int32_t));
    sv_d2h(absorbed_out, d_absorbed, (size_t)n_orphans);
    unsigned long long host_stats[ST_N];
    sv_d2h(host_stats, d_stats, sizeof host_stats);
    st->fast = (int64_t)host_stats[ST_FAST];
    st->local = (int64_t)host_stats[ST_LOCAL];
    st->full = (int64_t)host_stats[ST_FULL];
    st->moved = (int64_t)host_stats[ST_MOVED];
    st->added = (int64_t)host_stats[ST_ADDED];
    st->tie_rejected = (int64_t)host_stats[ST_TIE];
    st->dist_calls = (int64_t)host_stats[ST_CALLS];

    sv_dfree(d_best_dist); sv_dfree(d_best_idx); sv_dfree(d_best_idx_out); sv_dfree(d_absorbed);
    sv_dfree(d_full); sv_dfree(d_nfull); sv_dfree(d_stats);
    sv_dstrings_free(&os);
}
