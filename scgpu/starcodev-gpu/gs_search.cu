/*
** gs_search.cu -- candidate search on the GPU: S1 cores, the S4 filter and
** the optional S1 audit.
**
** S1 and the S4 filter use the same anchor-hash candidate generator as the
** C build (pairgen.c). One iteration it:
**
**   1. k_anchor_keys   one thread per string. Finds up to anchor_occ
**                      occurrences of this iteration's 4-mer anchor and
**                      hashes the 6 bases after each one (same formula as
**                      pg_anchor_keys_multi). Empty slots get a sentinel key
**                      that sorts last.
**   2. sort            (key, owner) pairs, thrust radix sort.
**   3. k_bucket_heads  marks where each run of equal keys starts; a max-scan
**   + scan + k_bucket_end then gives every entry the bounds of its bucket.
**   4. pair kernels    one thread per entry x, pairing it with every later
**                      entry of the same bucket (buckets above
**                      PG_BUCKET_CAP are skipped, like the C code).
**
** The C build lists all pairs first and then checks them one by one, with a
** hash set to skip pairs it has already seen. Here every thread checks its
** own pairs right away. Seeing a pair twice costs time but never changes the
** answer: in S1 the second union is a no-op, in S4 the minimum is the same.
** For S1 a pair whose two reads are already in one component is skipped
** before the edit distance, which is where most of the saving comes from.
*/
#include "sv_gpu.cuh"
#include "gs_api.h"

extern "C" {
#include "pairgen.h"
}

#if !defined(SV_CPU_SHIM)
#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/scan.h>
#include <thrust/sort.h>
#endif

#define SV_KEY_EMPTY (~0ULL)

/* ================================================================ helpers */
static void sort_key_owner(uint64_t *keys, int32_t *own, int64_t n) {
#if defined(SV_CPU_SHIM)
    std::vector<std::pair<uint64_t, int32_t>> v((size_t)n);
    for (int64_t i = 0; i < n; i++) v[(size_t)i] = std::make_pair(keys[i], own[i]);
    std::sort(v.begin(), v.end());
    for (int64_t i = 0; i < n; i++) { keys[i] = v[(size_t)i].first; own[i] = v[(size_t)i].second; }
#else
    thrust::sort_by_key(thrust::device, keys, keys + n, own);
#endif
}

static void scan_max_inplace(int32_t *a, int64_t n) {
#if defined(SV_CPU_SHIM)
    for (int64_t i = 1; i < n; i++) if (a[i - 1] > a[i]) a[i] = a[i - 1];
#else
    thrust::inclusive_scan(thrust::device, a, a + n, a, thrust::maximum<int32_t>());
#endif
}

extern "C" int32_t gs_max_len(void) { return SV_MAXLEN; }

extern "C" int gs_device_report(FILE *f) {
#if defined(SV_CPU_SHIM)
    if (f) fprintf(f, "device: CPU shim, %d threads (no GPU)\n", sv_shim_threads());
    return 1;
#else
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        fprintf(stderr, "starcodev-gpu: no CUDA device found\n");
        return 0;
    }
    cudaDeviceProp p;
    sv_cuda_check(cudaGetDeviceProperties(&p, 0), "cudaGetDeviceProperties");
    if (f) fprintf(f, "device: %s, sm_%d%d, %d SMs, %.1f GB\n", p.name, p.major, p.minor,
            p.multiProcessorCount, (double)p.totalGlobalMem / 1e9);
    return 1;
#endif
}

/* ====================================================== encoded string set */
/* Device copy of what pg_encode()/pg_signatures() produce on the host. The
** encoding itself is a single cheap pass, so it stays in the C code and the
** device gets the finished arrays. */
typedef struct {
    int32_t  n, maxlen, glen;
    uint8_t *T;    /* n x maxlen */
    int32_t *L;    /* n */
    int32_t *G;    /* n x glen */
    uint8_t *S;    /* n x PG_SIG_BYTES */
} gs_enc_t;

static void enc_upload(const char *const *seqs, const int32_t *lens, int32_t n, gs_enc_t *e) {
    pg_encoded_t enc;
    pg_encode(seqs, lens, n, &enc);
    pg_signatures_t sig;
    pg_signatures(&enc, &sig);
    e->n = n; e->maxlen = enc.maxlen; e->glen = enc.glen;
    size_t token_elems = (size_t)n * (size_t)enc.maxlen;
    size_t gram_elems = (size_t)n * (size_t)(enc.glen > 0 ? enc.glen : 0);
    e->T = sv_dupload(enc.T, token_elems > 0 ? token_elems : 1);
    e->L = sv_dupload(enc.L, (size_t)(n > 0 ? n : 1));
    e->G = gram_elems > 0 ? sv_dupload(enc.G, gram_elems) : sv_dalloc<int32_t>(1);
    e->S = sv_dupload(sig.S, (size_t)n * PG_SIG_BYTES);
    pg_free_signatures(&sig);
    pg_free_encoded(&enc);
}

static void enc_free(gs_enc_t *e) {
    sv_dfree(e->T); sv_dfree(e->L); sv_dfree(e->G); sv_dfree(e->S);
}

/* ============================================================ bucket kernels */
SV_GLOBAL k_anchor_keys(const uint8_t *T, const int32_t *L, const int32_t *G,
                        int32_t n, int32_t maxlen, int32_t glen, int32_t anchor, int32_t occ,
                        uint64_t *keys, int32_t *own, int32_t *nvalid) {
    SV_FOR(i, n) {
        const int32_t *gram_row = G + i * (int64_t)glen;
        const uint8_t *row = T + i * (int64_t)maxlen;
        int32_t found = 0;
        for (int32_t k = 0; k < glen && found < occ; k++) {
            if (gram_row[k] != anchor) continue;
            int32_t start = k + PG_W_ANCHOR;
            uint64_t key = 0;
            for (int j = 0; j < PG_L_HASH; j++) {
                int32_t p = start + j;
                uint64_t ch;
                if (p >= L[i]) {
                    ch = 4;
                } else {
                    int32_t idx = p; if (idx < 0) idx = 0; if (idx >= maxlen) idx = maxlen - 1;
                    ch = (uint64_t)row[idx];
                }
                key = key * 5u + ch;
            }
            keys[i * occ + found] = key;
            own[i * occ + found] = (int32_t)i;
            found++;
        }
        if (found > 0) sv_add32(nvalid, found);
        for (int32_t k = found; k < occ; k++) {
            keys[i * occ + k] = SV_KEY_EMPTY;
            own[i * occ + k] = (int32_t)i;
        }
    }
}

SV_GLOBAL k_bucket_heads(const uint64_t *keys, int32_t num_vals, int32_t *hstart) {
    SV_FOR(x, num_vals) hstart[x] = (x == 0 || keys[x] != keys[x - 1]) ? (int32_t)x : 0;
}

SV_GLOBAL k_bucket_end(const uint64_t *keys, int32_t num_keys, const int32_t *hstart, int32_t *bend) {
    SV_FOR(x, num_keys) {
        if (x == num_keys - 1 || keys[x + 1] != keys[x]) bend[hstart[x]] = (int32_t)x + 1;
    }
}

/* Reusable buffers for one string set. */
typedef struct {
    int64_t   slots;
    uint64_t *keys;
    int32_t  *own;
    int32_t  *hstart;
    int32_t  *bend;
    int32_t  *nvalid;
} gs_buckets_t;

static void buckets_alloc(gs_buckets_t *b, int32_t n, int32_t occ) {
    b->slots = (int64_t)n * occ;
    b->keys = sv_dalloc<uint64_t>((size_t)(b->slots > 0 ? b->slots : 1));
    b->own = sv_dalloc<int32_t>((size_t)(b->slots > 0 ? b->slots : 1));
    b->hstart = sv_dalloc<int32_t>((size_t)(b->slots > 0 ? b->slots : 1));
    b->bend = sv_dalloc<int32_t>((size_t)(b->slots > 0 ? b->slots : 1));
    b->nvalid = sv_dalloc<int32_t>(1);
}

static void buckets_free(gs_buckets_t *b) {
    sv_dfree(b->keys); sv_dfree(b->own); sv_dfree(b->hstart); sv_dfree(b->bend); sv_dfree(b->nvalid);
}

/* Steps 1-3 for iteration it. Returns the number of real entries (the
** sorted prefix of keys/own). */
static int32_t buckets_build(gs_buckets_t *b, const gs_enc_t *e, int32_t round_idx, int32_t occ) {
    int32_t alen;
    const int32_t *anchors = pg_anchor_table(&alen);
    int32_t a = anchors[round_idx % alen];
    sv_dzero(b->nvalid, sizeof(int32_t));
    SV_LAUNCH(e->n, k_anchor_keys, e->T, e->L, e->G, e->n, e->maxlen, e->glen, a, occ,
              b->keys, b->own, b->nvalid);
    SV_SYNC();
    int32_t nv = 0;
    sv_d2h(&nv, b->nvalid, sizeof(int32_t));
    if (nv < 2) return nv;
    sort_key_owner(b->keys, b->own, b->slots);
    SV_LAUNCH(nv, k_bucket_heads, b->keys, nv, b->hstart);
    SV_SYNC();
    scan_max_inplace(b->hstart, nv);
    SV_LAUNCH(nv, k_bucket_end, b->keys, nv, b->hstart, b->bend);
    SV_SYNC();
    return nv;
}

/* ===================================================================== S1 */
SV_GLOBAL k_s1_pairs(int32_t nv, const int32_t *own, const int32_t *hstart, const int32_t *bend,
                     int32_t cap, const uint8_t *S, int32_t theta,
                     const char *chars, const int64_t *off, const int32_t *len, int32_t tau,
                     int32_t *parent, unsigned long long *nunion) {
    SV_FOR(x, nv) {
        int32_t s = hstart[x], e = bend[s];
        int32_t m = e - s;
        if (m < 2 || m > cap) continue;
        int32_t a = own[x];
        for (int32_t y = (int32_t)x + 1; y < e; y++) {
            int32_t b = own[y];
            if (a == b) continue;
            if (sv_sig_hamming(S, a, b) > theta) continue;
            int32_t len_a = len[a], len_b = len[b];
            int32_t len_diff = len_a - len_b; if (len_diff < 0) len_diff = -len_diff;
            if (len_diff > tau) continue;   /* the distance is at least the length gap */
            if (sv_uf_find_d(parent, a) == sv_uf_find_d(parent, b)) continue;
            int32_t d = sv_dist(chars + off[a], len_a, chars + off[b], len_b);
            if (d <= tau && sv_uf_union_d(parent, a, b)) sv_add64(nunion, 1ULL);
        }
    }
}

extern "C" void gs_s1_cores(const char *const *seqs, const int32_t *lens, int32_t n,
                            int32_t tau_core, int32_t n_iter, int32_t theta, int32_t anchor_occ,
                            int32_t *lab_out, sv_work_t *work_out, int32_t *iters_done_out) {
    if (anchor_occ < 1) anchor_occ = 1;
    gs_enc_t e;
    enc_upload(seqs, lens, n, &e);
    sv_dstrings_t dstrings;
    sv_dstrings_upload(seqs, lens, n, &dstrings);
    gs_buckets_t b;
    buckets_alloc(&b, n, anchor_occ);
    int32_t *parent = sv_dalloc<int32_t>((size_t)(n > 0 ? n : 1));
    unsigned long long *nunion = sv_dalloc<unsigned long long>(1);
    SV_LAUNCH(n, k_uf_init, parent, n);

    int32_t it;
    for (it = 0; it < n_iter; it++) {
        int32_t bucket_size = buckets_build(&b, &e, it, anchor_occ);
        if (bucket_size < 2) continue;
        SV_LAUNCH(bucket_size, k_s1_pairs, bucket_size, b.own, b.hstart, b.bend, PG_BUCKET_CAP, e.S, theta,
                  dstrings.chars, dstrings.off, dstrings.len, tau_core, parent, nunion);
        SV_SYNC();
    }
    int32_t *dev_lab = sv_dalloc<int32_t>((size_t)(n > 0 ? n : 1));
    SV_LAUNCH(n, k_uf_labels, parent, n, dev_lab);
    SV_SYNC();
    sv_d2h(lab_out, dev_lab, (size_t)n * sizeof(int32_t));
    unsigned long long union_count = 0;
    sv_d2h(&union_count, nunion, sizeof union_count);
    if (work_out) { memset(work_out, 0, sizeof(*work_out)); work_out->n_unions = (int64_t)union_count; }
    if (iters_done_out) *iters_done_out = it;

    sv_dfree(dev_lab); sv_dfree(parent); sv_dfree(nunion);
    buckets_free(&b);
    sv_dstrings_free(&dstrings);
    enc_free(&e);
}

/* ============================================================== S4 filter */
/* Strings 0..n_orphans-1 are orphans, n_orphans.. are consensus sequences. Only
** orphan-consensus pairs count. Each hit lowers best[orphan] to
** (d << 32 | consensus index), the same packed key as sv_s4_absorb(), so
** an atomicMin gives the same winner (smallest d, then smallest index). */
SV_GLOBAL k_s4_pairs(int32_t nv, const int32_t *own, const int32_t *hstart, const int32_t *bend,
                     int32_t cap, const uint8_t *S, int32_t sig_abs,
                     const char *chars, const int64_t *off, const int32_t *len,
                     int32_t n_orphans, int32_t tau, unsigned long long *best) {
    SV_FOR(x, nv) {
        int32_t s = hstart[x], e = bend[s];
        int32_t m = e - s;
        if (m < 2 || m > cap) continue;
        int32_t a = own[x];
        int a_cons = a >= n_orphans;
        for (int32_t y = (int32_t)x + 1; y < e; y++) {
            int32_t b = own[y];
            if (a == b) continue;
            int b_cons = b >= n_orphans;
            if (a_cons == b_cons) continue;
            int32_t orphan_idx = a_cons ? b : a;
            int32_t cons_idx = a_cons ? a : b;
            if (sv_sig_hamming(S, orphan_idx, cons_idx) > sig_abs) continue;
            int32_t lo = len[orphan_idx], cons_len = len[cons_idx];
            int32_t len_diff = lo - cons_len; if (len_diff < 0) len_diff = -len_diff;
            if (len_diff > tau) continue;
            int32_t d = sv_dist(chars + off[orphan_idx], lo, chars + off[cons_idx], cons_len);
            if (d <= tau) {
                unsigned long long key = ((unsigned long long)d << 32) | (unsigned long long)(uint32_t)(cons_idx - n_orphans);
                if (key < SV_LD(&best[orphan_idx])) sv_min64(&best[orphan_idx], key);
            }
        }
    }
}

SV_GLOBAL k_s4_best_init(unsigned long long *best, int32_t n_orphans, int32_t tau) {
    SV_FOR(i, n_orphans) best[i] = ((unsigned long long)(tau + 1) << 32) | 0xFFFFFFFFULL;
}

extern "C" void gs_s4_absorb(const char *const *orph_seqs, const int32_t *orph_lens, int32_t n_orphans,
                             const char *const *cons, const int32_t *cons_lens, int32_t ncons,
                             int32_t tau_abs, int32_t sig_abs, int32_t n_iter, int32_t anchor_occ,
                             int32_t *bd_out, int32_t *best_idx_out, uint8_t *absorbed_out,
                             sv_work_t *work_out) {
    if (anchor_occ < 1) anchor_occ = 1;
    int32_t ntot = n_orphans + ncons;
    const char **all = (const char **)sv_malloc((size_t)ntot * sizeof(char *));
    int32_t *all_lens = (int32_t *)sv_malloc((size_t)ntot * sizeof(int32_t));
    for (int32_t i = 0; i < n_orphans; i++) { all[i] = orph_seqs[i]; all_lens[i] = orph_lens[i]; }
    for (int32_t i = 0; i < ncons; i++) { all[n_orphans + i] = cons[i]; all_lens[n_orphans + i] = cons_lens[i]; }

    gs_enc_t e;
    enc_upload(all, all_lens, ntot, &e);
    sv_dstrings_t ds;
    sv_dstrings_upload(all, all_lens, ntot, &ds);
    gs_buckets_t b;
    buckets_alloc(&b, ntot, anchor_occ);
    unsigned long long *best = sv_dalloc<unsigned long long>((size_t)(n_orphans > 0 ? n_orphans : 1));
    SV_LAUNCH(n_orphans, k_s4_best_init, best, n_orphans, tau_abs);

    for (int32_t it = 0; it < n_iter; it++) {
        int32_t nv = buckets_build(&b, &e, it, anchor_occ);
        if (nv < 2) continue;
        SV_LAUNCH(nv, k_s4_pairs, nv, b.own, b.hstart, b.bend, PG_BUCKET_CAP, e.S, sig_abs,
                  ds.chars, ds.off, ds.len, n_orphans, tau_abs, best);
        SV_SYNC();
    }
    unsigned long long *best_host = (unsigned long long *)sv_malloc((size_t)(n_orphans > 0 ? n_orphans : 1) * sizeof(*best_host));
    sv_d2h(best_host, best, (size_t)n_orphans * sizeof(*best_host));
    for (int32_t i = 0; i < n_orphans; i++) {
        int32_t best_dist = (int32_t)(best_host[i] >> 32);
        int32_t best_idx = (int32_t)(best_host[i] & 0xFFFFFFFFULL);
        bd_out[i] = best_dist;
        uint8_t is_absorbed = best_dist <= tau_abs;
        absorbed_out[i] = is_absorbed;
        best_idx_out[i] = is_absorbed ? best_idx : -1;
    }
    if (work_out) memset(work_out, 0, sizeof(*work_out));
    free(best_host); sv_dfree(best);
    buckets_free(&b);
    sv_dstrings_free(&ds);
    enc_free(&e);
    free(all); free(all_lens);
}

/* ================================================================ S1 audit */
SV_DEV int sv_pigeonhole(const char *a, int32_t len_a, const char *b, int32_t len_b, int32_t tau) {
    int32_t pieces = tau + 1;
    if (len_a < pieces) return 1;
    for (int32_t t = 0; t < pieces; t++) {
        int32_t s = (int32_t)((int64_t)t * len_a / pieces);
        int32_t e = (int32_t)((int64_t)(t + 1) * len_a / pieces);
        int32_t L = e - s;
        for (int32_t delta = -tau; delta <= tau; delta++) {
            int32_t q = s + delta;
            if (q < 0 || q + L > len_b) continue;
            int32_t k = 0;
            while (k < L && a[s + k] == b[q + k]) k++;
            if (k == L) return 1;
        }
    }
    return 0;
}

/* One thread per (sampled read, other read). */
SV_GLOBAL k_audit(int32_t n, int32_t sample, const char *chars, const int64_t *off,
                  const int32_t *len, const int32_t *lab, int32_t tau,
                  unsigned long long *cnt /* [0]=neighbours [1]=cross */, int32_t *flag) {
    SV_FOR(p, (int64_t)sample * n) {
        int32_t s = (int32_t)(p / n), j = (int32_t)(p % n);
        int32_t i = (int32_t)((int64_t)s * n / sample);
        if (j == i) continue;
        int32_t len_diff = len[i] - len[j]; if (len_diff < 0) len_diff = -len_diff;
        if (len_diff > tau) continue;
        const char *a = chars + off[i], *b = chars + off[j];
        if (!sv_pigeonhole(a, len[i], b, len[j], tau)) continue;
        if (sv_dist(a, len[i], b, len[j]) > tau) continue;
        sv_add64(&cnt[0], 1ULL);
        if (lab[i] != lab[j]) { sv_add64(&cnt[1], 1ULL); SV_ST(&flag[s], 1); }
    }
}

extern "C" void gs_s1_audit(const char *const *seqs, const int32_t *lens, int32_t n,
                            const int32_t *lab1, int32_t tau_core, int32_t sample, ec_audit_t *out) {
    memset(out, 0, sizeof(*out));
    if (sample <= 0 || n < 2) return;
    if (sample > n) sample = n;
    out->sampled = sample;
    sv_dstrings_t dev_strings;
    sv_dstrings_upload(seqs, lens, n, &dev_strings);
    int32_t *dev_labels = sv_dupload(lab1, (size_t)n);
    unsigned long long *cnt = sv_dalloc<unsigned long long>(2);
    int32_t *flag = sv_dalloc<int32_t>((size_t)sample);
    SV_LAUNCH((int64_t)sample * n, k_audit, n, sample, dev_strings.chars, dev_strings.off, dev_strings.len, dev_labels, tau_core, cnt, flag);
    SV_SYNC();
    unsigned long long host_counts[2];
    sv_d2h(host_counts, cnt, sizeof host_counts);
    int32_t *host_flags = (int32_t *)sv_malloc((size_t)sample * sizeof(int32_t));
    sv_d2h(host_flags, flag, (size_t)sample * sizeof(int32_t));
    out->neighbours = (int64_t)host_counts[0];
    out->cross = (int64_t)host_counts[1];
    for (int32_t s = 0; s < sample; s++) out->reads_with_cross += host_flags[s] ? 1 : 0;
    free(host_flags);
    sv_dfree(flag); sv_dfree(cnt); sv_dfree(dev_labels);
    sv_dstrings_free(&dev_strings);
}
