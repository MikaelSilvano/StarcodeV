/*
** pairgen.c -- see pairgen.h.
**
** Encoding, signatures and keys are computed per string in parallel. The
** buckets of a round are built with a counting sort: each thread counts the
** keys of a contiguous range of strings, a prefix sum gives every thread
** its write position per key, and the entries are scattered in string
** order. The result is sorted by (key, string index) whatever the number
** of threads.
*/
#include "pairgen.h"
#include "sv_parallel.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include "sv_alloc.h"

/* ---------------------------------------------------------------- anchor table */
static int32_t g_anchors[1 << (2 * PG_W_ANCHOR)];   /* 4^PG_W_ANCHOR */
static int32_t g_anchors_len = 0;
static int     g_anchors_ready = 0;

void pg_init_anchors(void) {
    if (g_anchors_ready) return;
    const int32_t nmax = 1 << (2 * PG_W_ANCHOR);
    uint8_t *seen = (uint8_t *)sv_calloc((size_t)nmax, 1);
    uint32_t x = 1;
    int32_t count = 0;
    while (count < nmax) {
        x = (uint32_t)(1664525u * x + 1013904223u);   /* fixed constants: the anchor order never changes */
        int32_t v = (int32_t)(x % (uint32_t)nmax);
        if (!seen[v]) {
            seen[v] = 1;
            g_anchors[count++] = v;
        }
    }
    free(seen);
    g_anchors_len = count;
    g_anchors_ready = 1;
}

const int32_t *pg_anchor_table(int32_t *len_out) {
    pg_init_anchors();
    if (len_out) *len_out = g_anchors_len;
    return g_anchors;
}

/* ---------------------------------------------------------------- encode */
static inline uint8_t base_index(char c) {
    switch (c) {
        case 'A': return 0;
        case 'C': return 1;
        case 'G': return 2;
        case 'T': return 3;
        default:  return 255;
    }
}

typedef struct { const char *const *seqs; const int32_t *lens; uint8_t *T; int32_t *L; size_t width; } encode_ctx_t;

static void encode_body(int64_t lo, int64_t hi, int tid, void *c) {
    encode_ctx_t *q = (encode_ctx_t *)c;
    (void)tid;
    for (int64_t i = lo; i < hi; i++) {
        uint8_t *row = q->T + (size_t)i * q->width;
        const char *s = q->seqs[i];
        q->L[i] = q->lens[i];
        for (int32_t k = 0; k < q->lens[i]; k++) row[k] = base_index(s[k]);
        for (int32_t k = q->lens[i]; k < (int32_t)q->width; k++) row[k] = 255;
    }
}

void pg_encode(const char *const *seqs, const int32_t *lens, int32_t n, pg_encoded_t *out) {
    pg_init_anchors();
    int32_t maxlen = 0;
    for (int32_t i = 0; i < n; i++) if (lens[i] > maxlen) maxlen = lens[i];
    size_t width = (size_t)(maxlen > 0 ? maxlen : 1);
    uint8_t *T = (uint8_t *)sv_malloc((size_t)(n > 0 ? n : 1) * width);
    int32_t *L = (int32_t *)sv_malloc((size_t)(n > 0 ? n : 1) * sizeof(int32_t));

    encode_ctx_t cx = { seqs, lens, T, L, width };
    sv_parallel_for(n, 0, encode_body, &cx);
    out->n = n;
    out->maxlen = (int32_t)width;
    out->T = T;
    out->L = L;
}

void pg_free_encoded(pg_encoded_t *enc) {
    if (!enc) return;
    free(enc->T); free(enc->L);
    enc->T = NULL; enc->L = NULL;
}

/* ---------------------------------------------------------------- signatures
** Bit (block * 64 + q-gram code) mod 384 is set for every q-gram of the
** string, where block = position / PG_SIG_BLOCK (capped at the last block).
** Strings within a small edit distance share most bits. */
typedef struct { const pg_encoded_t *enc; uint64_t *S; int32_t n_qgrams, max_block_id, qlen; } sig_ctx_t;

static void sig_body(int64_t lo, int64_t hi, int tid, void *c) {
    sig_ctx_t *q = (sig_ctx_t *)c;
    const int32_t maxlen = q->enc->maxlen;
    (void)tid;
    for (int64_t i = lo; i < hi; i++) {
        const uint8_t *row = q->enc->T + (size_t)i * maxlen;
        uint64_t *sig_row = q->S + (size_t)i * PG_SIG_WORDS;
        for (int32_t k = 0; k < q->qlen; k++) {
            int32_t code = 0;
            int ok = 1;
            for (int j = 0; j < PG_Q_SIG; j++) {
                uint8_t b = row[k + j];
                if (b == 255) { ok = 0; break; }
                code = code * 4 + b;
            }
            if (!ok) continue;
            int32_t block_id = k / PG_SIG_BLOCK;
            if (block_id > q->max_block_id) block_id = q->max_block_id;
            int32_t bit = (block_id * q->n_qgrams + code) % PG_SIG_BITS;
            sig_row[bit >> 6] |= 1ULL << (bit & 63);
        }
    }
}

void pg_signatures(const pg_encoded_t *enc, pg_signatures_t *out) {
    int32_t n = enc->n, maxlen = enc->maxlen;
    uint64_t *S = (uint64_t *)sv_calloc((size_t)(n > 0 ? n : 1) * PG_SIG_WORDS, sizeof(uint64_t));
    const int32_t n_qgrams = 1 << (2 * PG_Q_SIG);
    const int32_t max_block_id = (PG_SIG_BITS / n_qgrams) - 1;
    int32_t qlen = maxlen - PG_Q_SIG + 1;
    if (qlen < 0) qlen = 0;

    sig_ctx_t sig_ctx = { enc, S, n_qgrams, max_block_id, qlen };
    sv_parallel_for(n, 0, sig_body, &sig_ctx);
    out->n = n;
    out->S = S;
}

void pg_free_signatures(pg_signatures_t *sig) {
    if (!sig) return;
    free(sig->S); sig->S = NULL;
}

/* ---------------------------------------------------------------- keys
** The anchor occupies positions p-3..p; the key is the base-5 number formed
** by the next PG_L_HASH base codes, where a position past the end of the
** string counts as 4. Keys stay below 2^20. */
int32_t pg_keys_of(const pg_encoded_t *enc, int32_t i, int32_t a, int32_t max_occ, uint32_t *keys) {
    const uint8_t *row = enc->T + (size_t)i * enc->maxlen;
    const int32_t len = enc->L[i];
    const int32_t mask = (1 << (2 * PG_W_ANCHOR)) - 1;
    int32_t found = 0, run = 0, code = 0;
    for (int32_t p = 0; p < len && found < max_occ; p++) {
        uint8_t b = row[p];
        if (b == 255) { run = 0; code = 0; continue; }
        code = ((code << 2) | b) & mask;
        if (++run < PG_W_ANCHOR || code != a) continue;
        int32_t start = p + 1;
        uint32_t key = 0;
        for (int j = 0; j < PG_L_HASH; j++) {
            int32_t q = start + j;
            uint32_t ch = q >= len ? 4u : (uint32_t)row[q];
            key = key * 5u + ch;
        }
        keys[found++] = key;
    }
    return found;
}

/* ---------------------------------------------------------------- buckets */
#define PG_NB_INIT 15626   /* 5^6 + 1: enough for strings made of A, C, G and T only */

void pg_buckets_init(pg_buckets_t *b, int32_t n, int32_t occ) {
    if (occ < 1) occ = 1;
    size_t slot_total = (size_t)(n > 0 ? n : 1) * (size_t)occ;
    b->n = n;
    b->occ = occ;
    b->slot_key = (uint32_t *)sv_malloc(slot_total * sizeof(uint32_t));
    b->slot_cnt = (uint8_t *)sv_malloc((size_t)(n > 0 ? n : 1));
    b->entry_key = (uint32_t *)sv_malloc(slot_total * sizeof(uint32_t));
    b->entry_owner = (int32_t *)sv_malloc(slot_total * sizeof(int32_t));
    b->total = 0;
    b->nb = 0;
    b->nb_cap = PG_NB_INIT;
    b->hist_threads = sv_max_threads();
    b->hist = (int64_t *)sv_malloc((size_t)b->hist_threads * (size_t)b->nb_cap * sizeof(int64_t));
    b->bucket_start = (int64_t *)sv_malloc((size_t)(b->nb_cap + 1) * sizeof(int64_t));
}

static void pg_buckets_reserve(pg_buckets_t *b, int64_t new_nb_cap) {
    if (new_nb_cap <= b->nb_cap) return;
    b->nb_cap = new_nb_cap;
    free(b->hist); free(b->bucket_start);
    b->hist = (int64_t *)sv_malloc((size_t)b->hist_threads * (size_t)new_nb_cap * sizeof(int64_t));
    b->bucket_start = (int64_t *)sv_malloc((size_t)(new_nb_cap + 1) * sizeof(int64_t));
}

typedef struct { pg_buckets_t *b; const pg_encoded_t *enc; int32_t a, occ; sv_acc_t *acc; } bkeys_ctx_t;

/* keys of strings [lo, hi): the largest key goes to the thread's slot 0 */
static void bkeys_body(int64_t lo, int64_t hi, int tid, void *c) {
    bkeys_ctx_t *q = (bkeys_ctx_t *)c;
    pg_buckets_t *b = q->b;
    uint32_t maxkey = (uint32_t)q->acc[tid].c[0];
    for (int64_t i = lo; i < hi; i++) {
        uint32_t *k = b->slot_key + (size_t)i * q->occ;
        int32_t cnt = pg_keys_of(q->enc, (int32_t)i, q->a, q->occ, k);
        b->slot_cnt[i] = (uint8_t)cnt;
        for (int32_t f = 0; f < cnt; f++) if (k[f] > maxkey) maxkey = k[f];
    }
    q->acc[tid].c[0] = (int64_t)maxkey;
}

typedef struct { pg_buckets_t *b; int32_t n; int T; int32_t occ; } bscan_ctx_t;

/* slice t of the strings: count how many entries each key gets */
static void bcount_body(int64_t lo, int64_t hi, int tid, void *c) {
    bscan_ctx_t *q = (bscan_ctx_t *)c;
    pg_buckets_t *b = q->b;
    const int64_t nb = b->nb;
    (void)tid;
    for (int64_t t = lo; t < hi; t++) {
        int64_t from = (int64_t)q->n * t / q->T, to = (int64_t)q->n * (t + 1) / q->T;
        int64_t *h = b->hist + (size_t)t * (size_t)nb;
        memset(h, 0, (size_t)nb * sizeof(int64_t));
        for (int64_t i = from; i < to; i++) {
            const uint32_t *k = b->slot_key + (size_t)i * q->occ;
            for (int32_t f = 0; f < b->slot_cnt[i]; f++) h[k[f]]++;
        }
    }
}

/* slice t of the strings: write the entries at the positions of the prefix pass */
static void bfill_body(int64_t lo, int64_t hi, int tid, void *c) {
    bscan_ctx_t *q = (bscan_ctx_t *)c;
    pg_buckets_t *b = q->b;
    const int64_t nb = b->nb;
    (void)tid;
    for (int64_t t = lo; t < hi; t++) {
        int64_t from = (int64_t)q->n * t / q->T, to = (int64_t)q->n * (t + 1) / q->T;
        int64_t *h = b->hist + (size_t)t * (size_t)nb;
        for (int64_t i = from; i < to; i++) {
            const uint32_t *k = b->slot_key + (size_t)i * q->occ;
            for (int32_t f = 0; f < b->slot_cnt[i]; f++) {
                int64_t pos = h[k[f]]++;
                b->entry_key[pos] = k[f];
                b->entry_owner[pos] = (int32_t)i;
            }
        }
    }
}

void pg_buckets_build(pg_buckets_t *b, const pg_encoded_t *enc, int32_t round_idx) {
    int32_t alen;
    const int32_t *anchors = pg_anchor_table(&alen);
    const int32_t a = anchors[round_idx % alen];
    const int32_t n = b->n, occ = b->occ;

    /* keys of every string */
    bkeys_ctx_t kc = { b, enc, a, occ, sv_acc_new() };
    sv_parallel_for(n, 0, bkeys_body, &kc);
    uint32_t maxkey = 0;
    for (int t = 0; t < sv_max_threads(); t++)
        if ((uint32_t)kc.acc[t].c[0] > maxkey) maxkey = (uint32_t)kc.acc[t].c[0];
    free(kc.acc);
    const int64_t num_buckets = (int64_t)maxkey + 1;
    pg_buckets_reserve(b, num_buckets);
    b->nb = num_buckets;

    /* counting sort by key, stable in string order: the strings are cut into
    ** one slice per buffer; each slice counts its keys, a prefix pass turns
    ** the counts into write positions (key by key, slice by slice, which is
    ** string order), and each slice writes its entries */
    int T = sv_max_threads();
    if (T > b->hist_threads) T = b->hist_threads;
    bscan_ctx_t scan_ctx = { b, n, T, occ };
    sv_parallel_for(T, 1, bcount_body, &scan_ctx);
    {
        int64_t run = 0;
        for (int64_t key = 0; key < num_buckets; key++) {
            b->bucket_start[key] = run;
            for (int tt = 0; tt < T; tt++) {
                int64_t *cell = b->hist + (size_t)tt * (size_t)num_buckets + (size_t)key;
                int64_t v = *cell;
                *cell = run;
                run += v;
            }
        }
        b->bucket_start[num_buckets] = run;
        b->total = run;
    }
    sv_parallel_for(T, 1, bfill_body, &scan_ctx);
}

void pg_buckets_free(pg_buckets_t *b) {
    free(b->slot_key); free(b->slot_cnt); free(b->entry_key); free(b->entry_owner);
    free(b->hist); free(b->bucket_start);
    memset(b, 0, sizeof(*b));
}

/* ---------------------------------------------------------------- single-key buckets */
typedef struct { const pg_encoded_t *enc; int32_t a; uint64_t *keys; } abucket_ctx_t;

static void abucket_body(int64_t lo, int64_t hi, int tid, void *c) {
    abucket_ctx_t *q = (abucket_ctx_t *)c;
    (void)tid;
    for (int64_t i = lo; i < hi; i++) {
        uint32_t k;
        if (pg_keys_of(q->enc, (int32_t)i, q->a, 1, &k) == 1) q->keys[i] = (uint64_t)k;
        else q->keys[i] = ((uint64_t)1 << 63) | (uint64_t)(uint32_t)i;
    }
}

void pg_anchor_bucket(const pg_encoded_t *enc, int32_t round_idx, uint64_t *keys_out) {
    int32_t alen;
    const int32_t *anchors = pg_anchor_table(&alen);
    const int32_t a = anchors[round_idx % alen];
    abucket_ctx_t bucket_ctx = { enc, a, keys_out };
    sv_parallel_for(enc->n, 0, abucket_body, &bucket_ctx);
}

typedef struct { uint64_t key; int32_t idx; } pg_keyed_t;

static int pg_keyed_cmp(const void *pa, const void *pb) {
    const pg_keyed_t *a = (const pg_keyed_t *)pa, *b = (const pg_keyed_t *)pb;
    if (a->key != b->key) return a->key < b->key ? -1 : 1;
    return (a->idx > b->idx) - (a->idx < b->idx);
}

void pg_pairlist_init(pg_pairlist_t *pl) {
    pl->a = NULL; pl->b = NULL; pl->count = 0; pl->cap = 0;
}

void pg_pairlist_push(pg_pairlist_t *pl, int64_t a, int64_t b) {
    if (pl->count >= pl->cap) {
        int64_t newcap = pl->cap ? pl->cap * 2 : 1024;
        pl->a = (int64_t *)sv_realloc(pl->a, (size_t)newcap * sizeof(int64_t));
        pl->b = (int64_t *)sv_realloc(pl->b, (size_t)newcap * sizeof(int64_t));
        pl->cap = newcap;
    }
    pl->a[pl->count] = a < b ? a : b;
    pl->b[pl->count] = a < b ? b : a;
    pl->count++;
}

void pg_pairlist_free(pg_pairlist_t *pl) {
    free(pl->a); free(pl->b);
    pl->a = NULL; pl->b = NULL; pl->count = 0; pl->cap = 0;
}

void pg_candidate_pairs(const uint64_t *keys, int32_t n, int32_t cap, pg_pairlist_t *out) {
    pg_pairlist_init(out);
    if (n <= 0) return;
    pg_keyed_t *ks = (pg_keyed_t *)sv_malloc((size_t)n * sizeof(pg_keyed_t));
    for (int32_t i = 0; i < n; i++) { ks[i].key = keys[i]; ks[i].idx = i; }
    qsort(ks, (size_t)n, sizeof(pg_keyed_t), pg_keyed_cmp);
    int32_t st = 0;
    while (st < n) {
        int32_t en = st + 1;
        while (en < n && ks[en].key == ks[st].key) en++;
        int32_t m = en - st;
        if (m >= 2 && m <= cap) {
            for (int32_t x = st; x < en; x++)
                for (int32_t y = x + 1; y < en; y++)
                    pg_pairlist_push(out, ks[x].idx, ks[y].idx);
        }
        st = en;
    }
    free(ks);
}
