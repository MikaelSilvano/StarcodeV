/*
** pairgen.h -- candidate pairs for StarcodeV.
**
** Two strings within a small edit distance almost always share a short
** exact word. StarcodeV searches in rounds. In each round one 4-base
** anchor is fixed, every occurrence of that anchor in a string gives a key
** made of the 6 bases that follow it, and strings with the same key fall
** into the same bucket. Every pair inside a bucket is a candidate. A 384-bit
** q-gram signature then gives a cheap Hamming pre-filter before the exact
** distance is computed.
**
** Everything here is deterministic: the anchor order comes from a fixed
** linear congruential sequence, buckets are filled in (key, string index)
** order, and nothing depends on the number of threads.
*/
#ifndef _PAIRGEN_HEADER
#define _PAIRGEN_HEADER

#include <stdint.h>
#include <stddef.h>

/* ---------------------------------------------------------------- constants */
#define PG_W_ANCHOR   4        /* anchor length (bases) */
#define PG_L_HASH     6        /* bases hashed after the anchor */
#define PG_Q_SIG      3        /* q-gram length of the signature */
#define PG_SIG_BLOCK  22       /* positions per signature block */
#define PG_SIG_BITS   384      /* signature size in bits */
#define PG_SIG_WORDS  (PG_SIG_BITS / 64)
#define PG_BUCKET_CAP 4096     /* buckets with more entries than this are skipped */

/* ---------------------------------------------------------------- encoding */
typedef struct {
    int32_t  n;        /* number of strings */
    int32_t  maxlen;   /* length of the longest string */
    uint8_t *T;        /* n x maxlen base codes: 0..3 for A,C,G,T; 255 for any other character and past the end */
    int32_t *L;        /* length of each string */
} pg_encoded_t;

typedef struct {
    int32_t   n;
    uint64_t *S;       /* n x PG_SIG_WORDS signature words */
} pg_signatures_t;

/* Candidate-pair list, used only by the single-threaded histogram of autocal.c
** (a[i] < b[i] always). */
typedef struct {
    int64_t *a;
    int64_t *b;
    int64_t  count;
    int64_t  cap;
} pg_pairlist_t;

/* Buckets of one round. After pg_buckets_build() the entries are sorted by
** (key, owner): entry x belongs to string entry_owner[x] and to bucket
** entry_key[x], and that bucket spans [bucket_start[entry_key[x]], bucket_start[entry_key[x]+1]).
** A string with several occurrences of the anchor owns several entries. */
typedef struct {
    int32_t   n;          /* strings */
    int32_t   occ;        /* at most this many anchor occurrences per string */
    uint32_t *slot_key;   /* n x occ, keys of each string */
    uint8_t  *slot_cnt;   /* n, number of keys of each string */
    int64_t   total;      /* number of entries */
    uint32_t *entry_key;      /* total */
    int32_t  *entry_owner;    /* total */
    int64_t  *bucket_start;     /* nb + 1 */
    int64_t   nb;         /* number of key values in this round (largest key + 1) */
    int64_t   nb_cap;
    int64_t  *hist;       /* threads x nb_cap, per-thread key counts */
    int       hist_threads;
} pg_buckets_t;

/* Anchor table: a permutation of the 4^PG_W_ANCHOR anchors from a fixed
** linear congruential sequence. Built once; identical on every machine. */
void            pg_init_anchors(void);
const int32_t  *pg_anchor_table(int32_t *len_out);

void pg_encode(const char *const *seqs, const int32_t *lens, int32_t n, pg_encoded_t *out);
void pg_free_encoded(pg_encoded_t *enc);

void pg_signatures(const pg_encoded_t *enc, pg_signatures_t *out);
void pg_free_signatures(pg_signatures_t *sig);

/* Hamming distance between two signatures. */
static inline int pg_sig_hamming(const pg_signatures_t *sig, int64_t a, int64_t b) {
    const uint64_t *sa = sig->S + (size_t)a * PG_SIG_WORDS;
    const uint64_t *sb = sig->S + (size_t)b * PG_SIG_WORDS;
    int d = 0;
    for (int k = 0; k < PG_SIG_WORDS; k++) d += __builtin_popcountll(sa[k] ^ sb[k]);
    return d;
}

/* Keys of string i for anchor code a: one key per occurrence, at most
** max_occ, in order of position. Returns the number of keys written. */
int32_t pg_keys_of(const pg_encoded_t *enc, int32_t i, int32_t a, int32_t max_occ, uint32_t *keys);

/* Parallel bucketing of one round (round `it` uses anchor number it). */
void pg_buckets_init(pg_buckets_t *b, int32_t n, int32_t occ);
void pg_buckets_build(pg_buckets_t *b, const pg_encoded_t *enc, int32_t round_idx);
void pg_buckets_free(pg_buckets_t *b);

/* One key per string for round `it` (first occurrence of the anchor); a
** string without the anchor gets a key of its own that matches no other.
** keys_out must hold enc->n entries. */
void pg_anchor_bucket(const pg_encoded_t *enc, int32_t round_idx, uint64_t *keys_out);

/* All pairs inside each bucket of at most `cap` strings. */
void pg_candidate_pairs(const uint64_t *keys, int32_t n, int32_t cap, pg_pairlist_t *out);

void pg_pairlist_init(pg_pairlist_t *pl);
void pg_pairlist_push(pg_pairlist_t *pl, int64_t a, int64_t b);
void pg_pairlist_free(pg_pairlist_t *pl);

#endif /* _PAIRGEN_HEADER */
