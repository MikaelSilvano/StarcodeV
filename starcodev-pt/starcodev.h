/*
** starcodev.h -- StarcodeV stages S1 to S4, union-find, canonical partition.
**
**   S1  exact cores: connected components of the read graph at d <= tau_core
**   S2  one consensus sequence per core (medoid frame + column vote)
**   H   exact distance histogram over all consensus pairs (exactcons.c)
**   S3  consensus merge: union-find over consensus pairs within tau_cons
**   S4  orphan absorption: a read left alone by S1 joins the cluster of its
**       nearest consensus within tau_abs
**
** Each stage is split into independent work items that run on a pool of
** POSIX threads. Ties are broken by fixed rules (K1-K5, see README.md and
** the comments next to the code), so the result does not depend on the
** input order, on the order in which pairs are visited, or on the number
** of threads.
*/
#ifndef _STARCODEV_HEADER
#define _STARCODEV_HEADER

#include <stdint.h>
#include <stddef.h>

/* ---------------------------------------------------------------- constants */
#define SV_TAU_CORE   8     /* S1 read-graph threshold */
#define SV_TAU_ABS    16    /* S4 orphan-absorption threshold, default */
#define SV_TAU_CONS   20    /* S3 consensus-merge threshold, default */
#define SV_SIG_ABS    96    /* signature pre-filter for the S3/S4 candidate searches */
#define SV_THETA_LOW  40
#define SV_THETA_HIGH 60    /* signature pre-filter for S1 */
#define SV_N_ITER_S1  64    /* S1 rounds, one anchor per round */
#define SV_N_ITER_S3  96    /* rounds of the filtered S3 search */
#define SV_N_ITER_S4  96    /* rounds of the S4 candidate search */
#define SV_M_MAX      64    /* at most this many members enter the medoid sums */
#define SV_S2_SPLIT   128   /* cores with more members align their members in parallel */

/* ---------------------------------------------------------------- union-find
** Lock-free: a root is linked under the other root with compare-and-swap,
** and the root is always the smaller index (K5), so the final labels do not
** depend on the order of the unions. */
typedef struct {
    int32_t *p;
    int32_t  n;
} sv_uf_t;

void    sv_uf_init(sv_uf_t *uf, int32_t n);
int32_t sv_uf_find(sv_uf_t *uf, int32_t x);
/* Returns 1 if a and b were in different components and are now joined. */
int     sv_uf_union(sv_uf_t *uf, int32_t a, int32_t b);
/* out must hold uf->n entries; out[i] = root of i = smallest index of its component. */
void    sv_uf_labels(sv_uf_t *uf, int32_t *out);
void    sv_uf_free(sv_uf_t *uf);

/* ---------------------------------------------------------------- K5: canonical partition
** Final cluster ID = lexicographic rank of the smallest member string of
** each cluster. out must hold n entries. */
void sv_canonical_partition(const int32_t *labels, const char *const *seqs,
                            int32_t n, int32_t *out);

/* ---------------------------------------------------------------- work counters */
typedef struct {
    int64_t cand;       /* candidate pairs */
    int64_t sig_pass;   /* pairs that passed the signature filter */
    int64_t edit;       /* exact distance computations */
    int64_t n_unions;        /* successful unions or absorptions */
} sv_work_t;

/* ---------------------------------------------------------------- STAGE 1: exact cores
** lab_out: n entries, union-find label (root index) per read. */
void sv_s1_cores(const char *const *seqs, const int32_t *lens, int32_t n,
                 int32_t tau_core, int32_t n_iter, int32_t theta, int32_t anchor_occ,
                 int32_t *lab_out, sv_work_t *work_out, int32_t *iters_done_out);

/* Cores (components with more than one read) and orphans (single reads),
** both in ascending order. */
typedef struct {
    int32_t **members;
    int32_t  *sizes;
    int32_t   count;
} sv_core_list_t;

void sv_split_cores_orphans(const int32_t *lab, int32_t n,
                            sv_core_list_t *cores_out,
                            int32_t **orphans_out, int32_t *n_orph_out);
void sv_core_list_free(sv_core_list_t *cl);

/* ---------------------------------------------------------------- STAGE 2: consensus */
typedef struct {
    char   **cons;
    int32_t *sizes;
    int32_t *anchors;
    int32_t  count;
    int32_t  tie_medoid;
    int32_t  tie_column;
} sv_s2_result_t;

void sv_s2_consensus(const sv_core_list_t *cores, const char *const *seqs,
                     sv_s2_result_t *out);
void sv_s2_result_free(sv_s2_result_t *r);

/* ---------------------------------------------------------------- STAGE 4: candidate search
** For every orphan, the nearest consensus within tau_abs among the
** candidate pairs. bd_out/best_idx_out/absorbed_out: n_orphans entries; best_idx_out is the
** consensus index, or -1 when nothing was found. */
void sv_s4_absorb(const char *const *orph_seqs, const int32_t *orph_lens, int32_t n_orphans,
                  const char *const *cons, const int32_t *cons_lens, int32_t ncons,
                  int32_t tau_abs, int32_t sig_abs, int32_t n_iter, int32_t anchor_occ,
                  int32_t *bd_out, int32_t *best_idx_out, uint8_t *absorbed_out,
                  sv_work_t *work_out);

/* ---------------------------------------------------------------- STAGE 3: filtered consensus merge
** Union-find over the candidate consensus pairs within tau_cons (used with
** --approx or when there are more cores than --exact-max).
** lab_out: ncons entries. */
void sv_s3_merge_cons(const char *const *cons, const int32_t *cons_lens, int32_t ncons,
                      int32_t tau_cons, int32_t sig_abs, int32_t n_iter,
                      int32_t *lab_out, sv_work_t *work_out);

/* ---------------------------------------------------------------- final assembly
** out: n_reads entries, final label per read (not yet canonical). */
void sv_assemble(const sv_core_list_t *cores,
                 const int32_t *orph_idx, int32_t n_orphans,
                 const int32_t *orph_core, const uint8_t *absorbed,
                 const int32_t *lab_s3, int32_t n_reads,
                 int32_t *out);

/* ---------------------------------------------------------------- edit distance
** sv_levenshtein: full dynamic programming. sv_lev_banded: only the band
** |i - j| <= k. Both return the exact edit distance when it is <= the
** cutoff, and some value > cutoff otherwise (callers only test "<= cutoff").
** sv_levenshtein accepts cutoff < 0 for "no cutoff". */
int32_t sv_levenshtein(const char *a, int32_t la, const char *b, int32_t lb,
                       int32_t score_cutoff);
int32_t sv_lev_banded(const char *a, int32_t len_a, const char *b, int32_t len_b, int32_t k);

#endif /* _STARCODEV_HEADER */
