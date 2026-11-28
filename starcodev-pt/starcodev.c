/*
** starcodev.c -- union-find, canonical partition, S1, S2 and the filtered
** searches of S3 and S4. See starcodev.h.
**
** Parallel structure (sv_parallel_for, see sv_parallel.h):
**   S1, S3, S4 search   one work item per bucket entry; the entry is paired
**                       with every later entry of its bucket
**   S2 medoid           one work item per core
**   S2 consensus        one work item per core; cores larger than SV_S2_SPLIT
**                       are processed one at a time with one work item per
**                       member alignment
** Whenever two choices tie (medoid, vote, absorption target) the rule is
** fixed and documented next to the code (K1-K5), so the result does not
** depend on the order in which threads finish.
*/
#include "starcodev.h"
#include "pairgen.h"
#include "exactcons.h"
#include "sv_parallel.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include "sv_alloc.h"

#define BASES "ACGT"
static inline int base_idx(char c) {
    switch (c) {
        case 'A': return 0; case 'C': return 1;
        case 'G': return 2; case 'T': return 3;
        default:  return -1;
    }
}
static inline int32_t iabs32(int32_t x) { return x < 0 ? -x : x; }

/* ================================================================== union-find */
static void uf_init_body(int64_t lo, int64_t hi, int tid, void *c) {
    int32_t *p = (int32_t *)c;
    (void)tid;
    for (int64_t i = lo; i < hi; i++) p[i] = (int32_t)i;
}

void sv_uf_init(sv_uf_t *uf, int32_t n) {
    uf->p = (int32_t *)sv_malloc((size_t)(n > 0 ? n : 1) * sizeof(int32_t));
    sv_parallel_for(n, 0, uf_init_body, uf->p);
    uf->n = n;
}

/* Path halving: every visited node is pointed at its grandparent. A parent
** pointer only ever moves to an ancestor, so concurrent finds stay correct. */
int32_t sv_uf_find(sv_uf_t *uf, int32_t x) {
    int32_t *p = uf->p;
    for (;;) {
        int32_t px = sv_load32(&p[x]);
        if (px == x) return x;
        int32_t gx = sv_load32(&p[px]);
        if (gx != px) sv_store32(&p[x], gx);
        x = gx;
    }
}

int sv_uf_union(sv_uf_t *uf, int32_t a, int32_t b) {
    for (;;) {
        int32_t ra = sv_uf_find(uf, a), rb = sv_uf_find(uf, b);
        if (ra == rb) return 0;
        /* K5: the root is always the smaller index, so links only go from a
        ** larger to a smaller index and the final root of every component
        ** is its smallest member, whatever the order of the unions. */
        if (rb < ra) { int32_t t = ra; ra = rb; rb = t; }
        if (sv_cas32(&uf->p[rb], rb, ra)) return 1;
        a = ra; b = rb;   /* rb was linked by another thread meanwhile: retry */
    }
}

typedef struct { sv_uf_t *uf; int32_t *out; } uf_labels_ctx_t;

static void uf_labels_body(int64_t lo, int64_t hi, int tid, void *c) {
    uf_labels_ctx_t *x = (uf_labels_ctx_t *)c;
    (void)tid;
    for (int64_t i = lo; i < hi; i++) x->out[i] = sv_uf_find(x->uf, (int32_t)i);
}

void sv_uf_labels(sv_uf_t *uf, int32_t *out) {
    uf_labels_ctx_t x = { uf, out };
    sv_parallel_for(uf->n, 0, uf_labels_body, &x);
}

void sv_uf_free(sv_uf_t *uf) {
    free(uf->p); uf->p = NULL; uf->n = 0;
}

/* ================================================================== K5: canonical partition */
typedef struct { const char *rep; int32_t lab; } sv_rep_t;

static int sv_rep_cmp(const void *pa, const void *pb) {
    const sv_rep_t *a = (const sv_rep_t *)pa, *b = (const sv_rep_t *)pb;
    int c = strcmp(a->rep, b->rep);
    if (c) return c;
    return (a->lab > b->lab) - (a->lab < b->lab);
}

typedef struct { int32_t *out; const int32_t *remap; const int32_t *labels; } canon_ctx_t;

static void canon_body(int64_t lo, int64_t hi, int tid, void *c) {
    canon_ctx_t *x = (canon_ctx_t *)c;
    (void)tid;
    for (int64_t i = lo; i < hi; i++) x->out[i] = x->remap[x->labels[i]];
}

void sv_canonical_partition(const int32_t *labels, const char *const *seqs,
                            int32_t n, int32_t *out) {
    /* labels are < n, so plain arrays of size n index them */
    const char **rep = (const char **)sv_calloc((size_t)(n > 0 ? n : 1), sizeof(char *));
    for (int32_t i = 0; i < n; i++) {
        int32_t l = labels[i];
        if (!rep[l] || strcmp(seqs[i], rep[l]) < 0) rep[l] = seqs[i];
    }
    sv_rep_t *u = (sv_rep_t *)sv_malloc((size_t)(n > 0 ? n : 1) * sizeof(sv_rep_t));
    int32_t num_uniq = 0;
    for (int32_t l = 0; l < n; l++) if (rep[l]) { u[num_uniq].rep = rep[l]; u[num_uniq].lab = l; num_uniq++; }
    qsort(u, (size_t)num_uniq, sizeof(sv_rep_t), sv_rep_cmp);
    int32_t *remap = (int32_t *)sv_malloc((size_t)(n > 0 ? n : 1) * sizeof(int32_t));
    for (int32_t k = 0; k < num_uniq; k++) remap[u[k].lab] = k;
    canon_ctx_t cx = { out, remap, labels };
    sv_parallel_for(n, 0, canon_body, &cx);
    free((void *)rep); free(u); free(remap);
}

/* ================================================================== edit distance */
int32_t sv_levenshtein(const char *a, int32_t la, const char *b, int32_t lb,
                       int32_t score_cutoff) {
    if (la == 0) return lb;
    if (lb == 0) return la;
    if (la < lb) { const char *t = a; a = b; b = t; int32_t tl = la; la = lb; lb = tl; }
    int32_t *prev = (int32_t *)sv_malloc((size_t)(lb + 1) * sizeof(int32_t));
    int32_t *cur  = (int32_t *)sv_malloc((size_t)(lb + 1) * sizeof(int32_t));
    for (int32_t j = 0; j <= lb; j++) prev[j] = j;
    for (int32_t i = 1; i <= la; i++) {
        cur[0] = i;
        int32_t rowmin = cur[0];
        char ca = a[i - 1];
        for (int32_t j = 1; j <= lb; j++) {
            int32_t cost_sub = prev[j - 1] + (ca != b[j - 1] ? 1 : 0);
            int32_t cost_del = prev[j] + 1;
            int32_t cost_ins = cur[j - 1] + 1;
            int32_t v = cost_sub < cost_del ? cost_sub : cost_del;
            if (cost_ins < v) v = cost_ins;
            cur[j] = v;
            if (v < rowmin) rowmin = v;
        }
        if (score_cutoff >= 0 && rowmin > score_cutoff) {
            free(prev); free(cur);
            return score_cutoff + 1;   /* the whole row is past the cutoff */
        }
        int32_t *t = prev; prev = cur; cur = t;
    }
    int32_t result = prev[lb];
    free(prev); free(cur);
    return result;
}

/* Banded dynamic programming: when the distance is at most k, an optimal
** alignment never leaves the diagonals |i - j| <= k, so only 2k+1 cells per
** row are needed. Cells are capped at k+1. */
#define SV_BAND_MAX 129
int32_t sv_lev_banded(const char *a, int32_t len_a, const char *b, int32_t len_b, int32_t k) {
    if (k < 0) return 1;
    if (iabs32(len_a - len_b) > k) return k + 1;
    if (len_a == 0) return len_b;
    if (len_b == 0) return len_a;
    const int32_t W = 2 * k + 1, BIG = k + 1;
    if (W > SV_BAND_MAX) return sv_levenshtein(a, len_a, b, len_b, k);
    int32_t bufA[SV_BAND_MAX + 2], bufB[SV_BAND_MAX + 2];
    int32_t *prev = bufA + 1, *cur = bufB + 1;      /* index -1 and W are border cells */
    for (int32_t o = -1; o <= W; o++) { prev[o] = BIG; cur[o] = BIG; }
    for (int32_t o = 0; o < W; o++) {                /* row 0: D[0][j] = j */
        int32_t j = o - k;
        if (j >= 0 && j <= len_b) prev[o] = j < BIG ? j : BIG;
    }
    for (int32_t i = 1; i <= len_a; i++) {
        int32_t rowmin = BIG;
        const char cur_char_a = a[i - 1];
        for (int32_t o = 0; o < W; o++) {           /* cell (i, j) with j = i + o - k */
            int32_t j = i + o - k, v;
            if (j < 0 || j > len_b) v = BIG;
            else if (j == 0) v = i < BIG ? i : BIG;
            else {
                int32_t sub = prev[o] + (cur_char_a != b[j - 1]);   /* D[i-1][j-1] */
                int32_t del = prev[o + 1] + 1;              /* D[i-1][j]   */
                int32_t ins = cur[o - 1] + 1;               /* D[i][j-1]   */
                v = sub < del ? sub : del;
                if (ins < v) v = ins;
                if (v > BIG) v = BIG;
            }
            cur[o] = v;
            if (v < rowmin) rowmin = v;
        }
        if (rowmin > k) return BIG;
        int32_t *t = prev; prev = cur; cur = t;
    }
    return prev[len_b - len_a + k];
}

typedef struct {
    pg_buckets_t *B; const pg_signatures_t *sig; sv_uf_t *uf;
    const char *const *seqs; const int32_t *lens;
    int32_t tau, theta;
    sv_acc_t *acc;                 /* per thread: pairs, signature passes, distance calls, unions */
} s1_ctx_t;

/* One bucket entry x is paired with every later entry of its bucket. */
static void s1_body(int64_t lo, int64_t hi, int tid, void *c) {
    s1_ctx_t *q = (s1_ctx_t *)c;
    const pg_buckets_t *B = q->B;
    int64_t cand = 0, n_sig_pass = 0, edit = 0, n_union = 0;
    for (int64_t x = lo; x < hi; x++) {
        const uint32_t key = B->entry_key[x];
        const int64_t bucket_end = B->bucket_start[key + 1], m = bucket_end - B->bucket_start[key];
        if (m < 2 || m > PG_BUCKET_CAP) continue;
        const int32_t i = B->entry_owner[x];
        for (int64_t y = x + 1; y < bucket_end; y++) {
            const int32_t j = B->entry_owner[y];
            if (j == i) continue;
            cand++;
            if (pg_sig_hamming(q->sig, i, j) > q->theta) continue;
            n_sig_pass++;
            if (iabs32(q->lens[i] - q->lens[j]) > q->tau) continue;   /* distance >= length gap */
            if (sv_uf_find(q->uf, i) == sv_uf_find(q->uf, j)) continue;
            edit++;
            if (sv_lev_banded(q->seqs[i], q->lens[i], q->seqs[j], q->lens[j], q->tau) <= q->tau)
                n_union += sv_uf_union(q->uf, i, j);
        }
    }
    q->acc[tid].c[0] += cand; q->acc[tid].c[1] += n_sig_pass;
    q->acc[tid].c[2] += edit; q->acc[tid].c[3] += n_union;
}

/* ================================================================== STAGE 1
** Every round buckets the reads by one anchor key. A candidate pair (i, j)
** is joined when its signatures are within theta and its exact distance is
** at most tau_core. Pairs already in the same component are skipped: the
** union would change nothing. */
void sv_s1_cores(const char *const *seqs, const int32_t *lens, int32_t n,
                 int32_t tau_core, int32_t n_iter, int32_t theta, int32_t anchor_occ,
                 int32_t *lab_out, sv_work_t *work_out, int32_t *iters_done_out) {
    pg_encoded_t enc;
    pg_encode(seqs, lens, n, &enc);
    pg_signatures_t sig;
    pg_signatures(&enc, &sig);
    sv_uf_t uf;
    sv_uf_init(&uf, n);
    if (anchor_occ < 1) anchor_occ = 1;
    pg_buckets_t B;
    pg_buckets_init(&B, n, anchor_occ);

    s1_ctx_t s1_ctx = { &B, &sig, &uf, seqs, lens, tau_core, theta, sv_acc_new() };
    int32_t it;
    for (it = 0; it < n_iter; it++) {
        pg_buckets_build(&B, &enc, it);
        sv_parallel_for(B.total, 64, s1_body, &s1_ctx);
    }
    int64_t cand = sv_acc_sum(s1_ctx.acc, 0), sigp = sv_acc_sum(s1_ctx.acc, 1);
    int64_t edit = sv_acc_sum(s1_ctx.acc, 2), uni = sv_acc_sum(s1_ctx.acc, 3);
    free(s1_ctx.acc);
    sv_uf_labels(&uf, lab_out);
    if (work_out) { work_out->cand = cand; work_out->sig_pass = sigp; work_out->edit = edit; work_out->n_unions = uni; }
    if (iters_done_out) *iters_done_out = it;

    pg_buckets_free(&B);
    sv_uf_free(&uf);
    pg_free_signatures(&sig);
    pg_free_encoded(&enc);
}

void sv_split_cores_orphans(const int32_t *lab, int32_t n,
                            sv_core_list_t *cores_out,
                            int32_t **orphans_out, int32_t *n_orph_out) {
    int32_t *cnt = (int32_t *)sv_calloc((size_t)(n > 0 ? n : 1), sizeof(int32_t));
    for (int32_t i = 0; i < n; i++) cnt[lab[i]]++;

    /* components with more than one read, in ascending label order */
    int32_t *core_labels = (int32_t *)sv_malloc((size_t)(n > 0 ? n : 1) * sizeof(int32_t));
    int32_t ncore = 0;
    for (int32_t l = 0; l < n; l++) if (cnt[l] > 1) core_labels[ncore++] = l;

    int32_t **members = (int32_t **)sv_malloc((size_t)(ncore > 0 ? ncore : 1) * sizeof(int32_t *));
    int32_t *sizes = (int32_t *)sv_malloc((size_t)(ncore > 0 ? ncore : 1) * sizeof(int32_t));
    int32_t *fillpos = (int32_t *)sv_calloc((size_t)(n > 0 ? n : 1), sizeof(int32_t));
    int32_t *label_to_coreidx = (int32_t *)sv_malloc((size_t)(n > 0 ? n : 1) * sizeof(int32_t));
    for (int32_t l = 0; l < n; l++) label_to_coreidx[l] = -1;
    for (int32_t c = 0; c < ncore; c++) {
        members[c] = (int32_t *)sv_malloc((size_t)cnt[core_labels[c]] * sizeof(int32_t));
        sizes[c] = cnt[core_labels[c]];
        label_to_coreidx[core_labels[c]] = c;
    }
    for (int32_t i = 0; i < n; i++) {
        int32_t c = label_to_coreidx[lab[i]];
        if (c >= 0) members[c][fillpos[lab[i]]++] = i;   /* ascending, since i is */
    }
    free(fillpos); free(label_to_coreidx); free(core_labels);

    cores_out->members = members;
    cores_out->sizes = sizes;
    cores_out->count = ncore;

    int32_t n_orphans = n;
    for (int32_t c = 0; c < ncore; c++) n_orphans -= sizes[c];
    int32_t *orph = (int32_t *)sv_malloc((size_t)(n_orphans > 0 ? n_orphans : 1) * sizeof(int32_t));
    int32_t orph_pos = 0;
    for (int32_t i = 0; i < n; i++) if (cnt[lab[i]] <= 1) orph[orph_pos++] = i;
    free(cnt);
    *orphans_out = orph;
    *n_orph_out = n_orphans;
}

void sv_core_list_free(sv_core_list_t *cl) {
    for (int32_t c = 0; c < cl->count; c++) free(cl->members[c]);
    free(cl->members); free(cl->sizes);
    cl->members = NULL; cl->sizes = NULL; cl->count = 0;
}

/* ================================================================== STAGE 2 */

/* Order of members: by string, then by index. A total order, so every
** correct sort gives the same result. */
static inline int cmp_seq_idx(int32_t ia, int32_t ib, const char *const *seqs) {
    int c = strcmp(seqs[ia], seqs[ib]);
    if (c != 0) return c;
    return (ia > ib) - (ia < ib);
}

/* Merge sort with an explicit context, safe to call from many threads. */
static void sort_members(int32_t *a, int32_t n, const char *const *seqs) {
    if (n < 2) return;
    if (n <= 16) {
        for (int32_t i = 1; i < n; i++) {
            int32_t v = a[i], j = i - 1;
            while (j >= 0 && cmp_seq_idx(a[j], v, seqs) > 0) { a[j + 1] = a[j]; j--; }
            a[j + 1] = v;
        }
        return;
    }
    int32_t *tmp = (int32_t *)sv_malloc((size_t)n * sizeof(int32_t));
    int32_t *src = a, *dst = tmp;
    for (int32_t w = 1; w < n; w *= 2) {
        for (int32_t lo = 0; lo < n; lo += 2 * w) {
            int32_t mid = lo + w < n ? lo + w : n, hi = lo + 2 * w < n ? lo + 2 * w : n;
            int32_t x = lo, y = mid, k = lo;
            while (x < mid && y < hi) dst[k++] = cmp_seq_idx(src[x], src[y], seqs) <= 0 ? src[x++] : src[y++];
            while (x < mid) dst[k++] = src[x++];
            while (y < hi) dst[k++] = src[y++];
        }
        int32_t *t = src; src = dst; dst = t;
    }
    if (src != a) memcpy(a, src, (size_t)n * sizeof(int32_t));
    free(tmp);
}

/* K2 -- medoid with a canonical tie-breaker. Among the members tied for the
** smallest summed distance, the lexicographically smallest string wins, and
** for identical strings the smallest index. K4 -- when a core has more than
** SV_M_MAX members, the SV_M_MAX lexicographically smallest members enter
** the sums. Distances are exact (bit-parallel edit distance). */
static int32_t medoid_pick(const int32_t *members, int32_t nmem,
                           const char *const *seqs, int32_t *n_tie_out) {
    int32_t nsub = nmem > SV_M_MAX ? SV_M_MAX : nmem;
    int32_t *sub = (int32_t *)sv_malloc((size_t)nmem * sizeof(int32_t));
    memcpy(sub, members, (size_t)nmem * sizeof(int32_t));
    sort_members(sub, nmem, seqs);

    ec_peq_t peqs[SV_M_MAX];
    int32_t slen[SV_M_MAX];
    int64_t dist_sum[SV_M_MAX];
    for (int32_t k = 0; k < nsub; k++) {
        slen[k] = (int32_t)strlen(seqs[sub[k]]);
        ec_peq_build(seqs[sub[k]], slen[k], &peqs[k]);
        dist_sum[k] = 0;
    }
    for (int32_t x = 0; x < nsub; x++)
        for (int32_t y = x + 1; y < nsub; y++) {
            int32_t d = ec_dist(&peqs[x], seqs[sub[y]], slen[y]);
            dist_sum[x] += d; dist_sum[y] += d;
        }
    int64_t best = dist_sum[0];
    for (int32_t k = 1; k < nsub; k++) if (dist_sum[k] < best) best = dist_sum[k];
    /* sub is sorted, so the first member reaching the minimum is the
    ** lexicographically smallest one */
    int32_t n_tie = 0, best_k = 0;
    for (int32_t k = nsub - 1; k >= 0; k--)
        if (dist_sum[k] == best) { n_tie++; best_k = k; }
    int32_t result = sub[best_k];
    for (int32_t k = 0; k < nsub; k++) ec_peq_free(&peqs[k]);
    free(sub);
    if (n_tie_out) *n_tie_out = n_tie;
    return result;
}

/* Full edit-distance backtrace producing a position-annotated edit script
** against the anchor. When several paths cost the same, the backtrace
** prefers delete, then diagonal (match/substitute), then insert. */
typedef enum { OP_EQ, OP_SUB, OP_DEL, OP_INS } op_tag_t;
typedef struct { op_tag_t tag; int32_t pos; char ch; } elem_op_t;

static int32_t align_ops(const char *a, int32_t la, const char *b, int32_t lb,
                         elem_op_t *ops_out /* capacity >= la+lb */) {
    int32_t *D = (int32_t *)sv_malloc((size_t)(la + 1) * (size_t)(lb + 1) * sizeof(int32_t));
    #define DIDX(i, j) ((size_t)(i) * (size_t)(lb + 1) + (size_t)(j))
    for (int32_t j = 0; j <= lb; j++) D[DIDX(0, j)] = j;
    for (int32_t i = 0; i <= la; i++) D[DIDX(i, 0)] = i;
    for (int32_t i = 1; i <= la; i++) {
        for (int32_t j = 1; j <= lb; j++) {
            int32_t sub = D[DIDX(i - 1, j - 1)] + (a[i - 1] != b[j - 1] ? 1 : 0);
            int32_t del = D[DIDX(i - 1, j)] + 1;
            int32_t ins = D[DIDX(i, j - 1)] + 1;
            int32_t v = sub < del ? sub : del;
            if (ins < v) v = ins;
            D[DIDX(i, j)] = v;
        }
    }
    int32_t i = la, j = lb, k = 0;
    /* Written in reverse, flipped at the end. The fixed priority (delete,
    ** diagonal, insert) matters in homopolymer runs ("XAAAAY" -> "XAAAY"):
    ** every position of the run is an equally good place for the deletion,
    ** and this order always picks the same one, so all members of a core
    ** vote on the same column. */
    while (i > 0 || j > 0) {
        if (i > 0 && D[DIDX(i, j)] == D[DIDX(i - 1, j)] + 1) {
            ops_out[k].tag = OP_DEL; ops_out[k].pos = i - 1; ops_out[k].ch = 0;
            k++; i--;
        } else if (i > 0 && j > 0 && D[DIDX(i, j)] == D[DIDX(i - 1, j - 1)] + (a[i - 1] != b[j - 1] ? 1 : 0)) {
            ops_out[k].tag = (a[i - 1] == b[j - 1]) ? OP_EQ : OP_SUB;
            ops_out[k].pos = i - 1; ops_out[k].ch = b[j - 1];
            k++; i--; j--;
        } else {
            ops_out[k].tag = OP_INS; ops_out[k].pos = i; ops_out[k].ch = b[j - 1];
            k++; j--;
        }
    }
    #undef DIDX
    free(D);
    for (int32_t x = 0, y = k - 1; x < y; x++, y--) {
        elem_op_t t = ops_out[x]; ops_out[x] = ops_out[y]; ops_out[y] = t;
    }
    return k;
}

/* K3 -- column profile. Match/substitute columns: majority vote, ties broken
** by the fixed order A < C < G < T. Insertion columns: accepted only with a
** strict majority; a tie drops the column. A deletion is applied when a
** strict majority of members delete that column. */
typedef struct { int32_t pos; char *text; int32_t count; } ins_entry_t;

typedef struct {
    int32_t       la;          /* anchor length */
    int32_t       m;           /* number of voting members */
    int32_t     (*sub_votes)[4];
    int32_t      *del_votes;
    ins_entry_t  *ins_tab;     /* distinct (position, inserted text) with their counts */
    int32_t       n_ins_tab;
    int32_t       ins_cap;
} vote_t;

static void vote_init(vote_t *v, int32_t la, const int32_t *members, int32_t nmem,
                      const char *const *seqs) {
    v->la = la;
    v->m = nmem;
    v->sub_votes = (int32_t (*)[4])sv_calloc((size_t)(la > 0 ? la : 1), sizeof(int32_t[4]));
    v->del_votes = (int32_t *)sv_calloc((size_t)(la > 0 ? la : 1), sizeof(int32_t));
    int32_t cap = 0;
    for (int32_t k = 0; k < nmem; k++) cap += (int32_t)strlen(seqs[members[k]]) + 2;
    v->ins_cap = cap;
    v->ins_tab = (ins_entry_t *)sv_malloc((size_t)(cap > 0 ? cap : 1) * sizeof(ins_entry_t));
    v->n_ins_tab = 0;
}

static ins_entry_t *ins_find_or_add(vote_t *v, int32_t pos, const char *text, int32_t tlen) {
    for (int32_t t = 0; t < v->n_ins_tab; t++) {
        ins_entry_t *e = &v->ins_tab[t];
        if (e->pos == pos && (int32_t)strlen(e->text) == tlen && memcmp(e->text, text, (size_t)tlen) == 0)
            return e;
    }
    if (v->n_ins_tab >= v->ins_cap) return NULL;   /* cannot happen: the capacity bounds all runs */
    ins_entry_t *e = &v->ins_tab[v->n_ins_tab++];
    e->pos = pos;
    e->text = (char *)sv_malloc((size_t)tlen + 1);
    memcpy(e->text, text, (size_t)tlen); e->text[tlen] = 0;
    e->count = 0;
    return e;
}

/* Add one member's edit script to the votes. Consecutive insertions at the
** same anchor position form one inserted text. */
static void vote_add(vote_t *v, const elem_op_t *ops, int32_t nops) {
    int32_t run_pos = -1, run_len = 0, run_cap = 64;
    char *run_buf = (char *)sv_malloc((size_t)run_cap);
    for (int32_t oi = 0; oi < nops; oi++) {
        const elem_op_t *op = &ops[oi];
        if (op->tag == OP_INS) {
            if (run_pos != op->pos && run_len > 0) {
                ins_entry_t *e = ins_find_or_add(v, run_pos, run_buf, run_len);
                if (e) e->count++;
                run_len = 0;
            }
            run_pos = op->pos;
            if (run_len + 1 > run_cap) { run_cap *= 2; run_buf = (char *)sv_realloc(run_buf, (size_t)run_cap); }
            run_buf[run_len++] = op->ch;
        } else {
            if (run_len > 0) {
                ins_entry_t *e = ins_find_or_add(v, run_pos, run_buf, run_len);
                if (e) e->count++;
                run_len = 0;
            }
            if (op->tag == OP_EQ || op->tag == OP_SUB) {
                int base_idx_val = base_idx(op->ch);
                if (base_idx_val >= 0) v->sub_votes[op->pos][base_idx_val]++;
            } else {
                v->del_votes[op->pos]++;
            }
        }
    }
    if (run_len > 0) {
        ins_entry_t *e = ins_find_or_add(v, run_pos, run_buf, run_len);
        if (e) e->count++;
    }
    free(run_buf);
}

static void vote_finish(vote_t *v, const char *anchor, char **out_str, int32_t *out_tieflag) {
    const int32_t anchor_len = v->la, m = v->m;
    /* Best insertion per position: strict majority (2c > m); different texts
    ** at the same position are ranked by (count, -length, text), the maximum
    ** wins. */
    int32_t *best_ins = (int32_t *)sv_malloc((size_t)(anchor_len + 1) * sizeof(int32_t));
    for (int32_t p = 0; p <= anchor_len; p++) best_ins[p] = -1;
    for (int32_t t = 0; t < v->n_ins_tab; t++) {
        ins_entry_t *e = &v->ins_tab[t];
        if (2 * e->count <= m) continue;
        int32_t p = e->pos, cur = best_ins[p];
        if (cur < 0) { best_ins[p] = t; continue; }
        ins_entry_t *ce = &v->ins_tab[cur];
        int32_t clen = (int32_t)strlen(ce->text), tlen = (int32_t)strlen(e->text);
        int take_new;
        if (e->count != ce->count) take_new = e->count > ce->count;
        else if (tlen != clen) take_new = tlen < clen;
        else take_new = strcmp(e->text, ce->text) < 0;
        if (take_new) best_ins[p] = t;
    }

    int32_t tie_col = 0;
    size_t outcap = (size_t)anchor_len * 2 + 16, olen = 0;
    char *out = (char *)sv_malloc(outcap);
    #define OUT_PUSH_STR(str, slen_) do { \
        if (olen + (size_t)(slen_) + 1 > outcap) { outcap = (olen + (size_t)(slen_) + 16) * 2; out = (char *)sv_realloc(out, outcap); } \
        memcpy(out + olen, (str), (size_t)(slen_)); olen += (size_t)(slen_); } while (0)
    #define OUT_PUSH_CH(c) do { \
        if (olen + 2 > outcap) { outcap *= 2; out = (char *)sv_realloc(out, outcap); } \
        out[olen++] = (c); } while (0)

    for (int32_t p = 0; p < anchor_len; p++) {
        if (best_ins[p] >= 0) {
            ins_entry_t *e = &v->ins_tab[best_ins[p]];
            OUT_PUSH_STR(e->text, (int32_t)strlen(e->text));
        }
        if (2 * v->del_votes[p] > m) continue;   /* majority deletes this column */
        int32_t *vv = v->sub_votes[p];
        int32_t vsum = vv[0] + vv[1] + vv[2] + vv[3];
        if (vsum == 0) { OUT_PUSH_CH(anchor[p]); continue; }
        int32_t mx = vv[0], argmax = 0;
        for (int32_t b = 1; b < 4; b++) if (vv[b] > mx) { mx = vv[b]; argmax = b; }
        int32_t ntie = 0;
        for (int32_t b = 0; b < 4; b++) if (vv[b] == mx) ntie++;
        if (ntie > 1) tie_col++;
        OUT_PUSH_CH(BASES[argmax]);
    }
    if (best_ins[anchor_len] >= 0) {
        ins_entry_t *e = &v->ins_tab[best_ins[anchor_len]];
        OUT_PUSH_STR(e->text, (int32_t)strlen(e->text));
    }
    OUT_PUSH_CH('\0'); olen--;
    #undef OUT_PUSH_STR
    #undef OUT_PUSH_CH

    for (int32_t t = 0; t < v->n_ins_tab; t++) free(v->ins_tab[t].text);
    free(v->ins_tab); free(best_ins);
    free(v->sub_votes); free(v->del_votes);
    *out_str = out;
    *out_tieflag = tie_col;
}

/* Consensus of a core, members aligned one after another (small cores). */
static void consensus_serial(const char *anchor, int32_t anchor_len,
                             const int32_t *members, int32_t nmem,
                             const char *const *seqs, char **out_str, int32_t *out_tie) {
    vote_t v;
    vote_init(&v, anchor_len, members, nmem, seqs);
    for (int32_t k = 0; k < nmem; k++) {
        const char *s = seqs[members[k]];
        int32_t seq_len = (int32_t)strlen(s);
        elem_op_t *ops = (elem_op_t *)sv_malloc((size_t)(anchor_len + seq_len + 2) * sizeof(elem_op_t));
        int32_t nops = align_ops(anchor, anchor_len, s, seq_len, ops);
        vote_add(&v, ops, nops);
        free(ops);
    }
    vote_finish(&v, anchor, out_str, out_tie);
}

typedef struct {
    const char *anchor; int32_t la; const int32_t *members;
    const char *const *seqs; elem_op_t **ops; int32_t *nops;
} cons_ctx_t;

static void cons_body(int64_t lo, int64_t hi, int tid, void *c) {
    cons_ctx_t *q = (cons_ctx_t *)c;
    (void)tid;
    for (int64_t k = lo; k < hi; k++) {
        const char *s = q->seqs[q->members[k]];
        int32_t seq_len = (int32_t)strlen(s);
        q->ops[k] = (elem_op_t *)sv_malloc((size_t)(q->la + seq_len + 2) * sizeof(elem_op_t));
        q->nops[k] = align_ops(q->anchor, q->la, s, seq_len, q->ops[k]);
    }
}

/* Consensus of a large core: the member alignments run in parallel, then
** the votes are added in member order. */
static void consensus_parallel(const char *anchor, int32_t anchor_len,
                               const int32_t *members, int32_t nmem,
                               const char *const *seqs, char **out_str, int32_t *out_tie) {
    elem_op_t **ops = (elem_op_t **)sv_malloc((size_t)nmem * sizeof(elem_op_t *));
    int32_t *nops = (int32_t *)sv_malloc((size_t)nmem * sizeof(int32_t));
    cons_ctx_t cx = { anchor, anchor_len, members, seqs, ops, nops };
    sv_parallel_for(nmem, 4, cons_body, &cx);
    vote_t v;
    vote_init(&v, anchor_len, members, nmem, seqs);
    for (int32_t k = 0; k < nmem; k++) { vote_add(&v, ops[k], nops[k]); free(ops[k]); }
    vote_finish(&v, anchor, out_str, out_tie);
    free(ops); free(nops);
}

typedef struct {
    const sv_core_list_t *cores; const char *const *seqs;
    int32_t *anchors; int32_t *sizes; char **cons;
    sv_acc_t *acc;                 /* per thread: medoid ties, column ties */
} s2_ctx_t;

static void s2_medoid_body(int64_t lo, int64_t hi, int tid, void *c) {
    s2_ctx_t *q = (s2_ctx_t *)c;
    for (int64_t k = lo; k < hi; k++) {
        int32_t num_ties;
        q->anchors[k] = medoid_pick(q->cores->members[k], q->cores->sizes[k], q->seqs, &num_ties);
        q->sizes[k] = q->cores->sizes[k];
        if (num_ties > 1) q->acc[tid].c[0]++;
    }
}

/* cores up to SV_S2_SPLIT members: one core per work item */
static void s2_small_body(int64_t lo, int64_t hi, int tid, void *c) {
    s2_ctx_t *q = (s2_ctx_t *)c;
    for (int64_t k = lo; k < hi; k++) {
        if (q->cores->sizes[k] > SV_S2_SPLIT) continue;
        const char *anchor_seq = q->seqs[q->anchors[k]];
        int32_t ct;
        consensus_serial(anchor_seq, (int32_t)strlen(anchor_seq), q->cores->members[k], q->cores->sizes[k],
                         q->seqs, &q->cons[k], &ct);
        if (ct > 0) q->acc[tid].c[1]++;
    }
}

void sv_s2_consensus(const sv_core_list_t *cores, const char *const *seqs,
                     sv_s2_result_t *out) {
    const int32_t nc = cores->count;
    char **cons = (char **)sv_malloc((size_t)(nc > 0 ? nc : 1) * sizeof(char *));
    int32_t *sizes = (int32_t *)sv_malloc((size_t)(nc > 0 ? nc : 1) * sizeof(int32_t));
    int32_t *anchors = (int32_t *)sv_malloc((size_t)(nc > 0 ? nc : 1) * sizeof(int32_t));
    int32_t tie_med = 0, tie_col = 0;

    s2_ctx_t s2_ctx = { cores, seqs, anchors, sizes, cons, sv_acc_new() };
    sv_parallel_for(nc, 1, s2_medoid_body, &s2_ctx);
    sv_parallel_for(nc, 1, s2_small_body, &s2_ctx);
    tie_med = (int32_t)sv_acc_sum(s2_ctx.acc, 0);
    tie_col = (int32_t)sv_acc_sum(s2_ctx.acc, 1);
    free(s2_ctx.acc);
    for (int32_t c = 0; c < nc; c++) {
        if (cores->sizes[c] <= SV_S2_SPLIT) continue;
        const char *anc = seqs[anchors[c]];
        int32_t ct;
        consensus_parallel(anc, (int32_t)strlen(anc), cores->members[c], cores->sizes[c], seqs, &cons[c], &ct);
        if (ct > 0) tie_col++;
    }
    out->cons = cons; out->sizes = sizes; out->anchors = anchors;
    out->count = nc; out->tie_medoid = tie_med; out->tie_column = tie_col;
}

void sv_s2_result_free(sv_s2_result_t *r) {
    for (int32_t c = 0; c < r->count; c++) free(r->cons[c]);
    free(r->cons); free(r->sizes); free(r->anchors);
    r->cons = NULL; r->sizes = NULL; r->anchors = NULL; r->count = 0;
}

/* ================================================================== STAGE 4: candidate search
** K1 -- decision key (d << 32) | consensus index. The nearest consensus is
** the minimum of this key; a minimum gives the same result in any order,
** so every thread updates the key of an orphan with an atomic minimum.
** A pair is only computed when it could still lower the current key. */
typedef struct { int64_t *best; int64_t sentinel; } best_init_ctx_t;

static void best_init_body(int64_t lo, int64_t hi, int tid, void *c) {
    best_init_ctx_t *q = (best_init_ctx_t *)c;
    (void)tid;
    for (int64_t i = lo; i < hi; i++) q->best[i] = q->sentinel;
}

typedef struct {
    pg_buckets_t *B; const pg_signatures_t *sig;
    int32_t n_orphans;
    const char *const *orph_seqs; const int32_t *orph_lens;
    const char *const *cons; const int32_t *cons_lens;
    int64_t *best;
    int32_t tau_abs, sig_abs;
    sv_acc_t *acc;                 /* per thread: pairs, signature passes, distance calls */
} s4_ctx_t;

/* An orphan entry x is paired with the consensus entries after it in its bucket. */
static void s4_body(int64_t lo, int64_t hi, int tid, void *c) {
    s4_ctx_t *q = (s4_ctx_t *)c;
    const pg_buckets_t *B = q->B;
    const int32_t n_orphans = q->n_orphans;
    int64_t cand = 0, sigp = 0, edit = 0;
    for (int64_t x = lo; x < hi; x++) {
        const int32_t orphan_idx = B->entry_owner[x];
        if (orphan_idx >= n_orphans) continue;   /* entries are sorted by owner: only orphans pair with later consensus */
        const uint32_t key = B->entry_key[x];
        const int64_t bucket_start = B->bucket_start[key], bucket_end = B->bucket_start[key + 1];
        if (bucket_end - bucket_start < 2 || bucket_end - bucket_start > PG_BUCKET_CAP) continue;
        int64_t lo_search = x + 1, hi_search = bucket_end;            /* first consensus entry of the bucket */
        while (lo_search < hi_search) { int64_t mid = (lo_search + hi_search) / 2; if (B->entry_owner[mid] < n_orphans) lo_search = mid + 1; else hi_search = mid; }
        for (int64_t y = lo_search; y < bucket_end; y++) {
            const int32_t cons_idx = B->entry_owner[y], ci = cons_idx - n_orphans;
            cand++;
            if (pg_sig_hamming(q->sig, orphan_idx, cons_idx) > q->sig_abs) continue;
            sigp++;
            const int32_t len_diff = iabs32(q->orph_lens[orphan_idx] - q->cons_lens[ci]);
            const int64_t cur = sv_load64(&q->best[orphan_idx]);
            const int32_t best_dist = (int32_t)(cur >> 32);
            const int64_t best_idx = cur & 0xFFFFFFFFLL;
            int32_t lim = (int64_t)ci < best_idx ? best_dist : best_dist - 1;   /* the pair only matters if d <= lim */
            if (lim > q->tau_abs) lim = q->tau_abs;
            if (lim < 0 || len_diff > lim) continue;
            edit++;
            int32_t d = sv_lev_banded(q->orph_seqs[orphan_idx], q->orph_lens[orphan_idx], q->cons[ci], q->cons_lens[ci], lim);
            if (d <= lim) sv_min64(&q->best[orphan_idx], ((int64_t)d << 32) | (int64_t)ci);
        }
    }
    q->acc[tid].c[0] += cand; q->acc[tid].c[1] += sigp; q->acc[tid].c[2] += edit;
}

void sv_s4_absorb(const char *const *orph_seqs, const int32_t *orph_lens, int32_t n_orphans,
                  const char *const *cons, const int32_t *cons_lens, int32_t ncons,
                  int32_t tau_abs, int32_t sig_abs, int32_t n_iter, int32_t anchor_occ,
                  int32_t *bd_out, int32_t *best_idx_out, uint8_t *absorbed_out,
                  sv_work_t *work_out) {
    const int32_t ntot = n_orphans + ncons;
    if (anchor_occ < 1) anchor_occ = 1;
    const char **allseq = (const char **)sv_malloc((size_t)(ntot > 0 ? ntot : 1) * sizeof(char *));
    int32_t *alllens = (int32_t *)sv_malloc((size_t)(ntot > 0 ? ntot : 1) * sizeof(int32_t));
    for (int32_t i = 0; i < n_orphans; i++) { allseq[i] = orph_seqs[i]; alllens[i] = orph_lens[i]; }
    for (int32_t i = 0; i < ncons; i++) { allseq[n_orphans + i] = cons[i]; alllens[n_orphans + i] = cons_lens[i]; }

    pg_encoded_t enc;
    pg_encode(allseq, alllens, ntot, &enc);
    pg_signatures_t sig;
    pg_signatures(&enc, &sig);

    int64_t *best = (int64_t *)sv_malloc((size_t)(n_orphans > 0 ? n_orphans : 1) * sizeof(int64_t));
    const int64_t sentinel = ((int64_t)(tau_abs + 1) << 32) | (int64_t)0xFFFFFFFFLL;
    best_init_ctx_t best_init_ctx = { best, sentinel };
    sv_parallel_for(n_orphans, 0, best_init_body, &best_init_ctx);

    pg_buckets_t B;
    pg_buckets_init(&B, ntot, anchor_occ);
    s4_ctx_t s4_ctx = { &B, &sig, n_orphans, orph_seqs, orph_lens, cons, cons_lens, best, tau_abs, sig_abs, sv_acc_new() };
    for (int32_t it = 0; it < n_iter; it++) {
        pg_buckets_build(&B, &enc, it);
        sv_parallel_for(B.total, 64, s4_body, &s4_ctx);
    }
    int64_t cand = sv_acc_sum(s4_ctx.acc, 0), n_sig_pass = sv_acc_sum(s4_ctx.acc, 1), edit = sv_acc_sum(s4_ctx.acc, 2);
    free(s4_ctx.acc);

    int64_t n_absorbed = 0;
    for (int32_t i = 0; i < n_orphans; i++) {
        int32_t best_dist = (int32_t)(best[i] >> 32);
        int32_t best_idx = (int32_t)(best[i] & 0xFFFFFFFFLL);
        bd_out[i] = best_dist;
        uint8_t is_absorbed = best_dist <= tau_abs;
        absorbed_out[i] = is_absorbed;
        best_idx_out[i] = is_absorbed ? best_idx : -1;
        n_absorbed += is_absorbed;
    }
    if (work_out) { work_out->cand = cand; work_out->sig_pass = n_sig_pass; work_out->edit = edit; work_out->n_unions = n_absorbed; }

    pg_buckets_free(&B);
    free(best);
    pg_free_signatures(&sig);
    pg_free_encoded(&enc);
    free(allseq); free(alllens);
}

/* ================================================================== STAGE 3: filtered merge */
void sv_s3_merge_cons(const char *const *cons, const int32_t *cons_lens, int32_t ncons,
                      int32_t tau_cons, int32_t sig_abs, int32_t n_iter,
                      int32_t *lab_out, sv_work_t *work_out) {
    pg_encoded_t enc;
    pg_encode(cons, cons_lens, ncons, &enc);
    pg_signatures_t sig;
    pg_signatures(&enc, &sig);
    sv_uf_t uf;
    sv_uf_init(&uf, ncons);
    pg_buckets_t B;
    pg_buckets_init(&B, ncons, 1);
    s1_ctx_t s1_ctx = { &B, &sig, &uf, cons, cons_lens, tau_cons, sig_abs, sv_acc_new() };
    for (int32_t iter = 0; iter < n_iter; iter++) {
        pg_buckets_build(&B, &enc, iter);
        sv_parallel_for(B.total, 64, s1_body, &s1_ctx);   /* same pair loop as S1 */
    }
    int64_t cand = sv_acc_sum(s1_ctx.acc, 0), sigp = sv_acc_sum(s1_ctx.acc, 1);
    int64_t edit = sv_acc_sum(s1_ctx.acc, 2), uni = sv_acc_sum(s1_ctx.acc, 3);
    free(s1_ctx.acc);
    sv_uf_labels(&uf, lab_out);
    if (work_out) { work_out->cand = cand; work_out->sig_pass = sigp; work_out->edit = edit; work_out->n_unions = uni; }
    pg_buckets_free(&B);
    sv_uf_free(&uf);
    pg_free_signatures(&sig);
    pg_free_encoded(&enc);
}

/* ================================================================== final assembly
** Core members take the S3 label of their core; an absorbed orphan takes the
** label of its consensus; every other orphan gets a label of its own. */
void sv_assemble(const sv_core_list_t *cores,
                 const int32_t *orph_idx, int32_t n_orphans,
                 const int32_t *orph_core, const uint8_t *absorbed,
                 const int32_t *lab_s3, int32_t n_reads,
                 int32_t *out) {
    for (int32_t i = 0; i < n_reads; i++) out[i] = -1;
    int32_t nc = cores->count, maxlab = -1;
    for (int32_t c = 0; c < nc; c++) {
        int32_t lab = lab_s3[c];
        if (lab > maxlab) maxlab = lab;
        const int32_t *mem = cores->members[c];
        for (int32_t k = 0; k < cores->sizes[c]; k++) out[mem[k]] = lab;
    }
    int32_t nxt = maxlab + 1;
    for (int32_t k = 0; k < n_orphans; k++) {
        int32_t g = orph_idx[k];
        out[g] = absorbed[k] ? lab_s3[orph_core[k]] : nxt++;
    }
}
