/*
** output_writer.c -- see output_writer.h.
**
** Example (tau = 2, five input lines, two of them identical):
**
**   default            TTTTGGGGCCCCAAAA<TAB>6
**   --print-clusters   TTTTGGGGCCCCAAAA<TAB>6<TAB>TTTTGGGGCCCCAAAA,TTTTGGGGCCCCAAAT
**   --seq-id           ...<TAB>3,4
**   --tidy             TTTTGGGGCCCCAAAT<TAB>TTTTGGGGCCCCAAAA   (one line per input line)
*/
#include "output_writer.h"
#include "starcodev.h"
#include "sv_parallel.h"

#include <stdlib.h>
#include <string.h>
#include "sv_alloc.h"

#define SV_OUT_LINE_CAP 1048576  /* longest accepted input line: 1 MiB */

/* ================================================================ sorting */

/* Parallel merge sort for arrays of fixed-size records. The array is cut
** into one run per thread, each run is sorted with qsort, and runs are
** merged pairwise. With a comparison that never returns 0 for two distinct
** records (a total order) the result is the same as a single qsort. */
typedef int (*sv_cmp_fn)(const void *, const void *);
typedef struct { const char *seq; int32_t line_idx; } sv_out_kv_t;

static void merge_runs(const char *a, size_t na, const char *b, size_t nb,
                       char *dst, size_t sz, sv_cmp_fn cmp) {
    size_t i = 0, j = 0;
    while (i < na && j < nb) {
        if (cmp(a + i * sz, b + j * sz) <= 0) { memcpy(dst, a + i * sz, sz); i++; }
        else                                  { memcpy(dst, b + j * sz, sz); j++; }
        dst += sz;
    }
    if (i < na) memcpy(dst, a + i * sz, (na - i) * sz);
    else if (j < nb) memcpy(dst, b + j * sz, (nb - j) * sz);
}

typedef struct {
    char *base, *src, *dst;
    size_t sz;
    const size_t *off;
    sv_cmp_fn cmp;
} sort_ctx_t;

/* run r of the array is sorted in place */
static void sort_runs_body(int64_t lo, int64_t hi, int tid, void *c) {
    sort_ctx_t *q = (sort_ctx_t *)c;
    (void)tid;
    for (int64_t r = lo; r < hi; r++)
        qsort(q->base + q->off[r] * q->sz, q->off[r + 1] - q->off[r], q->sz, q->cmp);
}

/* runs 2p and 2p+1 are merged from src into dst */
static void merge_pairs_body(int64_t lo, int64_t hi, int tid, void *c) {
    sort_ctx_t *q = (sort_ctx_t *)c;
    (void)tid;
    for (int64_t p = lo; p < hi; p++) {
        size_t run_start = q->off[2 * p], run_mid = q->off[2 * p + 1], run_end = q->off[2 * p + 2];
        merge_runs(q->src + run_start * q->sz, run_mid - run_start, q->src + run_mid * q->sz, run_end - run_mid,
                   q->dst + run_start * q->sz, q->sz, q->cmp);
    }
}

static void sv_par_sort(void *base, size_t n, size_t sz, sv_cmp_fn cmp) {
    int T = sv_max_threads();
    if (T <= 1 || n < 65536) { qsort(base, n, sz, cmp); return; }
    size_t runs = (size_t)T;
    size_t *off = (size_t *)sv_malloc((runs + 1) * sizeof(size_t));
    for (size_t r = 0; r <= runs; r++) off[r] = n * r / runs;

    char *tmp = (char *)sv_malloc(n * sz);
    sort_ctx_t cx = { (char *)base, (char *)base, tmp, sz, off, cmp };
    sv_parallel_for((int64_t)runs, 1, sort_runs_body, &cx);

    while (runs > 1) {
        size_t pairs = runs / 2;
        sv_parallel_for((int64_t)pairs, 1, merge_pairs_body, &cx);
        if (runs % 2) {   /* odd run out: copy it over unchanged */
            size_t odd_off = off[runs - 1];
            memcpy(cx.dst + odd_off * sz, cx.src + odd_off * sz, (n - odd_off) * sz);
        }
        size_t new_runs = 0;
        for (size_t r = 0; r < runs; r += 2) off[new_runs++] = off[r];
        off[new_runs] = n;
        runs = new_runs;
        char *t = cx.src; cx.src = cx.dst; cx.dst = t;
    }
    if (cx.src != (char *)base) memcpy(base, cx.src, n * sz);
    free(tmp);
    free(off);
}

/* ================================================================ input */

int sv_out_read_input(FILE *in, sv_out_rawinput_t *raw_out) {
    char *buf = (char *)sv_malloc(SV_OUT_LINE_CAP);
    size_t cap = 4096;
    char **seqs = (char **)sv_malloc(cap * sizeof(char *));
    int32_t *counts = (int32_t *)sv_malloc(cap * sizeof(int32_t));
    int32_t n = 0;

    while (fgets(buf, SV_OUT_LINE_CAP, in) != NULL) {
        size_t len = strlen(buf);
        while (len > 0 && (buf[len - 1] == '\n' || buf[len - 1] == '\r')) buf[--len] = '\0';
        if (len == 0) continue;                        /* blank line */

        char *tab = strchr(buf, '\t');
        int32_t count = 1;
        size_t seqlen = len;
        if (tab != NULL) {
            *tab = '\0';
            seqlen = (size_t)(tab - buf);
            count = atoi(tab + 1);
            if (count <= 0) count = 1;
        }
        if (n >= (int32_t)cap) {
            cap *= 2;
            seqs = (char **)sv_realloc(seqs, cap * sizeof(char *));
            counts = (int32_t *)sv_realloc(counts, cap * sizeof(int32_t));
        }
        seqs[n] = (char *)sv_malloc(seqlen + 1);
        memcpy(seqs[n], buf, seqlen + 1);
        counts[n] = count;
        n++;
    }
    free(buf);
    raw_out->seqs = seqs;
    raw_out->counts = counts;
    raw_out->n_lines = n;
    return n;
}

void sv_out_free_raw(sv_out_rawinput_t *raw) {
    for (int32_t i = 0; i < raw->n_lines; i++) free(raw->seqs[i]);
    free(raw->seqs); free(raw->counts);
    raw->seqs = NULL; raw->counts = NULL; raw->n_lines = 0;
}

/* ================================================================ de-duplication */

/* string first, then input line: a total order */
static int sv_out_kv_cmp(const void *pa, const void *pb) {
    const sv_out_kv_t *a = (const sv_out_kv_t *)pa, *b = (const sv_out_kv_t *)pb;
    int c = strcmp(a->seq, b->seq);
    if (c != 0) return c;
    return a->line_idx < b->line_idx ? -1 : (a->line_idx > b->line_idx ? 1 : 0);
}

typedef struct { const sv_out_kv_t *kv; uint8_t *first; } first_ctx_t;

static void first_body(int64_t lo, int64_t hi, int tid, void *c) {
    first_ctx_t *q = (first_ctx_t *)c;
    (void)tid;
    for (int64_t i = lo; i < hi; i++)
        q->first[i] = (uint8_t)(i == 0 || strcmp(q->kv[i].seq, q->kv[i - 1].seq) != 0);
}

typedef struct {
    const sv_out_kv_t *kv; const int32_t *gstart; const int32_t *counts;
    char **useqs; int32_t *ulens; int64_t *ucounts; int32_t **uids; int32_t *unids;
} group_ctx_t;

/* distinct read k: copy the string, collect its line numbers, add up its counts */
static void group_body(int64_t lo, int64_t hi, int tid, void *c) {
    group_ctx_t *q = (group_ctx_t *)c;
    (void)tid;
    for (int64_t k = lo; k < hi; k++) {
        int32_t s = q->gstart[k], e = q->gstart[k + 1];
        q->useqs[k] = strdup(q->kv[s].seq);
        q->ulens[k] = (int32_t)strlen(q->kv[s].seq);
        q->unids[k] = e - s;
        q->uids[k] = (int32_t *)sv_malloc((size_t)(e - s) * sizeof(int32_t));
        int64_t cnt = 0;
        for (int32_t i = s; i < e; i++) {
            q->uids[k][i - s] = q->kv[i].line_idx + 1;   /* 1-based, ascending */
            cnt += q->counts[q->kv[i].line_idx];
        }
        q->ucounts[k] = cnt;
    }
}

void sv_out_build_unique(const sv_out_rawinput_t *raw, sv_out_uniqinput_t *out) {
    int32_t nl = raw->n_lines;
    sv_out_kv_t *sorted_kv = (sv_out_kv_t *)sv_malloc((size_t)(nl > 0 ? nl : 1) * sizeof(sv_out_kv_t));
    for (int32_t i = 0; i < nl; i++) { sorted_kv[i].seq = raw->seqs[i]; sorted_kv[i].line_idx = i; }
    sv_par_sort(sorted_kv, (size_t)nl, sizeof(sv_out_kv_t), sv_out_kv_cmp);

    /* first[i] = 1 when line i of the sorted list starts a new distinct read */
    uint8_t *first = (uint8_t *)sv_malloc((size_t)(nl > 0 ? nl : 1));
    first_ctx_t first_ctx = { sorted_kv, first };
    sv_parallel_for(nl, 0, first_body, &first_ctx);
    int32_t n_uniq = 0;
    for (int32_t i = 0; i < nl; i++) n_uniq += first[i];

    char **useqs = (char **)sv_malloc((size_t)(n_uniq > 0 ? n_uniq : 1) * sizeof(char *));
    int32_t *ulens = (int32_t *)sv_malloc((size_t)(n_uniq > 0 ? n_uniq : 1) * sizeof(int32_t));
    int64_t *ucounts = (int64_t *)sv_calloc((size_t)(n_uniq > 0 ? n_uniq : 1), sizeof(int64_t));
    int32_t **uids = (int32_t **)sv_malloc((size_t)(n_uniq > 0 ? n_uniq : 1) * sizeof(int32_t *));
    int32_t *uniq_nids = (int32_t *)sv_calloc((size_t)(n_uniq > 0 ? n_uniq : 1), sizeof(int32_t));
    int32_t *group_start = (int32_t *)sv_malloc((size_t)(n_uniq + 1) * sizeof(int32_t));

    int32_t group_idx = 0;
    for (int32_t i = 0; i < nl; i++) if (first[i]) group_start[group_idx++] = i;
    group_start[n_uniq] = nl;
    free(first);

    group_ctx_t group_ctx = { sorted_kv, group_start, raw->counts, useqs, ulens, ucounts, uids, uniq_nids };
    sv_parallel_for(n_uniq, 1024, group_body, &group_ctx);
    free(group_start);
    free(sorted_kv);

    out->seqs = useqs; out->lens = ulens; out->counts = ucounts;
    out->ids = uids; out->nids = uniq_nids; out->n = n_uniq;
}

void sv_out_free_unique(sv_out_uniqinput_t *u) {
    for (int32_t i = 0; i < u->n; i++) { free(u->seqs[i]); free(u->ids[i]); }
    free(u->seqs); free(u->lens); free(u->counts); free(u->ids); free(u->nids);
    u->seqs = NULL; u->lens = NULL; u->counts = NULL; u->ids = NULL; u->nids = NULL; u->n = 0;
}

/* ================================================================ output */

typedef struct { int32_t label; int32_t *members; int32_t nmem; char *rep; } sv_out_cluster_t;

/* distinct reads are already sorted, so a smaller index is a smaller string */
static int int32_cmp(const void *pa, const void *pb) {
    int32_t a = *(const int32_t *)pa, b = *(const int32_t *)pb;
    return a < b ? -1 : (a > b ? 1 : 0);
}
/* representatives are distinct strings, so this is a total order */
static int sv_out_cluster_cmp(const void *pa, const void *pb) {
    const sv_out_cluster_t *a = (const sv_out_cluster_t *)pa, *b = (const sv_out_cluster_t *)pb;
    return strcmp(a->rep, b->rep);
}

void sv_out_write(FILE *out, const sv_out_uniqinput_t *u, const int32_t *labels,
                  const sv_out_rawinput_t *raw, const sv_out_opts_t *opts) {
    int32_t n = u->n;
    int32_t maxlab = -1;
    for (int32_t i = 0; i < n; i++) if (labels[i] > maxlab) maxlab = labels[i];

    if (opts->tidy) {
        /* rep[label] = lexicographically smallest member = smallest index */
        int32_t *rep = (int32_t *)sv_malloc((size_t)(maxlab + 1 > 0 ? maxlab + 1 : 1) * sizeof(int32_t));
        for (int32_t l = 0; l <= maxlab; l++) rep[l] = -1;
        for (int32_t i = 0; i < n; i++) if (rep[labels[i]] < 0) rep[labels[i]] = i;
        int32_t *line_to_uniq = (int32_t *)sv_malloc((size_t)(raw->n_lines > 0 ? raw->n_lines : 1) * sizeof(int32_t));
        for (int32_t i = 0; i < n; i++)
            for (int32_t k = 0; k < u->nids[i]; k++)
                line_to_uniq[u->ids[i][k] - 1] = i;
        for (int32_t li = 0; li < raw->n_lines; li++)
            fprintf(out, "%s\t%s\n", raw->seqs[li], u->seqs[rep[labels[line_to_uniq[li]]]]);
        free(line_to_uniq); free(rep);
        return;
    }

    int32_t nlab = maxlab + 1;
    int32_t *cnt = (int32_t *)sv_calloc((size_t)(nlab > 0 ? nlab : 1), sizeof(int32_t));
    for (int32_t i = 0; i < n; i++) cnt[labels[i]]++;

    sv_out_cluster_t *clusters = (sv_out_cluster_t *)sv_malloc((size_t)(nlab > 0 ? nlab : 1) * sizeof(sv_out_cluster_t));
    for (int32_t l = 0; l < nlab; l++) {
        clusters[l].label = l;
        clusters[l].members = (int32_t *)sv_malloc((size_t)(cnt[l] > 0 ? cnt[l] : 1) * sizeof(int32_t));
        clusters[l].nmem = 0;
        clusters[l].rep = NULL;
    }
    /* members are appended in increasing index, i.e. already in string order */
    for (int32_t i = 0; i < n; i++) {
        sv_out_cluster_t *c = &clusters[labels[i]];
        c->members[c->nmem++] = i;
    }
    /* every label in 0..maxlab is used (canonical partition), so rep is set */
    for (int32_t l = 0; l < nlab; l++) clusters[l].rep = clusters[l].nmem ? u->seqs[clusters[l].members[0]] : "";
    sv_par_sort(clusters, (size_t)nlab, sizeof(sv_out_cluster_t), sv_out_cluster_cmp);

    for (int32_t l = 0; l < nlab; l++) {
        sv_out_cluster_t *c = &clusters[l];
        if (c->nmem == 0) continue;
        int64_t total = 0;
        for (int32_t k = 0; k < c->nmem; k++) total += u->counts[c->members[k]];
        fprintf(out, "%s\t%lld", c->rep, (long long)total);

        if (opts->show_clusters) {
            fprintf(out, "\t%s", u->seqs[c->members[0]]);
            for (int32_t k = 1; k < c->nmem; k++) fprintf(out, ",%s", u->seqs[c->members[k]]);
        } else if (opts->show_seqid) {
            fprintf(out, "\t%s", c->rep);
        }

        if (opts->show_seqid) {
            /* all input line numbers of the cluster, ascending */
            int32_t total_ids = 0;
            for (int32_t k = 0; k < c->nmem; k++) total_ids += u->nids[c->members[k]];
            int32_t *id_list = (int32_t *)sv_malloc((size_t)(total_ids > 0 ? total_ids : 1) * sizeof(int32_t));
            int32_t p = 0;
            for (int32_t k = 0; k < c->nmem; k++) {
                int32_t uniq_idx = c->members[k];
                for (int32_t j = 0; j < u->nids[uniq_idx]; j++) id_list[p++] = u->ids[uniq_idx][j];
            }
            qsort(id_list, (size_t)total_ids, sizeof(int32_t), int32_cmp);
            fputc('\t', out);
            for (int32_t i = 0; i < total_ids; i++) fprintf(out, "%s%d", i ? "," : "", id_list[i]);
            free(id_list);
        }
        fputc('\n', out);
    }

    for (int32_t l = 0; l < nlab; l++) free(clusters[l].members);
    free(clusters); free(cnt);
}
