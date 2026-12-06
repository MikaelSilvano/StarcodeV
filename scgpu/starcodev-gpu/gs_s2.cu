/*
** gs_s2.cu -- S2 on the GPU: medoid pick and column-vote consensus for
** every core. Port of medoid_pick(), align_ops() and
** consensus_from_anchor() in starcodev.c; every tie rule is kept as is, so
** the consensus strings are byte-identical to the C build.
**
** Medoid (two kernels):
**   The host sorts each core's members by (sequence, index) and keeps the
**   first SV_M_MAX, exactly like medoid_pick(). k_medoid_pairs then gives
**   one thread to each pair inside such a subsample (all cores at once) and
**   adds the distance to both members' totals; k_medoid_pick takes, per core,
**   the first member reaching the minimum total.
**
** Consensus (one thread per core):
**   The alignment backtrace and the insertion table are inherently
**   sequential per core, and a core holds tens of reads, so a whole core per
**   thread is the natural grain: ~10^4 cores keep the GPU busy. Each thread
**   gets its own slice of a global scratch area for the DP matrix, the edit
**   script, the vote arrays and the insertion table. Cores are processed in
**   batches so the scratch area stays within SV_S2_SCRATCH_MB (default 1024).
**
** Large cores (one thread per member alignment):
**   A core with more than 128 members would keep one thread busy long after
**   the others are done, so those cores go to k_s2_align instead: one thread
**   per (core, member) alignment, votes added with integer atomicAdd. Both
**   kernels give the same consensus string; the split only evens out the
**   work. The environment variables SV_S2_MEMBER_MIN (the 128) and
**   SV_S2_KERNEL=thread|member override the split, which is handy for tests.
*/
#include "sv_gpu.cuh"
#include "gs_api.h"
#include "sv_alloc.h"

enum { OPK_EQ = 0, OPK_SUB = 1, OPK_DEL = 2, OPK_INS = 3 };

/* ============================================================== medoid */
SV_GLOBAL k_medoid_pairs(int64_t npairs, int32_t ncore, const int64_t *pc_off,
                         const int64_t *sub_off, const int32_t *sub_idx,
                         const char *chars, const int64_t *off, const int32_t *len,
                         unsigned long long *tot) {
    SV_FOR(p, npairs) {
        /* core c: the last one whose first pair index is <= p */
        int32_t lo = 0, hi = ncore - 1;
        while (lo < hi) {
            int32_t mid = (lo + hi + 1) / 2;
            if (pc_off[mid] <= p) lo = mid; else hi = mid - 1;
        }
        int32_t c = lo;
        int32_t nsub = (int32_t)(sub_off[c + 1] - sub_off[c]);
        int64_t rem = p - pc_off[c];
        int32_t x = 0;
        while (rem >= nsub - 1 - x) { rem -= nsub - 1 - x; x++; }
        int32_t y = x + 1 + (int32_t)rem;
        int32_t ridx_a = sub_idx[sub_off[c] + x], ridx_b = sub_idx[sub_off[c] + y];
        int32_t d = sv_dist(chars + off[ridx_a], len[ridx_a], chars + off[ridx_b], len[ridx_b]);
        sv_add64(&tot[sub_off[c] + x], (unsigned long long)d);
        sv_add64(&tot[sub_off[c] + y], (unsigned long long)d);
    }
}

SV_GLOBAL k_medoid_pick(int32_t ncore, const int64_t *sub_off, const int32_t *sub_idx,
                        const unsigned long long *tot, int32_t *anchor, int32_t *ntie_cores) {
    SV_FOR(c, ncore) {
        int64_t s = sub_off[c], e = sub_off[c + 1];
        unsigned long long best = tot[s];
        for (int64_t k = s + 1; k < e; k++) if (tot[k] < best) best = tot[k];
        int32_t ntie = 0;
        int64_t best_k = -1;
        for (int64_t k = s; k < e; k++) {
            if (tot[k] == best) {
                ntie++;
                if (best_k < 0) best_k = k;   /* list is sorted by (seq, idx) */
            }
        }
        anchor[c] = sub_idx[best_k];
        if (ntie > 1) sv_add32(ntie_cores, 1);
    }
}

/* ======================================================== scratch layout */
typedef struct {
    int64_t D, tag, pos, ch, sv, dv, ipos, itoff, itlen, icnt, txt, run, best, total;
    int32_t ins_cap, txt_cap;
} s2_layout_t;

SV_HD int64_t al8(int64_t x) { return (x + 7) & ~(int64_t)7; }

/* la = anchor length, lm = longest member, slen = sum of member lengths */
SV_HD void s2_layout(int32_t anchor_len, int32_t max_ops, int64_t seq_len, int32_t m, s2_layout_t *L) {
    int64_t o = 0;
    int64_t op_cap = (int64_t)anchor_len + max_ops + 2;
    L->ins_cap = (int32_t)(seq_len + 2 * (int64_t)m);
    L->txt_cap = (int32_t)(seq_len + 1);
    L->D = o;     o = al8(o + (int64_t)(anchor_len + 1) * (max_ops + 1) * 4);
    L->tag = o;   o = al8(o + op_cap);
    L->pos = o;   o = al8(o + op_cap * 4);
    L->ch = o;    o = al8(o + op_cap);
    L->sv = o;    o = al8(o + (int64_t)anchor_len * 16);
    L->dv = o;    o = al8(o + (int64_t)anchor_len * 4);
    L->ipos = o;  o = al8(o + (int64_t)L->ins_cap * 4);
    L->itoff = o; o = al8(o + (int64_t)L->ins_cap * 4);
    L->itlen = o; o = al8(o + (int64_t)L->ins_cap * 4);
    L->icnt = o;  o = al8(o + (int64_t)L->ins_cap * 4);
    L->txt = o;   o = al8(o + L->txt_cap);
    L->run = o;   o = al8(o + max_ops + 1);
    L->best = o;  o = al8(o + (int64_t)(anchor_len + 1) * 4);
    L->total = o;
}

/* ======================================================= align_ops port */
/* Full DP + backtrace; on equal costs the order is delete, then diagonal,
** then insert (see the long note above align_ops() in starcodev.c). The
** script is written backwards and flipped at the end. */
SV_DEV int32_t s2_align_ops(const char *a, int32_t la, const char *b, int32_t lb,
                            int32_t *D, int8_t *tag, int32_t *pos, char *ch) {
    const int64_t W = lb + 1;
    for (int32_t j = 0; j <= lb; j++) D[j] = j;
    for (int32_t i = 0; i <= la; i++) D[i * W] = i;
    for (int32_t i = 1; i <= la; i++) {
        char char_a = a[i - 1];
        int32_t *row = D + i * W, *prev = D + (i - 1) * W;
        for (int32_t j = 1; j <= lb; j++) {
            int32_t sub = prev[j - 1] + (char_a != b[j - 1] ? 1 : 0);
            int32_t del = prev[j] + 1;
            int32_t ins = row[j - 1] + 1;
            int32_t v = sub < del ? sub : del;
            if (ins < v) v = ins;
            row[j] = v;
        }
    }
    int32_t i = la, j = lb, k = 0;
    while (i > 0 || j > 0) {
        int32_t here = D[i * W + j];
        if (i > 0 && here == D[(i - 1) * W + j] + 1) {
            tag[k] = OPK_DEL; pos[k] = i - 1; ch[k] = 0;
            k++; i--;
        } else if (i > 0 && j > 0 && here == D[(i - 1) * W + (j - 1)] + (a[i - 1] != b[j - 1] ? 1 : 0)) {
            tag[k] = (a[i - 1] == b[j - 1]) ? OPK_EQ : OPK_SUB;
            pos[k] = i - 1; ch[k] = b[j - 1];
            k++; i--; j--;
        } else {
            tag[k] = OPK_INS; pos[k] = i; ch[k] = b[j - 1];
            k++; j--;
        }
    }
    for (int32_t x = 0, y = k - 1; x < y; x++, y--) {
        int8_t tt = tag[x]; tag[x] = tag[y]; tag[y] = tt;
        int32_t tp = pos[x]; pos[x] = pos[y]; pos[y] = tp;
        char tc = ch[x]; ch[x] = ch[y]; ch[y] = tc;
    }
    return k;
}

/* insertion table: (position, text) -> count, in first-seen order */
typedef struct {
    int32_t *pos, *toff, *tlen, *cnt;
    char    *txt;
    int32_t  n, cap, txt_used, txt_cap;
} s2_ins_t;

SV_DEV void s2_ins_vote(s2_ins_t *t, int32_t pos, const char *text, int32_t tlen) {
    for (int32_t x = 0; x < t->n; x++) {
        if (t->pos[x] != pos || t->tlen[x] != tlen) continue;
        const char *s = t->txt + t->toff[x];
        int32_t k = 0;
        while (k < tlen && s[k] == text[k]) k++;
        if (k == tlen) { t->cnt[x]++; return; }
    }
    if (t->n >= t->cap || t->txt_used + tlen > t->txt_cap) return;  /* cannot happen with the caps used */
    int32_t x = t->n++;
    t->pos[x] = pos;
    t->toff[x] = t->txt_used;
    t->tlen[x] = tlen;
    t->cnt[x] = 1;
    for (int32_t k = 0; k < tlen; k++) t->txt[t->txt_used + k] = text[k];
    t->txt_used += tlen;
}

/* -1 / 0 / +1 like strcmp, for two texts of the same length */
SV_DEV int s2_txtcmp(const char *a, const char *b, int32_t len) {
    for (int32_t k = 0; k < len; k++) {
        if (a[k] != b[k]) return (unsigned char)a[k] < (unsigned char)b[k] ? -1 : 1;
    }
    return 0;
}

SV_GLOBAL k_consensus(int32_t c0, int32_t c1,
                      const int64_t *mem_off, const int32_t *mem_idx, const int32_t *anchor,
                      const int32_t *lm_arr, const int64_t *slen_arr,
                      const char *chars, const int64_t *off, const int32_t *len,
                      uint8_t *scratch, const int64_t *scratch_off,
                      char *outbuf, const int64_t *out_off, const int32_t *out_cap,
                      int32_t *out_len, int32_t *tiecol, int32_t *err, int32_t mthr) {
    SV_FOR(t, c1 - c0) {
        int32_t c = c0 + (int32_t)t;
        int32_t m = (int32_t)(mem_off[c + 1] - mem_off[c]);
        if (m > mthr) continue;          /* large core: done by k_s2_align */
        const int32_t *mem = mem_idx + mem_off[c];
        const char *A = chars + off[anchor[c]];
        int32_t anchor_len = len[anchor[c]];
        s2_layout_t L;
        s2_layout(anchor_len, lm_arr[c], slen_arr[c], m, &L);
        uint8_t *thread_scratch = scratch + scratch_off[t];
        int32_t *D = (int32_t *)(thread_scratch + L.D);
        int8_t *tag = (int8_t *)(thread_scratch + L.tag);
        int32_t *pos = (int32_t *)(thread_scratch + L.pos);
        char *ch = (char *)(thread_scratch + L.ch);
        int32_t *sv = (int32_t *)(thread_scratch + L.sv);
        int32_t *dv = (int32_t *)(thread_scratch + L.dv);
        char *run = (char *)(thread_scratch + L.run);
        int32_t *best = (int32_t *)(thread_scratch + L.best);
        s2_ins_t ins;
        ins.pos = (int32_t *)(thread_scratch + L.ipos);
        ins.toff = (int32_t *)(thread_scratch + L.itoff);
        ins.tlen = (int32_t *)(thread_scratch + L.itlen);
        ins.cnt = (int32_t *)(thread_scratch + L.icnt);
        ins.txt = (char *)(thread_scratch + L.txt);
        ins.n = 0; ins.cap = L.ins_cap; ins.txt_used = 0; ins.txt_cap = L.txt_cap;

        for (int32_t p = 0; p < 4 * anchor_len; p++) sv[p] = 0;
        for (int32_t p = 0; p < anchor_len; p++) dv[p] = 0;

        for (int32_t k = 0; k < m; k++) {
            int32_t mem_id = mem[k];
            const char *mem_seq = chars + off[mem_id];
            int32_t mem_len = len[mem_id];
            int32_t nops = s2_align_ops(A, anchor_len, mem_seq, mem_len, D, tag, pos, ch);
            int32_t run_pos = -1, run_len = 0;
            for (int32_t oi = 0; oi < nops; oi++) {
                if (tag[oi] == OPK_INS) {
                    if (run_pos != pos[oi] && run_len > 0) {
                        s2_ins_vote(&ins, run_pos, run, run_len);
                        run_len = 0;
                    }
                    run_pos = pos[oi];
                    run[run_len++] = ch[oi];
                } else {
                    if (run_len > 0) {
                        s2_ins_vote(&ins, run_pos, run, run_len);
                        run_len = 0;
                    }
                    if (tag[oi] == OPK_EQ || tag[oi] == OPK_SUB) {
                        int bi = sv_base_code(ch[oi]);
                        if (bi >= 0) sv[pos[oi] * 4 + bi]++;
                    } else {
                        dv[pos[oi]]++;
                    }
                }
            }
            if (run_len > 0) s2_ins_vote(&ins, run_pos, run, run_len);
        }

        /* best insertion per position: strict majority, then (count, -len, text) */
        for (int32_t p = 0; p <= anchor_len; p++) best[p] = -1;
        for (int32_t x = 0; x < ins.n; x++) {
            if (2 * ins.cnt[x] <= m) continue;
            int32_t p = ins.pos[x];
            int32_t cur = best[p];
            if (cur < 0) { best[p] = x; continue; }
            int take = 0;
            if (ins.cnt[x] != ins.cnt[cur]) take = ins.cnt[x] > ins.cnt[cur];
            else if (ins.tlen[x] != ins.tlen[cur]) take = ins.tlen[x] < ins.tlen[cur];
            else take = s2_txtcmp(ins.txt + ins.toff[x], ins.txt + ins.toff[cur], ins.tlen[x]) < 0;
            if (take) best[p] = x;
        }

        char *out = outbuf + out_off[c];
        int32_t cap = out_cap[c], olen = 0, tie_col = 0, bad = 0;
        const char BASES[4] = {'A', 'C', 'G', 'T'};
        for (int32_t p = 0; p < anchor_len; p++) {
            if (best[p] >= 0) {
                int32_t x = best[p];
                if (olen + ins.tlen[x] > cap) { bad = 1; break; }
                for (int32_t k = 0; k < ins.tlen[x]; k++) out[olen++] = ins.txt[ins.toff[x] + k];
            }
            if (2 * dv[p] > m) continue;
            const int32_t *v = sv + p * 4;
            int32_t vsum = v[0] + v[1] + v[2] + v[3];
            if (olen + 1 > cap) { bad = 1; break; }
            if (vsum == 0) { out[olen++] = A[p]; continue; }
            int32_t mx = v[0], argmax = 0;
            for (int32_t b = 1; b < 4; b++) if (v[b] > mx) { mx = v[b]; argmax = b; }
            int32_t ntie = 0;
            for (int32_t b = 0; b < 4; b++) if (v[b] == mx) ntie++;
            if (ntie > 1) tie_col++;
            out[olen++] = BASES[argmax];
        }
        if (!bad && best[anchor_len] >= 0) {
            int32_t x = best[anchor_len];
            if (olen + ins.tlen[x] > cap) bad = 1;
            else for (int32_t k = 0; k < ins.tlen[x]; k++) out[olen++] = ins.txt[ins.toff[x] + k];
        }
        if (bad) sv_add32(err, 1);
        out_len[c] = olen;
        tiecol[c] = tie_col;
    }
}

/* ============================================= consensus, one thread per member */
/* Same DP and backtrace as s2_align_ops, with 16-bit cells (values stay below
** la + lb <= 1024). The scratch of all T threads is interleaved: element e of
** thread t lives at [e * S + t] with S = T, so the threads of a warp touch
** neighbouring addresses (coalesced) when they sit at the same cell. */
SV_DEV int32_t s2_align_ops16(const char *a, int32_t len_a, const char *b, int32_t len_b,
                              int16_t *D, int8_t *tag, int32_t *pos, char *ch, int64_t S) {
    const int64_t W = len_b + 1;
    for (int32_t j = 0; j <= len_b; j++) D[j * S] = (int16_t)j;
    for (int32_t i = 0; i <= len_a; i++) D[(i * W) * S] = (int16_t)i;
    for (int32_t i = 1; i <= len_a; i++) {
        char ca = a[i - 1];
        int16_t *row = D + (i * W) * S, *prev = D + ((i - 1) * W) * S;
        int32_t left = i;                       /* row[j-1] */
        for (int32_t j = 1; j <= len_b; j++) {
            int32_t sub = prev[(j - 1) * S] + (ca != b[j - 1] ? 1 : 0);
            int32_t del = prev[j * S] + 1;
            int32_t ins = left + 1;
            int32_t v = sub < del ? sub : del;
            if (ins < v) v = ins;
            row[j * S] = (int16_t)v;
            left = v;
        }
    }
    int32_t i = len_a, j = len_b, k = 0;
    while (i > 0 || j > 0) {
        int32_t here = D[(i * W + j) * S];
        if (i > 0 && here == D[((i - 1) * W + j) * S] + 1) {
            tag[k * S] = OPK_DEL; pos[k * S] = i - 1; ch[k * S] = 0;
            k++; i--;
        } else if (i > 0 && j > 0 && here == D[((i - 1) * W + (j - 1)) * S] + (a[i - 1] != b[j - 1] ? 1 : 0)) {
            tag[k * S] = (a[i - 1] == b[j - 1]) ? OPK_EQ : OPK_SUB;
            pos[k * S] = i - 1; ch[k * S] = b[j - 1];
            k++; i--; j--;
        } else {
            tag[k * S] = OPK_INS; pos[k * S] = i; ch[k * S] = b[j - 1];
            k++; j--;
        }
    }
    return k;     /* script is stored backwards; read it from k-1 down to 0 */
}

/* Every (core, member) pair is one work item. A slot t of the scratch area is
** owned by one thread, which walks the items t, t+T, t+2T, ... of the batch.
** Column votes go straight into the per-core vote arrays with integer
** atomicAdd; insertion runs are appended to a run list and counted on the
** host. Counts do not depend on the order in which members are processed,
** so the consensus is the same as in k_consensus. */
SV_GLOBAL k_s2_align(int64_t k0, int64_t k1, int64_t T,
                     const int32_t *item_core, const int32_t *mem_idx, const int32_t *anchor,
                     const char *chars, const int64_t *off, const int32_t *len,
                     int16_t *Dscr, int64_t dstride, int8_t *tagscr, int32_t *posscr, char *chscr,
                     int64_t ostride, char *runscr, int64_t rstride,
                     const int64_t *voff, int32_t *sv, int32_t *dv,
                     int32_t *r_core, int32_t *r_pos, int32_t *r_len, int64_t *r_toff, char *r_txt,
                     unsigned long long *r_n, unsigned long long *t_n) {
    (void)dstride; (void)ostride;
    SV_FOR(t, T) {
        int16_t *D = Dscr + t;
        int8_t *tag = tagscr + t;
        int32_t *pos = posscr + t;
        char *ch = chscr + t;
        char *run = runscr + t * rstride;
        for (int64_t k = k0 + t; k < k1; k += T) {
            int32_t c = item_core[k];
            int32_t r = mem_idx[k];
            const char *A = chars + off[anchor[c]];
            int32_t anchor_len = len[anchor[c]];
            int32_t nops = s2_align_ops16(A, anchor_len, chars + off[r], len[r], D, tag, pos, ch, T);
            int32_t *sub_counts = sv + voff[c] * 4, *del_counts = dv + voff[c];
            int32_t run_pos = -1, run_len = 0;
            for (int32_t op_idx = 0; op_idx <= nops; op_idx++) {
                int64_t e = (int64_t)(nops - 1 - op_idx) * T;     /* forward order */
                int is_ins = op_idx < nops && tag[e] == OPK_INS;
                if (run_len > 0 && (op_idx == nops || !is_ins || run_pos != pos[e])) {
                    unsigned long long slot = sv_add64(r_n, 1ULL);
                    unsigned long long to = sv_add64(t_n, (unsigned long long)run_len);
                    r_core[slot] = c; r_pos[slot] = run_pos; r_len[slot] = run_len; r_toff[slot] = (int64_t)to;
                    for (int32_t ins_i = 0; ins_i < run_len; ins_i++) r_txt[to + ins_i] = run[ins_i];
                    run_len = 0;
                }
                if (op_idx == nops) break;
                if (is_ins) {
                    run_pos = pos[e];
                    run[run_len++] = ch[e];
                } else if (tag[e] == OPK_EQ || tag[e] == OPK_SUB) {
                    int bi = sv_base_code(ch[e]);
                    if (bi >= 0) sv_add32(&sub_counts[pos[e] * 4 + bi], 1);
                } else {
                    sv_add32(&del_counts[pos[e]], 1);
                }
            }
        }
    }
}

/* ================================================================== host */
static const char *const *g_sort_seqs;
static int cmp_seq_idx(const void *pa, const void *pb) {
    int32_t ia = *(const int32_t *)pa, ib = *(const int32_t *)pb;
    int c = strcmp(g_sort_seqs[ia], g_sort_seqs[ib]);
    if (c != 0) return c;
    return ia < ib ? -1 : (ia > ib ? 1 : 0);
}


/* Consensus with one thread per (core, member) alignment; see k_s2_align. */
typedef struct { const char *txt; const int64_t *toff; const int32_t *core, *pos, *len; } s2_runs_view_t;
static s2_runs_view_t g_rv;
static int cmp_run(const void *pa, const void *pb) {
    int64_t a = *(const int64_t *)pa, b = *(const int64_t *)pb;
    if (g_rv.core[a] != g_rv.core[b]) return g_rv.core[a] < g_rv.core[b] ? -1 : 1;
    if (g_rv.pos[a] != g_rv.pos[b]) return g_rv.pos[a] < g_rv.pos[b] ? -1 : 1;
    if (g_rv.len[a] != g_rv.len[b]) return g_rv.len[a] < g_rv.len[b] ? -1 : 1;
    int c = memcmp(g_rv.txt + g_rv.toff[a], g_rv.txt + g_rv.toff[b], (size_t)g_rv.len[a]);
    if (c) return c < 0 ? -1 : 1;
    return a < b ? -1 : (a > b ? 1 : 0);
}

static const int64_t *g_core_off;
static int cmp_core_size_desc(const void *pa, const void *pb) {
    int32_t a = *(const int32_t *)pa, b = *(const int32_t *)pb;
    int64_t size_a = g_core_off[a + 1] - g_core_off[a], size_b = g_core_off[b + 1] - g_core_off[b];
    if (size_a != size_b) return size_a > size_b ? -1 : 1;
    return a < b ? -1 : (a > b ? 1 : 0);
}
static void s2_consensus_members(int32_t nc, const int64_t *mem_off, const int32_t *mem_idx,
                                 const int32_t *anchors, const char *const *seqs, const int32_t *lens,
                                 const sv_dstrings_t *dstr_tbl, const int32_t *d_anchor, const int32_t *d_mem,
                                 const int32_t *o_cap, int64_t budget, int32_t mthr, sv_s2_result_t *out) {
    (void)d_mem;
    /* work items: the members of the cores larger than mthr, in core order */
    int64_t nitem = 0;
    for (int32_t c = 0; c < nc; c++) if (mem_off[c + 1] - mem_off[c] > mthr) nitem += mem_off[c + 1] - mem_off[c];
    if (nitem == 0) return;
    int32_t lamax = 1, lmmax = 1;
    int64_t *voff = (int64_t *)sv_malloc(((size_t)nc + 1) * sizeof(int64_t));
    int32_t *item_core = (int32_t *)sv_malloc((size_t)nitem * sizeof(int32_t));
    int32_t *item_mem = (int32_t *)sv_malloc((size_t)nitem * sizeof(int32_t));
    int64_t voff_total = 0, ni = 0, max_core_members = 0;
    for (int32_t c = 0; c < nc; c++) {
        voff[c] = voff_total;
        int64_t m = mem_off[c + 1] - mem_off[c];
        if (m <= mthr) continue;
        int32_t la = lens[anchors[c]];
        if (la > lamax) lamax = la;
        voff_total += la;
        if (m > max_core_members) max_core_members = m;
        for (int64_t k = mem_off[c]; k < mem_off[c + 1]; k++)
            if (lens[mem_idx[k]] > lmmax) lmmax = lens[mem_idx[k]];
    }
    voff[nc] = voff_total;
    /* round-robin over the large cores (member r of every core, then r+1, ...)
    ** so that threads running at the same time vote into different cores */
    {
        int32_t n_big_cores = 0;
        int32_t *big = (int32_t *)sv_malloc((size_t)nc * sizeof(int32_t));
        for (int32_t c = 0; c < nc; c++) if (mem_off[c + 1] - mem_off[c] > mthr) big[n_big_cores++] = c;
        g_core_off = mem_off;
        qsort(big, (size_t)n_big_cores, sizeof(int32_t), cmp_core_size_desc);
        int32_t live = n_big_cores;
        for (int64_t r = 0; r < max_core_members && live > 0; r++) {
            while (live > 0 && mem_off[big[live - 1] + 1] - mem_off[big[live - 1]] <= r) live--;
            for (int32_t q = 0; q < live; q++) {
                int32_t c = big[q];
                item_core[ni] = c; item_mem[ni] = mem_idx[mem_off[c] + r]; ni++;
            }
        }
        free(big);
    }
    int64_t dstride = (int64_t)(lamax + 1) * (lmmax + 1);
    int64_t ostride = (int64_t)lamax + lmmax + 2;
    int64_t rstride = (int64_t)lmmax + 1;
    int64_t slot_bytes = dstride * 2 + ostride * 6 + rstride + 64;     /* per thread */
    int64_t T = budget / slot_bytes;
    if (T > 65536) T = 65536;
    if (T < 1) T = 1;
    if (T > nitem) T = nitem > 0 ? nitem : 1;
    int16_t *d_D = sv_dalloc<int16_t>((size_t)(T * dstride));
    int8_t *d_tag = sv_dalloc<int8_t>((size_t)(T * ostride));
    int32_t *d_pos = sv_dalloc<int32_t>((size_t)(T * ostride));
    char *d_ch = sv_dalloc<char>((size_t)(T * ostride));
    char *d_run = sv_dalloc<char>((size_t)(T * rstride));
    int64_t *d_voff = sv_dupload(voff, (size_t)nc + 1);
    int32_t *d_item = sv_dupload(item_core, (size_t)nitem);
    int32_t *d_imem = sv_dupload(item_mem, (size_t)nitem);
    int32_t *d_sv = sv_dalloc<int32_t>((size_t)(4 * voff_total > 0 ? 4 * voff_total : 1));
    int32_t *d_dv = sv_dalloc<int32_t>((size_t)(voff_total > 0 ? voff_total : 1));

    /* batches bounded by the summed member length (an upper bound on both
    ** the number of insertion runs and their total text) */
    const int64_t BCH = (int64_t)32 << 20;
    int64_t rcap = 0;
    { int64_t k = 0; while (k < nitem) { int64_t s = 0, k1 = k; while (k1 < nitem && (k1 == k || s + lens[item_mem[k1]] <= BCH)) { s += lens[item_mem[k1]]; k1++; } if (s > rcap) rcap = s; k = k1; } }
    if (rcap < 1) rcap = 1;
    int32_t *d_rc = sv_dalloc<int32_t>((size_t)rcap), *d_run_pos = sv_dalloc<int32_t>((size_t)rcap), *d_run_len = sv_dalloc<int32_t>((size_t)rcap);
    int64_t *d_run_toff = sv_dalloc<int64_t>((size_t)rcap);
    char *d_run_txt = sv_dalloc<char>((size_t)rcap);
    unsigned long long *d_run_cnt = sv_dalloc<unsigned long long>(1), *d_run_txt_cnt = sv_dalloc<unsigned long long>(1);

    int64_t run_rec_cap = 1 << 20, run_rec_n = 0, run_txt_cap = 1 << 22, run_txt_n = 0;
    int32_t *run_core_h = (int32_t *)sv_malloc((size_t)run_rec_cap * 4), *run_pos_h = (int32_t *)sv_malloc((size_t)run_rec_cap * 4), *run_len_h = (int32_t *)sv_malloc((size_t)run_rec_cap * 4);
    int64_t *run_toff_h = (int64_t *)sv_malloc((size_t)run_rec_cap * 8);
    char *run_txt_h = (char *)sv_malloc((size_t)run_txt_cap);
    int64_t k0 = 0;
    while (k0 < nitem) {
        int64_t s = 0, k1 = k0;
        while (k1 < nitem && (k1 == k0 || s + lens[item_mem[k1]] <= BCH)) { s += lens[item_mem[k1]]; k1++; }
        sv_dzero(d_run_cnt, sizeof(unsigned long long)); sv_dzero(d_run_txt_cnt, sizeof(unsigned long long));
        int64_t TT = T < (k1 - k0) ? T : (k1 - k0);
        SV_LAUNCH(TT, k_s2_align, k0, k1, TT, d_item, d_imem, d_anchor, dstr_tbl->chars, dstr_tbl->off, dstr_tbl->len,
                  d_D, dstride, d_tag, d_pos, d_ch, ostride, d_run, rstride, d_voff, d_sv, d_dv,
                  d_rc, d_run_pos, d_run_len, d_run_toff, d_run_txt, d_run_cnt, d_run_txt_cnt);
        SV_SYNC();
        unsigned long long run_cnt_h = 0, run_txt_cnt_h = 0;
        sv_d2h(&run_cnt_h, d_run_cnt, sizeof run_cnt_h); sv_d2h(&run_txt_cnt_h, d_run_txt_cnt, sizeof run_txt_cnt_h);
        if (run_cnt_h > 0) {
            while (run_rec_n + (int64_t)run_cnt_h > run_rec_cap) {
                run_rec_cap *= 2;
                run_core_h = (int32_t *)sv_realloc(run_core_h, (size_t)run_rec_cap * 4); run_pos_h = (int32_t *)sv_realloc(run_pos_h, (size_t)run_rec_cap * 4);
                run_len_h = (int32_t *)sv_realloc(run_len_h, (size_t)run_rec_cap * 4); run_toff_h = (int64_t *)sv_realloc(run_toff_h, (size_t)run_rec_cap * 8);
            }
            while (run_txt_n + (int64_t)run_txt_cnt_h > run_txt_cap) { run_txt_cap *= 2; run_txt_h = (char *)sv_realloc(run_txt_h, (size_t)run_txt_cap); }
            sv_d2h(run_core_h + run_rec_n, d_rc, (size_t)run_cnt_h * 4); sv_d2h(run_pos_h + run_rec_n, d_run_pos, (size_t)run_cnt_h * 4);
            sv_d2h(run_len_h + run_rec_n, d_run_len, (size_t)run_cnt_h * 4); sv_d2h(run_toff_h + run_rec_n, d_run_toff, (size_t)run_cnt_h * 8);
            sv_d2h(run_txt_h + run_txt_n, d_run_txt, (size_t)run_txt_cnt_h);
            for (int64_t q = run_rec_n; q < run_rec_n + (int64_t)run_cnt_h; q++) run_toff_h[q] += run_txt_n;
            run_rec_n += (int64_t)run_cnt_h; run_txt_n += (int64_t)run_txt_cnt_h;
        }
        k0 = k1;
    }
    int32_t *sv_votes_h = (int32_t *)sv_malloc((size_t)(4 * voff_total > 0 ? 4 * voff_total : 1) * 4);
    int32_t *dv_votes_h = (int32_t *)sv_malloc((size_t)(voff_total > 0 ? voff_total : 1) * 4);
    sv_d2h(sv_votes_h, d_sv, (size_t)(4 * voff_total) * 4); sv_d2h(dv_votes_h, d_dv, (size_t)voff_total * 4);
    sv_dfree(d_D); sv_dfree(d_tag); sv_dfree(d_pos); sv_dfree(d_ch); sv_dfree(d_run); sv_dfree(d_voff); sv_dfree(d_item); sv_dfree(d_imem);
    sv_dfree(d_sv); sv_dfree(d_dv); sv_dfree(d_rc); sv_dfree(d_run_pos); sv_dfree(d_run_len); sv_dfree(d_run_toff); sv_dfree(d_run_txt);
    sv_dfree(d_run_cnt); sv_dfree(d_run_txt_cnt);

    /* insertion runs: group equal (core, pos, text), keep a strict majority */
    int64_t *run_order = (int64_t *)sv_malloc((size_t)(run_rec_n > 0 ? run_rec_n : 1) * 8);
    for (int64_t q = 0; q < run_rec_n; q++) run_order[q] = q;
    g_rv.txt = run_txt_h; g_rv.toff = run_toff_h; g_rv.core = run_core_h; g_rv.pos = run_pos_h; g_rv.len = run_len_h;
    qsort(run_order, (size_t)run_rec_n, sizeof(int64_t), cmp_run);
    /* best[(core, p)] as (run index, count); stored sparsely per core */
    int64_t *best_run_idx = (int64_t *)sv_malloc((size_t)(voff_total + nc + 1) * 8);
    int32_t *best_run_cnt = (int32_t *)sv_malloc((size_t)(voff_total + nc + 1) * 4);
    for (int64_t q = 0; q < voff_total + nc + 1; q++) { best_run_idx[q] = -1; best_run_cnt[q] = 0; }
    for (int64_t q = 0; q < run_rec_n;) {
        int64_t q1 = q + 1;
        while (q1 < run_rec_n && run_core_h[run_order[q1]] == run_core_h[run_order[q]] && run_pos_h[run_order[q1]] == run_pos_h[run_order[q]] &&
               run_len_h[run_order[q1]] == run_len_h[run_order[q]] &&
               memcmp(run_txt_h + run_toff_h[run_order[q1]], run_txt_h + run_toff_h[run_order[q]], (size_t)run_len_h[run_order[q]]) == 0) q1++;
        int32_t c = run_core_h[run_order[q]], p = run_pos_h[run_order[q]], cnt = (int32_t)(q1 - q);
        int32_t m = (int32_t)(mem_off[c + 1] - mem_off[c]);
        if (2 * cnt > m) {
            int64_t slot = voff[c] + c + p;     /* positions 0..la of core c */
            int64_t cur = best_run_idx[slot], x = run_order[q];
            int take = cur < 0;
            if (!take) {
                if (cnt != best_run_cnt[slot]) take = cnt > best_run_cnt[slot];
                else if (run_len_h[x] != run_len_h[cur]) take = run_len_h[x] < run_len_h[cur];
                else take = memcmp(run_txt_h + run_toff_h[x], run_txt_h + run_toff_h[cur], (size_t)run_len_h[x]) < 0;
            }
            if (take) { best_run_idx[slot] = x; best_run_cnt[slot] = cnt; }
        }
        q = q1;
    }
    /* final assembly, as at the end of k_consensus */
    const char BASES[4] = {'A', 'C', 'G', 'T'};
    int32_t overflow_cnt = 0;
    for (int32_t c = 0; c < nc; c++) {
        if (mem_off[c + 1] - mem_off[c] <= mthr) continue;
        const char *A = seqs[anchors[c]];
        int32_t la = lens[anchors[c]], m = (int32_t)(mem_off[c + 1] - mem_off[c]);
        int32_t cap = o_cap[c], olen = 0, tie_col = 0, bad = 0;
        char *o = (char *)sv_malloc((size_t)cap + 1);
        const int32_t *core_sv = sv_votes_h + voff[c] * 4, *core_dv = dv_votes_h + voff[c];
        const int64_t *core_best_runs = best_run_idx + voff[c] + c;
        for (int32_t p = 0; p < la; p++) {
            if (core_best_runs[p] >= 0) {
                int64_t x = core_best_runs[p];
                if (olen + run_len_h[x] > cap) { bad = 1; break; }
                memcpy(o + olen, run_txt_h + run_toff_h[x], (size_t)run_len_h[x]); olen += run_len_h[x];
            }
            if (2 * core_dv[p] > m) continue;
            const int32_t *v = core_sv + p * 4;
            int32_t vsum = v[0] + v[1] + v[2] + v[3];
            if (olen + 1 > cap) { bad = 1; break; }
            if (vsum == 0) { o[olen++] = A[p]; continue; }
            int32_t mx = v[0], argmax = 0;
            for (int32_t b = 1; b < 4; b++) if (v[b] > mx) { mx = v[b]; argmax = b; }
            int32_t ntie = 0;
            for (int32_t b = 0; b < 4; b++) if (v[b] == mx) ntie++;
            if (ntie > 1) tie_col++;
            o[olen++] = BASES[argmax];
        }
        if (!bad && core_best_runs[la] >= 0) {
            int64_t x = core_best_runs[la];
            if (olen + run_len_h[x] > cap) bad = 1;
            else { memcpy(o + olen, run_txt_h + run_toff_h[x], (size_t)run_len_h[x]); olen += run_len_h[x]; }
        }
        if (bad) overflow_cnt++;
        o[olen] = 0;
        out->cons[c] = o;
        if (tie_col > 0) out->tie_column++;
    }
    if (overflow_cnt) { fprintf(stderr, "starcodev-gpu: S2 consensus buffer overflow in %d cores\n", overflow_cnt); exit(1); }
    free(run_order); free(best_run_idx); free(best_run_cnt); free(sv_votes_h); free(dv_votes_h);
    free(run_core_h); free(run_pos_h); free(run_len_h); free(run_toff_h); free(run_txt_h);
    free(voff); free(item_core); free(item_mem);
}

extern "C" void gs_s2_consensus(const sv_core_list_t *cores, const char *const *seqs,
                                const int32_t *lens, sv_s2_result_t *out) {
    int32_t nc = cores->count;
    memset(out, 0, sizeof(*out));
    out->cons = (char **)sv_malloc((size_t)(nc > 0 ? nc : 1) * sizeof(char *));
    out->sizes = (int32_t *)sv_malloc((size_t)(nc > 0 ? nc : 1) * sizeof(int32_t));
    out->anchors = (int32_t *)sv_malloc((size_t)(nc > 0 ? nc : 1) * sizeof(int32_t));
    out->count = nc;
    if (nc == 0) return;

    /* members in their original order (consensus), and the sorted subsample (medoid) */
    int64_t *mem_off = (int64_t *)sv_malloc(((size_t)nc + 1) * sizeof(int64_t));
    int64_t *sub_off = (int64_t *)sv_malloc(((size_t)nc + 1) * sizeof(int64_t));
    int64_t *pc_off = (int64_t *)sv_malloc(((size_t)nc + 1) * sizeof(int64_t));
    int64_t nmem_tot = 0, nsub_tot = 0, npair = 0;
    for (int32_t c = 0; c < nc; c++) {
        int32_t m = cores->sizes[c];
        int32_t ns = m > SV_M_MAX ? SV_M_MAX : m;
        mem_off[c] = nmem_tot; sub_off[c] = nsub_tot; pc_off[c] = npair;
        nmem_tot += m; nsub_tot += ns; npair += (int64_t)ns * (ns - 1) / 2;
        out->sizes[c] = m;
    }
    mem_off[nc] = nmem_tot; sub_off[nc] = nsub_tot; pc_off[nc] = npair;
    int32_t *mem_idx = (int32_t *)sv_malloc((size_t)nmem_tot * sizeof(int32_t));
    int32_t *sub_idx = (int32_t *)sv_malloc((size_t)nsub_tot * sizeof(int32_t));
    int32_t *tmp = (int32_t *)sv_malloc((size_t)nmem_tot * sizeof(int32_t));
    g_sort_seqs = seqs;
    for (int32_t c = 0; c < nc; c++) {
        int32_t m = cores->sizes[c];
        memcpy(mem_idx + mem_off[c], cores->members[c], (size_t)m * sizeof(int32_t));
        memcpy(tmp, cores->members[c], (size_t)m * sizeof(int32_t));
        qsort(tmp, (size_t)m, sizeof(int32_t), cmp_seq_idx);
        memcpy(sub_idx + sub_off[c], tmp, (size_t)(sub_off[c + 1] - sub_off[c]) * sizeof(int32_t));
    }
    free(tmp);

    /* all reads on the device (cores only reference distinct reads) */
    int32_t n = 0;
    for (int64_t k = 0; k < nmem_tot; k++) if (mem_idx[k] + 1 > n) n = mem_idx[k] + 1;
    sv_dstrings_t ds;
    sv_dstrings_upload(seqs, lens, n, &ds);

    /* ---- medoid */
    int64_t *d_pc = sv_dupload(pc_off, (size_t)nc + 1);
    int64_t *d_sub_off = sv_dupload(sub_off, (size_t)nc + 1);
    int32_t *d_sub_idx = sv_dupload(sub_idx, (size_t)nsub_tot);
    unsigned long long *d_pair_sum = sv_dalloc<unsigned long long>((size_t)nsub_tot);
    int32_t *d_anchor = sv_dalloc<int32_t>((size_t)nc);
    int32_t *d_ntie = sv_dalloc<int32_t>(1);
    SV_LAUNCH(npair, k_medoid_pairs, npair, nc, d_pc, d_sub_off, d_sub_idx, ds.chars, ds.off, ds.len, d_pair_sum);
    SV_SYNC();
    SV_LAUNCH(nc, k_medoid_pick, nc, d_sub_off, d_sub_idx, d_pair_sum, d_anchor, d_ntie);
    SV_SYNC();
    sv_d2h(out->anchors, d_anchor, (size_t)nc * sizeof(int32_t));
    sv_d2h(&out->tie_medoid, d_ntie, sizeof(int32_t));
    sv_dfree(d_pc); sv_dfree(d_sub_off); sv_dfree(d_sub_idx); sv_dfree(d_pair_sum); sv_dfree(d_ntie);

    /* ---- consensus: per-core sizes, then batches that fit the scratch budget */
    int32_t *max_mem_len = (int32_t *)sv_malloc((size_t)nc * sizeof(int32_t));
    int64_t *sum_mem_len = (int64_t *)sv_malloc((size_t)nc * sizeof(int64_t));
    int64_t *core_scratch_bytes = (int64_t *)sv_malloc((size_t)nc * sizeof(int64_t));
    int64_t *o_off = (int64_t *)sv_malloc((size_t)nc * sizeof(int64_t));
    int32_t *o_cap = (int32_t *)sv_malloc((size_t)nc * sizeof(int32_t));
    int64_t out_buf_size = 0;
    for (int32_t c = 0; c < nc; c++) {
        int32_t mx = 0; int64_t s = 0;
        for (int64_t k = mem_off[c]; k < mem_off[c + 1]; k++) {
            int32_t l = lens[mem_idx[k]];
            if (l > mx) mx = l;
            s += l;
        }
        max_mem_len[c] = mx; sum_mem_len[c] = s;
        int32_t anchor_len = lens[out->anchors[c]];
        s2_layout_t L;
        s2_layout(anchor_len, mx, s, (int32_t)(mem_off[c + 1] - mem_off[c]), &L);
        core_scratch_bytes[c] = L.total;
        /* accepted insertions need a strict majority, so together they add
        ** fewer than 2*max_mem_len bases to the anchor length */
        o_cap[c] = anchor_len + 2 * mx + 16;
        o_off[c] = out_buf_size;
        out_buf_size += o_cap[c];
    }
    const char *env_scratch_mb = getenv("SV_S2_SCRATCH_MB");
    int64_t budget = (int64_t)(env_scratch_mb && atoi(env_scratch_mb) > 0 ? atoi(env_scratch_mb) : 1024) << 20;

    int64_t *d_mem_off = sv_dupload(mem_off, (size_t)nc + 1);
    int32_t *d_mem_idx = sv_dupload(mem_idx, (size_t)nmem_tot);
    int32_t *d_max_mem_len = sv_dupload(max_mem_len, (size_t)nc);
    int64_t *d_sum_mem_len = sv_dupload(sum_mem_len, (size_t)nc);
    int64_t *d_out_off = sv_dupload(o_off, (size_t)nc);
    int32_t *d_out_cap = sv_dupload(o_cap, (size_t)nc);
    char *d_out = sv_dalloc<char>((size_t)out_buf_size);
    int32_t *d_out_len = sv_dalloc<int32_t>((size_t)nc);
    int32_t *d_tie_col = sv_dalloc<int32_t>((size_t)nc);
    int32_t *d_err = sv_dalloc<int32_t>(1);

    /* cores up to member_thresh members: one thread per core (k_consensus); larger
    ** cores: one thread per member alignment (k_s2_align). Both give the same
    ** consensus, the split only balances the work. */
    int32_t member_thresh = 128;
    { const char *env_kernel_mode = getenv("SV_S2_KERNEL"), *env_member_min = getenv("SV_S2_MEMBER_MIN");
      if (env_member_min && atoi(env_member_min) >= 0) member_thresh = atoi(env_member_min);
      if (env_kernel_mode && strcmp(env_kernel_mode, "thread") == 0) member_thresh = 0x7fffffff;
      if (env_kernel_mode && strcmp(env_kernel_mode, "member") == 0) member_thresh = 0; }
    for (int32_t c = 0; c < nc; c++) if (mem_off[c + 1] - mem_off[c] > member_thresh) core_scratch_bytes[c] = 0;
    s2_consensus_members(nc, mem_off, mem_idx, out->anchors, seqs, lens, &ds, d_anchor, d_mem_idx,
                         o_cap, budget, member_thresh, out);
    int64_t *batch_scratch_off = (int64_t *)sv_malloc((size_t)nc * sizeof(int64_t));
    int32_t batch_start = 0;
    while (batch_start < nc) {
        int64_t used = 0;
        int32_t batch_end = batch_start;
        while (batch_end < nc && (batch_end == batch_start || used + core_scratch_bytes[batch_end] <= budget)) {
            batch_scratch_off[batch_end - batch_start] = used;
            used += core_scratch_bytes[batch_end];
            batch_end++;
        }
        uint8_t *d_scratch = sv_dalloc<uint8_t>((size_t)used);
        int64_t *d_scratch_off = sv_dupload(batch_scratch_off, (size_t)(batch_end - batch_start));
        SV_LAUNCH(batch_end - batch_start, k_consensus, batch_start, batch_end, d_mem_off, d_mem_idx, d_anchor, d_max_mem_len, d_sum_mem_len,
                  ds.chars, ds.off, ds.len, d_scratch, d_scratch_off, d_out, d_out_off, d_out_cap,
                  d_out_len, d_tie_col, d_err, member_thresh);
        SV_SYNC();
        sv_dfree(d_scratch_off); sv_dfree(d_scratch);
        batch_start = batch_end;
    }

    int32_t herr = 0;
    sv_d2h(&herr, d_err, sizeof herr);
    if (herr) { fprintf(stderr, "starcodev-gpu: S2 consensus buffer overflow in %d cores\n", herr); exit(1); }
    char *hout = (char *)sv_malloc((size_t)out_buf_size);
    int32_t *holen = (int32_t *)sv_malloc((size_t)nc * sizeof(int32_t));
    int32_t *htie = (int32_t *)sv_malloc((size_t)nc * sizeof(int32_t));
    sv_d2h(hout, d_out, (size_t)out_buf_size);
    sv_d2h(holen, d_out_len, (size_t)nc * sizeof(int32_t));
    sv_d2h(htie, d_tie_col, (size_t)nc * sizeof(int32_t));
    for (int32_t c = 0; c < nc; c++) {
        if (mem_off[c + 1] - mem_off[c] > member_thresh) continue;
        char *s = (char *)sv_malloc((size_t)holen[c] + 1);
        memcpy(s, hout + o_off[c], (size_t)holen[c]);
        s[holen[c]] = 0;
        out->cons[c] = s;
        if (htie[c] > 0) out->tie_column++;
    }

    free(hout); free(holen); free(htie); free(batch_scratch_off);
    free(max_mem_len); free(sum_mem_len); free(core_scratch_bytes); free(o_off); free(o_cap);
    sv_dfree(d_mem_off); sv_dfree(d_mem_idx); sv_dfree(d_max_mem_len); sv_dfree(d_sum_mem_len); sv_dfree(d_out_off);
    sv_dfree(d_out_cap); sv_dfree(d_out); sv_dfree(d_out_len); sv_dfree(d_tie_col); sv_dfree(d_err);
    sv_dfree(d_anchor);
    sv_dstrings_free(&ds);
    free(mem_off); free(sub_off); free(pc_off); free(mem_idx); free(sub_idx);
}
