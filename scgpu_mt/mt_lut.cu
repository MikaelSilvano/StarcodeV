/* ============================================================================
 *  mt_lut.cu -- per-trie k-mer index and task generation (query, trie)
 *
 *  CPU equivalent: new_lookup(), lut_insert(), lut_search() in starcode.c.
 *
 *  Starcode gives each trie a lookup table. Every string in the trie
 *  inserts tau+1 k-mers at fixed positions (counted from the end of the
 *  padded string). A query tests k-mers at the same positions with an
 *  offset of +-(kmers-1-i) for table i. If none of the query's k-mers are
 *  in the table, the query is guaranteed to have no match within distance
 *  <= tau in that trie (pigeonhole principle), so the trie search is
 *  skipped.
 *
 *  On the GPU, T bitmap lookup tables (size 4^k bits per table per trie)
 *  are too big. Instead we use one REVERSE INDEX for all tries:
 *
 *      key   = (table, kmer, trie)        sorted ascending, unique
 *      value = smallest seqid owning that k-mer in that trie
 *
 *  One query probe (table i, kmer x) returns the list of tries that
 *  contain x. The smallest seqid is used for the query's own trie:
 *  in Starcode that trie is built incrementally, so when query q is
 *  tested, its table only contains strings before q. The condition
 *  msid < q reproduces that exactly.
 *
 *  Parallel mapping:
 *    kl_emit_keys : 1 thread / (string, table)       -> index keys
 *    kl_build_dir : 1 thread / directory slot         -> fast lookup
 *    kl_count     : 1 thread / query                  -> task count
 *    kl_fill      : 1 thread / query                  -> task list
 *    kl_lcp/head/runs : 1 thread / task                -> start of each run
 * ========================================================================== */
#include "scmt.cuh"

/* --------------------------------------------------------------------------
 *  Table geometry, equivalent to new_lookup(medianlen, height, tau).
 * ------------------------------------------------------------------------ */
LutGeom lut_geometry(int32_t medianlen, int32_t height, int32_t tau)
{
  LutGeom g;
  memset(&g, 0, sizeof g);
  g.slen  = height;
  g.kmers = tau + 1;
  int32_t k   = medianlen / (tau + 1);
  int32_t rem = tau - medianlen % (tau + 1);
  for (int32_t i = 0; i < tau + 1; ++i) {
    if (k > MAX_K_FOR_LOOKUP) g.klen[i] = MAX_K_FOR_LOOKUP;
    else                      g.klen[i] = k - (rem-- > 0);
    if (g.klen[i] < 1) g.klen[i] = 1;
  }
  int32_t off = height;
  for (int32_t i = g.kmers - 1; i >= 0; --i) { off -= g.klen[i]; g.koff[i] = off; }
  int64_t acc = 0;
  for (int32_t i = 0; i < g.kmers; ++i) {
    g.dir_bits[i]  = sc_min(2 * g.klen[i], 20);
    g.dir_start[i] = acc;
    acc += ((int64_t)1 << g.dir_bits[i]) + 1;
  }
  g.dir_start[g.kmers] = acc;
  return g;
}

/* --------------------------------------------------------------------------
 *  kmer_id -- equivalent to seq2id() in the translate code.
 *  Code: 0 = non-DNA, 1 = A, 2 = C, 3 = G, 4 = T, 5 = PAD.
 *  As in the original, padding counts as 'A' and a non-DNA character
 *  makes that k-mer get skipped (value -1).
 * ------------------------------------------------------------------------ */
SC_DEV static inline int32_t kmer_id(const int8_t *s, int32_t klen)
{
  int32_t id = 0;
  for (int32_t i = 0; i < klen; ++i) {
    int32_t v;
    switch (s[i]) {
      case 1: case PAD: v = 0; break;
      case 2:           v = 1; break;
      case 3:           v = 2; break;
      case 4:           v = 3; break;
      default:          return -1;
    }
    id = (id << 2) | v;
  }
  return id;
}

/* --------------------------------------------------------------------------
 *  kl_emit_keys -- each string contributes one k-mer per table
 *  (equivalent to lut_insert). K-mers with a non-DNA character get the
 *  sentinel key UINT64_MAX and are dropped after sorting.
 * ------------------------------------------------------------------------ */
SC_KERNEL kl_emit_keys(const int8_t *code, int32_t n, int32_t h, LutGeom g,
                       int32_t T, uint64_t *key, int32_t *val)
{
  const int64_t tot = (int64_t)n * g.kmers;
  for (int64_t e = SC_TID(); e < tot; e += SC_NTHREAD()) {
    const int32_t s = (int32_t)(e / g.kmers);
    const int32_t i = (int32_t)(e % g.kmers);
    const int32_t id = kmer_id(code + (int64_t)s * h + g.koff[i], g.klen[i]);
    if (id < 0) { key[e] = ~0ull; val[e] = s; continue; }
    key[e] = ((uint64_t)i << KEY_TABLE_SHIFT) | ((uint64_t)id << KEY_KMER_SHIFT)
           | (uint64_t)block_of(s, n, T);
    val[e] = s;
  }
}

/* lower_bound on the sorted key array */
SC_DEV static inline int64_t lb_key(const uint64_t *key, int64_t lo, int64_t hi,
                                    uint64_t x)
{
  while (lo < hi) {
    int64_t mid = lo + ((hi - lo) >> 1);
    if (key[mid] < x) lo = mid + 1; else hi = mid;
  }
  return lo;
}

/* --------------------------------------------------------------------------
 *  kl_build_dir -- per-table directory: dir[dir_start[i] + b] = first entry
 *  of table i with (kmer >> shift) >= b. One probe then only has to search
 *  inside one small bucket instead of the whole index.
 * ------------------------------------------------------------------------ */
SC_KERNEL kl_build_dir(KmerIndex ix, LutGeom g, int64_t *dir)
{
  const int64_t tot = g.dir_start[g.kmers];
  for (int64_t d = SC_TID(); d < tot; d += SC_NTHREAD()) {
    int32_t i = 0;
    while (i + 1 < g.kmers && d >= g.dir_start[i + 1]) ++i;
    const int64_t b  = d - g.dir_start[i];
    const int32_t shift = 2 * g.klen[i] - g.dir_bits[i];
    uint64_t x;
    if (b >= ((int64_t)1 << g.dir_bits[i]))
      x = (uint64_t)(i + 1) << KEY_TABLE_SHIFT;                  /* end of table */
    else
      x = ((uint64_t)i << KEY_TABLE_SHIFT) | (((uint64_t)b << shift) << KEY_KMER_SHIFT);
    dir[d] = lb_key(ix.key, 0, ix.n_entries, x);
  }
}

/* --------------------------------------------------------------------------
 *  probe_mask -- set of tries that query q must search.
 *
 *  Only tries numbered <= q's block are considered: a pair (q, r) with r
 *  in a smaller block is handled by q, so each pair is checked exactly
 *  once. For q's own trie, the condition msid < q ensures there is a
 *  string BEFORE q that shares the k-mer.
 *
 *  The probe follows lut_search(): table i is tested at position
 *  koff[i] + j, with j = -(kmers-1-i) .. +(kmers-1-i).
 * ------------------------------------------------------------------------ */
#define MASK_WORDS (MAX_TRIES / 32)

SC_DEV static void probe_mask(const int8_t *qs, int32_t q, int32_t bq, int32_t h,
                              const LutGeom &g, const KmerIndex &ix,
                              uint32_t *mk)
{
  const int32_t nwords = (bq >> 5) + 1;
  for (int32_t w = 0; w < nwords; ++w) mk[w] = 0;

  for (int32_t i = 0; i < g.kmers; ++i) {
    const int32_t span  = g.kmers - 1 - i;
    const int32_t kl  = g.klen[i];
    const int32_t dir_shift = 2 * kl - g.dir_bits[i];
    const int64_t *dir = ix.dir + g.dir_start[i];
    for (int32_t j = -span; j <= span; ++j) {
      const int32_t pos = g.koff[i] + j;
      if (pos < 0 || pos + kl > h) continue;
      const int32_t id = kmer_id(qs + pos, kl);
      if (id < 0) continue;
      const int64_t b  = (int64_t)id >> dir_shift;
      const uint64_t want = ((uint64_t)i << 32) | (uint64_t)id;   /* key >> 24 */
      int64_t entry  = lb_key(ix.key, dir[b], dir[b + 1],
                          want << KEY_KMER_SHIFT);
      const int64_t entry_end = dir[b + 1];
      for (; entry < entry_end; ++entry) {
        const uint64_t k = ix.key[entry];
        if ((k >> KEY_KMER_SHIFT) != want) break;
        const int32_t t = (int32_t)(k & KEY_TRIE_MASK);
        if (t > bq) break;                       /* trie sorted ascending  */
        if (t < bq || ix.msid[entry] < q) mk[t >> 5] |= 1u << (t & 31);
      }
    }
  }
}

SC_KERNEL kl_count(const int8_t *code, int32_t n, int32_t h, LutGeom g,
                   int32_t T, KmerIndex ix, int32_t qlo, int32_t qhi,
                   int32_t *ntask)
{
  uint32_t mk[MASK_WORDS];
  for (int64_t x = qlo + SC_TID(); x < qhi; x += SC_NTHREAD()) {
    const int32_t q  = (int32_t)x;
    const int32_t bq = block_of(q, n, T);
    probe_mask(code + (int64_t)q * h, q, bq, h, g, ix, mk);
    int32_t c = 0;
    for (int32_t w = 0; w <= (bq >> 5); ++w) c += __popc(mk[w]);
    ntask[q - qlo] = c;
  }
}

SC_KERNEL kl_fill(const int8_t *code, int32_t n, int32_t h, LutGeom g,
                  int32_t T, KmerIndex kmer_idx, int32_t qlo, int32_t qhi,
                  const int64_t *toff_q, uint64_t *task)
{
  uint32_t match_mask[MASK_WORDS];
  for (int64_t x = qlo + SC_TID(); x < qhi; x += SC_NTHREAD()) {
    const int32_t q  = (int32_t)x;
    const int32_t bq = block_of(q, n, T);
    probe_mask(code + (int64_t)q * h, q, bq, h, g, kmer_idx, match_mask);
    int64_t o = toff_q[q - qlo];
    for (int32_t w = 0; w <= (bq >> 5); ++w) {
      uint32_t m = match_mask[w];
      while (m) {
        const int32_t t = (w << 5) + __ffs(m) - 1;
        m &= m - 1;
        task[o++] = ((uint64_t)t << 32) | (uint32_t)q;
      }
    }
  }
}

/* --------------------------------------------------------------------------
 *  Run formation. Tasks are already sorted (trie, query), so queries that
 *  are adjacent in the same trie tend to share a long prefix.
 *
 *    kl_lcp  : lcp[k] = LCP(query k-1, query k) if same trie, else -1
 *    kl_head : head[k] = k if lcp[k] < Dmin (segment start), else 0
 *    (inclusive max scan over head -> seg[k] = start of k's segment)
 *    kl_runs : new run at each segment start and every R tasks inside it
 *
 *  This way a run only contains queries that share a prefix >= Dmin, and
 *  runs whose queries aren't similar still contain just one task.
 * ------------------------------------------------------------------------ */
SC_KERNEL kl_lcp(const uint64_t *task, int64_t ntask, const int8_t *qcode,
                 int32_t h, int32_t *lcp)
{
  for (int64_t k = SC_TID(); k < ntask; k += SC_NTHREAD()) {
    if (k == 0 || TASK_TRIE(task[k]) != TASK_TRIE(task[k - 1])) { lcp[k] = -1; continue; }
    const int8_t *a = qcode + (int64_t)TASK_SID(task[k - 1]) * h;
    const int8_t *b = qcode + (int64_t)TASK_SID(task[k]) * h;
    int32_t l = 0;
    while (l < h - 1 && a[l] == b[l]) ++l;
    lcp[k] = l;
  }
}

SC_KERNEL kl_head(const int32_t *lcp, int64_t ntask, int32_t dmin, int64_t *seg)
{
  for (int64_t k = SC_TID(); k < ntask; k += SC_NTHREAD())
    seg[k] = (lcp[k] < dmin) ? k : 0;
}

SC_KERNEL kl_runs(const int32_t *lcp, const int64_t *seg, int64_t ntask,
                  int32_t dmin, int32_t R, int32_t *is_start)
{
  for (int64_t k = SC_TID(); k < ntask; k += SC_NTHREAD())
    is_start[k] = (lcp[k] < dmin) || ((k - seg[k]) % R == 0);
}
