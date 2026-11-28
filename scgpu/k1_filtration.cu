/* ============================================================================
 *  k1_filtration.cu -- KERNEL 1: Lossless Filtration
 *
 *  Theory (pigeonhole principle / lossless seed):
 *    If a string is cut into (tau+1) non-overlapping k-mer blocks, then two
 *    strings with Levenshtein distance <= tau MUST share at least one
 *    identical block (possibly shifted by <= tau positions).
 *    Contrapositive: a string that shares no k-mer block with any other
 *    string has no match -> safe to skip (lossless).
 *
 *  Parallel mapping:
 *    - 1 thread = 1 string. Grid-stride loop.
 *    - Phase A (k1_build_lut): each thread inserts its (tau+1) k-mers
 *      into a global bitmap via atomicOr. Two bitmaps are used:
 *          bm1 = k-mer seen at least once (>=1 owner)
 *          bm2 = k-mer seen >=2 times (used by >=2 different strings)
 *      Since each string contributes EXACTLY ONE bit per table, bm2's bit
 *      is set <=> two different strings share that k-mer.
 *    - Phase B (k1_filter): each thread checks its string's k-mer at each
 *      sliding window j (mirrors lut_search() in starcode.c). For j == 0
 *      bm2 is checked (there must be an OTHER owner), for j != 0 bm1 is
 *      checked. If even one bit is set, the string goes into the candidate
 *      list (compaction via atomicAdd on ncand).
 *
 *  Memory optimization: bases are stored TRANSPOSED (column-major),
 *  basesT[pos * nseq + s], so 32 lanes in a warp read 32 consecutive
 *  addresses at each step pos -> coalesced access.
 * ========================================================================== */
#include "starcode_gpu.cuh"

/* Sentinel values for k-mer encoding (follows seq2id() in starcode.c).
 *   KID_NONDNA : a non-DNA character is present -> this shift is skipped
 *   KID_OOR    : window goes out of the string's bounds -> also skipped.
 *                Safe AND correct: a k-mer that sticks out past the string
 *                can never be the identical block that triggers the
 *                pigeonhole argument, so skipping it doesn't drop any match.
 *                (On the CPU this case never comes up because all strings
 *                are already padded to the same length.)                   */
#define KID_NONDNA  (-1)
#define KID_OOR     (-2)

/* --------------------------------------------------------------------------
 *  sc_kmer_id -- equivalent of seq2id() using base codes 0..5.
 *    code: 0 = non-DNA, 1 = A, 2 = C, 3 = G, 4 = T, 5 = PAD
 *  As in the original, only the last 16 characters are used (klen <= 14 in
 *  practice) and PAD is treated as 'A' -- starcode accepts the resulting
 *  false positives, the lossless property still holds.
 * ------------------------------------------------------------------------ */
SC_DEV static int32_t sc_kmer_id(const int8_t *bases_transposed, int32_t nseq,
                                 int32_t s, int32_t start, int32_t klen,
                                 int32_t slen)
{
  if (start < 0 || start + klen > slen) return KID_OOR;
  int32_t id   = 0;
  int32_t imin = klen > 16 ? klen - 16 : 0;
  for (int32_t i = imin; i < klen; i++) {
    int8_t c = bases_transposed[(int64_t)(start + i) * nseq + s];
    switch (c) {
      case 1: case PAD:            break;   /* A or padding -> 0 */
      case 2: id += 1;             break;   /* C */
      case 3: id += 2;             break;   /* G */
      case 4: id += 3;             break;   /* T */
      default: return KID_NONDNA;           /* non-DNA character  */
    }
    if (i < klen - 1) id <<= 2;
  }
  return id;
}

SC_DEV static inline void sc_bm_mark(uint32_t *seen_bits, uint32_t *dup_bits, int64_t bit)
{
  uint32_t mask = 1u << (bit & 31);
  uint32_t prev = atomicOr(&seen_bits[bit >> 5], mask);
  if (prev & mask) atomicOr(&dup_bits[bit >> 5], mask);   /* 2nd owner */
}

SC_DEV static inline int sc_bm_test(const uint32_t *bitmask, int64_t bit)
{
  return (bitmask[bit >> 5] >> (bit & 31)) & 1u;
}

/* ==========================================================================
 *  PHASE A -- build the global k-mer bitmap
 *  (equivalent of lut_insert(), starcode.c)
 * ========================================================================== */
SC_KERNEL k1_build_lut(const int8_t *basesT, int32_t nseq, LutGeom geom,
                       uint32_t *bm1, uint32_t *bm2)
{
  for (int32_t s = SC_TID(); s < nseq; s += SC_NTHREAD()) {
    int32_t offset = geom.slen;
    for (int32_t i = geom.kmers - 1; i >= 0; i--) {
      offset -= geom.klen[i];
      int32_t id = sc_kmer_id(basesT, nseq, s, offset, geom.klen[i], geom.slen);
      if (id >= 0) sc_bm_mark(bm1, bm2, geom.word_off[i] * 32 + id);
    }
  }
}

/* ==========================================================================
 *  PHASE B -- candidate selection
 *  (equivalent of lut_search(), starcode.c; return value 1 = must be searched)
 * ========================================================================== */
SC_KERNEL k1_filter(const int8_t *basesT, int32_t nseq, LutGeom geom,
                    const uint32_t *bm1, const uint32_t *bm2,
                    int32_t *cand, int32_t *ncand)
{
  for (int32_t s = SC_TID(); s < nseq; s += SC_NTHREAD()) {
    int  hit    = 0;
    int32_t offset = geom.slen;

    for (int32_t i = geom.kmers - 1; i >= 0 && !hit; i--) {
      offset -= geom.klen[i];
      const int32_t span = geom.kmers - 1 - i;      /* shift width      */
      for (int32_t j = -span; j <= span && !hit; j++) {
        int32_t id = sc_kmer_id(basesT, nseq, s, offset + j,
                                geom.klen[i], geom.slen);
        if (id < 0) continue;                       /* invalid window   */
        int64_t bit = geom.word_off[i] * 32 + id;
        /* j == 0 : this bit is guaranteed to be contributed by string s
         *          itself, so we need proof there's an OTHER owner -> check bm2.
         * j != 0 : window is shifted, the owner is another string -> check bm1. */
        if (j == 0 ? sc_bm_test(bm2, bit) : sc_bm_test(bm1, bit)) hit = 1;
      }
    }

    if (hit) {
      int32_t slot = atomicAdd(ncand, 1);
      cand[slot] = s;
    }
  }
}

/* ==========================================================================
 *  Lookup table geometry -- equivalent of new_lookup() (host side)
 * ========================================================================== */
LutGeom lut_geometry(int32_t slen, int32_t maxlen, int32_t tau)
{
  LutGeom g;
  memset(&g, 0, sizeof g);
  g.slen  = maxlen;
  g.kmers = tau + 1;

  int32_t k   = slen / (tau + 1);
  int32_t rem = tau - slen % (tau + 1);
  if (k > MAX_K_FOR_LOOKUP) {
    for (int32_t i = 0; i < g.kmers; i++) g.klen[i] = MAX_K_FOR_LOOKUP;
  } else {
    for (int32_t i = 0; i < g.kmers; i++) g.klen[i] = k - (rem-- > 0);
  }

  /* Bitmap per table: 4^klen bits = 2^(2*klen) bits = 2^(2*klen-5) 32-bit words */
  int64_t off = 0;
  for (int32_t i = 0; i < g.kmers; i++) {
    g.word_off[i] = off;
    int32_t shift = 2 * g.klen[i] - 5;
    off += (int64_t)1 << (shift > 0 ? shift : 0);
  }
  g.word_off[g.kmers] = off;                      /* total words across all bitmaps */
  return g;
}
