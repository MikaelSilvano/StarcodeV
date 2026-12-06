/* ==========================================================================
 *  p1_pairgen.cu -- Kernel 1' (pair generator) and Kernel 2' (verification)
 *
 *  ------------------------------------------------------------------------
 *  WHY THIS PATH EXISTS
 *  ------------------------------------------------------------------------
 *  The old path (k1_filtration + k2_search) answers "which strings have a
 *  candidate?" with one bit per string, then WALKS THE TRIE to find the
 *  partner. On the Jeong dataset (OP1, 40,014 unique strings, tau = 8) that
 *  means 7,591,494,752 trie node visits to produce 33,139 edges -- while the
 *  pairs that actually need checking are only 34,189 (97% selectivity). The
 *  waste factor is 222,000x.
 *
 *  The information we actually need is ALREADY THERE in Kernel 1's k-mer
 *  table: not just "this string has a candidate", but "with whom". Kernel 1
 *  throws that away down to one bit. This path keeps it.
 *
 *  ------------------------------------------------------------------------
 *  PIGEONHOLE PRINCIPLE (same as k1_filtration.cu)
 *  ------------------------------------------------------------------------
 *  Two strings at Levenshtein distance <= tau must share at least one of
 *  (tau + 1) k-mer blocks of length k = slen / (tau + 1): tau edit ops can
 *  damage at most tau blocks, so at least one block stays intact.
 *
 *  Indels SHIFT block positions, so block b of one string can show up at
 *  offset b*k + j in the other string. That's why each string registers its
 *  blocks at every shift window j in [-tau, +tau], exactly like lut_search()
 *  in starcode.c. THIS IS MANDATORY: without the shift window (only j = 0)
 *  verification on the OP1 pool of 22,797 reads produces 12,560 clusters
 *  instead of 12,559 -- two edges go missing, with no error message at all.
 *
 *  ------------------------------------------------------------------------
 *  EQUIVALENCE
 *  ------------------------------------------------------------------------
 *  This path is NOT an approximation. It produces an edge set identical to
 *  k2_search because:
 *    (a) pigeonhole + shift window guarantees every pair at distance <= tau
 *        gets generated (100% recall, already tested);
 *    (b) verification uses the same banded DP routine as k2_search, so no
 *        pair at distance > tau gets through;
 *    (c) SC_ACCEPT (mid < sid) and the degree[] update are kept exactly as
 *        is, so pair order and centroid tie-breaks don't shift.
 *  Measured on 113,985 reads: OP1 34,189 pairs -> 33,139 edges -> 18,138
 *  clusters; OP2 24,502 -> 20,456 -> 17,972. Both match the baseline exactly.
 *
 *  ------------------------------------------------------------------------
 *  WHAT'S GONE COMPARED TO THE OLD PATH
 *  ------------------------------------------------------------------------
 *  The flat trie, the 576 MB candidate bitmap, and the whole DFS stack in
 *  global memory -- including the class of warp semantics bugs that came
 *  with it (shuffle on a divergent branch, non-atomic RMW on a shared stack).
 * ========================================================================== */
#include "starcode_gpu.cuh"

/* --------------------------------------------------------------------------
 *  K-mer key encoding
 *
 *  3 bits per base (altranslate: A/C/G/T -> 1..4, PAD -> 5, '-' -> 0), so
 *  klen <= MAX_KMER_BITS/3 = 19 bases fit in 57 bits. The bottom four bits
 *  store the block number b (nblk = tau + 1 <= 9), so block 0 of one string
 *  never gets paired with block 3 of another string -- pigeonhole only holds
 *  when the blocks line up. Bit 63 is set as a "used" marker since value 0
 *  is used for empty slots.
 *
 *  On the Jeong dataset: slen = 152, tau = 8 -> klen = 16 (48 bits + 4 = 52).
 * ------------------------------------------------------------------------ */
#define MAX_KMER_LEN 19

/*  Portable 64-bit CAS.
 *
 *  CUDA only provides atomicCAS(unsigned long long*, ...). On 64-bit Linux
 *  uint64_t is `unsigned long` -- same width, but a DIFFERENT type, so a
 *  direct call fails overload resolution ("no instance of overloaded
 *  function"). The recast is safe: both are 8 bytes, unsigned, and share the
 *  same alignment. The CPU shim declares the same unsigned long long
 *  overload, so the recast is used in both builds (on macOS uint64_t is
 *  already unsigned long long, on Linux it is not). */
#define CAS64(p, cmp, val)                                                \
    ((uint64_t)atomicCAS((unsigned long long *)(p),                       \
                         (unsigned long long)(cmp),                       \
                         (unsigned long long)(val)))
#define KEY_BIT   (1ULL << 63)
#define EMPTY_KEY 0ULL

/*  Lane <-> band diagonal offset map, same as k2_search.cu. Redefined here
 *  because that macro is local to its own translation unit. */
#define LANE_OF(o)   ((o) + TAU_MAX)
#define O_OF(lane)   ((lane) - TAU_MAX)
#define L_CENTER     LANE_OF(0)

/*  Edge acceptance rule, identical to k2_search.cu. mid < sid restores two
 *  properties of the CPU incremental trie: no self-match, and each pair is
 *  recorded exactly once so degree[] (centroid tie-break) doesn't double up.
 *  In this path mid < sid is already guaranteed by the u > v convention on
 *  p2_pairs, but the check is kept anyway so the equivalence is visible. */
#define SC_ACCEPT(mid, sid, dist)  ((mid) < (sid) && (dist) >= 1)

SC_DEV static inline uint64_t kmer_key(const int8_t *seqbuf, int64_t base,
                                       int32_t start, int32_t klen, int32_t blk)
{
  uint64_t k = 0;
  for (int32_t i = 0; i < klen; ++i)
    k = (k << 3) | (uint64_t)(uint8_t)(seqbuf[base + start + i] & 7);
  return (((k << 4) | (uint64_t)blk) | KEY_BIT);
}

/*  64->64 bit mixer (splitmix64 finalizer). K-mer keys are highly correlated
 *  across similar strings; without mixing, linear probing piles up. */
SC_DEV static inline uint64_t hash64(uint64_t x)
{
  x ^= x >> 33;  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;  x *= 0xc4ceb9fe1a85ec53ULL;
  x ^= x >> 33;
  return x;
}

/* ==========================================================================
 *  KERNEL 1'a -- insert every (block, k-mer) into the open hash table
 *
 *  Table: open addressing, linear probing, power-of-two capacity.
 *    hkey[slot]  : k-mer key (0 = empty)
 *    hcnt[slot]  : number of owners of that slot
 *
 *  One thread per (string, block, shift). Measured on OP1 113,985: 5,802,030
 *  entries, 2,815,843 slots used, largest bucket only 10 owners -- no bucket
 *  blows up, so linear probing is safe.
 * ========================================================================== */
SC_KERNEL p1_count(const int8_t *seqbuf, int32_t nseq, int32_t slen,
                   int32_t klen, int32_t tau, int32_t nwin,
                   uint64_t *hkey, int32_t *hcnt, uint32_t hmask)
{
  const int32_t nblk  = tau + 1;
  const int64_t total = (int64_t)nseq * nblk * nwin;

  for (int64_t t = SC_TID(); t < total; t += SC_NTHREAD()) {
    const int32_t win_idx   = (int32_t)(t % nwin);
    const int64_t r   = t / nwin;
    const int32_t b   = (int32_t)(r % nblk);
    const int32_t sid = (int32_t)(r / nblk);
    const int32_t kstart  = b * klen + (win_idx - tau);
    if (kstart < 0 || kstart + klen > slen) continue;

    const uint64_t key = kmer_key(seqbuf, (int64_t)sid * slen, kstart, klen, b);
    uint32_t slot = (uint32_t)hash64(key) & hmask;
    /* The host allocates a table >= 2x the entry count (load factor <= 0.5), so
     * probing is guaranteed to stop. This budget is just a safety net against
     * a sizing mistake; without it a full table would hang the kernel. */
    uint32_t budget = hmask + 1;
    for (;;) {
      uint64_t cur = hkey[slot];
      if (cur == key) { atomicAdd(&hcnt[slot], 1); break; }
      if (cur == EMPTY_KEY) {
        uint64_t old = CAS64(&hkey[slot], EMPTY_KEY, key);
        if (old == EMPTY_KEY || old == key) { atomicAdd(&hcnt[slot], 1); break; }
      }
      if (--budget == 0) break;
      slot = (slot + 1) & hmask;      /* linear probing */
    }
  }
}

/* ==========================================================================
 *  KERNEL 1'b -- fill the per-slot owner list (CSR)
 *
 *  hoff[] already holds the exclusive prefix sum of hcnt[] (computed on the
 *  host), hfill[] is the per-slot write cursor.
 * ========================================================================== */
SC_KERNEL p1_fill(const int8_t *seqbuf, int32_t nseq, int32_t slen,
                  int32_t klen, int32_t tau, int32_t nwin,
                  const uint64_t *hkey, const int32_t *hoff, int32_t *hfill,
                  int32_t *owner, uint32_t hmask)
{
  const int32_t nblk  = tau + 1;
  const int64_t total = (int64_t)nseq * nblk * nwin;

  for (int64_t t = SC_TID(); t < total; t += SC_NTHREAD()) {
    const int32_t w   = (int32_t)(t % nwin);
    const int64_t r   = t / nwin;
    const int32_t b   = (int32_t)(r % nblk);
    const int32_t sid = (int32_t)(r / nblk);
    const int32_t st  = b * klen + (w - tau);
    if (st < 0 || st + klen > slen) continue;

    const uint64_t key = kmer_key(seqbuf, (int64_t)sid * slen, st, klen, b);
    uint32_t slot = (uint32_t)hash64(key) & hmask;
    while (hkey[slot] != key) slot = (slot + 1) & hmask;   /* always present */

    const int32_t k = atomicAdd(&hfill[slot], 1);
    owner[hoff[slot] + k] = sid;
  }
}

/* ==========================================================================
 *  KERNEL 2'a -- enumerate candidate pairs from each bucket
 *
 *  A bucket with m owners produces C(m,2) pairs. The same pair shows up
 *  more than once (once per matching block/shift) -- measured 128.5x
 *  duplication on OP1 113985: 4,393,375 raw pairs -> 34,189 unique.
 *  Dedup via a hash table on the pair itself; this is much cheaper than
 *  verifying the same pair 128x with banded DP.
 *
 *  Convention: u > v always (matches SC_ACCEPT's mid < sid, with u = sid).
 * ========================================================================== */
SC_KERNEL p2_pairs(const int32_t *hcnt, const int32_t *hoff,
                   const int32_t *owner, uint32_t nslot,
                   uint64_t *pkey, uint32_t pmask,
                   Edge *pairs, int32_t *npair, int32_t pair_cap,
                   int32_t *povf)
{
  for (uint32_t s = (uint32_t)SC_TID(); s < nslot; s += (uint32_t)SC_NTHREAD()) {
    const int32_t m = hcnt[s];
    if (m < 2) continue;
    const int32_t off = hoff[s];

    for (int32_t a = 0; a < m; ++a) {
      const int32_t ia = owner[off + a];
      for (int32_t b = a + 1; b < m; ++b) {
        const int32_t ib = owner[off + b];
        if (ia == ib) continue;
        const int32_t u = ia > ib ? ia : ib;      /* sid (larger index) */
        const int32_t v = ia > ib ? ib : ia;      /* mid (smaller index) */

        /* dedup: insert (u,v) into the pair hash table; only the first
         * inserter emits the pair. */
        /* Pair key: (u,v) fits fully in 64 bits since nseq < 2^31.
         * Bit 63 is set so it never collides with EMPTY_KEY;
         * u <= 2^31 so that bit is actually free. */
        const uint64_t key = (((uint64_t)(uint32_t)u << 32)
                              | (uint64_t)(uint32_t)v) | KEY_BIT;
        uint32_t slot = (uint32_t)hash64(key) & pmask;
        /* Probing budget: a full table must FAIL the kernel, not spin
         * forever or silently drop pairs. The host grows the table
         * and reruns if povf > 0. */
        uint32_t budget = pmask + 1;
        for (;;) {
          uint64_t cur = pkey[slot];
          if (cur == key) break;                  /* already present -> skip */
          if (cur == EMPTY_KEY) {
            uint64_t old = CAS64(&pkey[slot], EMPTY_KEY, key);
            if (old == EMPTY_KEY) {               /* first inserter        */
              int32_t pair_idx = atomicAdd(npair, 1);
              if (pair_idx < pair_cap) { pairs[pair_idx].u = u; pairs[pair_idx].v = v; }
              break;
            }
            if (old == key) break;
          }
          if (--budget == 0) { atomicAdd(povf, 1); break; }
          slot = (slot + 1) & pmask;
        }
      }
    }
  }
}

/* ==========================================================================
 *  KERNEL 3' -- banded DP verification, one WARP per pair
 *
 *  The BAND = 2*TAU_MAX + 1 = 17 cells is spread across lane registers
 *  (lane l holds diagonal offset o = l - TAU_MAX), same as k2_search.
 *  Levenshtein recurrence on the band:
 *
 *    cur[o] = min( prev[o] + (a[i] != b[i+o]),      substitution/match
 *                  cur[o-1] + 1,                    gap on one side
 *                  prev[o+1] + 1 )                  gap on the other side
 *
 *  The cur[o-1] + 1 term is recursive within the same column, so it is
 *  solved with a min-plus prefix scan across lanes -- the same wscan_up()
 *  already written and validated for k2_search. A sequential chain of
 *  17 steps turns into 5 shuffle steps.
 *
 *  Early cutoff: if the min cell in the band > tau at some row, the
 *  distance can never drop back down (DP values never decrease along a
 *  row), so the pair is rejected right away.
 * ========================================================================== */
SC_KERNEL p3_verify(const int8_t *seqbuf, int32_t slen,
                    const int32_t *slens,
                    const Edge *pairs, int32_t npair, int32_t tau,
                    Edge *edges, int32_t *nedges, int32_t edge_cap,
                    int32_t *degree, unsigned long long *nband)
{
  unsigned long long steps = 0;

  for (int32_t p = SC_WARPID(); p < npair; p += SC_NWARP()) {
    const int32_t sid = pairs[p].u;
    const int32_t mid = pairs[p].v;
    /*  Strings are padded on the LEFT up to height `slen`, so the raw base
     *  starts at offset (slen - original_length). Working in raw
     *  coordinates means PAD never enters the comparison at all -- this
     *  is the structural match to Starcode's "PAD exception". */
    const int32_t len_a  = slens[sid];
    const int32_t len_b  = slens[mid];
    const int64_t base_a  = (int64_t)sid * slen + (slen - len_a);
    const int64_t base_b  = (int64_t)mid * slen + (slen - len_b);

    /*  A length difference > tau can never give a distance <= tau (each
     *  indel closes at most 1). Dropped early so the terminal lane
     *  len_b-len_a is always inside the band. */
    if (len_a - len_b > tau || len_b - len_a > tau) continue;

    /* row 0: prev[o] = |o| (cost of aligning the string start with gaps) */
    warpreg_t P;
    WARP_FOR(lane) {
      const int32_t o = O_OF(lane);
      WREG(P, lane) = (o < 0 ? -o : o);
    }

    int32_t alive = 1;
    for (int32_t i = 0; i < len_a; ++i) {
      const int32_t char_a = (int32_t)(uint8_t)seqbuf[base_a + i];

      warpreg_t C;
      WARP_FOR(lane) {
        const int32_t o = O_OF(lane);
        const int32_t j = i + o;
        int32_t v;
        if (j < 0 || j >= len_b) {
          v = SC_INF;
        } else {
          const int32_t char_b = (int32_t)(uint8_t)seqbuf[base_b + j];
          v = WREG(P, lane) + (char_a != char_b);          /* prev[o] + mismatch   */
        }
        WREG(C, lane) = v;
      }

      /* prev[o+1] + 1: shift one lane down, then take the minimum */
      {
        warpreg_t Pd = P;
        WARP_FOR(lane) {
          const int32_t up = wshfl_dn(&Pd, lane, 1) + 1;
          if (lane + 1 < WARP_SZ && up < WREG(C, lane)) WREG(C, lane) = up;
        }
      }

      /* cur[o-1] + 1: min-plus prefix scan (17-step chain -> 5 steps) */
      wscan_up(&C);

      const int32_t mn = wreg_min(&C);
      P = C;
      ++steps;
      if (mn > tau) { alive = 0; break; }          /* early cutoff         */
    }

    /* Final distance = cell dp[len_a][len_b], which in diagonal coordinates is
     * at o = len_b - len_a (NOT o = 0 -- that's only correct when the lengths
     * are equal; using L_CENTER here is exactly the bug that dropped
     * 187 real edges on the Microsoft dataset, whose lengths are
     * 106-115 nt).
     * wshfl_idx() broadcasts the terminal lane value to the whole warp.
     *
     * IMPORTANT: the shuffle is called UNCONDITIONALLY, outside any
     * branch. __shfl_sync with mask 0xffffffff requires every lane in
     * the warp to participate; if called inside `alive ? ... : ...` and
     * `alive` turns out not to be uniform, the result is undefined.
     * Here `alive` is in fact uniform (derived from the same wreg_min
     * on all lanes), but this is exactly the pattern that once produced
     * 15 clusters instead of 12,559 on k2_search and is IMPOSSIBLE to
     * catch in emulation mode -- so the pattern is avoided entirely. */
    const int32_t last = wshfl_idx(&P, 0, LANE_OF(len_b - len_a));
    const int32_t dist = alive ? last : SC_INF;

    /* SC_ACCEPT is kept as is: mid < sid is already guaranteed by the
     * (u > v) convention in p2_pairs, the dist >= 1 condition rules out
     * identical pairs (impossible here since the input is already
     * deduped, but kept as a safeguard anyway). */
    if (dist <= tau && SC_ACCEPT(mid, sid, dist)) {
      if (SC_LEADER) {
        int32_t edge_idx = atomicAdd(nedges, 1);
        if (edge_idx < edge_cap) { edges[edge_idx].u = sid; edges[edge_idx].v = mid; }
        atomicAdd(&degree[sid], 1);
        atomicAdd(&degree[mid], 1);
      }
    }
  }
  if (SC_LEADER) atomicAdd(nband, steps);
}
