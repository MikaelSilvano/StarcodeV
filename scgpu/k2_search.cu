/* ============================================================================
 *  k2_search.cu -- KERNEL 2: Trie Traversal + Poucet + Banded NW
 *
 *  This is the core of the parallelization. CPU counterpart: poucet() +
 *  dash() + search() in src/trie.c of Starcode v1.4. The DP recurrence is
 *  copied line by line; only the MAPPING onto hardware changes.
 *
 *  ------------------------------------------------------------------------
 *  MAPPING: 1 QUERY / WARP
 *  ------------------------------------------------------------------------
 *  Design reason: in a single DFS search, the control flow (which node gets
 *  visited, which child gets pruned) depends on the query, NOT on the DP
 *  cell. If one string is mapped to one thread, the 32 threads in a warp
 *  will walk different trie branches -> massive warp divergence. So:
 *
 *      one WARP handles one query string;
 *      the DFS control flow is WARP-UNIFORM (stored in plain variables,
 *      identical across all 32 lanes, so there is NO divergence);
 *      the only thing spread across lanes is the 17 DP band cells.
 *
 *  Lane layout:  lane l  <->  band offset  o = l - TAU_MAX
 *      lane :  0   1   2  ...  8  ...  15  16 | 17 .. 31
 *      o    : -8  -7  -6  ...  0  ...   7   8 |  (unused)
 *  This is exactly Starcode's node->cache[] layout (17 cells, TAU=8), so
 *  values outside the band automatically come out as |o|, matching the CPU
 *  init {8,7,...,1,0,1,...,7,8}.
 *
 *  Honest tradeoff: only 17 of 32 lanes actually compute the band
 *  (~53% utilization). This is the price paid for removing warp
 *  divergence; the alternative (smaller tau per lane) was not chosen,
 *  since we want results identical to the CPU for tau <= 8.
 *
 *  ------------------------------------------------------------------------
 *  BAND RECURRENCE (banded Needleman-Wunsch, "L-shaped update")
 *  ------------------------------------------------------------------------
 *  Each trie node only needs to update one L-shape: the UPPER arm
 *  (positive offset) is the same for all children -- because the trie
 *  character comes from the ANCESTOR path -- so it's computed ONCE per
 *  node (CPU: 'common' array); the LOWER arm (negative offset) + the
 *  center cell are computed per child.
 *
 *  The dependency chain is a min-plus recurrence:
 *      A[o] = min( b[o], A[o+1] + 1 ),  b[o] = min( m[o], P[o-1] + 1 )
 *      B[a] = min( b'[a], B[a+1] + 1 ), b'[a] = min( m'[a], P[1-a] + 1 )
 *  This sequential chain of up to 8 steps is solved in log2(32) = 5
 *  shuffle steps using a min-plus scan (wscan_dn / wscan_up) --
 *  that's the DP-cell-level parallelization.
 *
 *  ------------------------------------------------------------------------
 *  NOTES ON CPU EQUIVALENCE
 *  ------------------------------------------------------------------------
 *  1. pebbles/trailing (start_depth, seed_depth) are NOT ported: both are
 *     reuse optimizations across sequential queries. On the GPU,
 *     start_depth = seed_depth = 0. Search results are unchanged: skipping
 *     dash() just makes poucet() continue and find the same hit.
 *  2. dash() is still ported (sc_dash) since it's purely a function of the
 *     query.
 *  3. hits at distance 0 = the string itself -> skipped (CPU: dist starts
 *     at 1).
 * ========================================================================== */
#include "starcode_gpu.cuh"

/* --------------------------------------------------------------------------
 *  SC_ACCEPT -- when a leaf hit is accepted as a graph edge.
 *
 *  This is the most delicate equivalence point of the whole port. On the
 *  CPU, the trie is built INCREMENTALLY inside do_query(): string i walks a
 *  trie that currently only holds strings 0..i-1, then its leaf is filled
 *  in (*data = query) AFTER its search completes. As a result:
 *
 *    (a) a string never matches ITSELF;
 *    (b) each pair (i, j) is found EXACTLY ONCE, namely by the
 *        higher-indexed string (query i finds match j < i).
 *
 *  On the GPU all leaves are already filled in before Kernel 2 runs (static
 *  trie -- that's exactly what lets all queries run in parallel). Without a
 *  filter, each pair would get recorded TWICE, doubling degree[] and
 *  shifting the centroid tie-break (edge count) away from the CPU. The
 *  condition mid < sid restores both properties above at once:
 *    - mid < sid automatically rules out self-matches (mid == sid);
 *    - only the "higher index finds lower index" direction is kept.
 *
 *  c0 >= 1 matches the CPU, which only uses hits[1..tau] (distance 0 is
 *  skipped).
 *
 *  Note: (a) isn't just theoretical. For non-DNA bases translate() = 0
 *  while altranslate() = 6, so the distance from a string to itself can be
 *  > 0, and without the filter it would become an edge.
 * ------------------------------------------------------------------------ */
#define SC_ACCEPT(mid, sid, dist)  ((mid) < (sid) && (dist) >= 1)

#define LANE_OF(o)   ((o) + TAU_MAX)      /* band offset -> lane index */
#define O_OF(lane)   ((lane) - TAU_MAX)   /* lane index  -> band offset */
#define L_CENTER     LANE_OF(0)           /* 8  */
#define L_LO         LANE_OF(-1)          /* 7  */
#define L_HI         LANE_OF(1)           /* 9  */

/* --------------------------------------------------------------------------
 *  Query character at Starcode-style index.
 *  CPU: translated[0] = length, translated[i+1] = altranslate[query[i]],
 *       translated[length+1] = EOS.
 * ------------------------------------------------------------------------ */
SC_DEV static inline int32_t qch(const int8_t *q, int32_t h, int32_t d) {
  if (d == 0)  return h;                       /* translated[0] = length */
  if (d <= h)  return (int32_t)q[d - 1];
  return EOS_CODE;
}

/* --------------------------------------------------------------------------
 *  sc_dash -- counterpart to dash() (trie.c). Walks the rest of the query
 *  EXACTLY. Called when every band cell is >= tau (no mismatch budget
 *  left), so the only possible solution is an identical suffix, giving a
 *  distance of exactly tau.
 *  Return value: leaf seqid, or -1 on a dead end.
 * ------------------------------------------------------------------------ */
SC_DEV static int32_t sc_dash(const TrieSoA *trie, const int8_t *q,
                              int32_t node, int32_t from_depth)
{
  const int32_t h = trie->height;
  for (int32_t d = from_depth; d <= h; ++d) {
    int32_t c = qch(q, h, d);
    if (c > 4) return -1;                       /* non-DNA or PAD: dead end  */
    int32_t slot = trie->child[(int64_t)node * NCHILD + c];
    if (slot == 0) return -1;
    if (slot <  0) return -slot - 1;            /* leaf (d == height)        */
    node = slot;
  }
  return -1;
}

/* --------------------------------------------------------------------------
 *  k2_upper_arm -- UPPER arm of the band, computed ONCE per node.
 *  Counterpart to the 'common[]' block in poucet().
 *      dp    : node depth (CPU: depth-1)
 *      maxa  : min(dp, tau)
 *      path  : node->path (4 bits per level, last 8 levels)
 * ------------------------------------------------------------------------ */
SC_DEV static void k2_upper_arm(const warpreg_t *P, int32_t dp, int32_t maxa,
                                int32_t path, const int8_t *q, int32_t h,
                                warpreg_t *A)
{
  const int32_t qd   = qch(q, h, dp + 1);   /* CPU: arg.query[depth]     */
  const int32_t qdm1 = qch(q, h, dp);       /* CPU: arg.query[depth-1]   */
  warpreg_t Ps = *P;

  WARP_FOR(lane) {
    const int32_t o = O_OF(lane);
    /* IMPORTANT: a shuffle must be executed by ALL 32 lanes. On real GPU
     * hardware, wshfl_up() = __shfl_up_sync(0xffffffff, ...) and that mask
     * requires the whole warp to take part; if it's called inside a
     * divergent branch (only lanes 9..8+maxa enter), inactive lanes don't
     * contribute a register value and the result is undefined.
     * This bug does NOT show up in the CPU shim, because wshfl_up() there
     * just reads a 32-element snapshot array with no notion of
     * participation. That's why the shuffle is hoisted out of the branch. */
    const int32_t pprev = wshfl_up(&Ps, lane, 1);      /* pcache[o-1] */
    int32_t val;
    if (o < 1) {
      val = SC_INF;                          /* not the upper-arm region */
    } else if (o <= maxa) {
      /* PAD exception: CPU -> (arg.query[depth-1] == PAD ? 0 : pcache[maxa]) */
      int32_t pc = (o == maxa && qdm1 == PAD) ? 0 : WREG(Ps, lane);
      int32_t path_char = (path >> (4 * (o - 1))) & 15;
      int32_t m  = pc + (path_char != qd);
      val = sc_min(m, pprev + 1);
    } else {
      val = o;                               /* initial value |o|    */
    }
    WREG(*A, lane) = val;
  }
  wscan_dn(A);          /* A[o] = min_{o'>=o} ( b[o'] + (o'-o) ) */
}

/* --------------------------------------------------------------------------
 *  k2_child_band -- LOWER arm + center cell for one child i.
 *  Counterpart of the block inside 'for (int i = 0 ; i < 6 ; i++)' in
 *  poucet().
 *  Returns the child band in *C and the center cell value via *c0.
 * ------------------------------------------------------------------------ */
SC_DEV static void k2_child_band(const warpreg_t *P, const warpreg_t *A,
                                  int32_t depth, int32_t maxa, int32_t path,
                                  int32_t i, const int8_t *q, int32_t h,
                                  warpreg_t *C, int32_t *out_center)
{
  const int32_t q_center_sym = qch(q, h, depth + 1);
  warpreg_t Ps = *P, B;

  /* ---- lower arm (negative offset) ---- */
  WARP_FOR(lane) {
    const int32_t o = O_OF(lane);
    const int32_t a = -o;
    /* Same as k2_upper_arm: __shfl_down_sync requires the whole warp to
     * take part, so the shuffle is hoisted out of the branch. */
    const int32_t prev_next = wshfl_dn(&Ps, lane, 1);      /* pcache[1-a] */
    int32_t val;
    if (o > -1) {
      val = SC_INF;
    } else if (a <= maxa) {
      /* PAD exception: CPU -> ((path & 15) == PAD ? 0 : pcache[-maxa]) */
      int32_t prev_cell = (a == maxa && (path & 15) == PAD) ? 0 : WREG(Ps, lane);
      int32_t q_sym = qch(q, h, depth + 1 + o);              /* query[depth-a] */
      int32_t m  = prev_cell + (i != q_sym);
      val = sc_min(m, prev_next + 1);
      /* band limit: B[TAU_MAX+1] holds TAU_MAX+1 (initialization) and has
       * no lane, so it's clamped manually at lane 0. */
      if (lane == 0) val = sc_min(val, (TAU_MAX + 1) + 1);
    } else {
      val = a;                               /* initial value |o|    */
    }
    WREG(B, lane) = val;
  }
  wscan_up(&B);          /* B[a] = min_{a'>=a} ( b'[a'] + (a'-a) ) */

  /* ---- merge both arms ---- */
  WARP_FOR(lane) {
    const int32_t o = O_OF(lane);
    WREG(*C, lane) = (o >= 1) ? WREG(*A, lane) : WREG(B, lane);
  }

  /* ---- center cell: needs both arms (CPU: 'Center cell') ---- */
  warpreg_t Cs = *C;
  int32_t c_lo = wshfl_idx(&Cs, 0, L_LO);          /* ccache[-1] */
  int32_t c_hi = wshfl_idx(&Cs, 0, L_HI);          /* ccache[+1] */
  int32_t p_center  = wshfl_idx(&Ps, 0, L_CENTER);      /* pcache[0]  */
  int32_t center_val = sc_min(p_center + (i != q_center_sym), sc_min(c_lo, c_hi) + 1);

  WARP_FOR(lane) { if (lane == L_CENTER) WREG(*C, lane) = center_val; }
  *out_center = center_val;
}

/* ==========================================================================
 *  KERNEL 2
 * ========================================================================== */
SC_KERNEL k2_search(TrieSoA trie, const int8_t *query, int32_t qstride,
                    const int32_t *cand, int32_t ncand, int32_t tau,
                    Edge *edges, int32_t *nedges, int32_t edge_cap,
                    int32_t *degree, unsigned long long *nvisit,
                    K2Scratch scr)
{
  const int32_t h      = trie.height;
  const int32_t nwarp  = SC_NWARP();
  const int32_t wglob  = SC_WARPID();

  for (int32_t qi = wglob; qi < ncand; qi += nwarp) {
    const int32_t  sid = cand[qi];
    const int8_t  *q   = query + (int64_t)sid * qstride;
    const int32_t  ws  = wglob;                 /* per-warp scratch slot   */
    int64_t visited = 0;

    /* -------- level 0 (root) initialization -------- */
    int32_t lvl = 0;
    if (SC_LEADER) { scr.stack_node[K2_CTRL(scr, ws, 0)] = 0;
                     scr.stack_child[K2_CTRL(scr, ws, 0)] = 0; }
    SC_SYNCWARP();
    {
      int32_t *b = K2_BAND(scr, ws, 0);
      warpreg_t P, A;
      WARP_FOR(lane) { WREG(P, lane) = (O_OF(lane) < 0) ? -O_OF(lane) : O_OF(lane); }
      k2_upper_arm(&P, 0, 0, trie.path[0], q, h, &A);
      WARP_FOR(lane) { b[lane]            = WREG(P, lane);
                       b[WARP_SZ + lane]  = WREG(A, lane); }
    }

    /* -------- iterative DFS (replaces poucet recursion) -------- */
    while (lvl >= 0) {
      const int64_t ci = K2_CTRL(scr, ws, lvl);
      /* IMPORTANT: stack_child[] lives in global memory and ONE slot is shared by
       * all 32 lanes in this warp. Writing "scr.stack_child[ci]++" directly makes
       * 32 threads do a non-atomic read-modify-write on the same address:
       * the child pointer jumps around unpredictably, and -- worse --
       * lanes can end up with DIFFERENT values of i, so control flow that
       * should be warp-uniform becomes divergent and the whole 1
       * query/warp mapping assumption falls apart.
       * This doesn't show up in the CPU shim: one shim thread represents
       * a whole warp, so there's only ever one writer.
       * Fix: lane 0 is the sole writer, and the result gets broadcast. */
      int32_t i = 0;
      if (SC_LEADER) i = scr.stack_child[ci]++;
      i = sc_bcast(i);
      if (i >= NCHILD) { --lvl; continue; }

      SC_SYNCWARP();
      const int32_t node = scr.stack_node[ci];
      const int32_t slot = trie.child[(int64_t)node * NCHILD + i];
      if (slot == 0) continue;

      const int32_t dp   = lvl;
      const int32_t maxa = sc_min(dp, tau);
      const int32_t path = trie.path[node];

      warpreg_t P, A, C;
      int32_t *b = K2_BAND(scr, ws, lvl);
      WARP_FOR(lane) { WREG(P, lane) = b[lane];
                       WREG(A, lane) = b[WARP_SZ + lane]; }

      int32_t c0;
      k2_child_band(&P, &A, dp, maxa, path, i, q, h, &C, &c0);
      ++visited;

      /* CPU: if (ccache[0] > arg.tau) continue; */
      if (c0 > tau) continue;

      /* CPU: if (depth == arg.height) -> hit */
      if (dp + 1 == h) {
        int32_t mid = -slot - 1;
        if (SC_ACCEPT(mid, sid, c0)) {
          if (SC_LEADER) {
            int32_t e = atomicAdd(nedges, 1);
            if (e < edge_cap) { edges[e].u = sid; edges[e].v = mid; }
            atomicAdd(&degree[sid], 1);
            atomicAdd(&degree[mid], 1);
          }
        }
        continue;
      }

      /* CPU: can_dash -- all cells |a| <= maxa are already >= tau */
      {
        warpreg_t W;
        WARP_FOR(lane) {
          int32_t o = O_OF(lane), a = o < 0 ? -o : o;
          WREG(W, lane) = (a <= maxa) ? WREG(C, lane) : SC_INF;
        }
        if (wreg_min(&W) >= tau) {
          /* dash() is only called once the mismatch budget runs out, so the
           * hit distance is exactly tau (always >= 1). */
          int32_t mid = sc_dash(&trie, q, slot, dp + 2);
          if (mid >= 0 && SC_ACCEPT(mid, sid, tau)) {
            if (SC_LEADER) {
              int32_t e = atomicAdd(nedges, 1);
              if (e < edge_cap) { edges[e].u = sid; edges[e].v = mid; }
              atomicAdd(&degree[sid], 1);
              atomicAdd(&degree[mid], 1);
            }
          }
          continue;
        }
      }

      /* CPU: poucet(child, depth+1, arg) -> go down one level */
      {
        int32_t *nb = K2_BAND(scr, ws, lvl + 1);
        warpreg_t A2;
        k2_upper_arm(&C, dp + 1, sc_min(dp + 1, tau), trie.path[slot], q, h, &A2);
        WARP_FOR(lane) { nb[lane]           = WREG(C,  lane);
                         nb[WARP_SZ + lane] = WREG(A2, lane); }
        ++lvl;
        const int64_t nci = K2_CTRL(scr, ws, lvl);
        if (SC_LEADER) { scr.stack_node[nci] = slot; scr.stack_child[nci] = 0; }
        SC_SYNCWARP();
      }
    }

    if (SC_LEADER) atomicAdd(nvisit, (unsigned long long)visited);
  }
}
