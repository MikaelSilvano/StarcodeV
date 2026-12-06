/* ============================================================================
 *  mt_search.cu -- trie search + Needleman-Wunsch banded DP (poucet)
 *
 *  CPU equivalent: search(), poucet(), dash() in src/trie.c Starcode v1.4.
 *  The DP recurrence follows poucet() line by line (including the "PAD
 *  exception"); what differs is how the work is split across GPU threads.
 *
 *  ------------------------------------------------------------------------
 *  MAPPING: 1 RUN / THREAD
 *  ------------------------------------------------------------------------
 *  A run is at most R consecutive tasks (query q_0 < q_1 < ...) on the
 *  same trie. Each thread grabs the next run from a global counter
 *  (atomicAdd), so a thread that finishes early immediately picks up new
 *  work and every lane in the warp stays busy.
 *
 *  All 17 band cells live in the thread's own registers. The upper arm of
 *  the band ("common" in poucet) is computed once per node, the lower arm
 *  and middle cell once per child, exactly like the CPU. There is no
 *  exchange between lanes.
 *
 *  ------------------------------------------------------------------------
 *  PREFIX REUSE WITHIN A RUN
 *  ------------------------------------------------------------------------
 *  The band of a node at depth d only depends on the first d characters
 *  of the query. If every query in the run shares a common prefix of
 *  length D, every node at depth <= D has an identical band for all
 *  those queries. So the search is split into two phases:
 *
 *    SHARED  : DFS from the root down to depth D, computed ONCE for the
 *              run. No dash happens in this phase (same as Starcode,
 *              which does not dash while depth <= seed_depth).
 *    PER QUERY: each node that survives at depth D (frontier) becomes a
 *              DFS starting point for q_0, q_1, ..., q_{R-1} in turn.
 *
 *  This is the equivalent of pebbles/trailing in Starcode: a node that
 *  survives at the shared-prefix depth gets reused by the next query.
 *  The difference is that the frontier is not stored in full; each
 *  frontier node is processed right away for all queries in the run
 *  before the shared DFS continues, so per-thread memory stays the size
 *  of a single DFS stack.
 *
 *  ------------------------------------------------------------------------
 *  DFS STACK
 *  ------------------------------------------------------------------------
 *  The active node (index, 8-character trail, depth, remaining children,
 *  and its band) lives in registers. A node is only pushed to the stack
 *  if it still has unvisited children; chains of single-child nodes
 *  (which make up most of the trie below depth log4(m)) are walked
 *  without touching stack memory at all.
 *
 *  Dash runs one step per main loop iteration, so a lane that is dashing
 *  does not hold up other lanes in the warp for more than one iteration.
 * ========================================================================== */
#include "scmt.cuh"

#define TAU   TAU_MAX
#define STK   (MAX_HEIGHT + 2)

/* --------------------------------------------------------------------------
 *  upper_arm -- upper arm of the band for all children of a node (poucet's
 *    common[]).
 *    P    : node's band (index TAU + a, a = -8..8)
 *    dp   : node depth; children are at dp + 1
 *    q    : altranslate code of the query (0-indexed), q[dp] = arg.query[dp+1]
 *  Result: U[a] for a = 1..8, becomes cell +a of each child's band.
 * ------------------------------------------------------------------------ */
SC_DEV static inline void upper_arm(const int32_t *P, int32_t dp, int32_t maxa,
                                    uint32_t path, const int8_t *q,
                                    int32_t *U)
{
  int32_t cur_col[TAU + 1];
#pragma unroll
  for (int32_t k = 0; k <= TAU; ++k) cur_col[k] = k + 1;
  if (maxa > 0) {
    const int32_t qd   = q[dp];
    const int32_t qdm1 = q[dp - 1];
#pragma unroll
    for (int32_t a = TAU; a >= 1; --a) {
      if (a <= maxa) {
        /* PAD exception: if the previous query character was PAD, the start
         * of the alignment incurs no cost. */
        const int32_t prev_diag = (a == maxa && qdm1 == PAD) ? 0 : P[TAU + a];
        const int32_t sub_cost = prev_diag + ((int32_t)((path >> (4 * (a - 1))) & 15u) != qd);
        const int32_t shift_cost = sc_min(P[TAU + a - 1], cur_col[a]) + 1;
        cur_col[a - 1] = sc_min(sub_cost, shift_cost);
      }
    }
  }
#pragma unroll
  for (int32_t a = 1; a <= TAU; ++a) U[a] = cur_col[a - 1];
}

/* --------------------------------------------------------------------------
 *  child_band -- band of a child with character c: lower arm + middle cell.
 *  Cells with |a| > maxa get value |a|, same as Starcode's cache init.
 * ------------------------------------------------------------------------ */
SC_DEV static inline void child_band(const int32_t *P, const int32_t *U,
                                     int32_t depth, int32_t maxa, uint32_t path,
                                     int32_t c, const int8_t *q, int32_t *C)
{
#pragma unroll
  for (int32_t a = 1; a <= TAU; ++a) { C[TAU + a] = U[a]; C[TAU - a] = a; }
  if (maxa > 0) {
#pragma unroll
    for (int32_t a = TAU; a >= 1; --a) {
      if (a <= maxa) {
        /* PAD exception on the lower arm: if the node is right after a PAD,
         * cell -maxa starts at zero. */
        const int32_t prev_cell = (a == maxa && (path & 15u) == PAD) ? 0 : P[TAU - a];
        const int32_t sub_cost = prev_cell + (c != q[depth - a]);
        const int32_t neighbor_cell = (a == maxa || a == TAU) ? (maxa + 1) : C[TAU - a - 1];
        const int32_t indel_cost = sc_min(P[TAU - a + 1], neighbor_cell) + 1;
        C[TAU - a] = sc_min(sub_cost, indel_cost);
      }
    }
  }
  const int32_t sub_cost = P[TAU] + (c != q[depth]);
  const int32_t indel_cost = sc_min(C[TAU - 1], C[TAU + 1]) + 1;
  C[TAU] = sc_min(sub_cost, indel_cost);
}

/* The 17-cell band is packed 1 byte per cell into 5 32-bit words for the stack. */
SC_DEV static inline void band_store(uint32_t *w, const int32_t *P)
{
#pragma unroll
  for (int32_t k = 0; k < 4; ++k)
    w[k] = (uint32_t)P[4 * k] | ((uint32_t)P[4 * k + 1] << 8)
         | ((uint32_t)P[4 * k + 2] << 16) | ((uint32_t)P[4 * k + 3] << 24);
  w[4] = (uint32_t)P[16];
}
SC_DEV static inline void band_load(const uint32_t *w, int32_t *P)
{
#pragma unroll
  for (int32_t k = 0; k < 4; ++k) {
    const uint32_t x = w[k];
    P[4 * k]     = (int32_t)(x & 255u);
    P[4 * k + 1] = (int32_t)((x >> 8) & 255u);
    P[4 * k + 2] = (int32_t)((x >> 16) & 255u);
    P[4 * k + 3] = (int32_t)(x >> 24);
  }
  P[16] = (int32_t)w[4];
}

/* Hit accepted: edge (sid, mid). Each pair is found exactly once
 * (by the larger seqid), so the degree of both endpoints goes up by one. */
SC_DEV static inline void accept_hit(int32_t *parent, int32_t *degree,
                                     int32_t sid, int32_t mid)
{
  atomicAdd(&degree[sid], 1);
  atomicAdd(&degree[mid], 1);
  uf_union(parent, sid, mid);
}

/* ==========================================================================
 *  SEARCH KERNEL
 * ========================================================================== */
/*  KM_MINB = minimum number of blocks per SM requested from the compiler.
 *  A larger value forces fewer registers per thread (occupancy goes up),
 *  at the risk of spilling to local memory.                              */
#ifndef KM_MINB
#  define KM_MINB 4
#endif
#if defined(STARCODE_CPU_SHIM)
#  define KM_BOUNDS
#else
#  define KM_BOUNDS __launch_bounds__(128, KM_MINB)
#endif

SC_KERNEL KM_BOUNDS km_search(TrieSet ts, const int8_t * SC_RESTRICT qcode, int32_t tau,
                    const uint64_t *task, const int64_t *run_start,
                    int64_t nrun, unsigned long long *next_run,
                    int32_t *parent, int32_t *degree, WorkCount *wc)
{
  const int32_t h = ts.height;

  /* DFS stack (thread local memory) */
  uint32_t st_node[STK], st_path[STK], st_meta[STK];
  uint32_t st_band[STK][5];

  unsigned long long c_nodes = 0, c_shared = 0, c_dash = 0, c_hits = 0,
                     c_tasks = 0, c_runs = 0;

  for (;;) {
    const unsigned long long run_idx = atomicAdd(next_run, 1ull);
    if ((int64_t)run_idx >= nrun) break;
    const int64_t k0 = run_start[run_idx];
    const int32_t R  = (int32_t)(run_start[run_idx + 1] - k0);
    const uint64_t tk0 = task[k0];
    const uint32_t *nw = ts.nw + ts.toff[TASK_TRIE(tk0)];
    const int8_t   *q0 = qcode + (int64_t)TASK_SID(tk0) * h;

    /* shared prefix depth D = min_r LCP(q_0, q_r), at most h-1 */
    int32_t D = 0;
    if (R > 1) {
      D = h - 1;
      for (int32_t r = 1; r < R && D > 0; ++r) {
        const int8_t *qr = qcode + (int64_t)TASK_SID(task[k0 + r]) * h;
        int32_t l = 0;
        while (l < D && qr[l] == q0[l]) ++l;
        D = l;
      }
    }
    ++c_runs; c_tasks += (unsigned long long)R;

    /* ---- search state ---- */
    bool     shared = (D > 0);       /* shared phase                       */
    int32_t  r      = 0;             /* active query in the per-query phase */
    int32_t  sid    = TASK_SID(tk0);
    const int8_t *q = q0;

    int32_t  P[BAND], U[TAU + 1], C[BAND];
    int32_t  FB[BAND];               /* frontier node's band               */
    uint32_t f_node = 0, f_path = 0;

    uint32_t cur = 0, cw = SC_LDG(&nw[0]), path = 0, rem = cw & 63u;
    int32_t  dp = 0;
#pragma unroll
    for (int32_t a = -TAU; a <= TAU; ++a) P[TAU + a] = a < 0 ? -a : a;
    if (!shared) {                   /* frontier = root                    */
#pragma unroll
      for (int32_t a = 0; a < BAND; ++a) FB[a] = P[a];
    }
    int32_t maxa = 0;
    upper_arm(P, dp, maxa, path, q, U);

    int32_t sp = 0, base = 0;
    bool     dashing = false;
    uint32_t dnode = 0;
    int32_t  ddp = 0;

    for (;;) {
      /* ---------------- one dash step ---------------- */
      if (dashing) {
        if (ddp == h) {
          const int32_t mid = (int32_t)nw[dnode];
          if (mid < sid) { accept_hit(parent, degree, sid, mid); ++c_hits; }
          dashing = false;
          continue;
        }
        ++c_dash;
        const int32_t  cc = q[ddp];
        const uint32_t w  = SC_LDG(&nw[dnode]);
        if (cc > 4 || !((w >> cc) & 1u)) { dashing = false; continue; }
        dnode = (w >> NODE_MASK_BITS) + __popc(w & 63u & ((1u << cc) - 1u));
        ++ddp;
        continue;
      }

      /* ---------------- active node exhausted: pop ---------------- */
      if (rem == 0) {
        if (sp > base) {
          --sp;
          cur  = st_node[sp];
          path = st_path[sp];
          dp   = (int32_t)(st_meta[sp] & 0xFFFFu);
          rem  = st_meta[sp] >> 16;
          cw   = SC_LDG(&nw[cur]);
          band_load(st_band[sp], P);
          maxa = sc_min(dp, tau);
          upper_arm(P, dp, maxa, path, q, U);
          continue;
        }
        if (!shared) {
          /* frontier subtree done for query r -> next query */
          if (++r < R) {
            sid  = TASK_SID(task[k0 + r]);
            q    = qcode + (int64_t)sid * h;
            cur  = f_node; cw = SC_LDG(&nw[cur]); path = f_path; dp = D;
            rem  = cw & 63u;
#pragma unroll
            for (int32_t a = 0; a < BAND; ++a) P[a] = FB[a];
            maxa = sc_min(dp, tau);
            upper_arm(P, dp, maxa, path, q, U);
            continue;
          }
          if (D > 0) {
            /* all queries done at this frontier node: go back to the shared
             * phase and continue the shared DFS */
            shared = true; base = 0; r = 0;
            sid = TASK_SID(tk0); q = q0;
            if (sp > 0) {
              --sp;
              cur  = st_node[sp];
              path = st_path[sp];
              dp   = (int32_t)(st_meta[sp] & 0xFFFFu);
              rem  = st_meta[sp] >> 16;
              cw   = SC_LDG(&nw[cur]);
              band_load(st_band[sp], P);
              maxa = sc_min(dp, tau);
              upper_arm(P, dp, maxa, path, q, U);
              continue;
            }
          }
        }
        break;                                       /* run done            */
      }

      /* ---------------- visit next child ---------------- */
      const int32_t c = __ffs(rem) - 1;
      rem &= rem - 1u;
      const uint32_t child = (cw >> NODE_MASK_BITS)
                           + __popc(cw & 63u & ((1u << c) - 1u));
      child_band(P, U, dp, maxa, path, c, q, C);
      ++c_nodes; if (shared) ++c_shared;

      /* CPU: if (ccache[0] > arg.tau) continue; */
      if (C[TAU] > tau) continue;

      /* CPU: if (depth == arg.height) -> hit */
      if (dp + 1 == h) {
        const int32_t mid = (int32_t)nw[child];
        if (mid < sid && C[TAU] >= 1) { accept_hit(parent, degree, sid, mid); ++c_hits; }
        continue;
      }

      const uint32_t cpath = (path << 4) | (uint32_t)c;

      if (shared && dp + 1 == D) {
        /* frontier node: start per-query phase from this node */
        if (rem) {
          st_node[sp] = cur; st_path[sp] = path;
          st_meta[sp] = (uint32_t)dp | (rem << 16);
          band_store(st_band[sp], P);
          ++sp;
        }
        base = sp; shared = false; r = 0;
        f_node = child; f_path = cpath;
#pragma unroll
        for (int32_t a = 0; a < BAND; ++a) { FB[a] = C[a]; P[a] = C[a]; }
        cur = child; cw = SC_LDG(&nw[cur]); path = cpath; dp = D; rem = cw & 63u;
        maxa = sc_min(dp, tau);
        upper_arm(P, dp, maxa, path, q, U);
        continue;
      }

      if (!shared) {
        /* CPU: can_dash -- every cell |a| <= maxa is already >= tau */
        bool can_dash = true;
#pragma unroll
        for (int32_t a = -TAU; a <= TAU; ++a) {
          const int32_t aa = a < 0 ? -a : a;
          if (aa <= maxa && C[TAU + a] < tau) can_dash = false;
        }
        if (can_dash) {
          dashing = true; dnode = child; ddp = dp + 1;
          continue;
        }
      }

      /* CPU: poucet(child, depth+1, arg) -> go down one level */
      if (rem) {
        st_node[sp] = cur; st_path[sp] = path;
        st_meta[sp] = (uint32_t)dp | (rem << 16);
        band_store(st_band[sp], P);
        ++sp;
      }
#pragma unroll
      for (int32_t a = 0; a < BAND; ++a) P[a] = C[a];
      cur = child; cw = SC_LDG(&nw[cur]); path = cpath; ++dp; rem = cw & 63u;
      maxa = sc_min(dp, tau);
      upper_arm(P, dp, maxa, path, q, U);
    }
  }

  atomicAdd(&wc->nodes,  c_nodes);
  atomicAdd(&wc->shared, c_shared);
  atomicAdd(&wc->dash,   c_dash);
  atomicAdd(&wc->hits,   c_hits);
  atomicAdd(&wc->tasks,  c_tasks);
  atomicAdd(&wc->runs,   c_runs);
}
