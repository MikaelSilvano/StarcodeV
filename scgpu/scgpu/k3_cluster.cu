/* ============================================================================
 *  k3_cluster.cu -- KERNEL 3: Clustering Connected Components
 *
 *  CPU equivalent: connected_components() + compute_clusters() in src/starcode.c.
 *  On the CPU connected components are found with recursive DFS per strand --
 *  purely sequential. On the GPU that pattern is replaced with parallel
 *  UNION-FIND (disjoint set union) using two standard techniques:
 *
 *    (a) root-by-min      : the component root is always the smallest index,
 *                           so the result is DETERMINISTIC regardless of edge
 *                           processing order (GPU atomic ordering is not
 *                           guaranteed).
 *    (b) path compression  : find() shortens the parent[] chain via atomicCAS
 *                           so tree depth stays ~O(1) amortized.
 *
 *  Parallel mapping:
 *    k3_init_parent : 1 thread / strand    -> parent[i] = i
 *    k3_union_edges : 1 thread / EDGE      -> union(u, v)
 *    k3_flatten     : 1 thread / strand    -> parent[i] = find(i) (final label)
 *
 *  Centroid selection & cluster weight (compute_clusters on the CPU) are also
 *  parallelized as a per-component reduction in 4 atomic passes:
 *    k3_sum_count   : csum[root]  += count[i]        (cluster weight)
 *    k3_max_count   : bcount[root] = max count[i]
 *    k3_max_degree  : bdeg[root]   = max degree[i] among count winners
 *    k3_pick        : centroid[root] = min i among count & degree winners
 *
 *  CPU centroid rule: largest count, tie-break by largest edge_count. If still
 *  tied, the CPU uses its DFS visit order; that order has no parallel
 *  equivalent, so the GPU uses the smallest index instead (deterministic).
 *  The difference only affects which strand is picked as the REPRESENTATIVE,
 *  not cluster MEMBERSHIP -- this is reported separately in validation.
 * ========================================================================== */
#include "starcode_gpu.cuh"

/* --------------------------------------------------------------------------
 *  find with path compression (atomicCAS)
 * ------------------------------------------------------------------------ */
SC_DEV static inline int32_t uf_find(int32_t *parent, int32_t x)
{
  while (parent[x] != x) {
    int32_t p = parent[x];
    int32_t g = parent[p];
    if (p != g) atomicCAS(&parent[x], p, g);   /* jump to grandparent */
    x = g;
  }
  return x;
}

/* --------------------------------------------------------------------------
 *  union with root-by-min
 * ------------------------------------------------------------------------ */
SC_DEV static inline void uf_union(int32_t *parent, int32_t a, int32_t b)
{
  for (;;) {
    a = uf_find(parent, a);
    b = uf_find(parent, b);
    if (a == b) return;
    if (a > b) { int32_t t = a; a = b; b = t; }   /* a = smaller root */
    if (atomicCAS(&parent[b], b, a) == b) return;
    /* failed: root b already changed -> retry */
  }
}

/* ========================================================================== */
SC_KERNEL k3_init_parent(int32_t *parent, int32_t nseq)
{
  for (int32_t i = SC_TID(); i < nseq; i += SC_NTHREAD()) parent[i] = i;
}

SC_KERNEL k3_union_edges(const Edge *edges, int32_t nedges, int32_t *parent)
{
  for (int32_t e = SC_TID(); e < nedges; e += SC_NTHREAD())
    uf_union(parent, edges[e].u, edges[e].v);
}

SC_KERNEL k3_flatten(int32_t *parent, int32_t nseq)
{
  for (int32_t i = SC_TID(); i < nseq; i += SC_NTHREAD())
    parent[i] = uf_find(parent, i);
}

/* ---------------- per-component reduction: weight & centroid ------------- */
SC_KERNEL k3_sum_count(const int32_t *parent, const int32_t *count,
                       int32_t nseq, int32_t *csum)
{
  for (int32_t i = SC_TID(); i < nseq; i += SC_NTHREAD())
    atomicAdd(&csum[parent[i]], count[i]);
}

SC_KERNEL k3_max_count(const int32_t *parent, const int32_t *count,
                       int32_t nseq, int32_t *best_count)
{
  for (int32_t i = SC_TID(); i < nseq; i += SC_NTHREAD())
    atomicMax(&best_count[parent[i]], count[i]);
}

SC_KERNEL k3_max_degree(const int32_t *parent, const int32_t *count,
                        const int32_t *degree, int32_t nseq,
                        const int32_t *bcount, int32_t *bdeg)
{
  for (int32_t i = SC_TID(); i < nseq; i += SC_NTHREAD()) {
    int32_t r = parent[i];
    if (count[i] == bcount[r]) atomicMax(&bdeg[r], degree[i]);
  }
}

SC_KERNEL k3_pick(const int32_t *parent, const int32_t *count,
                  const int32_t *degree, int32_t nseq,
                  const int32_t *best_count, const int32_t *best_degree,
                  int32_t *centroid)
{
  for (int32_t i = SC_TID(); i < nseq; i += SC_NTHREAD()) {
    int32_t r = parent[i];
    if (count[i] == best_count[r] && degree[i] == best_degree[r])
      atomicMin(&centroid[r], i);
  }
}
