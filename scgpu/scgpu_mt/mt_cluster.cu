/* ============================================================================
 *  mt_cluster.cu -- Connected components and centroid selection
 *
 *  Edges are already merged during traversal (uf_union in mt_search.cu), so
 *  here we just need:
 *
 *    kc_init_parent : parent[i] = i                     (before traversal)
 *    kc_flatten     : parent[i] = find(i)               (final label)
 *    kc_sum_count   : csum[root]  += count[i]           (cluster weight)
 *    kc_max_count   : bcount[root] = max count[i]
 *    kc_max_degree  : bdeg[root]   = max degree[i] among count winners
 *    kc_pick        : centroid[root] = min i among count & degree winners
 *
 *  Centroid rule: highest count, then highest edge count. On a further
 *  tie, the CPU uses DFS visit order, which has no parallel equivalent,
 *  so the GPU uses the smallest index instead (deterministic). This only
 *  affects which sequence represents the cluster, not cluster membership.
 * ========================================================================== */
#include "scmt.cuh"

SC_KERNEL kc_init_parent(int32_t *parent, int32_t n)
{
  for (int64_t i = SC_TID(); i < n; i += SC_NTHREAD()) parent[i] = (int32_t)i;
}

SC_KERNEL kc_flatten(int32_t *parent, int32_t n)
{
  for (int64_t i = SC_TID(); i < n; i += SC_NTHREAD())
    parent[i] = uf_find(parent, (int32_t)i);
}

SC_KERNEL kc_sum_count(const int32_t *parent, const int32_t *count,
                       int32_t n, int32_t *csum)
{
  for (int64_t i = SC_TID(); i < n; i += SC_NTHREAD())
    atomicAdd(&csum[parent[i]], count[i]);
}

SC_KERNEL kc_max_count(const int32_t *parent, const int32_t *count,
                       int32_t n, int32_t *best_count)
{
  for (int64_t i = SC_TID(); i < n; i += SC_NTHREAD())
    atomicMax(&best_count[parent[i]], count[i]);
}

SC_KERNEL kc_max_degree(const int32_t *parent, const int32_t *count,
                        const int32_t *degree, int32_t n,
                        const int32_t *root_val_count, int32_t *root_max_deg)
{
  for (int64_t i = SC_TID(); i < n; i += SC_NTHREAD()) {
    const int32_t r = parent[i];
    if (count[i] == root_val_count[r]) atomicMax(&root_max_deg[r], degree[i]);
  }
}

SC_KERNEL kc_pick(const int32_t *parent, const int32_t *count,
                  const int32_t *degree, int32_t n,
                  const int32_t *bcount, const int32_t *bdeg,
                  int32_t *centroid)
{
  for (int64_t i = SC_TID(); i < n; i += SC_NTHREAD()) {
    const int32_t r = parent[i];
    if (count[i] == bcount[r] && degree[i] == bdeg[r])
      atomicMin(&centroid[r], (int32_t)i);
  }
}
