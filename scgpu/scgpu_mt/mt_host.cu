/* ============================================================================
 *  mt_host.cu -- Host driver for Starcode-GPU multi-trie (SC-GPU-MT)
 *
 *  Flow:
 *    1. Read reads file, dedup, sort like seqsort()                  (host)
 *    2. Left-pad to max length + median length                       (host)
 *    3. Split strings into T blocks and build one trie per block     (host)
 *    4. Transfer H->D: string codes, query codes, trie, count
 *    5. Inverted k-mer index + directory                             (device)
 *    6. Count then fill task list (query, trie) that pass the        (device)
 *       filter; sort by (trie, query) and split into runs
 *    7. Trie search + atomic union-find                              (device)
 *    8. Connected components + centroid                               (device)
 *    9. Transfer D->H + write output                                 (host)
 *
 *  Steps 6-7 run per query batch if the task list exceeds
 *  --task-cap, so GPU memory for tasks stays bounded.
 *
 *  Output follows the Starcode --print-clusters format:
 *      <centroid>\t<count>\t<centroid>,<member>,...
 *  sorted descending by count.
 *
 *  Usage:
 *      starcode_gpu_mt -i reads.txt -d TAU [-o out.txt] [--tries T]
 *                      [--trie-size M] [--run R] [--task-cap N]
 *                      [--host-threads N] [--metrics m.json] [-q]
 * ========================================================================== */
#include "scmt.cuh"
#include <string>
#include <vector>
#include <algorithm>
#include <numeric>
#include <thread>
#include <atomic>
#include <map>
#include <cstdarg>
#include <ctime>
#include <chrono>
#include <sys/resource.h>
#include <functional>

#if !defined(STARCODE_CPU_SHIM)
#  include <thrust/device_ptr.h>
#  include <thrust/sort.h>
#  include <thrust/reduce.h>
#  include <thrust/copy.h>
#  include <thrust/scan.h>
#  include <thrust/iterator/counting_iterator.h>
#  include <thrust/execution_policy.h>
#endif

#if !defined(STARCODE_CPU_SHIM)
struct EqU64  { __host__ __device__ bool    operator()(uint64_t a, uint64_t b) const { return a == b; } };
struct MinI32 { __host__ __device__ int32_t operator()(int32_t a, int32_t b) const { return a < b ? a : b; } };
struct NonZero{ __host__ __device__ bool    operator()(int32_t x) const { return x != 0; } };
struct MaxI64 { __host__ __device__ int64_t operator()(int64_t a, int64_t b) const { return a > b ? a : b; } };
#endif


/* ------------------------------------------------------------- utils --- */
static int sc_quiet = 0;
static void sc_log(const char *fmt, ...)
{
  if (sc_quiet) return;
  va_list ap; va_start(ap, fmt); vfprintf(stderr, fmt, ap); va_end(ap);
}

static double now_ms(void)
{
  return std::chrono::duration<double, std::milli>(
           std::chrono::steady_clock::now().time_since_epoch()).count();
}

static double host_peak_rss_mb(void)
{
  struct rusage ru;
  if (getrusage(RUSAGE_SELF, &ru) != 0) return 0.0;
#if defined(__APPLE__)
  return ru.ru_maxrss / 1048576.0;
#else
  return ru.ru_maxrss / 1024.0;
#endif
}

/*  VRAM tracker: each allocation is recorded per pointer so sc_vram_peak
 *  is the peak concurrent usage, not the sum of all allocations. Temp
 *  memory used by the sort library isn't tracked here; the official
 *  peak number comes from Nsight Systems (CUDA_GPU_MEMORY_USAGE_EVENTS). */
static std::map<void*, size_t> sc_alloc_sz;
static size_t sc_vram_cur = 0, sc_vram_peak = 0;

template <typename T>
static void dalloc(T **p, size_t count)
{
  size_t n = count * sizeof(T);
  if (n == 0) n = sizeof(T);
  CUDA_CHECK(cudaMalloc((void**)p, n));
  sc_alloc_sz[(void*)*p] = n;
  sc_vram_cur += n;
  if (sc_vram_cur > sc_vram_peak) sc_vram_peak = sc_vram_cur;
}
template <typename T>
static void dfree(T *&p)
{
  if (!p) return;
  auto it = sc_alloc_sz.find((void*)p);
  if (it != sc_alloc_sz.end()) { sc_vram_cur -= it->second; sc_alloc_sz.erase(it); }
  CUDA_CHECK(cudaFree((void*)p));
  p = NULL;
}

/* -------------------------------------------- bulk operations on device */
/*  Sort and reduce use Thrust on the GPU; the CPU shim uses the
 *  equivalent from the standard C++ library.                              */
static void dev_sort_kv(uint64_t *k, int32_t *v, int64_t n)
{
#if defined(STARCODE_CPU_SHIM)
  std::vector<std::pair<uint64_t,int32_t>> t((size_t)n);
  for (int64_t i = 0; i < n; ++i) t[i] = std::make_pair(k[i], v[i]);
  std::sort(t.begin(), t.end());
  for (int64_t i = 0; i < n; ++i) { k[i] = t[i].first; v[i] = t[i].second; }
#else
  thrust::sort_by_key(thrust::device, thrust::device_pointer_cast(k),
                      thrust::device_pointer_cast(k + n),
                      thrust::device_pointer_cast(v));
#endif
}

/* sorted keys -> unique keys + min value per key; return the count */
static int64_t dev_unique_min(const uint64_t *k, const int32_t *v, int64_t n,
                              uint64_t *uk, int32_t *uv)
{
#if defined(STARCODE_CPU_SHIM)
  int64_t m = 0;
  for (int64_t i = 0; i < n; ++i) {
    if (m > 0 && uk[m - 1] == k[i]) { if (v[i] < uv[m - 1]) uv[m - 1] = v[i]; }
    else { uk[m] = k[i]; uv[m] = v[i]; ++m; }
  }
  return m;
#else
  auto e = thrust::reduce_by_key(thrust::device,
             thrust::device_pointer_cast(k), thrust::device_pointer_cast(k + n),
             thrust::device_pointer_cast(v),
             thrust::device_pointer_cast(uk), thrust::device_pointer_cast(uv),
             EqU64(), MinI32());
  return (int64_t)(e.first - thrust::device_pointer_cast(uk));
#endif
}

static void dev_sort_u64(uint64_t *k, int64_t n)
{
#if defined(STARCODE_CPU_SHIM)
  std::sort(k, k + n);
#else
  thrust::sort(thrust::device, thrust::device_pointer_cast(k),
               thrust::device_pointer_cast(k + n));
#endif
}

/* inclusive max scan in place */
static void dev_scan_max(int64_t *x, int64_t n)
{
#if defined(STARCODE_CPU_SHIM)
  for (int64_t i = 1; i < n; ++i) if (x[i - 1] > x[i]) x[i] = x[i - 1];
#else
  thrust::inclusive_scan(thrust::device, thrust::device_pointer_cast(x),
                         thrust::device_pointer_cast(x + n),
                         thrust::device_pointer_cast(x), MaxI64());
#endif
}

/* positions k where flag[k] != 0, written in order to out; return count */
static int64_t dev_select(const int32_t *flag, int64_t n, int64_t *out)
{
#if defined(STARCODE_CPU_SHIM)
  int64_t m = 0;
  for (int64_t i = 0; i < n; ++i) if (flag[i]) out[m++] = i;
  return m;
#else
  auto e = thrust::copy_if(thrust::device,
             thrust::counting_iterator<int64_t>(0),
             thrust::counting_iterator<int64_t>(n),
             thrust::device_pointer_cast(flag),
             thrust::device_pointer_cast(out),
             NonZero());
  return (int64_t)(e - thrust::device_pointer_cast(out));
#endif
}

/* ------------------------------------------------------ kernel launches */
#if defined(STARCODE_CPU_SHIM)
#  define LAUNCH_N(nthr, k, ...) LAUNCH((nthr), k, __VA_ARGS__)
#else
static int g_nsm = 1;
#  define LAUNCH_N(nthr, k, ...) do {                                         \
     int64_t _n = (int64_t)(nthr); if (_n < 1) _n = 1;                       \
     int64_t _b = (_n + 255) / 256;                                           \
     if (_b > (int64_t)g_nsm * 64) _b = (int64_t)g_nsm * 64;                  \
     k<<<(unsigned)_b, 256>>>(__VA_ARGS__);                                   \
   } while (0)
#endif

/* ==========================================================================
 *  STEP 1-2 -- read, dedup, sort
 *
 *  Final order matches Starcode's seqsort(): length ascending, then
 *  lexicographic (unsigned byte). This order determines the seqid for
 *  the whole pipeline.
 *
 *  The file is read whole into one buffer. Each line becomes a record
 *  (pointer, length, count) without copying the string. Dedup uses a
 *  hash table partitioned by hash value, one partition per host thread,
 *  then only the unique strings are sorted (parallel sort per chunk,
 *  then merged).
 * ========================================================================== */
struct Rec { const char *p; uint32_t len; int32_t count; uint64_t hash; };

static inline uint64_t hash_bytes(const char *p, uint32_t n)
{
  uint64_t x = 1469598103934665603ull ^ (uint64_t)n;     /* FNV-1a 64 bit */
  for (uint32_t i = 0; i < n; ++i) { x ^= (unsigned char)p[i]; x *= 1099511628211ull; }
  x ^= x >> 29; x *= 0xbf58476d1ce4e5b9ull; x ^= x >> 32;
  return x;
}

static inline bool rec_lt(const Rec &a, const Rec &b)
{
  if (a.len != b.len) return a.len < b.len;
  return memcmp(a.p, b.p, a.len) < 0;
}

static void par_for(int nthr, const std::function<void(int)> &f)
{
  std::vector<std::thread> pool;
  for (int k = 0; k < nthr; ++k) pool.emplace_back(f, k);
  for (auto &th : pool) th.join();
}

static std::vector<Rec> read_and_dedup(const char *path, int nthr, int64_t *nreads_out,
                                       char **buf_out)
{
  FILE *f = fopen(path, "rb");
  if (!f) { fprintf(stderr, "error: cannot open %s\n", path); exit(1); }
  fseek(f, 0, SEEK_END); const long long file_size = ftell(f); fseek(f, 0, SEEK_SET);
  char *buf = (char *)malloc((size_t)file_size + 2);
  if (!buf) { fprintf(stderr, "error: not enough host memory\n"); exit(1); }
  const size_t got = fread(buf, 1, (size_t)file_size, f);
  fclose(f);
  buf[got] = '\n'; buf[got + 1] = 0;
  *buf_out = buf;

  /* newline-bounded chunk, one per thread */
  std::vector<size_t> cut(nthr + 1, 0);
  cut[nthr] = got;
  for (int k = 1; k < nthr; ++k) {
    size_t c = got * (size_t)k / (size_t)nthr;
    while (c < got && buf[c] != '\n') ++c;
    cut[k] = (c < got) ? c + 1 : got;
    if (cut[k] < cut[k - 1]) cut[k] = cut[k - 1];
  }
  std::vector<std::vector<Rec>> part(nthr);
  std::vector<int64_t> nr(nthr, 0);
  par_for(nthr, [&](int k) {
    size_t i = cut[k];
    const size_t e = cut[k + 1];
    std::vector<Rec> &v = part[k];
    while (i < e) {
      size_t j = i; while (j < e && buf[j] != '\n') ++j;
      size_t L = j - i;
      while (L > 0 && (buf[i + L - 1] == '\r')) --L;
      if (L > 0) {
        Rec r; r.p = buf + i; r.count = 1;
        const char *tab = (const char *)memchr(buf + i, '\t', L);
        if (tab) {
          const size_t name_len = (size_t)(tab - (buf + i));
          r.count = atoi(tab + 1); if (r.count < 1) r.count = 1;
          L = name_len;
        }
        if (L > 0) {
          r.len = (uint32_t)L; r.hash = hash_bytes(r.p, r.len);
          v.push_back(r); nr[k] += r.count;
        }
      }
      i = j + 1;
    }
  });
  int64_t nreads = 0; for (int k = 0; k < nthr; ++k) nreads += nr[k];
  *nreads_out = nreads;

  /* dedup: partition p handles records with hash % P == p */
  std::vector<std::vector<Rec>> uniq(nthr);
  par_for(nthr, [&](int p) {
    size_t cnt = 0;
    for (int k = 0; k < nthr; ++k) for (const Rec &r : part[k]) if ((int)(r.hash % (uint64_t)nthr) == p) ++cnt;
    size_t cap = 16; while (cap < cnt * 2) cap <<= 1;
    std::vector<int64_t> tab(cap, -1);
    std::vector<Rec> &u = uniq[p];
    u.reserve(cnt / 2 + 16);
    for (int k = 0; k < nthr; ++k) for (const Rec &r : part[k]) {
      if ((int)(r.hash % (uint64_t)nthr) != p) continue;
      size_t s = (size_t)(r.hash >> 7) & (cap - 1);
      for (;;) {
        const int64_t x = tab[s];
        if (x < 0) { tab[s] = (int64_t)u.size(); u.push_back(r); break; }
        Rec &o = u[(size_t)x];
        if (o.hash == r.hash && o.len == r.len && memcmp(o.p, r.p, r.len) == 0) { o.count += r.count; break; }
        s = (s + 1) & (cap - 1);
      }
    }
  });
  std::vector<std::vector<Rec>>().swap(part);

  /* parallel sort: each partition sorted on its own, then merged */
  par_for(nthr, [&](int p) { std::sort(uniq[p].begin(), uniq[p].end(), rec_lt); });
  while (uniq.size() > 1) {
    const size_t m = uniq.size();
    std::vector<std::vector<Rec>> nxt((m + 1) / 2);
    par_for((int)(m / 2), [&](int k) {
      std::vector<Rec> &a = uniq[2 * k], &b = uniq[2 * k + 1];
      nxt[k].resize(a.size() + b.size());
      std::merge(a.begin(), a.end(), b.begin(), b.end(), nxt[k].begin(), rec_lt);
      std::vector<Rec>().swap(a); std::vector<Rec>().swap(b);
    });
    if (m & 1) nxt[m / 2].swap(uniq[m - 1]);
    uniq.swap(nxt);
  }
  return uniq.empty() ? std::vector<Rec>() : uniq[0];
}

/* ==========================================================================
 *  STEP 3 -- one trie per block
 *
 *  Strings in a block are sorted by their translate code, then the trie
 *  is built level by level from the LCP of adjacent strings: the node
 *  at depth d corresponds to the first string j of a group of strings
 *  sharing d leading characters, i.e. j where LCP(j-1, j) < d. That
 *  node's children are depth d+1 nodes that initially fall within the
 *  group's range; because of the code ordering, children naturally come
 *  out sorted by increasing character and adjacent.
 *
 *  Complexity O(m * height) per trie; tries are built in parallel by
 *  --host-threads threads.
 * ========================================================================== */
struct OneTrie { std::vector<uint32_t> nw; };

static void build_one_trie(const int8_t *code, int32_t h, int32_t lo, int32_t hi,
                           OneTrie &out, std::atomic<int> &err)
{
  const int32_t m = hi - lo;
  std::vector<int32_t> idx(m);
  for (int32_t j = 0; j < m; ++j) idx[j] = lo + j;
  std::sort(idx.begin(), idx.end(), [&](int32_t a, int32_t b) {
    return memcmp(code + (int64_t)a * h, code + (int64_t)b * h, (size_t)h) < 0;
  });

  /* lcp[j] = LCP(string j-1, string j) in code order; lcp[0] = -1 */
  std::vector<int32_t> lcp(m);
  lcp[0] = -1;
  for (int32_t j = 1; j < m; ++j) {
    const int8_t *a = code + (int64_t)idx[j - 1] * h, *b = code + (int64_t)idx[j] * h;
    int32_t l = 0; while (l < h && a[l] == b[l]) ++l;
    if (l >= h) { err = 1; return; }                /* duplicate strings */
    lcp[j] = l;
  }
  /* new group start per depth: byd[d] = {j : lcp[j] == d} (sorted) */
  std::vector<int32_t> cntd(h + 1, 0);
  for (int32_t j = 1; j < m; ++j) cntd[lcp[j]]++;
  std::vector<int32_t> offd(h + 2, 0);
  for (int32_t d = 0; d <= h; ++d) offd[d + 1] = offd[d] + cntd[d];
  std::vector<int32_t> byd(offd[h + 1]);
  { std::vector<int32_t> fill(offd.begin(), offd.end() - 1);
    for (int32_t j = 1; j < m; ++j) byd[fill[lcp[j]]++] = j; }

  /* total node count = sum_d |S_d|; |S_{d+1}| = |S_d| + cntd[d] */
  int64_t total = 0; { int64_t sz = 1; for (int32_t d = 0; d <= h; ++d) { total += sz; sz += cntd[d]; } }
  if (total >= ((int64_t)1 << NODE_BASE_BITS)) { err = 2; return; }
  out.nw.assign((size_t)total, 0u);

  std::vector<int32_t> S(1, 0), S2;
  S.reserve(m); S2.reserve(m);
  int64_t Ld = 0;                                    /* offset of level d   */
  for (int32_t d = 0; d < h; ++d) {
    /* S_{d+1} = sorted union of S_d and byd[d] */
    S2.clear();
    { size_t a = 0; int32_t b = offd[d], seg_end = offd[d + 1];
      while (a < S.size() || b < seg_end) {
        if (b >= seg_end || (a < S.size() && S[a] < byd[b])) S2.push_back(S[a++]);
        else S2.push_back(byd[b++]);
      } }
    const int64_t Ld1 = Ld + (int64_t)S.size();
    size_t p = 0;
    for (size_t a = 0; a < S.size(); ++a) {
      const int32_t s0 = S[a];
      const int32_t s1 = (a + 1 < S.size()) ? S[a + 1] : m;
      while (S2[p] < s0) ++p;                        /* S2[p] == s0        */
      const uint32_t base = (uint32_t)(Ld1 + (int64_t)p);
      uint32_t mask = 0;
      while (p < S2.size() && S2[p] < s1) {
        mask |= 1u << code[(int64_t)idx[S2[p]] * h + d];
        ++p;
      }
      out.nw[(size_t)(Ld + (int64_t)a)] = (base << NODE_MASK_BITS) | mask;
    }
    Ld = Ld1;
    S.swap(S2);
  }
  /* level h: leaves, one per string, holding seqid */
  for (size_t a = 0; a < S.size(); ++a) out.nw[(size_t)(Ld + (int64_t)a)] = (uint32_t)idx[S[a]];
}

/* ==========================================================================
 *  Output structure
 * ========================================================================== */
struct Cluster { int32_t centroid; int32_t count; std::vector<int32_t> members; };
static bool cluster_gt(const Cluster &a, const Cluster &b) { return a.count > b.count; }

static void usage(const char *p)
{
  printf("usage: %s -i reads.txt -d TAU [options]\n", p);
  printf("  -i <file>          input (one string per line, or seq<TAB>count)\n");
  printf("  -d <tau>           Levenshtein distance threshold, 1..%d\n", TAU_MAX);
  printf("  -o <file>          output (default: stdout)\n");
  printf("  --tries <T>        number of tries (default: n / --trie-size)\n");
  printf("  --trie-size <M>    target strings per trie (default 128)\n");
  printf("  --run <R>          consecutive queries per run (prefix reuse, default 4)\n");
  printf("  --run-dmin <D>     min shared prefix for queries to share a run (default 12)\n");
  printf("  --task-cap <N>     max tasks per batch (default 134217728)\n");
  printf("  --host-threads <N> host threads for building tries (default 4)\n");
  printf("  --metrics <f>      write metrics as JSON\n");
  printf("  -q                 silence logs\n");
}

/* ==========================================================================
 *  MAIN
 * ========================================================================== */
int main(int argc, char **argv)
{
  const char *in = NULL, *out = NULL, *metrics = NULL;
  int32_t tau = 0, tries = 0, trie_size = 128, run_len = 4, run_dmin = 12, host_threads = 4;
  int64_t task_cap = (int64_t)1 << 27;

  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "-i") && i + 1 < argc)                  in = argv[++i];
    else if (!strcmp(argv[i], "-o") && i + 1 < argc)             out = argv[++i];
    else if (!strcmp(argv[i], "-d") && i + 1 < argc)             tau = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--tries") && i + 1 < argc)        tries = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--trie-size") && i + 1 < argc)    trie_size = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--run") && i + 1 < argc)          run_len = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--run-dmin") && i + 1 < argc)     run_dmin = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--task-cap") && i + 1 < argc)     task_cap = atoll(argv[++i]);
    else if (!strcmp(argv[i], "--host-threads") && i + 1 < argc) host_threads = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--metrics") && i + 1 < argc)      metrics = argv[++i];
    else if (!strcmp(argv[i], "-q"))                             sc_quiet = 1;
    else if (!strcmp(argv[i], "-h")) { usage(argv[0]); return 0; }
    else { fprintf(stderr, "error: unknown option '%s' (see -h)\n", argv[i]); return 1; }
  }
  if (!in) { fprintf(stderr, "error: -i is required\n"); return 1; }
  if (tau < 1 || tau > TAU_MAX) { fprintf(stderr, "error: -d must be 1..%d\n", TAU_MAX); return 1; }
  if (run_len < 1) run_len = 1;
  if (host_threads < 1) host_threads = 1;
  if (trie_size < 1) trie_size = 1;
  if (task_cap < 1024) task_cap = 1024;

  const double t_all0 = now_ms();
  double t0;

  /* ---- 1-2: read + dedup ---- */
  t0 = now_ms();
  int64_t nreads = 0;
  char *inbuf = NULL;
  std::vector<Rec> useq = read_and_dedup(in, host_threads, &nreads, &inbuf);
  const int32_t n = (int32_t)useq.size();
  if (n == 0) { fprintf(stderr, "error: no strings\n"); return 1; }
  const double t_read = now_ms() - t0;

  /* ---- left-pad to max length + median (pad_useq Starcode) ---- */
  t0 = now_ms();
  int32_t h = 0;
  for (int32_t s = 0; s < n; ++s) h = sc_max(h, (int32_t)useq[s].len);
  if (h > MAX_HEIGHT) { fprintf(stderr, "error: length %d > MAX_HEIGHT %d\n", h, MAX_HEIGHT); return 1; }
  int32_t medianlen = 0;
  {
    std::vector<int64_t> cnt(h + 2, 0);
    for (int32_t s = 0; s < n; ++s) cnt[useq[s].len]++;
    int32_t m = 0; int64_t acc = 0;
    do { acc += cnt[++m]; } while (acc < (int64_t)n / 2 && m < h);
    medianlen = m;
  }
  std::vector<int8_t> code((size_t)n * h), qcode((size_t)n * h);
  std::vector<int32_t> hcount(n);
  par_for(host_threads, [&](int k) {
    for (int32_t s = k; s < n; s += host_threads) {
      const Rec &r = useq[s];
      const int32_t padn = h - (int32_t)r.len;
      int8_t *c = &code[(size_t)s * h], *qc = &qcode[(size_t)s * h];
      for (int32_t j = 0; j < padn; ++j) { c[j] = h_translate[' ']; qc[j] = h_altranslate[' ']; }
      for (int32_t j = 0; j < (int32_t)r.len; ++j) {
        const unsigned char ch = (unsigned char)r.p[j] & 127;
        c[padn + j] = h_translate[ch]; qc[padn + j] = h_altranslate[ch];
      }
      hcount[s] = r.count;
    }
  });
  const double t_pad = now_ms() - t0;

  /* ---- 3: trie per block ---- */
  int32_t T = tries > 0 ? tries : (int32_t)((n + trie_size / 2) / trie_size);
  if (T < 1) T = 1;
  if (T > n) T = n;
  if (T > MAX_TRIES) T = MAX_TRIES;
  t0 = now_ms();
  std::vector<OneTrie> tr(T);
  {
    std::atomic<int> next(0), err(0);
    auto worker = [&]() {
      for (;;) {
        int t = next++;
        if (t >= T) break;
        build_one_trie(code.data(), h, block_lo(t, n, T), block_lo(t + 1, n, T), tr[t], err);
      }
    };
    std::vector<std::thread> pool;
    for (int k = 0; k < host_threads; ++k) pool.emplace_back(worker);
    for (auto &th : pool) th.join();
    if (err == 1) { fprintf(stderr, "error: duplicate strings after dedup\n"); return 1; }
    if (err == 2) { fprintf(stderr, "error: trie > 2^%d nodes, raise --tries\n", NODE_BASE_BITS); return 1; }
  }
  std::vector<int64_t> toff(T + 1, 0);
  for (int32_t t = 0; t < T; ++t) toff[t + 1] = toff[t] + (int64_t)tr[t].nw.size();
  const int64_t nnodes = toff[T];
  std::vector<uint32_t> nw_all((size_t)nnodes);
  for (int32_t t = 0; t < T; ++t) {
    std::copy(tr[t].nw.begin(), tr[t].nw.end(), nw_all.begin() + toff[t]);
    std::vector<uint32_t>().swap(tr[t].nw);
  }
  const double t_trie = now_ms() - t0;

  LutGeom g = lut_geometry(medianlen, h, tau);
  sc_log("[info] nreads=%lld nseq=%d height=%d medianlen=%d tau=%d\n",
         (long long)nreads, n, h, medianlen, tau);
  sc_log("[info] %d trie, %lld node (%.1f MB), run R=%d\n",
         T, (long long)nnodes, nnodes * 4.0 / 1048576.0, run_len);

#if !defined(STARCODE_CPU_SHIM)
  {
    cudaDeviceProp p; CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
    g_nsm = p.multiProcessorCount;
    sc_log("[info] GPU: %s sm_%d%d, %d SM\n", p.name, p.major, p.minor, g_nsm);
    cudaFuncAttributes func_attr;
    if (cudaFuncGetAttributes(&func_attr, (const void *)km_search) != cudaSuccess) {
      fprintf(stderr, "FATAL: binary has no code for sm_%d%d; rebuild "
                      "with -gencode arch=compute_%d%d,code=sm_%d%d\n",
              p.major, p.minor, p.major, p.minor, p.major, p.minor);
      return 1;
    }
    sc_log("[info] km_search: %d registers/thread, %zu B local/thread\n",
           func_attr.numRegs, (size_t)func_attr.localSizeBytes);
  }
#endif

  /* ---- 4: H2D ---- */
  t0 = now_ms();
  int8_t   *d_code = NULL, *d_qcode = NULL;
  uint32_t *d_nw = NULL;
  int64_t  *d_toff = NULL;
  int32_t  *d_count = NULL, *d_parent = NULL, *d_degree = NULL;
  WorkCount *d_wc = NULL;
  dalloc(&d_code,  (size_t)n * h);
  dalloc(&d_qcode, (size_t)n * h);
  dalloc(&d_nw,    (size_t)nnodes);
  dalloc(&d_toff,  (size_t)T + 1);
  dalloc(&d_count, (size_t)n);
  dalloc(&d_parent,(size_t)n);
  dalloc(&d_degree,(size_t)n);
  dalloc(&d_wc, 1);
  CUDA_CHECK(cudaMemcpy(d_code,  code.data(),  (size_t)n * h, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_qcode, qcode.data(), (size_t)n * h, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_nw, nw_all.data(), (size_t)nnodes * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_toff, toff.data(), (size_t)(T + 1) * 8, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_count, hcount.data(), (size_t)n * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_degree, 0, (size_t)n * 4));
  CUDA_CHECK(cudaMemset(d_wc, 0, sizeof(WorkCount)));
  std::vector<uint32_t>().swap(nw_all);
  const double t_h2d = now_ms() - t0;

  LAUNCH_N(n, kc_init_parent, d_parent, n);
  CUDA_SYNC("kc_init_parent");

  /* ---- 5: k-mer index ---- */
  t0 = now_ms();
  const int64_t nkey = (int64_t)n * g.kmers;
  uint64_t *d_key = NULL, *d_ukey = NULL; int32_t *d_val = NULL, *d_uval = NULL;
  int64_t  *d_dir = NULL;
  dalloc(&d_key, (size_t)nkey); dalloc(&d_val, (size_t)nkey);
  LAUNCH_N(nkey, kl_emit_keys, d_code, n, h, g, T, d_key, d_val);
  CUDA_SYNC("kl_emit_keys");
  dev_sort_kv(d_key, d_val, nkey);
  dalloc(&d_ukey, (size_t)nkey); dalloc(&d_uval, (size_t)nkey);
  int64_t n_entries = dev_unique_min(d_key, d_val, nkey, d_ukey, d_uval);
  dfree(d_key); dfree(d_val);
  if (n_entries > 0) {               /* drop sentinel keys (non-DNA k-mers) */
    uint64_t last = 0;
    CUDA_CHECK(cudaMemcpy(&last, d_ukey + n_entries - 1, 8, cudaMemcpyDeviceToHost));
    if (last == ~0ull) --n_entries;
  }
  dalloc(&d_dir, (size_t)g.dir_start[g.kmers]);
  KmerIndex kmer_idx; kmer_idx.key = d_ukey; kmer_idx.msid = d_uval; kmer_idx.dir = d_dir; kmer_idx.n_entries = n_entries;
  LAUNCH_N(g.dir_start[g.kmers], kl_build_dir, kmer_idx, g, d_dir);
  CUDA_SYNC("kl_build_dir");
  const double t_index = now_ms() - t0;
  sc_log("[lut] %lld index entries (%d tables, klen %d..%d)\n", (long long)n_entries,
         g.kmers, g.klen[0], g.klen[g.kmers - 1]);

  /* ---- 6a: compute tasks per query ---- */
  t0 = now_ms();
  int32_t *d_ntq = NULL;
  dalloc(&d_ntq, (size_t)n);
  LAUNCH_N(n, kl_count, d_code, n, h, g, T, kmer_idx, 0, n, d_ntq);
  CUDA_SYNC("kl_count");
  std::vector<int32_t> ntq(n);
  CUDA_CHECK(cudaMemcpy(ntq.data(), d_ntq, (size_t)n * 4, cudaMemcpyDeviceToHost));
  dfree(d_ntq);
  int64_t ntask_tot = 0; int32_t ntq_max = 0;
  for (int32_t s = 0; s < n; ++s) { ntask_tot += ntq[s]; ntq_max = sc_max(ntq_max, ntq[s]); }
  const double t_count = now_ms() - t0;
  /* tasks without filter = sum_q (block(q) + 1) */
  int64_t ntask_nofilter = 0;
  for (int32_t b = 0; b < T; ++b)
    ntask_nofilter += (int64_t)(block_lo(b + 1, n, T) - block_lo(b, n, T)) * (b + 1);
  sc_log("[lut] %lld tasks (%.2f%% of %lld without filter), max %d per query\n",
         (long long)ntask_tot,
         100.0 * (double)ntask_tot / (double)(ntask_nofilter > 0 ? ntask_nofilter : 1),
         (long long)ntask_nofilter, ntq_max);

  /* ---- 6b-7: per batch: fill, sort, cut runs, trace ---- */
  int32_t search_grid = 1, search_block = 128;
#if defined(STARCODE_CPU_SHIM)
  search_grid = sc_shim_nthreads() * 4;
  search_block = 1;
#else
  {
    int nb = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, km_search, search_block, 0));
    if (nb < 1) nb = 1;
    search_grid = nb * g_nsm;
    sc_log("[k2] %d blocks x %d threads (%d blocks/SM)\n", search_grid, search_block, nb);
  }
#endif
  unsigned long long *d_next = NULL;
  dalloc(&d_next, 1);

  double t_fill = 0.0, t_search = 0.0;
  int64_t nrun_tot = 0; int32_t nbatch = 0;
  {
    int32_t qa = 0;
    while (qa < n) {
      int32_t qb = qa; int64_t acc = 0;
      while (qb < n && (qb == qa || acc + ntq[qb] <= task_cap)) acc += ntq[qb++];
      ++nbatch;
      if (acc > 0) {
        t0 = now_ms();
        std::vector<int64_t> off(qb - qa);
        { int64_t o = 0; for (int32_t s = qa; s < qb; ++s) { off[s - qa] = o; o += ntq[s]; } }
        int64_t  *d_off = NULL; uint64_t *d_task = NULL; int32_t *d_flag = NULL;
        int64_t  *d_rs  = NULL;
        dalloc(&d_off, off.size());
        CUDA_CHECK(cudaMemcpy(d_off, off.data(), off.size() * 8, cudaMemcpyHostToDevice));
        dalloc(&d_task, (size_t)acc);
        LAUNCH_N(qb - qa, kl_fill, d_code, n, h, g, T, kmer_idx, qa, qb, d_off, d_task);
        CUDA_SYNC("kl_fill");
        dfree(d_off);
        dev_sort_u64(d_task, acc);
        dalloc(&d_flag, (size_t)acc);
        {
          int32_t *d_lcp = NULL; int64_t *d_seg = NULL;
          dalloc(&d_lcp, (size_t)acc); dalloc(&d_seg, (size_t)acc);
          LAUNCH_N(acc, kl_lcp, d_task, acc, d_qcode, h, d_lcp);
          CUDA_SYNC("kl_lcp");
          LAUNCH_N(acc, kl_head, d_lcp, acc, run_dmin, d_seg);
          CUDA_SYNC("kl_head");
          dev_scan_max(d_seg, acc);
          LAUNCH_N(acc, kl_runs, d_lcp, d_seg, acc, run_dmin, run_len, d_flag);
          CUDA_SYNC("kl_runs");
          dfree(d_lcp); dfree(d_seg);
        }
        dalloc(&d_rs, (size_t)acc + 1);
        const int64_t nrun = dev_select(d_flag, acc, d_rs);
        CUDA_CHECK(cudaMemcpy(d_rs + nrun, &acc, 8, cudaMemcpyHostToDevice));
        dfree(d_flag);
        t_fill += now_ms() - t0;

        t0 = now_ms();
        CUDA_CHECK(cudaMemset(d_next, 0, 8));
        TrieSet ts; ts.nw = d_nw; ts.toff = d_toff; ts.ntries = T; ts.height = h;
#if defined(STARCODE_CPU_SHIM)
        LAUNCH(search_grid, km_search, ts, d_qcode, tau, d_task, d_rs, nrun, d_next,
               d_parent, d_degree, d_wc);
#else
        km_search<<<search_grid, search_block>>>(ts, d_qcode, tau, d_task, d_rs, nrun,
               d_next, d_parent, d_degree, d_wc);
#endif
        CUDA_SYNC("km_search");
        t_search += now_ms() - t0;
        nrun_tot += nrun;
        dfree(d_task); dfree(d_rs);
      }
      qa = qb;
    }
  }
  dfree(d_next);
  WorkCount wc;
  CUDA_CHECK(cudaMemcpy(&wc, d_wc, sizeof wc, cudaMemcpyDeviceToHost));
  sc_log("[k2] %d batches, %lld runs, %llu nodes (%llu shared), %llu dash, %llu edges\n",
         nbatch, (long long)nrun_tot, wc.nodes, wc.shared, wc.dash, wc.hits);

  /* ---- 8: components + centroid ---- */
  t0 = now_ms();
  int32_t *d_csum = NULL, *d_bcount = NULL, *d_bdeg = NULL, *d_centroid = NULL;
  dalloc(&d_csum, (size_t)n); dalloc(&d_bcount, (size_t)n);
  dalloc(&d_bdeg, (size_t)n); dalloc(&d_centroid, (size_t)n);
  LAUNCH_N(n, kc_flatten, d_parent, n);
  CUDA_SYNC("kc_flatten");
  CUDA_CHECK(cudaMemset(d_csum, 0, (size_t)n * 4));
  CUDA_CHECK(cudaMemset(d_bcount, 0, (size_t)n * 4));
  CUDA_CHECK(cudaMemset(d_bdeg, 0, (size_t)n * 4));
  CUDA_CHECK(cudaMemset(d_centroid, 0x7f, (size_t)n * 4));
  LAUNCH_N(n, kc_sum_count,  d_parent, d_count, n, d_csum);
  CUDA_SYNC("kc_sum_count");
  LAUNCH_N(n, kc_max_count,  d_parent, d_count, n, d_bcount);
  CUDA_SYNC("kc_max_count");
  LAUNCH_N(n, kc_max_degree, d_parent, d_count, d_degree, n, d_bcount, d_bdeg);
  CUDA_SYNC("kc_max_degree");
  LAUNCH_N(n, kc_pick, d_parent, d_count, d_degree, n, d_bcount, d_bdeg, d_centroid);
  CUDA_SYNC("kc_pick");
  const double t_cluster = now_ms() - t0;

  /* ---- 9: D2H + output ---- */
  t0 = now_ms();
  std::vector<int32_t> parent(n), csum(n), centroid(n);
  CUDA_CHECK(cudaMemcpy(parent.data(),   d_parent,   (size_t)n * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(csum.data(),     d_csum,     (size_t)n * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(centroid.data(), d_centroid, (size_t)n * 4, cudaMemcpyDeviceToHost));
  const double t_d2h = now_ms() - t0;

  t0 = now_ms();
  std::vector<int32_t> slot(n, -1);
  std::vector<Cluster> clusters;
  for (int32_t i = 0; i < n; ++i) {
    const int32_t r = parent[i];
    if (slot[r] < 0) {
      slot[r] = (int32_t)clusters.size();
      Cluster c; c.centroid = centroid[r]; c.count = csum[r];
      clusters.push_back(c);
    }
    clusters[slot[r]].members.push_back(i);
  }
  std::stable_sort(clusters.begin(), clusters.end(), cluster_gt);
  FILE *out_fp = out ? fopen(out, "w") : stdout;
  if (!out_fp) { fprintf(stderr, "error: cannot write %s\n", out); return 1; }
  {
    std::vector<char> outbuf; outbuf.reserve((size_t)1 << 24);
    auto put = [&](const char *p, size_t L) { outbuf.insert(outbuf.end(), p, p + L); };
    char num[32];
    for (size_t i = 0; i < clusters.size(); ++i) {
      const Rec &c = useq[clusters[i].centroid];
      put(c.p, c.len);
      const int nl = snprintf(num, sizeof num, "\t%d\t", clusters[i].count);
      put(num, (size_t)nl);
      put(c.p, c.len);
      for (size_t k = 0; k < clusters[i].members.size(); ++k) {
        const int32_t mbr = clusters[i].members[k];
        if (mbr == clusters[i].centroid) continue;
        outbuf.push_back(',');
        put(useq[mbr].p, useq[mbr].len);
      }
      outbuf.push_back('\n');
      if (outbuf.size() > ((size_t)1 << 24)) { fwrite(outbuf.data(), 1, outbuf.size(), out_fp); outbuf.clear(); }
    }
    if (!outbuf.empty()) fwrite(outbuf.data(), 1, outbuf.size(), out_fp);
  }
  if (out) fclose(out_fp);
  const double t_out = now_ms() - t0;
  const double t_all = now_ms() - t_all0;

  sc_log("[result] %zu clusters from %d unique strings (%lld reads)\n", clusters.size(), n, (long long)nreads);
  sc_log("[time] read %.1f | pad %.1f | trie %.1f | H2D %.1f | index %.1f | count %.1f | "
         "fill+sort %.1f | trace %.1f | cluster %.1f | D2H %.1f | write %.1f | total %.1f ms\n",
         t_read, t_pad, t_trie, t_h2d, t_index, t_count, t_fill, t_search, t_cluster,
         t_d2h, t_out, t_all);

  if (metrics) {
    FILE *metrics_fp = fopen(metrics, "w");
    if (metrics_fp) {
      fprintf(metrics_fp, "{\n  \"mode\": \"%s\",\n",
#if defined(STARCODE_CPU_SHIM)
              "cpu-shim"
#else
              "cuda"
#endif
              );
      fprintf(metrics_fp, "  \"input\": \"%s\",\n  \"nreads\": %lld,\n  \"nseq_unique\": %d,\n",
              in, (long long)nreads, n);
      fprintf(metrics_fp, "  \"height\": %d,\n  \"medianlen\": %d,\n  \"tau\": %d,\n", h, medianlen, tau);
      fprintf(metrics_fp, "  \"ntries\": %d,\n  \"run_len\": %d,\n  \"run_dmin\": %d,\n  \"trie_nodes\": %lld,\n",
              T, run_len, run_dmin, (long long)nnodes);
      fprintf(metrics_fp, "  \"lut_entries\": %lld,\n  \"tasks\": %lld,\n  \"tasks_nofilter\": %lld,\n",
              (long long)n_entries, (long long)ntask_tot, (long long)ntask_nofilter);
      fprintf(metrics_fp, "  \"runs\": %lld,\n  \"batches\": %d,\n", (long long)nrun_tot, nbatch);
      fprintf(metrics_fp, "  \"nodes\": %llu,\n  \"nodes_shared\": %llu,\n  \"dash_steps\": %llu,\n"
                  "  \"edges\": %llu,\n", wc.nodes, wc.shared, wc.dash, wc.hits);
      fprintf(metrics_fp, "  \"nclusters\": %zu,\n", clusters.size());
      fprintf(metrics_fp, "  \"vram_tracked_peak_mb\": %.2f,\n", sc_vram_peak / 1048576.0);
      fprintf(metrics_fp, "  \"host_peak_rss_mb\": %.2f,\n", host_peak_rss_mb());
      fprintf(metrics_fp, "  \"ms\": { \"read_dedup\": %.3f, \"pad\": %.3f, \"trie\": %.3f, \"h2d\": %.3f,"
                  " \"index\": %.3f, \"count\": %.3f, \"fill_sort\": %.3f, \"search\": %.3f,"
                  " \"cluster\": %.3f, \"d2h\": %.3f, \"output\": %.3f, \"total\": %.3f }\n",
              t_read, t_pad, t_trie, t_h2d, t_index, t_count, t_fill, t_search,
              t_cluster, t_d2h, t_out, t_all);
      fprintf(metrics_fp, "}\n");
      fclose(metrics_fp);
    }
  }

  dfree(d_code); dfree(d_qcode); dfree(d_nw); dfree(d_toff); dfree(d_count);
  dfree(d_parent); dfree(d_degree); dfree(d_wc); dfree(d_ukey); dfree(d_uval);
  dfree(d_dir); dfree(d_csum); dfree(d_bcount); dfree(d_bdeg); dfree(d_centroid);
  free(inbuf);
  if (sc_vram_cur != 0)
    fprintf(stderr, "warning: VRAM tracker unbalanced (%.2f MB)\n", sc_vram_cur / 1048576.0);
  sc_log("[mem] tracked VRAM peak %.2f MB, host RSS %.2f MB\n",
         sc_vram_peak / 1048576.0, host_peak_rss_mb());
  return 0;
}
