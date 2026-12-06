/* ============================================================================
 *  host_pipeline.cu -- Starcode-GPU host driver
 *
 *  Nine-step host-device architecture:
 *    1. Read reads file                             (host)
 *    2. Dedup + count (CPU seqsort)                  (host)
 *    3. Left-pad to maxlen + compute medianlen        (host)
 *    4. Build flat trie (SoA) + transpose bases       (host)
 *    5. Transfer H->D                                 (cudaMemcpy)
 *    6. KERNEL 1  Lossless Filtration                 (device)
 *    7. KERNEL 2  Trie traversal + Poucet + NW         (device)
 *    8. KERNEL 3  Clustering connected components      (device)
 *    9. Transfer D->H + write output                   (host)
 *
 *  Output follows the default Starcode format:
 *      <centroid_seq>\t<cluster_count>\t<member,member,...>
 *  sorted descending by cluster_count (qsort cluster_count on CPU).
 *
 *  Usage:
 *      starcode_gpu -i reads.txt [-d TAU] [-o out.txt] [-t THREADS] [--metrics m.json]
 * ========================================================================== */
#include "starcode_gpu.cuh"
#include <string>
#include <vector>
#include <algorithm>
#include <cstring>
#include <cstdio>
#include <cstdarg>
#include <ctime>
#include <chrono>

/* ---------------------------------------------------------------- util ---- */
struct Useq { std::string seq; int32_t count; };

/* ------------------------------------------------- VRAM tracking ----------
 *
 *  Tracks PEAK VRAM allocation, not just the total ever allocated.
 *  The difference matters: this pipeline frees and reallocates d_edges
 *  (when the edge capacity is re-estimated) and frees the whole p1/p2 hash
 *  tables before K3 runs. Summing every cudaMalloc would report a number
 *  much bigger than the VRAM actually needed at any single point in time.
 *
 *  That's why each allocation is recorded per-pointer (sc_alloc_sz), and
 *  sc_free() subtracts exactly that pointer's size. sc_vram_cur tracks the
 *  real allocation lifecycle; sc_vram_peak holds its maximum value.
 *
 *  Nsight Systems gives a transfer timeline and API trace, but the PEAK
 *  allocation is read most accurately from inside the program: this tracker
 *  computes it exactly (bytes requested), and cudaMemGetInfo() is used as an
 *  independent driver-side check -- its number will be a bit higher since it
 *  includes the CUDA context and allocator granularity. Both are reported so
 *  they can be cross-checked.                                             */
#include <map>
static std::map<void*, size_t> sc_alloc_sz;
static size_t sc_vram_cur = 0, sc_vram_peak = 0, sc_vram_total = 0;
static int    sc_nalloc   = 0;

static cudaError_t sc_malloc(void **p, size_t n)
{
  cudaError_t e = cudaMalloc(p, n);
  if (e == cudaSuccess && n > 0) {
    sc_alloc_sz[*p] = n;
    sc_vram_cur   += n;
    sc_vram_total += n;
    ++sc_nalloc;
    if (sc_vram_cur > sc_vram_peak) sc_vram_peak = sc_vram_cur;
  }
  return e;
}

static cudaError_t sc_free(void *p)
{
  if (p) {
    std::map<void*, size_t>::iterator it = sc_alloc_sz.find(p);
    if (it != sc_alloc_sz.end()) { sc_vram_cur -= it->second; sc_alloc_sz.erase(it); }
  }
  return cudaFree(p);
}

/*  Peak as seen by the driver: (total - free) on the device, minus the
 *  baseline measured before the first allocation. Calling this after the
 *  largest allocation phase gives an independent comparison for sc_vram_peak. */
/*  Peak host RSS. The pairs path moves work to the GPU, but read + dedup
 *  still happens on the host and is the biggest host phase -- so a memory
 *  benchmark that only reports VRAM is incomplete. ru_maxrss is in KB on
 *  Linux, in BYTES on macOS/BSD. */
#include <sys/resource.h>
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

static size_t sc_vram_driver(size_t baseline_free)
{
  size_t free_bytes = 0, total_bytes = 0;
  if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) return 0;
  return (baseline_free > free_bytes) ? (baseline_free - free_bytes) : 0;
}

/* Log progress to stderr; silenced by -q. Error messages do NOT go through
 * here -- failures must always be visible. */
static int sc_quiet = 0;

static void sc_log(const char *fmt, ...)
{
  if (sc_quiet) return;
  va_list ap;
  va_start(ap, fmt);
  vfprintf(stderr, fmt, ap);
  va_end(ap);
}

static double now_ms(void) {
#if defined(STARCODE_CPU_SHIM)
  return std::chrono::duration<double, std::milli>(
             std::chrono::high_resolution_clock::now().time_since_epoch()).count();
#else
  struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
#endif
}

/* ==========================================================================
 *  STEP 1-2 -- read + dedup
 *  Result order must MATCH Starcode's seqsort(): length ascending, then
 *  lexicographic; identical strings are merged with counts summed. This
 *  order determines the string index numbering used throughout the pipeline.
 * ========================================================================== */
static bool useq_lt(const Useq &a, const Useq &b) {
  if (a.seq.size() != b.seq.size()) return a.seq.size() < b.seq.size();
  return a.seq < b.seq;
}

static std::vector<Useq> read_and_dedup(const char *path, int64_t *nreads_out)
{
  FILE *f = fopen(path, "r");
  if (!f) { fprintf(stderr, "error: cannot open %s\n", path); exit(1); }

  std::vector<Useq> v;
  char *line = NULL; size_t cap = 0; ssize_t n;
  int64_t nreads = 0;
  while ((n = getline(&line, &cap, f)) > 0) {
    while (n > 0 && (line[n-1] == '\n' || line[n-1] == '\r')) line[--n] = 0;
    if (n == 0) continue;
    /* starcode format: "seq" or "seq<TAB>count" */
    char *tab = strchr(line, '\t');
    int32_t c = 1;
    if (tab) { *tab = 0; c = atoi(tab + 1); if (c < 1) c = 1; }
    Useq u; u.seq = line; u.count = c;
    v.push_back(u);
    nreads += c;
  }
  free(line); fclose(f);

  std::sort(v.begin(), v.end(), useq_lt);
  std::vector<Useq> out;
  for (size_t i = 0; i < v.size(); ++i) {
    if (!out.empty() && out.back().seq == v[i].seq) out.back().count += v[i].count;
    else out.push_back(v[i]);
  }
  *nreads_out = nreads;
  return out;
}

/* ==========================================================================
 *  STEP 3 -- LEFT-pad with spaces to maxlen; medianlen
 *  (equivalent to pad_useq(), starcode.c: memcpy(padded + maxlen - len, seq, len))
 * ========================================================================== */
static int32_t pad_all(std::vector<Useq> &u, int32_t *medianlen)
{
  int32_t maxlen = 0;
  for (size_t i = 0; i < u.size(); ++i)
    maxlen = sc_max(maxlen, (int32_t)u[i].seq.size());

  std::vector<int64_t> cnt(maxlen + 2, 0);
  for (size_t i = 0; i < u.size(); ++i) {
    int32_t len = (int32_t)u[i].seq.size();
    cnt[len]++;
    if (len < maxlen) u[i].seq.insert(0, (size_t)(maxlen - len), ' ');
  }
  int32_t m = 0; int64_t acc = 0;
  do { acc += cnt[++m]; } while (acc < (int64_t)u.size() / 2 && m < maxlen);
  *medianlen = m;
  return maxlen;
}

/* ==========================================================================
 *  STEP 4a -- TRANSPOSED bases
 *  basesT[pos * nseq + s] : 32 lanes of one warp read 32 consecutive addresses
 * ========================================================================== */
static std::vector<int8_t> transpose_bases(const std::vector<Useq> &u, int32_t h)
{
  const int32_t nseq = (int32_t)u.size();
  std::vector<int8_t> t((int64_t)h * nseq, 0);
  for (int32_t s = 0; s < nseq; ++s)
    for (int32_t p = 0; p < h; ++p) {
      unsigned char ch = (unsigned char)u[s].seq[p];
      t[(int64_t)p * nseq + s] = h_translate[ch & 127];
    }
  return t;
}

/* query uses altranslate (non-DNA -> 6, never matches children 0..5) */
/* ==========================================================================
 *  LINEAR bases: seqlin[s * h + p] = base code at position p of string s.
 *
 *  The pairs path needs this layout (not transposed) because one warp
 *  handles ONE pair: 32 lanes read adjacent positions on the same two
 *  strings, so contiguous rows are what coalesce.
 *  (basesT is used by the old Kernel 1, where one lane = one string.)
 *
 *  Encoding uses h_translate: A/C/G/T -> 1..4, padding ' ' -> PAD = 5.
 *  Only injectivity matters -- base comparison only checks equal or not,
 *  same as the CPU.
 * ========================================================================== */
static std::vector<int8_t> build_bases_linear(const std::vector<Useq> &u, int32_t h)
{
  const int32_t nseq = (int32_t)u.size();
  std::vector<int8_t> b((int64_t)nseq * h, 0);
  for (int32_t s = 0; s < nseq; ++s)
    for (int32_t p = 0; p < h; ++p)
      b[(int64_t)s * h + p] = h_translate[(unsigned char)u[s].seq[p] & 127];
  return b;
}

static std::vector<int8_t> build_queries(const std::vector<Useq> &u, int32_t h)
{
  const int32_t nseq = (int32_t)u.size();
  std::vector<int8_t> q((int64_t)nseq * h, 0);
  for (int32_t s = 0; s < nseq; ++s)
    for (int32_t p = 0; p < h; ++p) {
      unsigned char ch = (unsigned char)u[s].seq[p];
      q[(int64_t)s * h + p] = h_altranslate[ch & 127];
    }
  return q;
}

/* ==========================================================================
 *  STEP 4b -- build FLAT TRIE (Figure 3.4)
 *  Equivalent to insert_string_wo_malloc()/insert_wo_malloc() (trie.c):
 *      child[n*NCHILD+c] > 0 : child node index
 *                         < 0 : LEAF, seqid = -child-1
 *      path[n] = (path[parent] << 4) + c
 *  The last level gets no node; it becomes leaf slots directly.
 * ========================================================================== */
struct FlatTrie {
  std::vector<int32_t> child;   /* nnodes * NCHILD */
  std::vector<int32_t> path;    /* nnodes          */
  int32_t nnodes, height;
};

static FlatTrie build_flat_trie(const std::vector<Useq> &u, int32_t h)
{
  FlatTrie t;
  t.height = h;
  t.child.assign(NCHILD, 0);       /* node 0 = root */
  t.path.assign(1, 0);
  t.nnodes = 1;

  for (size_t s = 0; s < u.size(); ++s) {
    int32_t node = 0;
    for (int32_t i = 0; i < h - 1; ++i) {
      int32_t c = h_translate[(unsigned char)u[s].seq[i] & 127];
      int32_t nxt = t.child[(int64_t)node * NCHILD + c];
      if (nxt == 0) {
        nxt = t.nnodes++;
        t.child.resize((int64_t)t.nnodes * NCHILD, 0);
        t.path.push_back((t.path[node] << 4) + c);
        t.child[(int64_t)node * NCHILD + c] = nxt;
      }
      node = nxt;
    }
    int32_t last_sym = h_translate[(unsigned char)u[s].seq[h-1] & 127];
    t.child[(int64_t)node * NCHILD + last_sym] = -(int32_t)s - 1;   /* leaf */
  }
  return t;
}

/* ==========================================================================
 *  Output structure
 * ========================================================================== */
struct Cluster { int32_t centroid; int32_t count; std::vector<int32_t> members; };

static bool cluster_gt(const Cluster &a, const Cluster &b) {
  return a.count > b.count;        /* equivalent to cluster_count(), starcode.c */
}

/* ==========================================================================
 *  MAIN
 * ========================================================================== */
int main(int argc, char **argv)
{
  const char *in = NULL, *out = NULL, *metrics = NULL;
  int32_t tau = 0;
  /*  Algorithm path selector. Default is the PAIRS path (--pairs) since
   *  that's the design used for the benchmark numbers; --trie keeps the old
   *  path (k1_filter + k2_search) so both can be compared on the same
   *  machine. Both produce identical output.                              */
  int use_pairs = 1;
#if !defined(STARCODE_CPU_SHIM)
  int blocks = 0, tpb = 128;
#endif

  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "-i") && i + 1 < argc)            in = argv[++i];
    else if (!strcmp(argv[i], "-o") && i + 1 < argc)       out = argv[++i];
    else if (!strcmp(argv[i], "-d") && i + 1 < argc)       tau = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--metrics") && i + 1 < argc) metrics = argv[++i];
    else if (!strcmp(argv[i], "-q"))                       sc_quiet = 1;
    else if (!strcmp(argv[i], "--pairs"))                  use_pairs = 1;
    else if (!strcmp(argv[i], "--trie"))                   use_pairs = 0;
    else if (!strcmp(argv[i], "-h")) {
      printf("usage: %s -i reads.txt [-d TAU] [-o out.txt] [-q] [--metrics m.json]\n",
             argv[0]);
      printf("  -i <file>     input (one string per line, or seq<TAB>count)\n");
      printf("  -d <tau>      Levenshtein distance threshold, <= %d (default: auto)\n", TAU_MAX);
      printf("  -o <file>     output (default: stdout)\n");
      printf("  -q            silence logging to stderr\n");
      printf("  --pairs       k-mer pair generation path (default)\n");
      printf("  --trie        old path: bitmap filter + trie search\n");
      printf("  --metrics <f> write instrumentation metrics as JSON\n");
      return 0;
    }
    else { fprintf(stderr, "error: unknown option '%s' (see -h)\n", argv[i]); return 1; }
  }
  if (!in) { fprintf(stderr, "error: -i is required (see -h)\n"); return 1; }

  double t_all0 = now_ms();

  /* ---- 1-2: read + dedup ---- */
  double t0 = now_ms();
  int64_t nreads = 0;
  std::vector<Useq> useq = read_and_dedup(in, &nreads);
  const int32_t nseq = (int32_t)useq.size();
  if (nseq == 0) { fprintf(stderr, "error: no strings\n"); return 1; }
  double t_read = now_ms() - t0;

  /* ---- 3: padding + median ---- */
  t0 = now_ms();
  /*  Original length is recorded BEFORE pad_all, since pad_all inserts PAD
   *  in place so seq.size() afterward always equals height. p3_verify needs
   *  the raw length so the DP doesn't count PAD as a mismatch. */
  std::vector<int32_t> slens_h(nseq);
  for (int32_t i = 0; i < nseq; ++i) slens_h[i] = (int32_t)useq[i].seq.size();
  int32_t medianlen = 0;
  const int32_t height = pad_all(useq, &medianlen);
  if (height > MAX_HEIGHT) {
    fprintf(stderr, "error: string length %d > MAX_HEIGHT %d\n", height, MAX_HEIGHT);
    return 1;
  }
  if (tau <= 0) {   /* matches starcode default: medianlen/... -> here it's 3 */
    tau = medianlen > 60 ? 3 : (medianlen > 30 ? 2 : 1);
    sc_log("[info] automatic tau = %d (medianlen %d)\n", tau, medianlen);
  }
  if (tau > TAU_MAX) { fprintf(stderr, "error: tau > %d\n", TAU_MAX); return 1; }
  double t_pad = now_ms() - t0;

  /* ---- 4: trie + transpose ---- */
  t0 = now_ms();
  /* The trie is only built for the old path. In the pairs path it's never
   * touched, and that's its biggest memory saving: on OP1 113,985 a flat
   * trie takes ~155 MB (2.27 million nodes x 7 int). */
  FlatTrie trie;
  if (!use_pairs) trie      = build_flat_trie(useq, height);
  else            trie.nnodes = 0;
  std::vector<int8_t> basesT   = transpose_bases(useq, height);
  std::vector<int8_t> baseslin = build_bases_linear(useq, height);
  std::vector<int8_t> qbuf   = build_queries(useq, height);
  std::vector<int32_t> hcount(nseq);
  for (int32_t i = 0; i < nseq; ++i) hcount[i] = useq[i].count;
  double t_trie = now_ms() - t0;

  LutGeom geom = lut_geometry(medianlen, height, tau);
  const int64_t bmwords = geom.word_off[geom.kmers];

  sc_log("[info] nreads=%lld  nseq=%d  height=%d  medianlen=%d  tau=%d\n",
          (long long)nreads, nseq, height, medianlen, tau);
  sc_log("[info] trie: %d node (%.1f MB)  bitmap: %.1f MB\n",
          trie.nnodes, trie.nnodes * (double)(NCHILD + 1) * 4 / 1048576.0,
          bmwords * 2 * 4 / 1048576.0);

  /* ---- 5: H->D transfer ---- */
  t0 = now_ms();

  /*  VRAM baseline BEFORE the first allocation. This isn't zero: the CUDA
   *  context itself uses VRAM. The reported peak is the difference against
   *  this baseline, so what's measured is the pipeline's own usage. */
  size_t vram_base_free = 0, vram_total_dev = 0, vram_driver_peak = 0;
  cudaMemGetInfo(&vram_base_free, &vram_total_dev);

  int8_t   *d_basesT = NULL, *d_basesT_lin = NULL, *d_query = NULL;
  int32_t  *d_slens = NULL;
  int32_t  *d_child = NULL, *d_path = NULL, *d_cand = NULL, *d_ncand = NULL;
  int32_t  *d_degree = NULL, *d_parent = NULL, *d_nedges = NULL;
  int32_t  *d_count = NULL, *d_csum = NULL, *d_bcount = NULL, *d_bdeg = NULL, *d_centroid = NULL;
  uint32_t *d_bm1 = NULL, *d_bm2 = NULL;
  Edge     *d_edges = NULL;
  unsigned long long *d_nvisit = NULL;

  /* edge capacity: grow if needed (retried) */
  int32_t edge_cap = sc_max(1024, nseq * 16);

  CUDA_CHECK(sc_malloc((void**)&d_basesT_lin, baseslin.size()));
  CUDA_CHECK(sc_malloc((void**)&d_slens, (size_t)nseq * sizeof(int32_t)));
  CUDA_CHECK(sc_malloc((void**)&d_basesT, basesT.size()));
  CUDA_CHECK(sc_malloc((void**)&d_query,  qbuf.size()));
  /* The flat trie and the two k-mer bitmaps are only allocated for the old
   * path. In the pairs path both are zero bytes -- on OP1 113,985 that's
   * ~155 MB trie + 576 MB bitmap that's never touched. cudaMalloc(0) isn't
   * portable, so the branch is explicit. */
  if (!use_pairs) {
    CUDA_CHECK(sc_malloc((void**)&d_child,  trie.child.size() * 4));
    CUDA_CHECK(sc_malloc((void**)&d_path,   trie.path.size()  * 4));
    CUDA_CHECK(sc_malloc((void**)&d_bm1,    bmwords * 4));
    CUDA_CHECK(sc_malloc((void**)&d_bm2,    bmwords * 4));
  }
  CUDA_CHECK(sc_malloc((void**)&d_cand,   (size_t)nseq * 4));
  CUDA_CHECK(sc_malloc((void**)&d_ncand,  4));
  CUDA_CHECK(sc_malloc((void**)&d_degree, (size_t)nseq * 4));
  CUDA_CHECK(sc_malloc((void**)&d_parent, (size_t)nseq * 4));
  CUDA_CHECK(sc_malloc((void**)&d_count,  (size_t)nseq * 4));
  CUDA_CHECK(sc_malloc((void**)&d_csum,   (size_t)nseq * 4));
  CUDA_CHECK(sc_malloc((void**)&d_bcount, (size_t)nseq * 4));
  CUDA_CHECK(sc_malloc((void**)&d_bdeg,   (size_t)nseq * 4));
  CUDA_CHECK(sc_malloc((void**)&d_centroid, (size_t)nseq * 4));
  CUDA_CHECK(sc_malloc((void**)&d_nedges, 4));
  CUDA_CHECK(sc_malloc((void**)&d_nvisit, 8));
  CUDA_CHECK(sc_malloc((void**)&d_edges,  (size_t)edge_cap * sizeof(Edge)));

  CUDA_CHECK(cudaMemcpy(d_basesT, basesT.data(), basesT.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_basesT_lin, baseslin.data(), baseslin.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_slens, slens_h.data(), (size_t)nseq * sizeof(int32_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_query,  qbuf.data(),   qbuf.size(),   cudaMemcpyHostToDevice));
  if (!use_pairs) {
    CUDA_CHECK(cudaMemcpy(d_child, trie.child.data(), trie.child.size()*4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_path,  trie.path.data(),  trie.path.size()*4,  cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_bm1, 0, bmwords*4));
    CUDA_CHECK(cudaMemset(d_bm2, 0, bmwords*4));
  }
  CUDA_CHECK(cudaMemcpy(d_count, hcount.data(),     (size_t)nseq*4,      cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_ncand, 0, 4));
  CUDA_CHECK(cudaMemset(d_nedges, 0, 4));
  CUDA_CHECK(cudaMemset(d_nvisit, 0, 8));
  CUDA_CHECK(cudaMemset(d_degree, 0, (size_t)nseq*4));
  double t_h2d = now_ms() - t0;

  TrieSoA dtrie; dtrie.nnodes = trie.nnodes; dtrie.height = height;
  dtrie.child = d_child; dtrie.path = d_path;

  /* ---- 6: KERNEL 1 ---- */
#if defined(STARCODE_CPU_SHIM)
  #define GRID_N(n)   (int)(n)
  #define K1_LAUNCH(k, ...) LAUNCH(nseq, k, __VA_ARGS__)
#else
  int nsm = 0; { cudaDeviceProp p; cudaGetDeviceProperties(&p, 0);
                 nsm = p.multiProcessorCount;
                 sc_log("[info] GPU: %s sm_%d%d, %d SM\n",
                         p.name, p.major, p.minor, nsm);
    /* Verify that the fatbin actually contains code for this GPU.
     * cudaFuncGetAttributes() fails with cudaErrorNoKernelImageForDevice
     * if it doesn't. Checked here, BEFORE the first kernel, because a
     * launch error isn't visible in cudaDeviceSynchronize() and the only
     * symptom is "zero entries" followed by a segfault much further down. */
    cudaFuncAttributes fa;
    cudaError_t _a = cudaFuncGetAttributes(&fa, (const void *)p1_count);
    if (_a != cudaSuccess) {
      fprintf(stderr,
        "FATAL: binary doesn't include code for sm_%d%d (%s).\n"
        "       Rebuild with -gencode arch=compute_%d%d,code=sm_%d%d\n",
        p.major, p.minor, cudaGetErrorString(_a),
        p.major, p.minor, p.major, p.minor);
      exit(EXIT_FAILURE);
    }
  }
  if (blocks <= 0) blocks = sc_max(1, sc_min((nseq + tpb - 1) / tpb, nsm * 32));
  #define K1_LAUNCH(k, ...) k<<<blocks, tpb>>>(__VA_ARGS__)
#endif

  double  t_k1 = 0.0;
  int32_t ncand = 0;
  if (!use_pairs) {
  t0 = now_ms();
  K1_LAUNCH(k1_build_lut, d_basesT, nseq, geom, d_bm1, d_bm2);
  CUDA_SYNC("k1_build_lut");
  K1_LAUNCH(k1_filter, d_basesT, nseq, geom, d_bm1, d_bm2, d_cand, d_ncand);
  CUDA_SYNC("k1_filter");
  t_k1 = now_ms() - t0;

  CUDA_CHECK(cudaMemcpy(&ncand, d_ncand, 4, cudaMemcpyDeviceToHost));
  sc_log("[k1] candidates = %d / %d (%.1f%% filtered out)\n",
          ncand, nseq, 100.0 * (nseq - ncand) / (double)nseq);

  /* sort candidates so output is deterministic regardless of atomic order */
  {
    std::vector<int32_t> hc(ncand);
    if (ncand) CUDA_CHECK(cudaMemcpy(hc.data(), d_cand, (size_t)ncand*4, cudaMemcpyDeviceToHost));
    std::sort(hc.begin(), hc.end());
    if (ncand) CUDA_CHECK(cudaMemcpy(d_cand, hc.data(), (size_t)ncand*4, cudaMemcpyHostToDevice));
  }
  }

  /* ======================================================================
   *  STAGE 7' -- PAIRS PATH (p1_pairgen.cu)
   *
   *  Replaces trie traversal. Four steps:
   *    p1_count  : count owners per (block, k-mer)   -> hcnt[]
   *    (host)      exclusive prefix sum              -> hoff[]
   *    p1_fill   : fill owner list (CSR)             -> owner[]
   *    p2_pairs  : enumerate + dedup pairs            -> pairs[]
   *    p3_verify : banded DP per pair                 -> edges[], degree[]
   *
   *  The trie, candidate bitmap, and DFS scratch are not used at all in
   *  this path.
   * ====================================================================== */
  int32_t  npair = 0, nedges_p = 0;
  uint32_t nslot = 0;
  double   t_p1 = 0.0, t_p2 = 0.0, t_p3 = 0.0;
  unsigned long long nband = 0;

  if (use_pairs) {
    const int32_t nblk = tau + 1;
    const int32_t klen = height / nblk;
    const int32_t nwin = 2 * tau + 1;
    if (klen < 1) { fprintf(stderr, "error: klen < 1 (height %d, tau %d)\n", height, tau); return 1; }
    if (klen > 19) { fprintf(stderr, "error: klen %d > 19, 64-bit key isn't enough\n", klen); return 1; }

    /* Max number of entries; table is made >= 2x so the load factor is <= 0.5.
     * Measured on OP1 113,985: 5,802,030 entries out of 6,122,142 max. */
    const int64_t nent_max = (int64_t)nseq * nblk * nwin;
    nslot = 1u; while ((int64_t)nslot < nent_max * 2) nslot <<= 1;
    const uint32_t hmask = nslot - 1u;

    uint64_t *d_hkey = NULL; int32_t *d_hcnt = NULL, *d_hoff = NULL,
             *d_hfill = NULL, *d_owner = NULL, *d_npair = NULL, *d_povf = NULL;
    uint64_t *d_pkey = NULL; Edge *d_pairs = NULL;

    CUDA_CHECK(sc_malloc((void**)&d_hkey,  (size_t)nslot * 8));
    CUDA_CHECK(sc_malloc((void**)&d_hcnt,  (size_t)nslot * 4));
    CUDA_CHECK(sc_malloc((void**)&d_hoff,  (size_t)nslot * 4));
    CUDA_CHECK(sc_malloc((void**)&d_hfill, (size_t)nslot * 4));
    CUDA_CHECK(sc_malloc((void**)&d_npair, 4));
    CUDA_CHECK(sc_malloc((void**)&d_povf,  4));
    CUDA_CHECK(cudaMemset(d_hkey, 0, (size_t)nslot * 8));
    CUDA_CHECK(cudaMemset(d_hcnt, 0, (size_t)nslot * 4));
    sc_log("[p1] klen %d, %d blocks x %d shifts, table %u slots (%.1f MB)\n",
            klen, nblk, nwin, nslot, nslot * 16.0 / 1048576.0);

    /* ---- p1_count ---- */
    t0 = now_ms();
#if defined(STARCODE_CPU_SHIM)
    LAUNCH(nent_max, p1_count, d_basesT_lin, nseq, height, klen, tau, nwin,
           d_hkey, d_hcnt, hmask);
#else
    p1_count<<<blocks, tpb>>>(d_basesT_lin, nseq, height, klen, tau, nwin,
           d_hkey, d_hcnt, hmask);
#endif
    CUDA_SYNC("p1_count");

    /* ---- exclusive prefix sum on host (once, ~O(nslot)) ---- */
    {
      std::vector<int32_t> hcnt(nslot), hoff(nslot);
      CUDA_CHECK(cudaMemcpy(hcnt.data(), d_hcnt, (size_t)nslot*4, cudaMemcpyDeviceToHost));
      int64_t acc = 0; int32_t nbucket_multi = 0, max_owners = 0;
      for (uint32_t s = 0; s < nslot; ++s) {
        hoff[s] = (int32_t)acc; acc += hcnt[s];
        if (hcnt[s] > 1) ++nbucket_multi;
        if (hcnt[s] > max_owners) max_owners = hcnt[s];
      }
      CUDA_CHECK(cudaMemcpy(d_hoff, hoff.data(), (size_t)nslot*4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemset(d_hfill, 0, (size_t)nslot*4));
      CUDA_CHECK(sc_malloc((void**)&d_owner, (size_t)acc * 4));
      sc_log("[p1] %lld entries, %d buckets with >1 owner, largest has %d owners\n",
              (long long)acc, nbucket_multi, max_owners);
    }

    /* ---- p1_fill ---- */
#if defined(STARCODE_CPU_SHIM)
    LAUNCH(nent_max, p1_fill, d_basesT_lin, nseq, height, klen, tau, nwin,
           d_hkey, d_hoff, d_hfill, d_owner, hmask);
#else
    p1_fill<<<blocks, tpb>>>(d_basesT_lin, nseq, height, klen, tau, nwin,
           d_hkey, d_hoff, d_hfill, d_owner, hmask);
#endif
    CUDA_SYNC("p1_fill");
    t_p1 = now_ms() - t0;

    /* ---- p2_pairs (with table growth if needed) ---- */
    int32_t pair_cap = sc_max(1024, nseq * 4);
    uint32_t pslot = 1u; while (pslot < (uint32_t)pair_cap * 2u) pslot <<= 1;
    for (int attempt = 0; attempt < 6; ++attempt) {
      CUDA_CHECK(sc_malloc((void**)&d_pkey,  (size_t)pslot * 8));
      CUDA_CHECK(sc_malloc((void**)&d_pairs, (size_t)pair_cap * sizeof(Edge)));
      CUDA_CHECK(cudaMemset(d_pkey, 0, (size_t)pslot * 8));
      CUDA_CHECK(cudaMemset(d_npair, 0, 4));
      CUDA_CHECK(cudaMemset(d_povf,  0, 4));
      t0 = now_ms();
#if defined(STARCODE_CPU_SHIM)
      LAUNCH(nslot, p2_pairs, d_hcnt, d_hoff, d_owner, nslot,
             d_pkey, pslot - 1u, d_pairs, d_npair, pair_cap, d_povf);
#else
      p2_pairs<<<blocks, tpb>>>(d_hcnt, d_hoff, d_owner, nslot,
             d_pkey, pslot - 1u, d_pairs, d_npair, pair_cap, d_povf);
#endif
      CUDA_SYNC("p2_pairs");
      t_p2 = now_ms() - t0;

      int32_t got = 0, hash_overflow = 0;
      CUDA_CHECK(cudaMemcpy(&got, d_npair, 4, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&hash_overflow, d_povf,  4, cudaMemcpyDeviceToHost));
      if (got <= pair_cap && hash_overflow == 0) { npair = got; break; }
      /* Capacity too small OR dedup table too dense -> grow both and retry.
       * Silently dropping pairs would break correctness, so this has to
       * either converge or fail loudly. */
      sc_log("[p2] retry: pairs %d/%d, probing overflow %d\n", got, pair_cap, hash_overflow);
      CUDA_CHECK(sc_free(d_pkey)); CUDA_CHECK(sc_free(d_pairs));
      d_pkey = NULL; d_pairs = NULL;
      pair_cap = sc_max(pair_cap * 2, got * 2);
      pslot = 1u; while (pslot < (uint32_t)pair_cap * 2u) pslot <<= 1;
      npair = -1;
    }
    if (npair < 0) { fprintf(stderr, "error: pair capacity didn't converge\n"); return 1; }
    sc_log("[p2] %d unique candidate pairs (%.2f per string)\n",
            npair, npair / (double)nseq);

    /* ---- p3_verify ---- */
    if (edge_cap < npair) {
      CUDA_CHECK(sc_free(d_edges));
      edge_cap = npair + 16;
      CUDA_CHECK(sc_malloc((void**)&d_edges, (size_t)edge_cap * sizeof(Edge)));
    }
    CUDA_CHECK(cudaMemset(d_nedges, 0, 4));
    CUDA_CHECK(cudaMemset(d_degree, 0, (size_t)nseq*4));
    CUDA_CHECK(cudaMemset(d_nvisit, 0, 8));
    t0 = now_ms();
#if defined(STARCODE_CPU_SHIM)
    {
      int32_t nwarp_cpu = sc_max(1, sc_min(npair, sc_shim_nthreads() * 4));
      LAUNCH_WARP(nwarp_cpu, p3_verify, d_basesT_lin, height, d_slens, d_pairs, npair, tau,
                  d_edges, d_nedges, edge_cap, d_degree, d_nvisit);
    }
#else
    {
      int32_t nwarp_cpu = sc_max(1, sc_min(npair, nsm * 32 * (tpb / WARP_SZ)));
      int  p3_blocks = (nwarp_cpu * WARP_SZ + tpb - 1) / tpb;
      p3_verify<<<p3_blocks, tpb>>>(d_basesT_lin, height, d_slens, d_pairs, npair, tau,
                  d_edges, d_nedges, edge_cap, d_degree, d_nvisit);
    }
#endif
    CUDA_SYNC("p3_verify");
    t_p3 = now_ms() - t0;

    CUDA_CHECK(cudaMemcpy(&nedges_p, d_nedges, 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&nband,    d_nvisit, 8, cudaMemcpyDeviceToHost));
    if (nedges_p > edge_cap) { fprintf(stderr, "error: edges exceed capacity\n"); return 1; }
    sc_log("[p3] %d edges from %d pairs (%.1f%% selectivity), %llu band rows\n",
            nedges_p, npair, 100.0 * nedges_p / (double)sc_max(npair,1), nband);

    /*  Highest VRAM point of the pairs path: the k-mer hash table, pair list,
     *  edge list, and base buffer are all still alive here. Read BEFORE the
     *  frees below, so the comparison against the driver matches sc_vram_peak
     *  as computed by the tracker. */
    vram_driver_peak = sc_vram_driver(vram_base_free);

    sc_free(d_hkey); sc_free(d_hcnt); sc_free(d_hoff); sc_free(d_hfill);
    sc_free(d_owner); sc_free(d_npair); sc_free(d_povf);
    sc_free(d_pkey);  sc_free(d_pairs);
  }

  /* ---- 7: KERNEL 2 ---- */
  K2Scratch scr; memset(&scr, 0, sizeof scr);
  scr.height1 = height + 1;

  int32_t nedges = -1;
  double  t_k2   = 0.0;
  unsigned long long nvisit = 0;

  if (use_pairs) {
    /* Edges were already produced by p3_verify; K2 and all its scratch are
     * skipped. nvisit is reported as the number of band rows so the metrics
     * column keeps meaning as "core operation" in both paths. */
    nedges = nedges_p;
    nvisit = nband;
  } else {

#if defined(STARCODE_CPU_SHIM)
  int32_t nwarp = sc_max(1, sc_min(ncand, sc_shim_nthreads() * 4));
#else
  int32_t nwarp = sc_max(1, sc_min(ncand, nsm * 32 * (tpb / WARP_SZ)));
  int  k2_blocks = (nwarp * WARP_SZ + tpb - 1) / tpb;
  nwarp = k2_blocks * (tpb / WARP_SZ);
#endif
  {
    int64_t nb = (int64_t)nwarp * scr.height1;
    CUDA_CHECK(sc_malloc((void**)&scr.band,  (size_t)nb * 2 * WARP_SZ * 4));
    CUDA_CHECK(sc_malloc((void**)&scr.stack_node, (size_t)nb * 4));
    CUDA_CHECK(sc_malloc((void**)&scr.stack_child, (size_t)nb * 4));
    sc_log("[k2] %d warp, scratch %.1f MB\n",
            nwarp, nb * (2.0 * WARP_SZ + 2) * 4 / 1048576.0);
  }

  for (int attempt = 0; attempt < 3; ++attempt) {
    CUDA_CHECK(cudaMemset(d_nedges, 0, 4));
    CUDA_CHECK(cudaMemset(d_degree, 0, (size_t)nseq*4));
    CUDA_CHECK(cudaMemset(d_nvisit, 0, 8));
    t0 = now_ms();
#if defined(STARCODE_CPU_SHIM)
    LAUNCH_WARP(nwarp, k2_search, dtrie, d_query, height, d_cand, ncand, tau,
                d_edges, d_nedges, edge_cap, d_degree, d_nvisit, scr);
#else
    k2_search<<<k2_blocks, tpb>>>(dtrie, d_query, height, d_cand, ncand, tau,
                d_edges, d_nedges, edge_cap, d_degree, d_nvisit, scr);
#endif
    CUDA_SYNC("k2_search");
    t_k2 = now_ms() - t0;

    /*  Highest point of the trie path: flat trie, two k-mer bitmaps, K2 band
     *  scratch, and the edge list are all alive at once. Read here so it's
     *  comparable to the pairs path peak. */
    if (vram_driver_peak == 0) vram_driver_peak = sc_vram_driver(vram_base_free);

    int32_t got = 0;
    CUDA_CHECK(cudaMemcpy(&got, d_nedges, 4, cudaMemcpyDeviceToHost));
    if (got <= edge_cap) { nedges = got; break; }
    /* atomicAdd still increments the counter even when the slot is full -> we
     * know the capacity needed and rerun Kernel 2. */
    sc_log("[k2] edge capacity %d < %d, reallocating\n", edge_cap, got);
    CUDA_CHECK(sc_free(d_edges));
    edge_cap = got * 2;
    CUDA_CHECK(sc_malloc((void**)&d_edges, (size_t)edge_cap * sizeof(Edge)));
  }
  if (nedges < 0) { fprintf(stderr, "error: edge capacity didn't converge\n"); return 1; }

  CUDA_CHECK(cudaMemcpy(&nvisit, d_nvisit, 8, cudaMemcpyDeviceToHost));
  sc_log("[k2] %d edges, %llu nodes visited\n", nedges, nvisit);
  }

  /* ---- 8: KERNEL 3 ---- */
  t0 = now_ms();
#if defined(STARCODE_CPU_SHIM)
  LAUNCH(nseq,   k3_init_parent, d_parent, nseq);
  CUDA_CHECK(cudaDeviceSynchronize());
  LAUNCH(nedges, k3_union_edges, d_edges, nedges, d_parent);
  CUDA_CHECK(cudaDeviceSynchronize());
  LAUNCH(nseq,   k3_flatten, d_parent, nseq);
  CUDA_CHECK(cudaDeviceSynchronize());
#else
  k3_init_parent<<<blocks, tpb>>>(d_parent, nseq);
  CUDA_CHECK(cudaDeviceSynchronize());
  k3_union_edges<<<sc_max(1,(nedges+tpb-1)/tpb), tpb>>>(d_edges, nedges, d_parent);
  CUDA_CHECK(cudaDeviceSynchronize());
  k3_flatten<<<blocks, tpb>>>(d_parent, nseq);
  CUDA_CHECK(cudaDeviceSynchronize());
#endif

  CUDA_CHECK(cudaMemset(d_csum, 0, (size_t)nseq*4));
  CUDA_CHECK(cudaMemset(d_bcount, 0, (size_t)nseq*4));
  CUDA_CHECK(cudaMemset(d_bdeg, 0, (size_t)nseq*4));
  { std::vector<int32_t> big(nseq, 0x7fffffff);
    CUDA_CHECK(cudaMemcpy(d_centroid, big.data(), (size_t)nseq*4, cudaMemcpyHostToDevice)); }

#if defined(STARCODE_CPU_SHIM)
  LAUNCH(nseq, k3_sum_count,  d_parent, d_count, nseq, d_csum);
  CUDA_CHECK(cudaDeviceSynchronize());
  LAUNCH(nseq, k3_max_count,  d_parent, d_count, nseq, d_bcount);
  CUDA_CHECK(cudaDeviceSynchronize());
  LAUNCH(nseq, k3_max_degree, d_parent, d_count, d_degree, nseq, d_bcount, d_bdeg);
  CUDA_CHECK(cudaDeviceSynchronize());
  LAUNCH(nseq, k3_pick, d_parent, d_count, d_degree, nseq, d_bcount, d_bdeg, d_centroid);
  CUDA_CHECK(cudaDeviceSynchronize());
#else
  k3_sum_count <<<blocks, tpb>>>(d_parent, d_count, nseq, d_csum);
  CUDA_CHECK(cudaDeviceSynchronize());
  k3_max_count <<<blocks, tpb>>>(d_parent, d_count, nseq, d_bcount);
  CUDA_CHECK(cudaDeviceSynchronize());
  k3_max_degree<<<blocks, tpb>>>(d_parent, d_count, d_degree, nseq, d_bcount, d_bdeg);
  CUDA_CHECK(cudaDeviceSynchronize());
  k3_pick      <<<blocks, tpb>>>(d_parent, d_count, d_degree, nseq, d_bcount, d_bdeg, d_centroid);
  CUDA_CHECK(cudaDeviceSynchronize());
#endif
  double t_k3 = now_ms() - t0;

  /* ---- 9: D->H transfer + output ---- */
  t0 = now_ms();
  std::vector<int32_t> parent(nseq), csum(nseq), centroid(nseq);
  CUDA_CHECK(cudaMemcpy(parent.data(),   d_parent,   (size_t)nseq*4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(csum.data(),     d_csum,     (size_t)nseq*4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(centroid.data(), d_centroid, (size_t)nseq*4, cudaMemcpyDeviceToHost));
  double t_d2h = now_ms() - t0;

  /* build clusters: root -> members */
  std::vector<int32_t> slot(nseq, -1);
  std::vector<Cluster> cl;
  for (int32_t i = 0; i < nseq; ++i) {
    int32_t r = parent[i];
    if (slot[r] < 0) {
      slot[r] = (int32_t)cl.size();
      Cluster c; c.centroid = centroid[r]; c.count = csum[r];
      cl.push_back(c);
    }
    cl[slot[r]].members.push_back(i);
  }
  std::stable_sort(cl.begin(), cl.end(), cluster_gt);

  FILE *fo = out ? fopen(out, "w") : stdout;
  if (!fo) { fprintf(stderr, "error: cannot write %s\n", out); return 1; }

  /* strings have their padding stripped when printed (matches unpad_useq) */
  auto unpad = [](const std::string &s) {
    size_t p = 0; while (p < s.size() && s[p] == ' ') ++p; return s.substr(p);
  };
  for (size_t i = 0; i < cl.size(); ++i) {
    fprintf(fo, "%s\t%d\t", unpad(useq[cl[i].centroid].seq).c_str(), cl[i].count);
    /* members: centroid first, then the rest by index */
    fprintf(fo, "%s", unpad(useq[cl[i].centroid].seq).c_str());
    for (size_t k = 0; k < cl[i].members.size(); ++k) {
      int32_t m = cl[i].members[k];
      if (m == cl[i].centroid) continue;
      fprintf(fo, ",%s", unpad(useq[m].seq).c_str());
    }
    fprintf(fo, "\n");
  }
  if (out) fclose(fo);

  double t_all = now_ms() - t_all0;
  sc_log("[result] %zu clusters from %d unique strings (%lld reads)\n",
          cl.size(), nseq, (long long)nreads);
  sc_log("[time] read+dedup %.1f | pad %.1f | trie %.1f | H2D %.1f | "
                  "K1 %.1f | K2 %.1f | K3 %.1f | D2H %.1f | total %.1f ms\n",
          t_read, t_pad, t_trie, t_h2d, t_k1, t_k2, t_k3, t_d2h, t_all);

  if (metrics) {
    FILE *fm = fopen(metrics, "w");
    if (fm) {
      fprintf(fm, "{\n");
      fprintf(fm, "  \"mode\": \"%s\",\n",
#if defined(STARCODE_CPU_SHIM)
              "cpu-shim"
#else
              "cuda"
#endif
              );
      fprintf(fm, "  \"input\": \"%s\",\n", in);
      fprintf(fm, "  \"nreads\": %lld,\n", (long long)nreads);
      fprintf(fm, "  \"nseq_unique\": %d,\n", nseq);
      fprintf(fm, "  \"height\": %d,\n  \"medianlen\": %d,\n  \"tau\": %d,\n",
              height, medianlen, tau);
      fprintf(fm, "  \"trie_nodes\": %d,\n", trie.nnodes);
      fprintf(fm, "  \"k1_candidates\": %d,\n", ncand);
      fprintf(fm, "  \"k1_filtered_pct\": %.2f,\n", 100.0*(nseq-ncand)/(double)nseq);
      fprintf(fm, "  \"k2_edges\": %d,\n", nedges);
      fprintf(fm, "  \"k2_nodes_visited\": %llu,\n", nvisit);
      fprintf(fm, "  \"nclusters\": %zu,\n", cl.size());
      fprintf(fm, "  \"path\": \"%s\",\n", use_pairs ? "pairs" : "trie");
      fprintf(fm, "  \"p2_pairs\": %d,\n", npair);
      fprintf(fm, "  \"p2_kmer_slots\": %u,\n", nslot);
      fprintf(fm, "  \"p3_band_rows\": %llu,\n", nband);
      /*  vram_peak_mb   = exact peak requested by the program (tracker)
       *  vram_driver_mb = peak seen by the driver (cudaMemGetInfo);
       *                   always >= vram_peak_mb since it includes the CUDA
       *                   context and allocator granularity.
       *  vram_alloc_total_mb = sum of ALL allocations without accounting
       *                   for frees; reported only to show that the peak
       *                   number isn't a naive sum.                       */
      fprintf(fm, "  \"vram_peak_mb\": %.2f,\n", sc_vram_peak / 1048576.0);
      fprintf(fm, "  \"vram_driver_mb\": %.2f,\n", vram_driver_peak / 1048576.0);
      fprintf(fm, "  \"vram_alloc_total_mb\": %.2f,\n", sc_vram_total / 1048576.0);
      fprintf(fm, "  \"vram_device_total_mb\": %.2f,\n", vram_total_dev / 1048576.0);
      fprintf(fm, "  \"vram_nalloc\": %d,\n", sc_nalloc);
      fprintf(fm, "  \"host_peak_rss_mb\": %.2f,\n", host_peak_rss_mb());
      fprintf(fm, "  \"ms\": { \"read_dedup\": %.3f, \"pad\": %.3f, \"trie\": %.3f,"
                  " \"h2d\": %.3f, \"k1\": %.3f, \"k2\": %.3f, \"k3\": %.3f,"
                  " \"p1\": %.3f, \"p2\": %.3f, \"p3\": %.3f,"
                  " \"d2h\": %.3f, \"total\": %.3f }\n",
              t_read, t_pad, t_trie, t_h2d, t_k1, t_k2, t_k3,
              t_p1, t_p2, t_p3, t_d2h, t_all);
      fprintf(fm, "}\n");
      fclose(fm);
    }
  }

  /*  Tracker self-test: after ALL frees below, sc_vram_cur must be zero.
   *  A nonzero value means either some allocation was never freed OR
   *  sc_free() failed to decrement -- and in the second case the reported
   *  peak numbers can't be trusted. Checked at the end, reported to stderr
   *  so it doesn't slip by silently. */
  sc_free(d_basesT); sc_free(d_basesT_lin); sc_free(d_query); sc_free(d_slens);
  sc_free(d_child); sc_free(d_path);
  sc_free(d_bm1); sc_free(d_bm2); sc_free(d_cand); sc_free(d_ncand);
  sc_free(d_degree); sc_free(d_parent); sc_free(d_count); sc_free(d_csum);
  sc_free(d_bcount); sc_free(d_bdeg); sc_free(d_centroid);
  sc_free(d_nedges); sc_free(d_nvisit); sc_free(d_edges);
  sc_free(scr.band); sc_free(scr.stack_node); sc_free(scr.stack_child);

  if (sc_vram_cur != 0)
    fprintf(stderr, "warning: VRAM tracker unbalanced -- %.2f MB "
                    "not freed (%zu allocations); the peak of %.2f MB "
                    "may be too low\n",
            sc_vram_cur / 1048576.0, sc_alloc_sz.size(), sc_vram_peak / 1048576.0);
  else
    sc_log("[mem] VRAM peak %.2f MB (%d allocations, balanced), host RSS %.2f MB\n",
           sc_vram_peak / 1048576.0, sc_nalloc, host_peak_rss_mb());
  return 0;
}
