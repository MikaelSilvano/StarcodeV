/*
** main-starcodev-gpu.c -- driver of the GPU build of StarcodeV.
**
** Same driver as main-starcodev.c, with the heavy stages calling their GPU
** versions from gs_api.h: S1 and the S1 audit, S2, H, S3 and S4 (the
** filtered candidate search and the exact check). Options, log messages,
** thresholds and output format are those of the sequential build, and the
** output is byte-identical to it (README.md describes the check). The
** extra log lines are the device report at the start and the wall time per
** stage at the end.
**
** With --approx, or with more cores than --exact-max, the filtered S4 search
** runs on the GPU while the filtered S3 merge and the filtered auto-tau
** histogram stay on the CPU.
**
** Pipeline: S1 cores -> S2 consensus -> H exact distance histogram ->
** S3 consensus merge -> S4 orphan absorption. S3 runs before S4 because S4
** checks its picks against the S3 components and the gap between them.
** In the filtered path S4 runs first; the two stages read nothing from each
** other there, so their order does not matter.
**
** The Starcode options (-i -o -t -d -c -q -v -h, --print-clusters,
** --seq-id, --tidy) keep their meaning, as in src/main-starcode.c of
** Starcode v1.4; -r and -s are rejected because StarcodeV has no message
** passing or sphere mode.
*/
#include <getopt.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "starcodev.h"
#include "pairgen.h"
#include "autocal.h"
#include "exactcons.h"
#include "output_writer.h"
#include "gs_api.h"
#include "sv_alloc.h"

#define ERRM "starcodev error:"
#define STARCODEV_MAX_TAU 32

char *USAGE =
"\n"
"Usage:  starcodev [options]\n"
"\n"
"  general options:\n"
"    -t --threads: accepted for compatibility (the GPU decides its own parallelism)\n"
"    -q --quiet: quiet output (default verbose)\n"
"    -v --version: display version and exit\n"
"    -h --help: display this help and exit\n"
"\n"
"  cluster options: (algorithm: StarcodeV's 4-stage connected components)\n"
"    -c --connected-comp: accepted for compatibility (always on)\n"
"       --tau-core: Levenshtein threshold for Stage 1 core formation (default 8)\n"
"       --tau-abs: Stage 4 orphan-absorption threshold (default 16, or automatic with --auto-tau)\n"
"       --tau-cons: Stage 3 consensus-merge threshold (default 20, or automatic with --auto-tau)\n"
"       --auto-tau: pick tau-abs & tau-cons automatically from the separability gap (see autocal.h)\n"
"       --sig-abs: Hamming signature pre-filter threshold for the Stage 3/4 candidate searches (default 96)\n"
"       --margin: safety margin for --auto-tau, tau = floor((ceiling-1)*(1-margin)) (default 0.25)\n"
"       --auto-tau-hist: file to write the consensus distance histogram to (TSV: d, pairs)\n"
"\n"
"  candidate search and checks\n"
"       --anchor-occ: anchor occurrences used per read in the S1/S4 candidate search (default 4)\n"
"       --exact-max: largest number of cores handled with exact S3/S4 (default 50000)\n"
"       --audit-sample: reads checked exactly against S1 (default 0 = off)\n"
"       --approx: filtered S3/S4 only, one anchor occurrence per read (faster, no exact checks)\n"
"\n"
"  input/output options (single file, default)\n"
"    -i --input: input file (default stdin)\n"
"    -o --output: output file (default stdout)\n"
"\n"
"  output format options\n"
"       --print-clusters: outputs cluster compositions\n"
"       --seq-id: print sequence id numbers (1-based)\n"
"       --tidy: print each sequence and its centroid\n"
"\n";

#define VERSION "starcodev-gpu"

void say_usage(void) { fprintf(stderr, "%s\n", USAGE); }
void say_version(void) { fprintf(stderr, VERSION "\n"); }

static double wall_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

void SIGSEGV_handler(int sig) {
    fprintf(stderr, "Error: signal %d (starcodev)\n", sig);
    exit(1);
}

int main(int argc, char **argv) {
    signal(SIGSEGV, SIGSEGV_handler);

    static int cl_flag = 0;   /* --print-clusters */
    static int id_flag = 0;   /* --seq-id */
    static int tidy_flag = 0; /* --tidy */
    static int vb_flag = 1;   /* verbose, turned off with -q */
    static int cp_flag = 0;   /* -c, accepted, doesn't change behavior */
    static int auto_flag = 0; /* --auto-tau */

    int tau_core = SV_TAU_CORE;
    int tau_abs = SV_TAU_ABS;
    int tau_cons = SV_TAU_CONS;
    int sig_abs = SV_SIG_ABS;
    double margin = CAL_MARGIN;
    char *hist_path = NULL;
    static int approx_flag = 0;  /* --approx */
    int anchor_occ = 4;
    int exact_max = 50000;
    int audit_sample = 0;
    int threads = -1;  /* accepted for Starcode compatibility, ignored (the GPU does the parallel work) */
    (void)threads;

    char *const UNSET = "unset";
    char *input = UNSET;
    char *output = UNSET;

    if (argc == 1 && isatty(0)) {
        say_usage();
        return EXIT_SUCCESS;
    }

    int c;
    while (1) {
        int option_index = 0;
        static struct option long_options[] = {
            {"print-clusters", no_argument,       &cl_flag,   1},
            {"seq-id",         no_argument,       &id_flag,   1},
            {"tidy",           no_argument,       &tidy_flag, 1},
            {"quiet",          no_argument,       &vb_flag,   0},
            {"connected-comp", no_argument,       &cp_flag,   1},
            {"auto-tau",       no_argument,       &auto_flag, 1},
            {"version",        no_argument,             0, 'v'},
            {"help",           no_argument,             0, 'h'},
            {"input",          required_argument,       0, 'i'},
            {"output",         required_argument,       0, 'o'},
            {"threads",        required_argument,       0, 't'},
            {"tau-core",       required_argument,       0, 1001},
            {"tau-abs",        required_argument,       0, 1002},
            {"tau-cons",       required_argument,       0, 1003},
            {"sig-abs",        required_argument,       0, 1004},
            {"margin",         required_argument,       0, 1005},
            {"auto-tau-hist",  required_argument,       0, 1006},
            {"approx",         no_argument,       &approx_flag, 1},
            {"anchor-occ",     required_argument,       0, 1007},
            {"exact-max",      required_argument,       0, 1008},
            {"audit-sample",   required_argument,       0, 1009},
            {"dist",           required_argument,       0, 'd'},  /* alias for --tau-core, for compatibility */
            {"sphere",         no_argument,             0, 's'},
            {"cluster-ratio",  required_argument,       0, 'r'},
            {0, 0, 0, 0}
        };

        c = getopt_long(argc, argv, "hi:o:qct:v", long_options, &option_index);
        if (c == -1) break;

        switch (c) {
        case 0:
            break;  /* the flag was already set directly by getopt_long */
        case 'v':
            say_version();
            return EXIT_SUCCESS;
        case 'h':
            say_version();
            say_usage();
            return EXIT_SUCCESS;
        case 'i':
            if (input == UNSET) input = optarg;
            else { fprintf(stderr, "%s --input set more than once\n", ERRM); say_usage(); return EXIT_FAILURE; }
            break;
        case 'o':
            if (output == UNSET) output = optarg;
            else { fprintf(stderr, "%s --output set more than once\n", ERRM); say_usage(); return EXIT_FAILURE; }
            break;
        case 'q':
            vb_flag = 0;
            break;
        case 'c':
            cp_flag = 1;
            break;
        case 't':
            threads = atoi(optarg);
            break;
        case 'd':
        case 1001:
            tau_core = atoi(optarg);
            if (tau_core < 0 || tau_core > STARCODEV_MAX_TAU) {
                fprintf(stderr, "%s --tau-core/--dist must be in [0,%d]\n", ERRM, STARCODEV_MAX_TAU);
                return EXIT_FAILURE;
            }
            break;
        case 1002:
            tau_abs = atoi(optarg);
            break;
        case 1003:
            tau_cons = atoi(optarg);
            break;
        case 1004:
            sig_abs = atoi(optarg);
            break;
        case 1005:
            margin = atof(optarg);
            if (margin < 0.0 || margin >= 1.0) {
                fprintf(stderr, "%s --margin must be in [0,1)\n", ERRM);
                return EXIT_FAILURE;
            }
            break;
        case 1006:
            hist_path = optarg;
            break;
        case 1007:
            anchor_occ = atoi(optarg);
            if (anchor_occ < 1 || anchor_occ > 64) {
                fprintf(stderr, "%s --anchor-occ must be in [1,64]\n", ERRM);
                return EXIT_FAILURE;
            }
            break;
        case 1008:
            exact_max = atoi(optarg);
            break;
        case 1009:
            audit_sample = atoi(optarg);
            break;
        case 's':
            fprintf(stderr, "%s --sphere is not supported by StarcodeV "
                    "(connected-components only)\n", ERRM);
            return EXIT_FAILURE;
        case 'r':
            fprintf(stderr, "%s --cluster-ratio is not supported by StarcodeV "
                    "(there is no message-passing algorithm)\n", ERRM);
            return EXIT_FAILURE;
        default:
            say_usage();
            return EXIT_FAILURE;
        }
    }

    if (optind < argc) {
        if (optind == argc - 1 && input == UNSET) {
            input = argv[optind];
        } else {
            fprintf(stderr, "%s too many options\n", ERRM);
            say_usage();
            return EXIT_FAILURE;
        }
    }

    if (tidy_flag && (cl_flag || id_flag)) {
        fprintf(stderr, "%s --tidy flag is not compatible with options "
                "--print-clusters and --seq-id\n", ERRM);
        say_usage();
        return EXIT_FAILURE;
    }

    FILE *fin = stdin;
    if (input != UNSET) {
        fin = fopen(input, "r");
        if (!fin) { fprintf(stderr, "%s cannot open input file %s\n", ERRM, input); return EXIT_FAILURE; }
    }
    FILE *fout = stdout;
    if (output != UNSET) {
        fout = fopen(output, "w");
        if (!fout) { fprintf(stderr, "%s cannot open output file %s\n", ERRM, output); return EXIT_FAILURE; }
    }

    if (vb_flag) fprintf(stderr, "running %s\n", VERSION);
    if (!gs_device_report(vb_flag ? stderr : NULL)) return EXIT_FAILURE;
    double t_start = wall_now(), t_mark = t_start;
    double t_s1 = 0, t_s2 = 0, t_h = 0, t_s3 = 0, t_s4 = 0;

    /* ---------------------------------------------------------- read input */
    sv_out_rawinput_t raw;
    sv_out_read_input(fin, &raw);
    if (fin != stdin) fclose(fin);
    if (raw.n_lines == 0) {
        fprintf(stderr, "%s no input sequences\n", ERRM);
        return EXIT_FAILURE;
    }

    sv_out_uniqinput_t uniq;
    sv_out_build_unique(&raw, &uniq);
    int32_t n = uniq.n;
    if (vb_flag) fprintf(stderr, "%d input lines, %d distinct reads\n", raw.n_lines, n);

    const char **seqs_c = (const char **)sv_malloc((size_t)n * sizeof(char *));
    for (int32_t i = 0; i < n; i++) seqs_c[i] = uniq.seqs[i];
    for (int32_t i = 0; i < n; i++) {
        if (uniq.lens[i] > gs_max_len()) {
            fprintf(stderr, "%s read %d has %d bases; the GPU build handles up to %d "
                    "(use the sequential build for longer reads)\n", ERRM, i + 1, uniq.lens[i], gs_max_len());
            return EXIT_FAILURE;
        }
    }
    t_mark = wall_now();

    /* ---------------------------------------------------------- pipeline */
    if (approx_flag) anchor_occ = 1;
    int32_t *lab1 = (int32_t *)sv_malloc((size_t)n * sizeof(int32_t));
    sv_work_t w1; int32_t iters1;
    gs_s1_cores((const char *const *)seqs_c, uniq.lens, n, tau_core,
                SV_N_ITER_S1, SV_THETA_HIGH, anchor_occ, lab1, &w1, &iters1);

    sv_core_list_t cores;
    int32_t *orph_idx; int32_t n_orphans;
    sv_split_cores_orphans(lab1, n, &cores, &orph_idx, &n_orphans);

    if (vb_flag) {
        cal_coverage_t coverage = cal_core_coverage(lab1, n);
        fprintf(stderr, "S1: %d cores, %d orphans, %.2f%% of distinct reads in cores (anchor occurrences: %d)\n",
                coverage.core_count, coverage.orphan_count, 100.0 * coverage.frac_reads_in_cores, anchor_occ);
    }
    if (audit_sample > 0) {
        ec_audit_t audit;
        gs_s1_audit((const char *const *)seqs_c, uniq.lens, n, lab1, tau_core, audit_sample, &audit);
        if (vb_flag)
            fprintf(stderr, "S1 audit: %d sampled reads, %lld exact neighbours within %d, "
                    "%lld of them in another S1 component (%d sampled reads affected)\n",
                    audit.sampled, (long long)audit.neighbours, tau_core, (long long)audit.cross, audit.reads_with_cross);
    }

    t_s1 = wall_now() - t_mark; t_mark = wall_now();
    sv_s2_result_t s2;
    gs_s2_consensus(&cores, (const char *const *)seqs_c, uniq.lens, &s2);
    t_s2 = wall_now() - t_mark; t_mark = wall_now();
    int32_t K = s2.count;

    const char **orph_seqs = (const char **)sv_malloc((size_t)(n_orphans > 0 ? n_orphans : 1) * sizeof(char *));
    int32_t *orph_lens = (int32_t *)sv_malloc((size_t)(n_orphans > 0 ? n_orphans : 1) * sizeof(int32_t));
    for (int32_t k = 0; k < n_orphans; k++) {
        orph_seqs[k] = seqs_c[orph_idx[k]];
        orph_lens[k] = uniq.lens[orph_idx[k]];
    }
    int32_t *cons_lens = (int32_t *)sv_malloc((size_t)(K > 0 ? K : 1) * sizeof(int32_t));
    for (int32_t k = 0; k < K; k++) {
        cons_lens[k] = (int32_t)strlen(s2.cons[k]);
        if (cons_lens[k] > gs_max_len()) {
            fprintf(stderr, "%s consensus %d has %d bases; the GPU build handles up to %d\n",
                    ERRM, k, cons_lens[k], gs_max_len());
            return EXIT_FAILURE;
        }
    }

    int exact = !approx_flag && K >= 2 && K <= exact_max;
    if (!approx_flag && K > exact_max && vb_flag)
        fprintf(stderr, "warning: %d cores > --exact-max %d, using the filtered S3/S4 "
                "(mode=approx, no purity guarantee)\n", K, exact_max);

    int32_t *best_dist = (int32_t *)sv_malloc((size_t)(n_orphans > 0 ? n_orphans : 1) * sizeof(int32_t));
    int32_t *best_idx = (int32_t *)sv_malloc((size_t)(n_orphans > 0 ? n_orphans : 1) * sizeof(int32_t));
    uint8_t *absorbed = (uint8_t *)sv_calloc((size_t)(n_orphans > 0 ? n_orphans : 1), 1);
    int32_t *s3_label = (int32_t *)sv_malloc((size_t)(K > 0 ? K : 1) * sizeof(int32_t));
    for (int32_t k = 0; k < n_orphans; k++) best_idx[k] = -1;

    if (exact) {
        /* ---- H: exact distance histogram over all consensus pairs */
        gs_exact_t *exact_ctx = gs_exact_create((const char *const *)s2.cons, cons_lens, K);
        int32_t dmax = cal_estimate_dmax(cons_lens, K, 0.5);
        int64_t *hist = (int64_t *)sv_calloc((size_t)dmax + 2, sizeof(int64_t));

        /* Edges are only needed up to 2*tau (S4 neighbour search), since storing
        ** everything up to dmax can run into millions of pairs on long reads.
        ** With --auto-tau tau isn't known yet, so that case takes two passes. */
        int32_t keep = 0;   /* set below in both branches */
        if (auto_flag) {
            gs_exact_all_pairs(exact_ctx, dmax, -1, hist);
        } else {
            int32_t tmax = tau_abs > tau_cons ? tau_abs : tau_cons;
            keep = 2 * tmax + 1 < dmax ? 2 * tmax + 1 : dmax;
            gs_exact_all_pairs(exact_ctx, dmax, keep, hist);
        }

        int32_t peak = -1, gap_start = 0, gap_len = 0, ceiling = -1; int kind = 0;
        if (!cal_ceiling_below_peak(hist, dmax, CAL_MIN_GAP, &peak, &gap_start, &gap_len, &ceiling, &kind))
            ceiling = dmax + 1;   /* no pair within dmax at all */
        int32_t tau_safe = (int32_t)((double)(ceiling - 1) * (1.0 - margin));
        if (tau_safe > ceiling - 1) tau_safe = ceiling - 1;
        if (tau_safe < 2) tau_safe = 2;

        if (vb_flag) {
            int64_t pair_count = 0; for (int32_t d = 0; d <= dmax; d++) pair_count += hist[d];
            if (kind == 1)
                fprintf(stderr, "H: %d consensus, %lld pairs within %d, peak d=%d, gap d=%d..%d, ceiling C=%d\n",
                        K, (long long)pair_count, dmax, peak, gap_start, gap_start + gap_len - 1, ceiling);
            else
                fprintf(stderr, "H: %d consensus, %lld pairs within %d, no gap below the peak, ceiling C=%d\n",
                        K, (long long)pair_count, dmax, ceiling);
        }
        if (hist_path) {
            FILE *fh = fopen(hist_path, "w");
            if (fh) { for (int32_t d = 0; d <= dmax; d++) fprintf(fh, "%d\t%lld\n", d, (long long)hist[d]); fclose(fh); }
        }

        if (auto_flag) {
            tau_abs = tau_cons = tau_safe;
            int32_t want = 2 * tau_safe + 1;
            keep = want < dmax ? want : dmax;
            gs_exact_all_pairs(exact_ctx, dmax, keep, hist);
            if (vb_flag) fprintf(stderr, "auto-tau: tau_abs=tau_cons=%d (margin %.2f)\n", tau_safe, margin);
        } else {
            /* a fixed threshold at or above the ceiling would join different oligos */
            if (tau_cons >= ceiling) {
                if (vb_flag) fprintf(stderr, "warning: tau_cons=%d >= ceiling %d, lowered to %d\n", tau_cons, ceiling, tau_safe);
                tau_cons = tau_safe;
            }
            if (tau_abs >= ceiling) {
                if (vb_flag) fprintf(stderr, "warning: tau_abs=%d >= ceiling %d, lowered to %d\n", tau_abs, ceiling, tau_safe);
                tau_abs = tau_safe;
            }
        }

        /* ---- S3: exact merge; S4 needs its components and the gap between them */
        t_h = wall_now() - t_mark; t_mark = wall_now();
        int32_t c_post;
        int64_t unions = gs_exact_merge(exact_ctx, tau_cons, keep, s3_label, &c_post);
        t_s3 = wall_now() - t_mark; t_mark = wall_now();
        if (vb_flag)
            fprintf(stderr, "S3: %d consensus -> %lld components at tau_cons=%d, closest pair across components d%s%d\n",
                    K, (long long)(K - unions), tau_cons, c_post > keep ? ">=" : "=", c_post);

        /* ---- S4: filtered candidates first, then the exact check */
        if (n_orphans > 0) {
            int32_t *s4_best_dist = (int32_t *)sv_malloc((size_t)n_orphans * sizeof(int32_t));
            int32_t *s4_best_idx = (int32_t *)sv_malloc((size_t)n_orphans * sizeof(int32_t));
            uint8_t *s4_absorbed = (uint8_t *)sv_calloc((size_t)n_orphans, 1);
            sv_work_t w3 = {0,0,0,0};
            gs_s4_absorb(orph_seqs, orph_lens, n_orphans, (const char *const *)s2.cons, cons_lens, K,
                         tau_abs, sig_abs, SV_N_ITER_S4, anchor_occ, s4_best_dist, s4_best_idx, s4_absorbed, &w3);
            ec_s4_stats_t s4_stats;
            gs_exact_s4_resolve(exact_ctx, orph_seqs, orph_lens, n_orphans, keep, c_post, tau_abs,
                                s4_best_dist, s4_best_idx, best_idx, absorbed, &s4_stats);
            for (int32_t k = 0; k < n_orphans; k++) best_dist[k] = s4_best_dist[k];
            if (vb_flag) {
                int64_t n_absorbed = 0; for (int32_t k = 0; k < n_orphans; k++) n_absorbed += absorbed[k];
                fprintf(stderr, "S4: %lld of %d orphans absorbed at tau_abs=%d; %lld proven by 2d < %d, "
                        "%lld checked against neighbours, %lld full scans; %lld moved to another component, "
                        "%lld found only by the exact check, %lld left alone on a tie\n",
                        (long long)n_absorbed, n_orphans, tau_abs, (long long)s4_stats.fast, c_post, (long long)s4_stats.local,
                        (long long)s4_stats.full, (long long)s4_stats.moved, (long long)s4_stats.added, (long long)s4_stats.tie_rejected);
            }
            free(s4_best_dist); free(s4_best_idx); free(s4_absorbed);
        }
        t_s4 = wall_now() - t_mark;
        gs_exact_free(exact_ctx);
        free(hist);
    } else {
        /* ---- filtered path: --approx, or more cores than --exact-max */
        if (auto_flag && K > 0) {
            int32_t tau_out = -1, ceiling_out = -1;
            cal_diagnostics_t diag;
            cal_auto_tau((const char *const *)s2.cons, cons_lens, K, margin, SV_N_ITER_S4, sig_abs,
                         &tau_out, &ceiling_out, &diag);
            if (hist_path && diag.hist) {
                FILE *fh = fopen(hist_path, "w");
                if (fh) { for (int32_t d = 0; d <= diag.dmax; d++) fprintf(fh, "%d\t%lld\n", d, (long long)diag.hist[d]); fclose(fh); }
            }
            if (tau_out > 0) {
                tau_abs = tau_out;
                tau_cons = tau_out;
                if (vb_flag) {
                    if (diag.kind == 1)
                        fprintf(stderr, "auto-tau: %lld candidate pairs, peak d=%d, gap d=%d..%d, ceiling=%d -> tau_abs=tau_cons=%d (margin %.2f)\n",
                                (long long)diag.n_pairs, diag.peak, diag.gap_start, diag.gap_start + diag.gap_len - 1, ceiling_out, tau_out, margin);
                    else
                        fprintf(stderr, "auto-tau: %lld candidate pairs, peak d=%d, no gap below the peak (no same-oligo mode); "
                                "ceiling = smallest distance %d -> tau_abs=tau_cons=%d (margin %.2f)\n",
                                (long long)diag.n_pairs, diag.peak, ceiling_out, tau_out, margin);
                }
            } else if (vb_flag) {
                fprintf(stderr, "auto-tau: empty histogram, falling back to default tau_abs=%d tau_cons=%d\n",
                        tau_abs, tau_cons);
            }
            free(diag.hist);
        }
        sv_work_t w3 = {0,0,0,0};
        if (n_orphans > 0 && K > 0)
            gs_s4_absorb(orph_seqs, orph_lens, n_orphans, (const char *const *)s2.cons, cons_lens, K,
                         tau_abs, sig_abs, SV_N_ITER_S4, anchor_occ, best_dist, best_idx, absorbed, &w3);
        sv_work_t w4 = {0,0,0,0};
        if (K > 0)
            sv_s3_merge_cons((const char *const *)s2.cons, cons_lens, K, tau_cons, sig_abs, SV_N_ITER_S3, s3_label, &w4);
    }

    int32_t *final_lab = (int32_t *)sv_malloc((size_t)n * sizeof(int32_t));
    sv_assemble(&cores, orph_idx, n_orphans, best_idx, absorbed, s3_label, n, final_lab);

    int32_t *canon = (int32_t *)sv_malloc((size_t)n * sizeof(int32_t));
    sv_canonical_partition(final_lab, seqs_c, n, canon);

    if (vb_flag) {
        int32_t maxc = -1;
        for (int32_t i = 0; i < n; i++) if (canon[i] > maxc) maxc = canon[i];
        fprintf(stderr, "done: %d clusters from %d distinct reads\n", maxc + 1, n);
        fprintf(stderr, "wall time (s): S1 %.2f, S2 %.2f, H %.2f, S3 %.2f, S4 %.2f, total %.2f\n",
                t_s1, t_s2, t_h, t_s3, t_s4, wall_now() - t_start);
    }

    sv_out_opts_t opts = { .show_clusters = cl_flag, .show_seqid = id_flag, .tidy = tidy_flag };
    sv_out_write(fout, &uniq, canon, &raw, &opts);

    if (fout != stdout) fclose(fout);

    free(seqs_c); free(lab1); free(orph_idx);
    free(orph_seqs); free(orph_lens); free(cons_lens);
    free(best_dist); free(best_idx); free(absorbed); free(s3_label); free(final_lab); free(canon);
    sv_core_list_free(&cores);
    sv_s2_result_free(&s2);
    sv_out_free_unique(&uniq);
    sv_out_free_raw(&raw);

    return EXIT_SUCCESS;
}
