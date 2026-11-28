/*
** gs_api.h -- the GPU stages of StarcodeV, callable from plain C.
**
** Every function here is a drop-in replacement for one sequential function
** of the C build (named next to it) and produces the same result, so
** main-starcodev-gpu.c is the C driver with those calls swapped; it only
** adds a device report, a read-length check and per-stage timers. Host-side
** work that costs well under a second (reading
** input, de-duplication, splitting cores, the gap rule, assembly, the
** canonical relabelling, output) stays in the C files of the sequential
** build.
**
**   gs_s1_cores        <- sv_s1_cores       (S1, exact cores at tau_core)
**   gs_s1_audit        <- ec_s1_audit       (optional S1 recall check)
**   gs_s2_consensus    <- sv_s2_consensus   (S2, medoid + column vote)
**   gs_s4_absorb       <- sv_s4_absorb      (S4 filtered candidates)
**   gs_exact_*         <- ec_all_pairs / ec_s3_merge / ec_s4_resolve
*/
#ifndef GS_API_H
#define GS_API_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stdint.h>
#include <stdio.h>
#include "starcodev.h"
#include "exactcons.h"

/* Prints the device in use (or "CPU shim") to f. Returns 0 if no usable device. */
int  gs_device_report(FILE *f);

/* Largest string length the device code accepts. */
int32_t gs_max_len(void);

void gs_s1_cores(const char *const *seqs, const int32_t *lens, int32_t n,
                 int32_t tau_core, int32_t n_iter, int32_t theta, int32_t anchor_occ,
                 int32_t *lab_out, sv_work_t *work_out, int32_t *iters_done_out);

void gs_s1_audit(const char *const *seqs, const int32_t *lens, int32_t n,
                 const int32_t *lab1, int32_t tau_core, int32_t sample, ec_audit_t *out);

void gs_s2_consensus(const sv_core_list_t *cores, const char *const *seqs,
                     const int32_t *lens, sv_s2_result_t *out);

void gs_s4_absorb(const char *const *orph_seqs, const int32_t *orph_lens, int32_t n_orphans,
                  const char *const *cons, const int32_t *cons_lens, int32_t ncons,
                  int32_t tau_abs, int32_t sig_abs, int32_t n_iter, int32_t anchor_occ,
                  int32_t *bd_out, int32_t *best_idx_out, uint8_t *absorbed_out,
                  sv_work_t *work_out);

/* The consensus set stays on the device between H, S3 and S4. */
typedef struct gs_exact gs_exact_t;

gs_exact_t *gs_exact_create(const char *const *cons, const int32_t *lens, int32_t k);

/* Exact histogram of d(c_i, c_j) <= dmax over all pairs (hist has dmax+1
** slots). keep >= 0 also stores every pair with d <= keep on the device for
** S3/S4; keep < 0 only counts (first pass of --auto-tau). */
void gs_exact_all_pairs(gs_exact_t *x, int32_t dmax, int32_t keep, int64_t *hist);

/* S3 over the stored pairs. Returns the number of successful unions;
** lab_out[k] is the smallest consensus index of k's component. */
int64_t gs_exact_merge(gs_exact_t *x, int32_t tau, int32_t keep,
                       int32_t *lab_out, int32_t *c_post_out);

void gs_exact_s4_resolve(gs_exact_t *x, const char *const *orph, const int32_t *orph_lens,
                         int32_t n_orphans, int32_t keep, int32_t c_post, int32_t tau_abs,
                         const int32_t *best_dist_in, const int32_t *best_idx_in,
                         int32_t *best_idx_out, uint8_t *absorbed_out, ec_s4_stats_t *st);

void gs_exact_free(gs_exact_t *x);

#ifdef __cplusplus
}
#endif

#endif /* GS_API_H */
