/*
** output_writer.h -- input parsing, de-duplication and output of StarcodeV.
**
** Input: one read per line, optionally followed by <TAB>count. Blank lines
** are skipped.
**
** Output, one line per cluster, clusters sorted by their representative
** (the lexicographically smallest member):
**   default            representative<TAB>size
**   --print-clusters   representative<TAB>size<TAB>member1,member2,...
**   --seq-id           adds the 1-based input line numbers of all members
**                      (without --print-clusters:
**                       representative<TAB>size<TAB>representative<TAB>id1,id2,...)
**   --tidy             one line per input line: read<TAB>representative
**                      (cannot be combined with --print-clusters/--seq-id)
**
** "size" is the total count of the cluster's members (the sum of the count
** column), not the number of distinct reads.
*/
#ifndef _OUTPUT_WRITER_HEADER
#define _OUTPUT_WRITER_HEADER

#include <stdint.h>
#include <stdio.h>

/* Input lines in file order (needed for --seq-id and --tidy). */
typedef struct {
    char    **seqs;      /* n_lines, the read of each input line */
    int32_t  *counts;    /* n_lines, count column (1 when absent) */
    int32_t   n_lines;
} sv_out_rawinput_t;

/* Distinct reads, sorted lexicographically, with the 1-based input line
** numbers of each. */
typedef struct {
    char    **seqs;         /* n, owned by this struct */
    int32_t  *lens;         /* n */
    int64_t  *counts;       /* n, total count over all identical lines */
    int32_t **ids;          /* n, ids[i][0..nids[i]-1] */
    int32_t  *nids;         /* n */
    int32_t   n;
} sv_out_uniqinput_t;

int  sv_out_read_input(FILE *in, sv_out_rawinput_t *raw_out);
void sv_out_free_raw(sv_out_rawinput_t *raw);

/* De-duplication with count aggregation and id collection. The sort runs in
** parallel; its order (string, then line number) is total, so the result
** does not depend on the number of threads. */
void sv_out_build_unique(const sv_out_rawinput_t *raw, sv_out_uniqinput_t *out);
void sv_out_free_unique(sv_out_uniqinput_t *u);

typedef struct {
    int show_clusters;   /* --print-clusters */
    int show_seqid;      /* --seq-id */
    int tidy;            /* --tidy */
} sv_out_opts_t;

/* labels: u->n entries, canonical label per distinct read. raw is used by
** --tidy to recover the input line order. */
void sv_out_write(FILE *out, const sv_out_uniqinput_t *u, const int32_t *labels,
                  const sv_out_rawinput_t *raw, const sv_out_opts_t *opts);

#endif /* _OUTPUT_WRITER_HEADER */
