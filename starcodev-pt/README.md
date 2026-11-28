# StarcodeV, CPU build (POSIX threads)

This is StarcodeV for one multicore machine. It reads DNA reads, groups the ones that come from the same source sequence, and writes clusters in the format of `starcode -c`. The result is the same at every thread count; `make test` checks that on every run. See the [top-level README](../README.md) for what StarcodeV is for and how it compares with Starcode.

## Build and run

```sh
make                 # ./starcodev  (any C11 compiler with pthreads)
make test            # tests/run_tests.sh

./starcodev -t 8 -i reads.txt -o clusters.txt
./starcodev -t 8 --print-clusters --seq-id -i reads.txt -o clusters.txt
```

It builds on Linux and macOS and needs nothing beyond libc, libm and pthreads.

The input is one read per line, optionally `read<TAB>count`; blank lines are skipped. The output has one line per cluster, sorted by representative, which is the lexicographically smallest member:

| option | line |
|---|---|
| (default) | `representative<TAB>size` |
| `--print-clusters` | `representative<TAB>size<TAB>member1,member2,...` |
| `--seq-id` | adds the 1-based input line numbers of all members |
| `--tidy` | one line per input line: `read<TAB>representative` |

`size` is the summed count of all members, as in Starcode.

## Options

| option | meaning | default |
|---|---|---|
| `-t, --threads N` | number of threads | every CPU the process may use |
| `-d, --dist`, `--tau-core` | S1 read-graph threshold | 8 |
| `--tau-cons` | S3 consensus-merge threshold | 20 |
| `--tau-abs` | S4 orphan-absorption threshold | 16 |
| `--auto-tau` | pick `tau-cons` and `tau-abs` from the consensus distance histogram | off |
| `--margin` | safety margin used by `--auto-tau` | 0.25 |
| `--auto-tau-hist FILE` | write the consensus distance histogram to FILE | off |
| `--sig-abs` | signature filter of the S3/S4 searches | 96 |
| `--anchor-occ` | anchor occurrences per read in the S1/S4 search | 4 |
| `--exact-max` | largest number of cores handled by the exact H, S3 and S4 | 50000 |
| `--audit-sample N` | check N sampled reads exactly against S1 | 0 |
| `--approx` | always take the filtered S3/S4 path | off |
| `-q` | no progress messages | verbose |

In verbose mode the last line on stderr gives the wall time per stage, for example:

```
wall time (s): input 0.17, S1 6.36, S2 0.53, H 46.70, S3 0.00, S4 64.10, output 0.03, total 117.88
```

## How the work is split across threads

A pool of worker threads is created once. Each parallel loop is a call to `sv_parallel_for(n, chunk, fn, ctx)`: the n work items are cut into chunks, and every thread, the caller included, takes the next chunk from a shared atomic counter until nothing's left, so one slow chunk doesn't hold the others back. Counters are kept per thread and added up after the loop.

| step | one work item | shared writes |
|---|---|---|
| encoding, signatures, bucket keys | a read | none |
| bucket build | a slice of reads (counting sort by key) | none, prefix sums |
| S1, filtered S3 | a bucket entry, paired with every later entry of its bucket | union-find links (compare-and-swap) |
| filtered S4 | a bucket entry | best key per orphan (atomic minimum) |
| S2 medoid | a core | none |
| S2 consensus | a core; for cores above 128 members, one member alignment | none, votes are added in member order |
| H | one row i of the pair triangle | none, per-thread histograms and edge lists merged in (i, j) order |
| exact S4 | an orphan | none |
| de-duplication, output sort | a slice per thread, then pairwise merges | none |

Pairs are never stored. A thread computes a candidate pair, tests it and forgets it; a pair whose two reads already share a component is skipped before any distance is computed, and the banded edit distance only fills `|i - j| <= tau`.

Ties are broken by the fixed rules K1 to K5 described in [CONVENTIONS_STARCODEV.md](../CONVENTIONS_STARCODEV.md) §3. All shared decisions are unions or minima, which commute, so neither thread count nor scheduling changes the output.

## Tests

`tests/run_tests.sh` runs the 15 synthetic inputs in `tests/data` with 7 option sets at 1, 2, 4 and 8 threads and compares each output with `tests/expected.md5`. A change that alters any of those 420 outputs changes the clustering, so it needs a reason.

## Files

| file | contents |
|---|---|
| `main.c` | command line, stage order, timers |
| `starcodev.c`, `starcodev.h` | union-find, S1, S2, filtered S3/S4, final assembly, edit distance |
| `pairgen.c`, `pairgen.h` | read encoding, q-gram signatures, anchor buckets |
| `exactcons.c`, `exactcons.h` | bit-parallel edit distance (Myers), H, exact S3/S4, the S1 audit |
| `autocal.c`, `autocal.h` | histogram gap rule and `--auto-tau` |
| `output_writer.c`, `output_writer.h` | input, de-duplication, output formats |
| `sv_parallel.c`, `sv_parallel.h` | thread pool, `sv_parallel_for`, atomic helpers |
| `sv_alloc.h` | checked `malloc`, `calloc` and `realloc` |
