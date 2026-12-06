# StarcodeV, CPU build (POSIX threads)

This folder contains StarcodeV for a single multicore machine. The program reads DNA sequencing reads, groups the reads that come from the same designed oligo, and writes the clusters in the format of `starcode -c`. Its output does not depend on the number of threads: `make test` checks this property on every run, and the GPU build in [`starcodev-gpu`](../starcodev-gpu) prints the same bytes. The [top-level README](../README.md) describes the purpose of StarcodeV and how it compares with Starcode.

## Building and running

```sh
make                 # ./starcodev  (any C11 compiler with POSIX threads)
make test            # tests/run_tests.sh

./starcodev -t 8 -i reads.txt -o clusters.txt
./starcodev -t 8 --print-clusters --seq-id -i reads.txt -o clusters.txt
```

The program builds on Linux and macOS and needs only libc, libm and the POSIX threads library.

The input holds one read per line, optionally followed by a tab and a count (`read<TAB>count`); blank lines are skipped. The output has one line per cluster, sorted by representative, which is the lexicographically smallest member of the cluster:

| Option | Line |
|---|---|
| (default) | `representative<TAB>size` |
| `--print-clusters` | `representative<TAB>size<TAB>member1,member2,...` |
| `--seq-id` | adds the 1-based input line numbers of all members |
| `--tidy` | one line per input line: `read<TAB>representative` |

`size` is the summed count of all members, as in Starcode.

## Options

| Option | Meaning | Default |
|---|---|---|
| `-t, --threads N` | number of threads | every CPU available to the process |
| `-d, --dist`, `--tau-core` | S1 read-graph threshold | 8 |
| `--tau-cons` | S3 consensus-merge threshold | 20 |
| `--tau-abs` | S4 orphan-absorption threshold | 16 |
| `--auto-tau` | choose `tau-cons` and `tau-abs` from the consensus distance histogram | off |
| `--margin` | safety margin used by `--auto-tau` | 0.25 |
| `--auto-tau-hist FILE` | write the consensus distance histogram to FILE | off |
| `--sig-abs` | signature filter of the S3 and S4 searches | 96 |
| `--anchor-occ` | anchor occurrences per read in the S1 and S4 searches | 4 |
| `--exact-max` | largest number of cores handled by the exact H, S3 and S4 | 50000 |
| `--audit-sample N` | check N sampled reads exactly against S1 | 0 |
| `--approx` | always take the filtered S3 and S4 path | off |
| `-q` | no progress messages | verbose |

In verbose mode the last line on standard error gives the wall time of each stage, for example:

```
wall time (s): input 0.17, S1 6.36, S2 0.53, H 46.70, S3 0.00, S4 64.10, output 0.03, total 117.88
```

## Division of work across threads

The program creates a pool of worker threads once. Each parallel loop is a call to `sv_parallel_for(n, chunk, fn, ctx)`, which cuts the n work items into chunks; every thread, the calling thread included, takes the next chunk from a shared atomic counter until no chunk remains, so a slow chunk does not hold the others back. Counters are kept per thread and added after the loop.

| Step | One work item | Shared writes |
|---|---|---|
| encoding, signatures, bucket keys | a read | none |
| bucket build | a slice of reads (counting sort by key) | none, prefix sums |
| S1, filtered S3 | a bucket entry, paired with every later entry of its bucket | union-find links (compare-and-swap) |
| filtered S4 | a bucket entry | best key per orphan (atomic minimum) |
| S2 medoid | a core | none |
| S2 consensus | a core; for cores with more than 128 members, one member alignment | none, votes are added in member order |
| H | one row i of the pair triangle | none, per-thread histograms and edge lists merged in (i, j) order |
| exact S4 | an orphan | none |
| de-duplication, output sort | a slice per thread, then pairwise merges | none |

Pairs are never stored. A thread computes a candidate pair, tests it and discards it. A pair whose two reads already share a component is skipped before any distance is computed, and the banded edit distance fills only the cells with `|i - j| <= tau`.

Ties are broken by the fixed rules K1 to K5 described in [CONVENTIONS_STARCODEV.md](../CONVENTIONS_STARCODEV.md) §3. Every shared decision is a union or a minimum, and both operations commute, so neither the thread count nor the scheduling order changes the output.

## Tests

`tests/run_tests.sh` runs the 15 synthetic inputs in [`../datasets/synthetic`](../datasets/synthetic) with 7 option sets at 1, 2, 4 and 8 threads and compares each output with `tests/expected.md5`. A change that alters any of these 420 outputs changes the clustering and therefore needs a justification.

## Reproducing the thesis measurements

The subsets come from [`../datasets`](../datasets): the Microsoft subsets are stored in the repository, and `../datasets/jeong/scripts/download_jeong.sh` and `../datasets/e2e/scripts/download_e2e.sh` build the others (see the top-level README).

| Script | Purpose |
|---|---|
| `scripts/run_subsets.sh DATASET [THREADS]` | runs the program on every subset of `microsoft`, `jeong`, `e2e_hac_q8`, `e2e_fast_q8`, `e2e_hac_qlow` or `e2e_fast_qlow`, stores the cluster files in `results/DATASET` and adds the wall time, quality metrics and md5 of each subset to `results/DATASET/run_summary.txt` |
| `scripts/benchmark.sbatch INPUT [THREADS]` | Slurm job for one subset and thread count, with the protocol of the thesis: GNU time for wall time and peak memory, and a limit of 7,200 s |

```sh
sh scripts/run_subsets.sh microsoft 8
TIME_LIMIT=7200 sh scripts/run_subsets.sh e2e_hac_q8 1
for f in ../datasets/jeong/jeong_*.in; do for t in 1 8; do sbatch scripts/benchmark.sbatch "$f" "$t"; done; done
```

The md5 in `run_summary.txt` is computed without the `--seq-id` column, which gives the md5 of a `--print-clusters` run; it should equal `results/equivalence_md5.csv` on Microsoft and Jeong.

## Results

The `results` folder holds the measurements of StarcodeV pthread from Chapter IV of the thesis, one CSV file per metric. All of them come from one run per configuration on the server described in the top-level README (Intel Core Ultra 7 265KF, 8 performance cores). `TS` marks a run stopped at the limit of 7,200 s; larger subsets of the same condition were not attempted after a TS.

| File | Thesis | Contents |
|---|---|---|
| `time.csv` | Table 4.8 | wall time with 1 and 8 threads on every subset |
| `speedup.csv` | Table 4.9 | 8 threads over 1 thread |
| `memory.csv` | Table 4.14 | peak resident set size with 1 and 8 threads |
| `quality.csv` | Table 4.5 | clusters, mixed clusters, A_0.9 and A_1.0 of StarcodeV |
| `sensitivity_tau_abs.csv` | Table 4.6 | A_0.9 / A_1.0 and mixed clusters for several values of `tau_abs` |
| `equivalence_md5.csv` | Tables B.1, B.2 | md5 of the `--print-clusters` output on Microsoft and Jeong, identical for 1 thread, 8 threads and the GPU build |
| `equivalence_fingerprint_e2e.csv` | Table B.3 | partition fingerprints on the E2E sets at 100% |
| `scalability.csv` | Table 4.15 | slope b of log time against log reads |
| `thread_scaling_microsoft.csv` | Figure 4.9 | time and speedup at 1, 2, 4 and 8 threads on Microsoft 100%, with the Amdahl bound |
| `amdahl_microsoft.csv` | Table 4.10 | serial fraction and Amdahl bound |
| `brent_fit_microsoft.csv` | Table 4.11 | work and span fitted with the Brent model, in total and per stage |
| `stage_times_microsoft.csv` | Table 4.12 | wall time of each stage with 1 and 8 threads |
| `microsoft/` | | cluster files (`--print-clusters --seq-id`) of the five Microsoft subsets, `MANIFEST.txt` (comparison with the thesis) and `run_summary.txt` |

The main figures on Microsoft 100% are 111.72 s on 1 thread and 15.07 s on 8 threads (7.41×, against an Amdahl bound of 7.95× for a serial part of 0.11 s), 11,163 clusters, no mixed cluster, A_0.9 = 97.63% and A_1.0 = 95.06%.

The cluster files in `results/microsoft` were produced again for this repository with `scripts/run_subsets.sh microsoft` on the subsets in `../datasets/microsoft`. The md5 of every `--print-clusters` output equals the value in Table B.1, and `evaluate_quality.py` on the stored files gives the StarcodeV rows of Table 4.5. `results/microsoft/MANIFEST.txt` lists the clusters and both md5 values of each subset.

## Files

| File | Contents |
|---|---|
| `main.c` | command line, stage order, timers |
| `starcodev.c`, `starcodev.h` | union-find, S1, S2, filtered S3 and S4, final assembly, edit distance |
| `pairgen.c`, `pairgen.h` | read encoding, q-gram signatures, anchor buckets |
| `exactcons.c`, `exactcons.h` | bit-parallel edit distance (Myers), H, exact S3 and S4, the S1 audit |
| `autocal.c`, `autocal.h` | histogram gap rule and `--auto-tau` |
| `output_writer.c`, `output_writer.h` | input, de-duplication, output formats |
| `sv_parallel.c`, `sv_parallel.h` | thread pool, `sv_parallel_for`, atomic helpers |
| `sv_alloc.h` | checked `malloc`, `calloc` and `realloc` |
| `tests/` | `run_tests.sh` and `expected.md5` |
| `scripts/` | `run_subsets.sh` and `benchmark.sbatch` |
| `results/` | thesis measurements and Microsoft cluster files |
