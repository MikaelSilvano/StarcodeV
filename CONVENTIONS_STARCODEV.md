# StarcodeV conventions

This file explains the decisions that the source comments point to (for example "see CONVENTIONS_STARCODEV.md §5"). It is written for someone who wants to change the code without breaking the one property everything else depends on: for a given input and set of options, every build of StarcodeV prints the same bytes.

## §1 Relation to Starcode v1.4

StarcodeV started from the layout of [Starcode v1.4](https://github.com/gui11aume/starcode) and kept it on purpose, so that a reader who knows Starcode can find the matching piece quickly.

| Starcode v1.4 | StarcodeV | role |
|---|---|---|
| `src/main-starcode.c` | `main.c` (pthread), `main-starcodev.c`, `main-starcodev-gpu.c` | command line and stage order |
| `src/starcode.c`, `starcode.h` | `starcodev.c`, `starcodev.h` | clustering stages and union-find |
| `src/trie.c`, `trie.h` | `pairgen.c`, `pairgen.h` | finding candidate pairs within a distance (see §2) |
| `src/view.c`, `view.h` | `output_writer.c`, `output_writer.h` | reading input and writing clusters (see §5) |
| (none) | `exactcons.c`, `autocal.c` | exact distances between consensus sequences, the histogram gap rule |

The Starcode options `-i -o -t -d -c -q -v -h --print-clusters --seq-id --tidy` keep their names and meaning, which means StarcodeV can be dropped into a pipeline that already calls `starcode -c`. `-c` is accepted and does nothing, since StarcodeV only has one clustering mode. Starcode's `-r` (the cluster ratio of message passing) and `-s` (sphere clustering) mean nothing here: the drivers in `starcodev-gpu` stop with a message that says so, and the pthread build treats them as unknown options.

## §2 Why there is no trie

Starcode finds every pair within distance tau by walking a prefix trie and filling a banded Needleman-Wunsch matrix along the way. That search is exact and fast on a CPU, but it has two properties that get in the way here. The walk is depth-first, so each step waits on the one before it and queries take very different amounts of time, which is hard on a GPU warp. And the trie code is built around a band of 2 * 8 + 1 cells (`#define TAU 8` in `trie.h`), so `starcode` refuses `--dist` above 8. Nanopore reads from one source sequence are often further apart than that, which is the reason StarcodeV exists in the first place.

`pairgen.c` answers the same question ("which strings might be within tau of this one?") with anchor hashing. A string gets a key from the first occurrence of a 4-base anchor and the 6 bases after it; strings that share a key land in the same bucket; and every pair inside a bucket goes through a cheap q-gram signature test before the exact edit distance is computed. Each of those steps works on one string or one pair, independent of all the others, so the same code runs as a loop on one thread, a `sv_parallel_for` over a thread pool, or a CUDA kernel.

The price is completeness. Anchor hashing is not lossless: a pair can miss every bucket, and buckets larger than `PG_BUCKET_CAP` (4,096 entries) are skipped. StarcodeV runs 64 rounds with different anchors in S1 to make a miss unlikely, but it can happen, and the README of each build says so. A merge, on the other hand, is never accepted on the hash alone; it always rests on an exact distance.

## §3 Determinism

The rules below hold for the whole code base. They're what make the pthread build give the same output at 1 and 8 threads, and the GPU build give the same output as the sequential one.

- No random number generator at run time. The anchor table comes from a fixed-constant LCG and is identical on every machine.
- Thresholds, keys and votes are integers. Floating point shows up in two places only, the histogram range (from the median consensus length) and the `--margin` of `--auto-tau`, and in both it is computed once from integers and turned into an integer before anything uses it. Progress messages don't count.
- Shared results are built only from operations that commute: a union in a union-find whose root is always the smaller index, an integer sum, or a minimum over a packed key. Threads may finish in any order.
- Nothing depends on input order. Reads are de-duplicated and sorted before any stage runs.

Where two choices tie, a fixed rule decides. The labels K1 to K5 appear in the comments next to the code that applies them.

| rule | where | tie | broken by |
|---|---|---|---|
| K1 | S4 | two consensus sequences equally close to an orphan | smaller consensus index: the key `(d << 32) \| index` is minimised, so an atomic minimum gives the same winner as a sequential loop |
| K2 | S2 medoid | two members with the same summed distance | lexicographically smaller string, then smaller index |
| K3 | S2 vote | two bases with the same vote in a column | fixed order A < C < G < T; an inserted run needs a strict majority, otherwise the column is dropped |
| K4 | S2 medoid | a core with more than `SV_M_MAX` (64) members | only the 64 lexicographically smallest members enter the medoid sums |
| K5 | union-find and output | which index becomes the root, which label a cluster gets | the root is always the smaller index; the final label is the rank of the cluster's smallest member string |

## §4 Writing code here

The C parts are C99 (`gnu11` for the pthread build) and the GPU parts are CUDA C++, kept close to C. A few habits keep the files consistent:

- Names are snake_case with a module prefix: `sv_` for StarcodeV core functions, `pg_` for pairgen, `ec_` for exactcons, `cal_` for autocal, `gs_` for the GPU stages and `k_` for kernels. Types end in `_t`.
- Local names say what they hold, for example `len_a`, `len_diff`, `best_idx` or `thread_scratch`. Short names stay where they follow the notation of the algorithm: `i`, `j` and `k` for loops, `a` and `b` for the two ends of a pair, `d` for a distance, `m` for the members of a core, and `W`, `D`, `pv`, `mv`, `ph`, `mh` in the Myers code. A pointer to device memory keeps the `d_` prefix. In `scgpu` and `scgpu_mt`, names that come from Starcode v1.4 itself (`useq`, `pebble`, `poucet`, `lut`, `maxa`) are left as they are so the two code bases can be read side by side.
- Sizes and indices use `int32_t` and `int64_t` explicitly, because the same structures are copied to the device.
- Comments use `/* */`. A file starts with a `**` block that names the file, says what it holds, and names the Starcode function it corresponds to when there is one.
- Host allocations go through `sv_malloc`, `sv_calloc` and `sv_realloc` from `sv_alloc.h`, which print the call site and exit on failure. Device allocations and kernel launches go through `sv_dmalloc_bytes` and `SV_LAUNCH`, which check `cudaGetLastError()` after every launch; a launch error doesn't show up in `cudaDeviceSynchronize()`, so without that check a missing `sm_XX` image looks like a kernel that silently did nothing.
- In the GPU build a kernel is written once with `SV_GLOBAL` and `SV_FOR`. Compiled by `nvcc` it is a CUDA kernel; compiled by `g++ -DSV_CPU_SHIM` it runs on CPU threads. Keep that shim build working, because it's the quickest way to test a kernel change on a laptop.

## §5 Output format

`output_writer.c` reproduces the output of `starcode -c` line for line, so scripts that parse Starcode output can read StarcodeV output unchanged. The format was checked by hand against the Starcode v1.4 binary from bioconda; the examples are kept at the top of `output_writer.c`.

| option | one line per | line |
|---|---|---|
| (default) | cluster | `representative<TAB>size` |
| `--print-clusters` | cluster | `representative<TAB>size<TAB>member1,member2,...` |
| `--seq-id` | cluster | adds the 1-based input line numbers of all members, sorted ascending |
| `--tidy` | input line | `read<TAB>representative` |

Two details are easy to get wrong. `size` is the summed count of a cluster's members (the second column of a `read<TAB>count` input), not the number of distinct reads, which follows Starcode. And the representative is the lexicographically smallest member of the cluster (K5), so it doesn't depend on read counts or on thread timing.

`--tidy` keeps Starcode's line format, but the values come from StarcodeV's own clusters after S4. In Starcode the same option is usually run with message passing, so expect different representatives even though the lines look alike. `--tidy` can't be combined with `--print-clusters` or `--seq-id`; the original binary refuses that combination too.

## §6 Checking a change

Before trusting a change, compare outputs, not just "it runs".

- `starcodev-pt`: `make test` runs 15 synthetic inputs with 7 option sets at 1, 2, 4 and 8 threads and compares every output with `tests/expected.md5`.
- `starcodev-gpu`: `make seq shim` (or `make seq gpu` on a machine with CUDA) and then `make check`, which runs `tests/equiv.sh` and compares each built binary with `starcodev_seq`, output and stage log, in the default, `--auto-tau` and `--approx` modes.
- On the Microsoft clustered nanopore reads, `--print-clusters` with the default options gives 11,163 clusters and the md5 `718f7ff76d71bd70838fca8cdb285ecb` for every build.
