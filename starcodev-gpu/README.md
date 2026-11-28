# StarcodeV, GPU build (CUDA)

This folder runs StarcodeV on an NVIDIA GPU. The output is byte-identical to the sequential C build in the same folder (`starcodev_seq`) and to the pthread build in [`starcodev-pt`](../starcodev-pt); only the running time changes. See the [top-level README](../README.md) for the algorithm and the measured results.

One source tree builds three programs. `nvcc` turns the kernels into CUDA code, while `g++` can compile the very same kernel code against a small CPU shim, which is how most of this was tested on a laptop without a GPU.

## Build

```sh
make gpu     # ./starcodev_gpu   needs nvcc and CUDA 12 or newer
make seq     # ./starcodev_seq   sequential reference, plain C
make shim    # ./starcodev_shim  kernels on CPU threads, any C++17 compiler
make check   # tests/equiv.sh: every built binary against starcodev_seq
```

The Makefile's default `GENCODE` builds SASS for sm_61 (Pascal) and sm_70 plus sm_61 PTX. For a newer card pass your own, for example on an RTX 5070:

```sh
make gpu GENCODE="-gencode arch=compute_120,code=sm_120 -gencode arch=compute_120,code=compute_120"
```

Building a fatbin instead of a single `-arch` matters more than it looks. A binary without code for the card in use doesn't crash; every kernel launch fails quietly and the program reports nothing found. `SV_LAUNCH` checks `cudaGetLastError()` after each launch so that this turns into an error message. The build uses `-std=c++17`, which the Thrust shipped with CUDA 12 requires.

The command line is the same as the CPU build (`-i -o --print-clusters --seq-id --tidy --auto-tau --tau-abs --tau-cons --margin --anchor-occ --exact-max --audit-sample --approx`, see [`starcodev-pt`](../starcodev-pt)). `-t` is accepted for compatibility and ignored. Without `-q` the log has two extra lines, the device in use and the wall time per stage.

## Files

| file | role |
|---|---|
| `sv_gpu.cuh` | portability layer (CUDA or CPU shim), Myers edit distance, signature Hamming distance, lock-free union-find, `SV_FOR` and `SV_LAUNCH` |
| `gs_search.cu` | S1 cores, the S4 candidate filter and the S1 audit, with the anchor-hash candidate generator on the GPU |
| `gs_s2.cu` | S2 medoid and column-vote consensus |
| `gs_exact.cu` | H (exact all-pairs histogram), exact S3 merge, exact S4 check |
| `gs_api.h` | C interface to the GPU stages |
| `main-starcodev-gpu.c` | driver of `starcodev_gpu`: `main-starcodev.c` with the heavy calls replaced by `gs_*` |
| `main-starcodev.c` | driver of the sequential reference `starcodev_seq` |
| `main-starcodev-timed.c` | `main-starcodev.c` with a timer per stage; not built by default |
| `starcodev.c`, `pairgen.c`, `exactcons.c`, `autocal.c`, `output_writer.c` and headers | host code shared with the sequential build: input, de-duplication, encoding, gap rule, assembly, output |
| `sv_alloc.h` | checked host allocations |
| `tests/equiv.sh`, `tests/data/` | equivalence test and the 15 synthetic inputs |
| `scripts/paralab_validate.sbatch` | Slurm job that builds, checks and times the GPU binary on a lab server |
| `validation/` | logs of earlier equivalence and timing runs (see below) |

## Stages and their kernels

The pipeline is S1 cores, S2 consensus, H histogram, S3 merge, S4 absorption. Every heavy step of the sequential build has a kernel counterpart:

| Stage | Sequential C function | GPU | Parallel grain |
|---|---|---|---|
| encode, signatures | `pg_encode`, `pg_signatures` | host C, result copied to the device | – |
| S1 keys | `pg_anchor_keys_multi` | `k_anchor_keys` | 1 thread / read |
| S1 bucketing | `qsort` + scan in `pg_candidate_pairs_owned` | Thrust radix sort of (key, owner), `k_bucket_heads` + max-scan + `k_bucket_end` | 1 thread / entry |
| S1 check + union | loop over the pair list, `sv_levenshtein`, `sv_uf_union` | `k_s1_pairs`: signature test, length test, "already joined" test, Myers distance, lock-free union | 1 thread / bucket entry (paired with the rest of its bucket) |
| S1 labels | `sv_uf_labels` | `k_uf_labels` | 1 thread / read |
| S1 audit | `ec_s1_audit` | `k_audit` | 1 thread / (sampled read, read) |
| split cores | `sv_split_cores_orphans` | host C | – |
| S2 medoid | `medoid_pick` | host sorts members by (sequence, index); `k_medoid_pairs` (atomicAdd of distances), `k_medoid_pick` | 1 thread / member pair, then 1 thread / core |
| S2 consensus | `align_ops` + `consensus_from_anchor` | `k_consensus` | 1 thread / core, private scratch slice |
| S2 consensus, cores with more than 128 members | same | `k_s2_align` | 1 thread / (core, member) pair, interleaved (coalesced) 16-bit DP scratch, round-robin item order, atomicAdd votes; insertion runs aggregated on host by qsort |
| H | `ec_peq_build`, `ec_all_pairs` | `k_build_peq`, `k_all_pairs` (atomicAdd histogram, atomic edge append) | 1 thread / consensus pair |
| gap rule, τ clamp | `cal_ceiling_below_peak` | host C | – |
| S3 merge | `ec_s3_merge` | `k_s3_union`, `k_uf_labels`, `k_s3_cpost` (atomicMin) | 1 thread / edge |
| neighbour lists | `csr_build` | `k_csr_degree`, host prefix sum, `k_csr_fill` | 1 thread / edge |
| S4 filter | `sv_s4_absorb` | same bucketing as S1, `k_s4_pairs` with atomicMin on (d << 32 \| consensus) | 1 thread / bucket entry |
| S4 exact check | `ec_s4_resolve` | `k_s4_local` (2a < c_post rule and neighbour check), `k_s4_full_min`, `k_s4_full_tie`, `k_s4_full_final` | 1 thread / orphan; 1 thread / (orphan, consensus) for full scans |
| assembly, canonical labels, output | `sv_assemble`, `sv_canonical_partition`, `sv_out_write` | host C | – |

## Why the GPU gives the same answer

GPU threads finish in no particular order, so each step is written to give the same result in any order. The rules behind this are in [CONVENTIONS_STARCODEV.md](../CONVENTIONS_STARCODEV.md) §3; on the GPU side they work out as follows.

A union in S1 or S3 always hooks the larger root under the smaller one with a compare-and-swap, and path halving only jumps to ancestors. The root of a component is therefore its smallest member, and the labels equal those of `sv_uf_*()` in the C build.

The C build skips pairs it has already seen with a hash set. The GPU doesn't need that set, because a repeated union changes nothing and a repeated minimum gives the same minimum. Pairs whose reads already share a component are skipped before the edit distance, which saves time without touching the result.

For the S4 minimum, distance and index are packed into one 64-bit key, `d << 32 | index`, and `atomicMin` over that key picks the smallest distance and then the smallest index: the same winner the sequential loop finds. Medoid totals are integer sums, so the order of `atomicAdd` doesn't matter either.

In S2 each small core is handled by one thread that runs the C logic line by line: same DP, same backtrace priority (delete, then diagonal, then insert), same insertion table in first-seen order. A core with more than 128 members would keep its thread busy long after the rest finish, so those cores go to `k_s2_align`, one thread per member alignment, with integer `atomicAdd` votes. The two kernels produce the same consensus strings. The environment variables `SV_S2_MEMBER_MIN` and `SV_S2_KERNEL=thread|member` move that split, which is handy for testing.

The H kernel appends edges in whatever order threads finish. Everything that reads those edges (the union-find, the `c_post` minimum and the S4 neighbour loops) takes minima, so order doesn't matter; if the edge buffer turns out too small, the pass simply runs again with the exact size.

## Limits

- Reads and consensus sequences can be at most 512 bases (`SV_MAXW` = 8 words of 64 bits in the distance code). Longer inputs are refused with a message.
- With `--approx`, or with more cores than `--exact-max`, S1, S2 and the S4 filter run on the GPU but the filtered S3 merge and the filtered `--auto-tau` histogram run on one host thread. On large inputs that host part dominates the time; on the full E2E HAC set it was 86.5% of the run.
- S2 works in batches that fit `SV_S2_SCRATCH_MB` (1024 MB by default). Lower it on a smaller card.

## Checking it

`make check` runs `tests/equiv.sh`, which runs every built binary on the 15 synthetic inputs in the default, `--auto-tau` and `--approx` modes and compares both the output file and the stage log with `starcodev_seq`. Lines that legitimately differ (version, device, timing) are dropped from the logs first.

On the RTX 5070 server described in the top-level README, `starcodev_gpu` matched StarcodeV pthread at 1 and 8 threads byte for byte on 5 sizes of the Microsoft set, 8 sizes of Jeong OP2 R1, and every E2E size where both finished, on the exact and the filtered path. On the full Microsoft set it gives 11,163 clusters; the `--print-clusters` output has the md5 `718f7ff76d71bd70838fca8cdb285ecb`, and the profiled run took 2.46 s.

The files in `validation/` come from earlier checks on a GTX 1080 Ti server and on an M1 Pro laptop (shim build). They're kept because they show the same equivalence on other hardware, but their timings aren't comparable with the RTX 5070 numbers.

To repeat the check on a Slurm cluster:

```sh
sbatch scripts/paralab_validate.sbatch /path/to/microsoft.in
cat results_<jobid>/SUMMARY.txt
```
