# StarcodeV, GPU build (CUDA)

This folder runs StarcodeV on an NVIDIA GPU. Its output is byte-identical to that of the sequential C build in the same folder (`starcodev_seq`) and to that of the pthread build in [`starcodev-pt`](../starcodev-pt); only the running time changes. The [top-level README](../README.md) describes the algorithm and the measured results.

One source tree builds three programs. `nvcc` compiles the kernels as CUDA code, while `g++` compiles the same kernel code against a small CPU shim. Most of the development and testing used the shim on a laptop without a GPU.

## Building

```sh
make gpu     # ./starcodev_gpu   needs nvcc and CUDA 12 or newer
make seq     # ./starcodev_seq   sequential reference, plain C
make shim    # ./starcodev_shim  kernels on CPU threads, any C++17 compiler
make check   # tests/equiv.sh: every built binary against starcodev_seq
```

The default `GENCODE` of the Makefile builds SASS for sm_61 (Pascal) and sm_70, plus sm_61 PTX. For a newer card, pass the architecture explicitly; the thesis used an RTX 5070:

```sh
make gpu GENCODE="-gencode arch=compute_120,code=sm_120 -gencode arch=compute_120,code=compute_120"
```

The choice of a fatbin over a single `-arch` matters. A binary without code for the card in use does not crash; every kernel launch fails silently and the program reports that it found nothing. `SV_LAUNCH` checks `cudaGetLastError()` after each launch so that this case ends with an error message. The build uses `-std=c++17`, which the Thrust library of CUDA 12 requires.

The command line is the same as that of the CPU build (`-i -o --print-clusters --seq-id --tidy --auto-tau --tau-abs --tau-cons --margin --anchor-occ --exact-max --audit-sample --approx`; see [`starcodev-pt`](../starcodev-pt)). `-t` is accepted for compatibility and ignored. Without `-q` the log contains two extra lines: the device in use and the wall time of each stage.

## Stages and their kernels

The pipeline consists of S1 cores, S2 consensus, H histogram, S3 merge and S4 absorption. Every heavy step of the sequential build has a kernel counterpart:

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
| S2 consensus, cores with more than 128 members | same | `k_s2_align` | 1 thread / (core, member) pair, interleaved (coalesced) 16-bit DP scratch, round-robin item order, atomicAdd votes; insertion runs aggregated on the host by qsort |
| H | `ec_peq_build`, `ec_all_pairs` | `k_build_peq`, `k_all_pairs` (atomicAdd histogram, atomic edge append) | 1 thread / consensus pair |
| gap rule, τ clamp | `cal_ceiling_below_peak` | host C | – |
| S3 merge | `ec_s3_merge` | `k_s3_union`, `k_uf_labels`, `k_s3_cpost` (atomicMin) | 1 thread / edge |
| neighbour lists | `csr_build` | `k_csr_degree`, host prefix sum, `k_csr_fill` | 1 thread / edge |
| S4 filter | `sv_s4_absorb` | same bucketing as S1, `k_s4_pairs` with atomicMin on (d << 32 \| consensus) | 1 thread / bucket entry |
| S4 exact check | `ec_s4_resolve` | `k_s4_local` (2a < c_post rule and neighbour check), `k_s4_full_min`, `k_s4_full_tie`, `k_s4_full_final` | 1 thread / orphan; 1 thread / (orphan, consensus) for full scans |
| assembly, canonical labels, output | `sv_assemble`, `sv_canonical_partition`, `sv_out_write` | host C | – |

## Why the GPU gives the same answer

GPU threads finish in no fixed order, so every step is written to give the same result in any order. [CONVENTIONS_STARCODEV.md](../CONVENTIONS_STARCODEV.md) §3 states the general rules; on the GPU they take the following form.

A union in S1 or S3 always hooks the larger root under the smaller one with a compare-and-swap, and path halving only jumps to ancestors. The root of a component is therefore its smallest member, and the labels equal those of `sv_uf_*()` in the C build.

The C build skips pairs it has already seen with a hash set. The GPU build needs no such set, because a repeated union changes nothing and a repeated minimum gives the same minimum. Pairs whose reads already share a component are skipped before the edit distance is computed, which saves time without affecting the result.

For the S4 minimum, the distance and the index are packed into one 64-bit key, `d << 32 | index`, and `atomicMin` over that key selects the smallest distance and then the smallest index, which is the winner of the sequential loop. Medoid totals are integer sums, so the order of `atomicAdd` has no effect either.

In S2 each small core is handled by one thread that runs the C logic line by line: the same DP, the same backtrace priority (deletion, then diagonal, then insertion) and the same insertion table in first-seen order. A core with more than 128 members would keep its thread busy long after the others finish, so such cores go to `k_s2_align`, with one thread per member alignment and integer `atomicAdd` votes. The two kernels produce the same consensus strings. The environment variables `SV_S2_MEMBER_MIN` and `SV_S2_KERNEL=thread|member` move this split, which is useful for testing.

The H kernel appends edges in the order in which threads finish. Every consumer of these edges (the union-find, the `c_post` minimum and the S4 neighbour loops) takes minima, so the order has no effect; if the edge buffer turns out to be too small, the pass runs again with the exact size.

## Limits

- Reads and consensus sequences may have at most 512 bases (`SV_MAXW` = 8 words of 64 bits in the distance code). Longer inputs are refused with a message.
- With `--approx`, or with more cores than `--exact-max`, S1, S2 and the S4 filter run on the GPU, but the filtered S3 merge and the filtered `--auto-tau` histogram run on one host thread. On large inputs this host part dominates the time; on the full E2E HAC set it took 86.5% of the run.
- S2 works in batches that fit `SV_S2_SCRATCH_MB` (1,024 MB by default). Lower it on a card with less memory.

## Tests

`make check` runs `tests/equiv.sh`, which runs every built binary on the 15 synthetic inputs in [`../datasets/synthetic`](../datasets/synthetic) in the default, `--auto-tau` and `--approx` modes and compares both the output file and the stage log with those of `starcodev_seq`. Lines that legitimately differ (version, device, timing) are removed from the logs before the comparison.

## Reproducing the thesis measurements

The subsets come from [`../datasets`](../datasets): the Microsoft subsets are stored in the repository, and `../datasets/jeong/scripts/download_jeong.sh` and `../datasets/e2e/scripts/download_e2e.sh` build the others (see the top-level README).

| Script | Purpose |
|---|---|
| `scripts/run_subsets.sh DATASET [BINARY]` | runs a build (default `./starcodev_gpu`) on every subset of `microsoft`, `jeong`, `e2e_hac_q8`, `e2e_fast_q8`, `e2e_hac_qlow` or `e2e_fast_qlow`, stores the cluster files in `results/DATASET` and adds the wall time, quality metrics and md5 of each subset to `results/DATASET/run_summary.txt` |
| `scripts/benchmark.sbatch INPUT` | Slurm job for one subset, with the protocol of the thesis: a run under Nsight Systems for the time, the kernel times and the device memory, then a run without the profiler for the host memory; both stop at 7,200 s |
| `scripts/summarize_nsys.py` | session duration, kernel and copy times, peak device memory and per-kernel totals from an Nsight report exported to SQLite |
| `scripts/paralab_validate.sbatch` | Slurm job that builds the GPU binary, checks it against the sequential build on the synthetic inputs and times it on the full Microsoft set |

```sh
sh scripts/run_subsets.sh microsoft                     # ./starcodev_gpu
sh scripts/run_subsets.sh microsoft ./starcodev_shim    # same output without a GPU
for f in ../datasets/jeong/jeong_*.in; do sbatch scripts/benchmark.sbatch "$f"; done
```

## Results

The `results` folder holds the measurements of StarcodeV GPU from Chapter IV of the thesis, measured once per configuration on an NVIDIA GeForce RTX 5070 (12 GB, CUDA 13.3). Times are durations of the Nsight Systems session, which include the creation of the CUDA context and have a resolution of about 0.25 s, so runs shorter than about 2 s look slower than they are.

| File | Thesis | Contents |
|---|---|---|
| `time.csv` | Table 4.8 | Nsight session duration on every subset |
| `speedup.csv` | Table 4.9 | speedup over StarcodeV pthread with 1 and 8 threads |
| `memory.csv` | Table 4.14 | peak host memory and peak device memory |
| `quality.csv` | Table 4.5 | clusters, mixed clusters, A_0.9 and A_1.0 (the same as the pthread build) |
| `sensitivity_tau_abs.csv` | Table 4.6 | quality for several values of `tau_abs` |
| `equivalence_md5.csv` | Tables B.1, B.2 | md5 of the `--print-clusters` output on Microsoft and Jeong |
| `equivalence_fingerprint_e2e.csv` | Table B.3 | partition fingerprints on the E2E sets at 100% |
| `scalability.csv` | Table 4.15 | slope b of log time against log reads |
| `kernel_groups.csv` | Table 4.13 | kernel time per group of kernels on the four conditions at 100% |
| `nsys_kernel_summary_microsoft_100.csv` | Table G.1 | `nsys stats` kernel summary (`cuda_gpu_kern_sum`) of the Microsoft 100% report |
| `kernel_top5_other_conditions.csv` | Table G.2 | the five longest kernels on Jeong, E2E HAC and E2E fast at 100% |
| `stage_times_microsoft.csv` | Table 4.12 | kernel time per stage on Microsoft 100%, compared with the pthread build |
| `microsoft/` | | cluster files (`--print-clusters --seq-id`) of the five Microsoft subsets, `MANIFEST.txt` (comparison with the thesis) and `run_summary.txt` |
| `validation/` | | logs of earlier equivalence and timing checks on a GTX 1080 Ti server and on an M1 Pro laptop (shim build) |

On Microsoft 100% the GPU build needs 2.46 s (45.46× over 1 CPU thread, 6.13× over 8 threads), of which 1.28 s are spent in kernels, and at most 0.91 GB of device memory. On the full Microsoft set its `--print-clusters` output has the md5 `718f7ff76d71bd70838fca8cdb285ecb`, the same as both pthread runs.

The cluster files in `results/microsoft` were produced again for this repository with `scripts/run_subsets.sh microsoft ./starcodev_shim`, since the machine used for that step has no GPU. The shim runs the kernel code of this folder on CPU threads; every `--print-clusters` md5 equals the value in Table B.1, which the RTX 5070 runs of the thesis also produced. The timings in `validation/` come from other hardware and cannot be compared with the RTX 5070 figures.

## Files

| File | Role |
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
| `tests/equiv.sh` | equivalence test against `starcodev_seq` |
| `scripts/` | run script, Slurm jobs and the Nsight summary |
| `results/` | thesis measurements, Microsoft cluster files and validation logs |
