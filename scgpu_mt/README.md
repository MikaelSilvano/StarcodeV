# Starcode GPU multi-trie

This folder contains a CUDA port of the connected-components clustering of Starcode v1.4 (`starcode -c -d TAU`) that returns the same partition as the CPU program. It serves as the fast and faithful Starcode reference of the thesis: it keeps the distance limit of 8 and the exact trie search of Starcode and changes only the distribution of the work over the GPU. Comparing it with StarcodeV GPU separates the effect of the algorithm from the effect of the hardware.

## Division of work

The unique reads are sorted as Starcode's `seqsort()` sorts them, padded on the left and cut into T consecutive blocks, with one small trie per block, as in Starcode's `plan_mt()`. By default a block holds 128 sequences (`--trie-size`), which gives 2,090 tries on the full Microsoft set. Each trie receives a k-mer index (Starcode's lookup table), so a query walks only the tries that pass the k-mer filter, and only tries whose block number does not exceed that of the query, so that each pair is checked once.

One task is a (query, trie) pair. The tasks are sorted by (trie, query) and cut into runs of up to `--run` consecutive queries on the same trie, and one GPU thread takes one run from a global counter. The queries of a run share a prefix, so the trie nodes above that depth are computed once for the whole run. The 17-cell band of the Needleman-Wunsch matrix stays in registers, the depth-first stack keeps only nodes with children still to visit, and every hit goes directly into an atomic union-find in global memory, so the edge list is never stored. The recurrence follows `poucet()` in Starcode's `trie.c` line by line, including its exception for padding characters.

## Building and running

```sh
make gpu     # ./starcode_gpu_mt   (default GENCODE: sm_120 SASS + PTX)
make shim    # ./starcode_mt_shim  (g++, runs the kernels on CPU threads)

./starcode_gpu_mt -i reads.txt -d 8 -o clusters.txt
```

For an older card, override the architecture, for example `make gpu GENCODE="-gencode arch=compute_61,code=sm_61"` for a GTX 1080 Ti.

| Option | Meaning | Default |
|---|---|---|
| `-i FILE` | input, one read per line or `read<TAB>count` | required |
| `-d TAU` | Levenshtein threshold, 1 to 8 | required |
| `-o FILE` | output | standard output |
| `--tries T` | number of tries | n / `--trie-size` |
| `--trie-size M` | target number of sequences per trie | 128 |
| `--run R` | consecutive queries per run | 4 |
| `--run-dmin D` | shortest shared prefix for two queries to share a run | 12 |
| `--task-cap N` | largest number of tasks per batch, which bounds GPU memory | 134217728 |
| `--host-threads N` | host threads used to build the tries | 4 |
| `--metrics FILE` | per-phase times and counters as JSON | off |
| `-q` | no log | |

The output follows Starcode's `--print-clusters` format, `centroid<TAB>count<TAB>centroid,member,...`, sorted by count in descending order. The program has no `--seq-id` option; `../datasets/common/evaluate_quality.py` therefore takes the input file as a third argument and matches reads to clusters by their sequence.

## Equivalence with Starcode

A byte comparison with Starcode v1.4 is not meaningful, because the order of clusters with equal counts and the choice between tied centroids may differ even when the members are the same. The thesis therefore compares the partitions with a fingerprint (Equation 3.3), computed by `../datasets/common/cluster_fingerprint.py`: the first 8 bytes of the md5 of every cluster's sorted member list, read as a little-endian integer and summed modulo 2^64. Two outputs are equivalent when the fingerprint and the numbers of clusters, member sequences and reads all agree. Starcode with 1 thread, Starcode with 8 threads and this program gave the same fingerprint on every subset that at least two of them finished.

## Reproducing the thesis measurements

The subsets come from [`../datasets`](../datasets): the Microsoft subsets are stored in the repository, and `../datasets/jeong/scripts/download_jeong.sh` and `../datasets/e2e/scripts/download_e2e.sh` build the others (see the top-level README).

| Script | Purpose |
|---|---|
| `scripts/run_subsets.sh DATASET [BINARY]` | runs a build (default `./starcode_gpu_mt`) with `-d 8` on every subset of `microsoft`, `jeong`, `e2e_hac_q8`, `e2e_fast_q8`, `e2e_hac_qlow` or `e2e_fast_qlow`, stores the cluster files in `results/DATASET` and adds the wall time, quality metrics and partition fingerprint of each subset to `results/DATASET/run_summary.txt` |
| `scripts/benchmark.sbatch INPUT` | Slurm job for one subset, with the protocol of the thesis: a run under Nsight Systems for the time, the kernel times and the device memory, then a run without the profiler for the host memory; both stop at 7,200 s |

```sh
sh scripts/run_subsets.sh microsoft                       # ./starcode_gpu_mt
sh scripts/run_subsets.sh microsoft ./starcode_mt_shim    # same partition without a GPU
for f in ../datasets/e2e/e2e_hac_q8_*[0-9].in; do sbatch scripts/benchmark.sbatch "$f"; done
```

The fingerprints in `run_summary.txt` should equal `results/equivalence_fingerprint.csv` on Microsoft and Jeong.

## Results

The `results` folder holds the measurements of Starcode GPU multi-trie from Chapter IV of the thesis, measured once per configuration on an NVIDIA GeForce RTX 5070. Because the speedup of this program is defined against Starcode v1.4 on the CPU, the files also carry the Starcode CPU baseline (columns and files marked `baseline`). Starcode v1.4 itself is not part of this repository; it is available from [gui11aume/starcode](https://github.com/gui11aume/starcode). `TS` marks a run stopped at the limit of 7,200 s and `OOM` a run that exhausted the host memory.

| File | Thesis | Contents |
|---|---|---|
| `time.csv` | Table 4.8 | Nsight session duration of this program, wall time of Starcode with 1 and 8 threads |
| `speedup.csv` | Table 4.9 | speedup over Starcode with 1 and 8 threads, and of Starcode 8 threads over 1 thread |
| `memory.csv` | Table 4.14 | peak host and device memory, and the peak host memory of Starcode |
| `quality.csv` | Table 4.5 | clusters, mixed clusters, A_0.9 and A_1.0 of the Starcode partition |
| `equivalence_fingerprint.csv` | Section 4.9 | partition fingerprints on every Microsoft and Jeong subset, shared by all Starcode implementations |
| `equivalence_fingerprint_e2e.csv` | Table B.3 | partition fingerprints on the E2E sets at 100% |
| `scalability.csv` | Table 4.15 | slope b of log time against log reads, for this program and for Starcode |
| `baseline_thread_scaling_microsoft.csv` | Figure 4.9 | Starcode at 1, 2, 4 and 8 threads on Microsoft 100%, with its default number of tries and with 25 tries |
| `baseline_amdahl_microsoft.csv` | Table 4.10 | serial fraction and Amdahl bound of Starcode |
| `baseline_brent_fit_microsoft.csv` | Table 4.11 | work and span of Starcode with 25 tries, fitted with the Brent model |
| `microsoft/` | | cluster files of the five Microsoft subsets, `MANIFEST.txt` (comparison with the thesis) and `run_summary.txt` |

On Microsoft 100% the program needs 1.23 s (153.93× over Starcode with 8 threads and 2,773.44× over 1 thread) and returns 74,435 clusters, the Starcode partition. It finished every subset of every condition, including Jeong 100%, where Starcode with 8 threads ran out of memory, and was faster than StarcodeV GPU on Microsoft, Jeong and E2E fast at 100%.

The cluster files in `results/microsoft` were produced again for this repository with `scripts/run_subsets.sh microsoft ./starcode_mt_shim`, since the machine used for that step has no GPU. The fingerprint of every file equals the fingerprint of Starcode v1.4 on the same subset in `equivalence_fingerprint.csv`; `results/microsoft/MANIFEST.txt` lists both.

## Files

| File | Contents |
|---|---|
| `scmt.cuh` | shared header: constants, data layout, kernel declarations |
| `mt_host.cu` | host driver: input, padding, trie building, batching, output, `--metrics` |
| `mt_lut.cu` | per-trie k-mer index and generation of (query, trie) tasks |
| `mt_search.cu` | trie search with the banded Needleman-Wunsch recurrence (`km_search`) |
| `mt_cluster.cu` | connected components and centroid choice |
| `cuda_shim.h` | CPU stand-in for the CUDA runtime used by `make shim` |
| `scripts/` | `run_subsets.sh` and `benchmark.sbatch` |
| `results/` | thesis measurements, Starcode baseline and Microsoft cluster files |
