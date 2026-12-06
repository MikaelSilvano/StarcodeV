# Starcode GPU, single trie

This folder contains the first attempt of the thesis to move the search of Starcode to the GPU, kept for comparison. The host builds one global trie, flattens it into arrays (a structure of arrays), copies it to the device and lets one warp walk the trie for each query. The partition it produces equals that of Starcode on the CPU.

The program also explains the design of the other programs in this repository. In the preliminary study of the thesis (Section 3.2.3, Figure 3.3, and Appendix C), it ran 8.07 to 11.62 times faster than Starcode on one thread on the Microsoft subsets, but only 0.56 to 0.66 times as fast as Starcode on eight threads. A depth-first trie walk makes every step wait for the previous one, queries need very different amounts of work, and the memory accesses follow pointers scattered over the whole trie, so a single large trie cannot keep a GPU busy. [`scgpu_mt`](../scgpu_mt) addresses this with many small tries and thread-level runs, and StarcodeV drops the trie altogether (see [CONVENTIONS_STARCODEV.md](../CONVENTIONS_STARCODEV.md) §2).

## Method

The host reads and de-duplicates the input, pads every sequence on the left to the length of the longest one, builds the flat trie and transposes the bases. Three kernels then run on the device:

1. **K1, lossless filtration.** The k-mer filter of Starcode removes queries that cannot have a neighbour.
2. **K2, trie search.** One warp per query walks the trie and computes the band of the Needleman-Wunsch matrix as Starcode's `poucet()` does.
3. **K3, clustering.** A union-find over the hits gives the connected components and their centroids.

Two candidate paths exist side by side and give the same output. `--pairs`, the default, generates candidate pairs from shared k-mers (`p1_pairgen.cu`) before the banded check; `--trie` uses the original bitmap filter and trie walk.

## Building and running

```sh
make gpu     # ./starcode_gpu   (default GENCODE: sm_61 + sm_70 SASS, sm_61 PTX)
make shim    # ./starcode_shim  (g++, kernels on CPU threads)

./starcode_gpu -i reads.txt -d 8 -o clusters.txt --metrics m.json
```

| Option | Meaning | Default |
|---|---|---|
| `-i FILE` | input, one read per line or `read<TAB>count` | required |
| `-d TAU` | Levenshtein threshold, at most 8 | chosen from the median length, as in Starcode |
| `-o FILE` | output | standard output |
| `--pairs` | k-mer pair path | on |
| `--trie` | bitmap filter and trie walk | off |
| `--metrics FILE` | per-phase times, peak device memory and counters as JSON | off |
| `-q` | no log | |

The output follows Starcode's `--print-clusters` format. Like `scgpu_mt`, the program has no `--seq-id` option.

## Reproducing the thesis measurements

`scripts/run_subsets.sh DATASET [BINARY]` runs a build (default `./starcode_gpu`) on every subset of a dataset in [`../datasets`](../datasets) with the options of the preliminary study, `-d 8 --trie`. It stores the cluster files in `results/DATASET` and adds the wall time, the quality metrics and the partition fingerprint of each subset (Equation 3.3 of the thesis) to `results/DATASET/run_summary.txt`. The preliminary study used only the Microsoft subsets; on the GPU of the thesis the five runs take about 9 minutes in total.

```sh
make gpu && sh scripts/run_subsets.sh microsoft
```

## Results

| File | Thesis | Contents |
|---|---|---|
| `results/preliminary_study_microsoft.csv` | Figure 3.3, Appendix C | wall time of this program and of Starcode with 1 and 8 threads on the Microsoft subsets, with both speedups |
| `results/equivalence_fingerprint_microsoft.csv` | | fingerprints of the outputs of this program on the Microsoft subsets, next to those of Starcode v1.4 |

The preliminary study ran once per configuration with `-d 8 --trie`, before the final evaluation of Chapter IV. Its Starcode times therefore differ slightly from Table 4.8 (for example 3,304.06 s against 3,421.10 s for Starcode with 1 thread on Microsoft 100%). On every subset the output of this program has the same fingerprint as Starcode v1.4, so it returns the Starcode partition.

The folder does not include cluster files of its own. Its CPU shim runs one emulated warp per query on CPU threads, which is far too slow for this purpose: the 12.5% subset did not finish within 10 minutes on the two-core machine used to prepare the repository, while the GPU needs 5.94 s. Because the partition equals that of Starcode, the cluster files of Starcode GPU multi-trie in [`../scgpu_mt/results/microsoft`](../scgpu_mt/results/microsoft) contain the same clusters; on a machine with an NVIDIA GPU, `scripts/run_subsets.sh microsoft` writes this program's own files to `results/microsoft`.

## Files

| File | Contents |
|---|---|
| `starcode_gpu.cuh` | shared header: constants, flat trie layout, kernel declarations |
| `host_pipeline.cu` | host driver, tracking of device memory, `--metrics` |
| `k1_filtration.cu` | K1, lossless filtration |
| `k2_search.cu` | K2, warp-per-query trie search |
| `k3_cluster.cu` | K3, union-find and centroids |
| `p1_pairgen.cu` | k-mer candidate pairs for the `--pairs` path |
| `cuda_shim.h` | CPU stand-in for the CUDA runtime used by `make shim` |
| `scripts/` | `run_subsets.sh` |
| `results/` | preliminary study and fingerprints |
