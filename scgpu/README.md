# Starcode GPU, single trie

The first attempt at moving Starcode's search to the GPU, kept for comparison. It builds one global trie on the host, flattens it into arrays (structure of arrays), copies it to the device and lets one warp walk the trie for each query. The partition it produces is the same as Starcode's on the CPU.

It's also the reason the other programs in this repository look the way they do. On subsets of the Microsoft nanopore set it ran 8 to 12 times faster than Starcode on one thread, but only 0.56 to 0.66 times as fast as Starcode on eight threads. A depth-first trie walk makes every step wait for the previous one, queries need very different amounts of work, and the memory accesses follow pointers scattered over the whole trie; one big trie just doesn't keep a GPU busy. [`scgpu_mt`](../scgpu_mt) answers that with many small tries and thread-level runs, and StarcodeV drops the trie altogether (see [CONVENTIONS_STARCODEV.md](../CONVENTIONS_STARCODEV.md) §2).

## How it runs

The host reads and de-duplicates the input, pads every sequence on the left to the longest length, builds the flat trie and transposes the bases. Then three kernels run on the device:

1. **K1, lossless filtration.** The k-mer filter from Starcode drops queries that can't have a neighbour.
2. **K2, trie search.** One warp per query walks the trie and computes the band of the Needleman-Wunsch matrix as Starcode's `poucet()` does.
3. **K3, clustering.** A union-find over the hits gives the connected components and their centroids.

Two candidate paths exist side by side and give the same output. `--pairs`, the default, generates candidate pairs from shared k-mers (`p1_pairgen.cu`) before the banded check; `--trie` is the original bitmap filter plus trie walk.

## Build and run

```sh
make gpu     # ./starcode_gpu   (default GENCODE: sm_61 + sm_70 SASS, sm_61 PTX)
make shim    # ./starcode_shim  (g++, kernels on CPU threads)

./starcode_gpu -i reads.txt -d 8 -o clusters.txt --metrics m.json
```

| option | meaning | default |
|---|---|---|
| `-i FILE` | input, one read per line or `read<TAB>count` | required |
| `-d TAU` | Levenshtein threshold, at most 8 | chosen from the median length, as in Starcode |
| `-o FILE` | output | stdout |
| `--pairs` | k-mer pair path | on |
| `--trie` | bitmap filter plus trie walk | off |
| `--metrics FILE` | per-phase times, VRAM peak and counters as JSON | off |
| `-q` | no log | |

The Makefile also has a `make test` target, which expects a `tools/verify.sh` script that isn't part of this folder.

## Files

| file | contents |
|---|---|
| `starcode_gpu.cuh` | shared header: constants, flat trie layout, kernel declarations |
| `host_pipeline.cu` | host driver, VRAM tracking, `--metrics` |
| `k1_filtration.cu` | K1, lossless filtration |
| `k2_search.cu` | K2, warp-per-query trie search |
| `k3_cluster.cu` | K3, union-find and centroids |
| `p1_pairgen.cu` | k-mer candidate pairs for the `--pairs` path |
| `cuda_shim.h` | CPU stand-in for the CUDA runtime used by `make shim` |
