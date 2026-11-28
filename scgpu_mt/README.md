# Starcode GPU multi-trie

A CUDA port of Starcode v1.4's connected-components clustering (`starcode -c -d TAU`) that gives the same partition as the CPU program. It's here as the "fast and faithful to Starcode" reference: it keeps Starcode's distance limit of 8 and its exact trie search, and only changes how the work is spread over the GPU.

## How it splits the work

The unique reads are sorted the way Starcode's `seqsort()` sorts them, padded on the left, and cut into T consecutive blocks with one small trie per block, as in Starcode's `plan_mt()`. By default a block holds 128 sequences (`--trie-size`), which gives 2,090 tries on the full Microsoft set. Each trie gets a k-mer index, Starcode's lookup table, so a query only walks the tries that pass the k-mer filter, and only tries whose block number is at most the query's own, so each pair is checked once.

One task is a (query, trie) pair. Tasks are sorted by (trie, query) and cut into runs of up to `--run` consecutive queries on the same trie; one GPU thread takes one run from a global counter. Queries in a run share a prefix, so the trie nodes above that depth are computed once for the whole run. The 17-cell band of the Needleman-Wunsch matrix lives in registers, the DFS stack only keeps nodes with children still to visit, and every hit goes straight into an atomic union-find in global memory, so the edge list is never stored. The recurrence follows `poucet()` in Starcode's `trie.c` line for line, PAD exception included.

## Build and run

```sh
make gpu     # ./starcode_gpu_mt   (default GENCODE: sm_120 SASS + PTX)
make shim    # ./starcode_mt_shim  (g++, runs the kernels on CPU threads)

./starcode_gpu_mt -i reads.txt -d 8 -o clusters.txt
```

For an older card, override the architecture, for example `make gpu GENCODE="-gencode arch=compute_61,code=sm_61"` for a GTX 1080 Ti.

| option | meaning | default |
|---|---|---|
| `-i FILE` | input, one read per line or `read<TAB>count` | required |
| `-d TAU` | Levenshtein threshold, 1 to 8 | required |
| `-o FILE` | output | stdout |
| `--tries T` | number of tries | n / `--trie-size` |
| `--trie-size M` | target sequences per trie | 128 |
| `--run R` | consecutive queries per run | 4 |
| `--run-dmin D` | shortest shared prefix for two queries to share a run | 12 |
| `--task-cap N` | most tasks per batch, which bounds GPU memory | 134217728 |
| `--host-threads N` | host threads used to build the tries | 4 |
| `--metrics FILE` | per-phase times and counters as JSON | off |
| `-q` | no log | |

The output follows Starcode's `--print-clusters` format, `centroid<TAB>count<TAB>centroid,member,...`, sorted by count in descending order.

## Files

| file | contents |
|---|---|
| `scmt.cuh` | shared header: constants, data layout, kernel declarations |
| `mt_host.cu` | host driver: input, padding, trie building, batching, output, `--metrics` |
| `mt_lut.cu` | per-trie k-mer index and generation of (query, trie) tasks |
| `mt_search.cu` | trie search with the banded Needleman-Wunsch recurrence (`km_search`) |
| `mt_cluster.cu` | connected components and centroid choice |
| `cuda_shim.h` | CPU stand-in for the CUDA runtime used by `make shim` |
