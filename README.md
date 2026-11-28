# StarcodeV

StarcodeV clusters DNA reads by edit distance. It was built for DNA data storage, where every stored oligo comes back from the sequencer as tens of noisy copies and the decoder first has to put those copies back together. [Starcode](https://github.com/gui11aume/starcode) already does that job well on Illumina-like data, but it can't look past an edit distance of 8; on nanopore reads, two copies of the same oligo are often further apart than that, so one oligo breaks into many clusters. On the Microsoft clustered nanopore reads (269,709 reads of 10,000 oligos, 110 bases each), `starcode -c -d 8` returns 74,435 clusters for the 9,984 oligos that have reads.

StarcodeV keeps Starcode's distance-8 graph for the first step and only applies larger thresholds to consensus sequences, which carry far fewer errors than single reads. Every merge is checked with an exact edit distance. On the same Microsoft set it returns 11,163 clusters, and the share of oligos recovered at gamma = 0.9 goes from 5.93% to 97.63%, with no cluster mixing two oligos.

This repository holds two builds of StarcodeV and two GPU ports of Starcode that were used as reference points.

| folder | program | what it is |
|---|---|---|
| [`starcodev-pt`](starcodev-pt) | `starcodev` | StarcodeV on the CPU with POSIX threads |
| [`starcodev-gpu`](starcodev-gpu) | `starcodev_gpu`, `starcodev_seq`, `starcodev_shim` | StarcodeV on an NVIDIA GPU (CUDA), plus a sequential reference and a CPU build of the same kernels |
| [`scgpu_mt`](scgpu_mt) | `starcode_gpu_mt` | Starcode on the GPU with one small trie per block of sequences; same partition as `starcode -c` |
| [`scgpu`](scgpu) | `starcode_gpu` | an earlier GPU port of Starcode with a single global trie, kept for comparison |

[CONVENTIONS_STARCODEV.md](CONVENTIONS_STARCODEV.md) explains how the code maps onto Starcode v1.4, why there's no trie in StarcodeV, the tie-breaking rules K1 to K5, and the output format.

## How StarcodeV works

The input goes through five stages. The names S1 to S4 and H show up everywhere in the code and in the logs.

| stage | what happens | default |
|---|---|---|
| S1 cores | Reads within distance `tau_core` are linked, and connected components with more than one distinct read become *cores*. Reads left alone are *orphans*. Candidate pairs come from anchor hashing (64 rounds, a 4-base anchor plus the next 6 bases as the key) and a q-gram signature filter; each pair is then checked with the exact distance. | `tau_core` = 8 |
| S2 consensus | Each core gets one consensus sequence: the medoid is the frame, and the members vote column by column after alignment. | |
| H histogram | Exact distances between all pairs of consensus sequences. Pairs from the same oligo and pairs from different oligos form two humps; the empty gap between them gives a ceiling C that no threshold may reach. | |
| S3 merge | Consensus sequences within `tau_cons` are merged with a union-find. | `tau_cons` = 20 |
| S4 absorption | Each orphan joins the cluster of its nearest consensus within `tau_abs`. When the nearest one can't be proven with the triangle inequality, StarcodeV computes the remaining distances exactly; an orphan tied between two clusters stays alone. | `tau_abs` = 16 |

With more than 50,000 cores (`--exact-max`), or with `--approx`, H is skipped and S3 and S4 search their candidates with the same anchor hashing as S1. That filtered path is much faster on large inputs, but it doesn't guarantee pure clusters.

The output does not depend on the thread count, the scheduling or the input order. The pthread build at 1 and 8 threads and the GPU build give byte-identical files; the tests in both folders check exactly that.

## Building

```sh
# CPU, POSIX threads
cd starcodev-pt && make && make test

# GPU (CUDA 12 or newer); the GENCODE below is for an RTX 5070 (sm_120)
cd starcodev-gpu
make gpu GENCODE="-gencode arch=compute_120,code=sm_120 -gencode arch=compute_120,code=compute_120"
make seq          # sequential reference
make check        # every built binary against starcodev_seq
```

No GPU at hand? `make shim` in `starcodev-gpu`, `scgpu_mt` or `scgpu` compiles the kernels with `g++` and runs them on CPU threads, which is enough to test a change.

```sh
./starcodev -t 8 -i reads.txt -o clusters.txt --print-clusters --seq-id
./starcodev_gpu  -i reads.txt -o clusters.txt --print-clusters --seq-id
```

The input is one read per line, or `read<TAB>count`. The output follows `starcode -c`, so existing scripts can read it.

## Results

All numbers below come from one lab server: an Intel Core Ultra 7 265KF (8 performance cores used), an NVIDIA GeForce RTX 5070 with 12 GB, CUDA 13.3 and gcc 15.2. Each configuration ran once, and GPU times come from runs profiled with Nsight Systems, so treat small differences (below about 0.25 s) as noise.

Wall time in seconds on the full datasets (TS: not finished within 7,200 s, OOM: out of host memory):

| dataset | reads | Starcode 8 threads | Starcode GPU multi-trie | StarcodeV pthread 1 thread | StarcodeV pthread 8 threads | StarcodeV GPU |
|---|---|---|---|---|---|---|
| Microsoft clustered nanopore reads | 269,709 | 189.88 | 1.23 | 111.72 | 15.07 | 2.46 |
| Jeong et al. OP2 R1 (Illumina) | 21,293,659 | OOM | 13.50 | 1,242.19 | 165.37 | 79.02 |
| E2E nanopore, HAC, Q >= 8 | 2,436,631 | TS | 157.83 | 537.32 | 71.54 | 85.04 |
| E2E nanopore, fast, Q >= 8 | 2,151,151 | TS | 137.84 | TS | TS | 610.32 |

On Microsoft the GPU build is 45.5 times faster than StarcodeV pthread on one thread and 6.1 times faster than on eight. The gap gets smaller on the filtered path: on E2E HAC at full size the GPU build is slower than eight CPU threads, because the filtered S3 and S4 still run on a single host thread and 86.5% of the time is spent outside the kernels. StarcodeV GPU never needed more than 4.16 GB of GPU memory, while Starcode on eight threads took up to 22.18 GB of host memory and ran out of it on the full Jeong set.

The quality gain depends on how noisy the reads are. On Microsoft and on E2E HAC (gamma = 0.9 recovery from 14.14% to 75.58%) it's large. On Jeong, where 88.3% of same-oligo read pairs are already within distance 8, StarcodeV and Starcode do about equally well, and on E2E fast, where only 0.46% are, StarcodeV is only a little better. If speed matters more than recovering noisy reads, Starcode GPU multi-trie gives Starcode's own partition and beat StarcodeV GPU in three of the four conditions (1.23 s on Microsoft, 13.50 s on Jeong, 137.84 s on E2E fast).

## Known limits

- The default `tau_cons` = 20 and `tau_abs` = 16 were picked on the Microsoft data, so the Microsoft results are in-sample. E2E quality moves a lot with `tau_abs`.
- Anchor hashing isn't lossless. Buckets with more than 4,096 entries are skipped, which dropped 10.36% of the keys on the full Jeong set.
- The filtered path (above `--exact-max` cores) can produce mixed clusters, and `--auto-tau` can too.
- The GPU build accepts reads and consensus sequences up to 512 bases (`SV_MAXW` in `sv_gpu.cuh`).

## Data

The tests use small synthetic inputs in `starcodev-pt/tests/data` and `starcodev-gpu/tests/data`. The real datasets aren't included:

- Microsoft clustered nanopore reads: <https://github.com/microsoft/clustered-nanopore-reads-dataset>, described by Srinivasavaradhan et al. (2021), doi:10.1109/ISIT45174.2021.9517821
- Illumina reads of the OP1 and OP2 pools from Jeong et al. (2021), *Bioinformatics*, doi:10.1093/bioinformatics/btab246
- E2E nanopore reads (HAC and fast basecalling) from Sokolovskii and Welter (2024), Zenodo, doi:10.5281/zenodo.10943282

## Acknowledgement

StarcodeV borrows its command line, its output format and much of its structure from Starcode by Eduard Zorita, Pol Cuscó and Guillaume J. Filion (*Bioinformatics*, 2015, doi:10.1093/bioinformatics/btv053). The two GPU ports in `scgpu_mt` and `scgpu` follow Starcode v1.4's search code closely.
