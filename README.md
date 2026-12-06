# StarcodeV

StarcodeV is an edit-distance clustering program for sequencing reads in DNA data storage. A DNA storage pipeline writes each block of data as a short synthetic oligo, and the sequencer returns many noisy copies (reads) of every oligo. Before decoding can begin, the reads must be grouped so that each group corresponds to a single oligo. StarcodeV performs this grouping on the CPU with POSIX threads and on NVIDIA GPUs with CUDA C, and both builds produce byte-identical output.

StarcodeV builds on [Starcode](https://github.com/gui11aume/starcode) (Zorita, Cuscó and Filion, 2015). Starcode works well on Illumina reads, but its search is limited to an edit distance of 8. On nanopore reads, two copies of the same oligo often differ by more than that, so Starcode splits one oligo into many clusters. On the Microsoft clustered nanopore reads (269,709 reads from 10,000 oligos of 110 bases), only 24.3% of read pairs from the same oligo lie within distance 8, and `starcode -c -d 8` returns 74,435 clusters for the 9,984 oligos that have reads.

StarcodeV keeps Starcode's distance-8 graph for the first stage and applies larger thresholds only to consensus sequences, which contain far fewer errors than individual reads. An exact edit distance confirms every merge. On the same Microsoft data, StarcodeV returns 11,163 clusters, raises the share of recovered oligos at γ = 0.9 from 5.93% to 97.63%, and produces no cluster that mixes two oligos.

## Contents of the repository

The repository contains two builds of StarcodeV and two GPU ports of Starcode. The Starcode ports serve as baselines, so that the effect of the algorithm can be separated from the effect of running on a GPU. The inputs of all experiments sit in one shared folder, and every program folder holds, next to its source code, the scripts that run it and the results it produced in the thesis.

| Folder | Program | Description |
|---|---|---|
| [`starcodev-pt`](starcodev-pt) | `starcodev` | StarcodeV on the CPU with POSIX threads |
| [`starcodev-gpu`](starcodev-gpu) | `starcodev_gpu`, `starcodev_seq`, `starcodev_shim` | StarcodeV on an NVIDIA GPU (23 CUDA C kernels), a sequential reference, and a CPU build of the same kernels |
| [`scgpu_mt`](scgpu_mt) | `starcode_gpu_mt` | Starcode on the GPU with one small trie per block of sequences; it returns the same partition as `starcode -c` |
| [`scgpu`](scgpu) | `starcode_gpu` | an earlier GPU port of Starcode with a single global trie, kept for comparison |
| [`datasets`](datasets) | | synthetic test inputs, the Microsoft subsets, and the scripts that rebuild the Jeong and E2E subsets and compute the quality metrics |
| [`Helper Script`](Helper%20Script) | | the two analysis scripts behind Section 3.2.1 of the thesis, which measure how Starcode fragments the Microsoft oligos |

Each program folder follows the same layout:

```
<program folder>/
├── README.md        method, build, options, results and files of that program
├── Makefile, *.c, *.cu, *.h
├── scripts/         run_subsets.sh (all subsets of one dataset) and, for the programs of Chapter IV, a Slurm job
├── results/         thesis measurements as CSV files, and one folder per dataset with the cluster
│                    files and run_summary.txt (scgpu: fingerprints only, see its README)
└── tests/           equivalence tests (starcodev-pt and starcodev-gpu)
```

[CONVENTIONS_STARCODEV.md](CONVENTIONS_STARCODEV.md) describes how the code relates to Starcode v1.4, why StarcodeV does not use a trie, the tie-breaking rules K1 to K5, the naming conventions, and the output format.

## Method

StarcodeV processes the input in five stages. The stage names S1 to S4 and H appear throughout the source code and the log messages.

| Stage | Operation | Default |
|---|---|---|
| S1 cores | Reads within distance `tau_core` are linked, and every connected component with more than one distinct read becomes a *core*. The remaining reads are *orphans*. Candidate pairs come from anchor hashing (64 rounds; a 4-base anchor followed by 6 bases forms the key) and a q-gram signature filter, and an exact distance confirms each pair. | `tau_core` = 8 |
| S2 consensus | Each core receives one consensus sequence. The medoid serves as the frame, and the members vote column by column after alignment. | |
| H histogram | The program computes exact distances between all pairs of consensus sequences. Pairs from the same oligo and pairs from different oligos form two separate groups; the first empty gap between them defines a ceiling C that no threshold may reach. | |
| S3 merge | Consensus sequences within `tau_cons` are merged with a union-find structure. | `tau_cons` = 20 |
| S4 absorption | Each orphan joins the cluster of its nearest consensus within `tau_abs`. If the triangle inequality cannot prove which consensus is nearest, StarcodeV computes the remaining distances exactly. An orphan tied between two clusters stays alone. | `tau_abs` = 16 |

When the number of cores exceeds 50,000 (`--exact-max`), or when `--approx` is given, StarcodeV skips H, and S3 and S4 search for candidates with the same anchor hashing as S1. This filtered path runs much faster on large inputs, but it does not guarantee pure clusters.

The output does not depend on the number of threads, the scheduling order, or the order of the input. The pthread build with 1 and 8 threads and the GPU build write byte-identical files, and the tests in both folders check this property.

## Building and running

```sh
# CPU, POSIX threads
cd starcodev-pt && make && make test

# GPU (CUDA 12 or newer); the GENCODE below targets an RTX 5070 (sm_120)
cd starcodev-gpu
make gpu GENCODE="-gencode arch=compute_120,code=sm_120 -gencode arch=compute_120,code=compute_120"
make seq          # sequential reference
make check        # compares every built binary with starcodev_seq
```

Without a GPU, `make shim` in `starcodev-gpu`, `scgpu_mt` or `scgpu` compiles the kernels with `g++` and runs them on CPU threads. This build is sufficient to test a change to the kernel code, and it prints the same clusters as the GPU build.

```sh
./starcodev -t 8 -i reads.txt -o clusters.txt --print-clusters --seq-id
./starcodev_gpu  -i reads.txt -o clusters.txt --print-clusters --seq-id
```

The input contains one read per line, or `read<TAB>count`. The output follows the format of `starcode -c`, so existing scripts for Starcode can read it without changes.

## Reproducing the experiments

Every experiment of the thesis follows the same three steps: the script `download_<dataset>.sh` in `datasets/<dataset>/scripts` downloads one dataset and builds its subsets, a script in each program folder runs that program on every subset, and the results land in the `results` folder of the program.

**1. Download the data and build the subsets.** Each download script fetches the original files from their authors, checks them, builds the subsets with the seed of the thesis (2026) and compares the result with the manifest of the dataset. The Microsoft subsets are already stored in the repository, so that step is optional.

```sh
sh datasets/microsoft/scripts/download_microsoft.sh   # 30 MB download (optional)
sh datasets/jeong/scripts/download_jeong.sh           # roughly 15 GB on disk
sh datasets/e2e/scripts/download_e2e.sh               # 138 MB download, several GB on disk
```

Both large scripts accept a different target folder, for example a scratch disk (`sh datasets/jeong/scripts/download_jeong.sh /scratch/jeong`); the run scripts then need `DATASETS_DIR` pointing to its parent, as shown below.

**2. Run a program on every subset of a dataset.** `scripts/run_subsets.sh` exists in all four program folders and takes the name of a dataset:

| Dataset name | Subsets | Folder |
|---|---|---|
| `microsoft` | 12.5%, 25%, 50%, 75%, 100% | `datasets/microsoft` |
| `jeong` | 0.5%, 1%, 2%, 6.25%, 12.5%, 25%, 50%, 100% | `datasets/jeong` |
| `e2e_hac_q8`, `e2e_fast_q8` | 1%, 2.5%, 5%, 12.5%, 25%, 50%, 75%, 100% | `datasets/e2e` |
| `e2e_hac_qlow`, `e2e_fast_qlow` | the same sizes, reads with Q < 8 (supplementary) | `datasets/e2e` |

```sh
# examples, each started from the root of the repository
(cd starcodev-pt && make && sh scripts/run_subsets.sh microsoft 8)
(cd starcodev-gpu && make gpu GENCODE="..." && sh scripts/run_subsets.sh jeong)
(cd scgpu_mt && make gpu && TIME_LIMIT=7200 sh scripts/run_subsets.sh e2e_hac_q8)
(cd starcodev-pt && DATASETS_DIR=/scratch sh scripts/run_subsets.sh jeong 8)   # subsets in /scratch/jeong
```

The second argument is the number of threads for `starcodev-pt` and the binary for the GPU folders (for example `./starcodev_shim` on a machine without a GPU). The subsets run from the smallest to the largest. With `TIME_LIMIT=7200` a run stops after 7,200 s, as in the thesis, and the larger subsets are then skipped.

**3. Read the results.** For every subset the script stores the cluster file in `results/<dataset>/` of the program folder and adds one line to `results/<dataset>/run_summary.txt`: wall time, number of clusters, mixed clusters, A_0.9, A_1.0, and the md5 (StarcodeV) or partition fingerprint (Starcode ports) that checks the output against the thesis. The CSV files next to those folders hold the measurements reported in the thesis. The run scripts measure wall time only; the time, memory and kernel figures of the thesis come from one Slurm job per subset on the evaluation server, and `scripts/benchmark.sbatch` in `starcodev-pt`, `starcodev-gpu` and `scgpu_mt` repeats that protocol:

```sh
cd starcodev-pt
for f in /scratch/jeong/jeong_*.in; do sbatch scripts/benchmark.sbatch "$f" 8; done
```

## Data

All inputs live in [`datasets`](datasets), whose README describes each source, the subset procedure and the scripts. The tests of both StarcodeV builds use the 15 small inputs in `datasets/synthetic`. The five Microsoft subsets are stored in the repository as gzip files, together with a label for every read. The Jeong and E2E subsets take several GB and belong to other authors, so they are built on demand by `download_jeong.sh` and `download_e2e.sh`, and the manifests in `datasets/jeong` and `datasets/e2e` list the counts that a rebuild must reproduce.

| Dataset | Source | Technology | Oligos | Reads (full set) | Ground-truth labels |
|---|---|---|---|---|---|
| Microsoft clustered nanopore reads | [microsoft/clustered-nanopore-reads-dataset](https://github.com/microsoft/clustered-nanopore-reads-dataset); Srinivasavaradhan et al. (2021), [doi:10.1109/ISIT45174.2021.9517821](https://doi.org/10.1109/ISIT45174.2021.9517821) | nanopore | 10,000 × 110 nt (9,984 have reads) | 269,709 | oligo of origin, provided with the dataset |
| Jeong et al. OP2 pool, read 1 | [jhjeong0702/dna-storage](https://github.com/jhjeong0702/dna-storage); Jeong et al. (2021), *Bioinformatics* 37(19):3136-3143, [doi:10.1093/bioinformatics/btab246](https://doi.org/10.1093/bioinformatics/btab246) | Illumina MiSeq | 18,000 × 152 nt (16 seed, 128 payload, 8 Reed-Solomon) | 21,293,659 | 20-mer voting against the reference payloads; 90.7% of reads receive a label |
| E2E nanopore reads (HAC and fast basecalling) | Sokolovskii and Welter (2024), Zenodo, [doi:10.5281/zenodo.10943282](https://doi.org/10.5281/zenodo.10943282); scheme described by Welter et al. (2026), *IEEE JSAIT* 7:17-32, [doi:10.1109/JSAIT.2026.3655592](https://doi.org/10.1109/JSAIT.2026.3655592) | nanopore MinION, Guppy HAC and fast models | 91,766 × 150 nt (110 payload between two 20-nt primers) | 2,436,631 (HAC), 2,151,151 (fast), Q ≥ 8 | oligo and strand orientation, provided by the dataset authors |

The E2E data contain the same raw signal basecalled with two Guppy models, and the evaluation treats them as two separate conditions. Only reads with quality Q ≥ 8 are used, and the primers are not trimmed. Because the labels include the strand, the unit of evaluation for E2E is the pair (oligo, orientation) rather than the oligo alone. The Jeong FASTQ files carry no origin labels, so each read is assigned to the reference payload that shares the most 20-mers with it; reads that cannot be labelled in this way are ignored by the quality metrics.

### Subsets

Each dataset was divided into subsets so that the growth of time and memory with data size could be measured, and so that slow CPU programs still produce measurements at small sizes. The three datasets grow in different ways, so each one was divided differently:

- **Microsoft (pool scaling).** 12.5%, 25%, 50%, 75% and 100% of the oligo blocks were drawn at random with a fixed seed (2026). A selected oligo brings all of its reads, so the coverage per oligo stays constant while the number of oligos increases.
- **Jeong OP2 R1 (coverage scaling).** 0.5%, 1%, 2%, 6.25%, 12.5%, 25% and 50% of the reads were drawn at random with the same seed, plus the full set. The subsets are nested: every smaller subset is contained in the next larger one. Almost all 18,000 oligos already appear in the 2% subset, so larger subsets add coverage rather than oligos.
- **E2E HAC and E2E fast (pool scaling).** 1%, 2.5%, 5%, 12.5%, 25%, 50%, 75% and 100% of the (oligo, orientation) units were selected with the same seed, together with all of their reads.

| Dataset | Subsets | Reads | Unique sequences | Labelled oligos / units |
|---|---|---|---|---|
| Microsoft | 12.5% → 100% | 34,967 → 269,709 | 34,659 → 267,558 | 1,245 → 9,984 |
| Jeong OP2 R1 | 0.5% → 100% | 106,468 → 21,293,659 | 46,604 → 4,116,426 | 17,738 → 18,000 |
| E2E HAC, Q ≥ 8 | 1% → 100% | 24,120 → 2,436,631 | 23,188 → 2,345,200 | 1,809 → 180,687 |
| E2E fast, Q ≥ 8 | 1% → 100% | 21,147 → 2,151,151 | 21,147 → 2,151,138 | 1,772 → 177,914 |

The unique-sequence column reflects the sequencing technology. Many Illumina reads in Jeong are identical, so 21.3 million reads collapse to 4.1 million distinct sequences; the E2E fast reads contain so many errors that almost none of them repeat.

## Helper scripts

The folder [`Helper Script`](Helper%20Script) holds the two Python scripts behind the preliminary analysis in Section 3.2.1 of the thesis, which established why StarcodeV was needed. `fragmentation_analysis.py` maps every read of the `starcode -c -d 8` output on the full Microsoft set back to its oligo. It counts how many oligos Starcode keeps in a single cluster (129 of 9,984) and lists the read pairs of oligo 4007 that lie within distance 8 (7 of 91). `distance_distribution.py` samples 400,000 read pairs within blocks and 400,000 between blocks and reports their edit distances: only 24.3% of the pairs within a block lie within distance 8, while no sampled pair from two different blocks comes closer than 26. The README of that folder explains the inputs, the commands and the expected output.

## Evaluation setup

All measurements come from one server with an Intel Core Ultra 7 265KF (8 performance cores used), an NVIDIA GeForce RTX 5070 with 12 GB of memory, CUDA 13.3 and gcc 15.2. Each configuration (dataset, subset, program) ran once as a separate Slurm job with a limit of 7,200 s. Runs that exceeded the limit are marked TS (*tidak selesai*, not finished), and runs that exhausted host memory are marked OOM. When a program did not finish at one size, larger sizes of the same condition were not attempted and are also marked TS.

- **Time.** CPU programs report wall-clock time from GNU time. GPU programs report the duration of an NVIDIA Nsight Systems session, which includes CUDA context creation and has a resolution of about 0.25 s; GPU runs shorter than about 2 s therefore look slower than they are.
- **Memory.** Host memory is the maximum resident set size from GNU time. GPU memory is the peak device allocation reported by Nsight Systems. The host memory of GPU programs comes from separate runs without the profiler.
- **Quality.** A_γ is the share of oligos (or E2E units) C for which some cluster P contains only reads of C and more than γ·|C| of them. A_0.9 allows a cluster to miss up to 10% of the reads of its oligo; A_1.0 requires every read. A cluster is *mixed* when it contains reads from more than one oligo. `datasets/common/evaluate_quality.py` computes these metrics.
- **Equivalence.** Implementations of the same algorithm must return the same partition. StarcodeV builds are compared by the md5 of the `--print-clusters` output, and Starcode builds by an order-independent fingerprint of the cluster sets: the first 8 bytes of the md5 of every cluster's sorted member list, read as a little-endian integer and summed modulo 2^64, following the AdHASH construction of Bellare and Micciancio (1997) and reported together with the numbers of clusters, members and reads. `datasets/common/cluster_fingerprint.py` computes it.

The tables below summarise the measurements. The complete values for every subset are stored as CSV files in the `results` folder of each program: StarcodeV in [`starcodev-pt/results`](starcodev-pt/results) and [`starcodev-gpu/results`](starcodev-gpu/results), Starcode GPU multi-trie together with the Starcode v1.4 CPU baseline in [`scgpu_mt/results`](scgpu_mt/results), and the preliminary study of the single-trie port in [`scgpu/results`](scgpu/results).

## Results

### Output equivalence

Every comparison passed. On Microsoft 100%, StarcodeV pthread with 1 and 8 threads and StarcodeV GPU all produce md5 `718f7ff76d71bd70838fca8cdb285ecb`. The equivalence also holds on the filtered path (Jeong 100% and E2E HAC from 50%). On E2E, 117 of 128 groups could be compared; the remaining 11 were completed only by the GPU programs because the CPU programs reached the time limit. Starcode 1 thread, Starcode 8 threads and Starcode GPU multi-trie produce the same partition on every size where at least two of them finished. As a result, the quality figures below apply to all implementations of each algorithm.

### Clustering quality

Quality at the full size of each condition:

| Condition | Oligos / units | Clusters, Starcode | Clusters, StarcodeV | Mixed (Starcode / StarcodeV) | A_0.9 Starcode | A_0.9 StarcodeV | A_1.0 Starcode | A_1.0 StarcodeV |
|---|---|---|---|---|---|---|---|---|
| Microsoft | 9,984 | 74,435 | 11,163 | 0 / 0 | 5.93% | **97.63%** | 1.29% | **95.06%** |
| Jeong OP2 R1 | 18,000 | 401,133 | 265,806 | 0 / 363 | 99.93% | 99.96% | 0.00% | 0.00% |
| E2E HAC, Q ≥ 8 | 180,687 | 845,033 | 326,294 | 1 / 1 | 14.14% | **75.58%** | 9.60% | **53.79%** |
| E2E fast, Q ≥ 8 | 177,914 | 2,063,733 | 1,698,760 | 0 / 0 | 5.35% | 6.36% | 5.35% | 5.86% |

```mermaid
---
config:
  themeVariables:
    xyChart:
      plotColorPalette: "#000000, #9e9e9e"
---
xychart-beta
    title "A_0.9 at full size (black: StarcodeV, grey: Starcode)"
    x-axis ["Microsoft", "Jeong OP2 R1", "E2E HAC", "E2E fast"]
    y-axis "A_0.9 (%)" 0 --> 100
    bar [97.63, 99.96, 75.58, 6.36]
    bar [5.93, 99.93, 14.14, 5.35]
```

*On Jeong the two bars overlap because the values differ by only 0.03 points.*

The size of the gain depends on how noisy the reads are. On Microsoft, StarcodeV cuts the number of clusters by a factor of 6.7 and keeps A_0.9 between 97.55% and 97.63% on every subset, so quality does not degrade as the pool grows. E2E HAC shows a similar but smaller gain: A_0.9 rises from 14.14% to 75.58%. One mixed cluster appears at 75% and 100% for both algorithms, which points to the data or the labels rather than to the consensus stage.

On Jeong, 88.3% of same-oligo read pairs already lie within distance 8, so the two algorithms perform almost identically on every subset. A_1.0 falls from about 87% at 0.5% to 0 at 50% and 100% for both of them; at a coverage near 1,000 reads per oligo, nearly every oligo has at least one read that lands in another cluster. The filtered path at Jeong 100% produced 363 mixed clusters out of 265,806, while no exact-path subset of Jeong produced any. On E2E fast, only 0.46% of same-oligo pairs lie within distance 8, and StarcodeV improves A_0.9 only from 5.35% to 6.36%.

StarcodeV GPU was also evaluated on the two Jeong et al. pools used by Sankar et al. (2022), OP1 R1 and OP2 R1, at five coverages from 1.27× to 6.33× with 10 random seeds each. At γ = 0.5, StarcodeV exceeded the best baseline reported in that study on 99 of 100 subsets, by 4.76 to 13.63 points on OP1 and 0.16 to 4.97 points on OP2. Nearly all of this advantage comes from the connected-components mode at τ = 8 rather than from the consensus stage: StarcodeV and Starcode GPU multi-trie recover the same number of oligos on 97 of the 100 subsets.

### Execution time

Wall time in seconds at full size:

| Condition | Reads | Starcode 1 thread | Starcode 8 threads | Starcode GPU multi-trie | StarcodeV pthread 1 thread | StarcodeV pthread 8 threads | StarcodeV GPU |
|---|---|---|---|---|---|---|---|
| Microsoft | 269,709 | 3,421.10 | 189.88 | 1.23 | 111.72 | 15.07 | 2.46 |
| Jeong OP2 R1 | 21,293,659 | TS | OOM | 13.50 | 1,242.19 | 165.37 | 79.02 |
| E2E HAC, Q ≥ 8 | 2,436,631 | TS | TS | 157.83 | 537.32 | 71.54 | 85.04 |
| E2E fast, Q ≥ 8 | 2,151,151 | TS | TS | 137.84 | TS | TS | 610.32 |

Jeong 100% and E2E HAC from 50% run on the filtered path of StarcodeV, which explains why those times are lower than at the preceding subset (for example, StarcodeV pthread 1 thread needs 4,373.54 s on Jeong 50% but 1,242.19 s on Jeong 100%).

Wall time of the four parallel programs on the Microsoft subsets:

| Subset | Reads | Starcode 8 threads | Starcode GPU multi-trie | StarcodeV pthread 8 threads | StarcodeV GPU |
|---|---|---|---|---|---|
| 12.5% | 34,967 | 3.41 | 0.94 | 1.16 | 1.19 |
| 25% | 67,913 | 11.65 | 0.74 | 2.40 | 1.45 |
| 50% | 134,115 | 42.03 | 0.99 | 5.60 | 1.69 |
| 75% | 202,070 | 96.22 | 0.98 | 9.85 | 1.96 |
| 100% | 269,709 | 189.88 | 1.23 | 15.07 | 2.46 |

```mermaid
---
config:
  themeVariables:
    xyChart:
      plotColorPalette: "#d62728, #1f77b4, #ff7f0e, #2ca02c"
---
xychart-beta
    title "Microsoft: wall time of the parallel programs"
    x-axis "Subset" ["12.5%", "25%", "50%", "75%", "100%"]
    y-axis "Time (s)" 0 --> 200
    line [3.41, 11.65, 42.03, 96.22, 189.88]
    line [0.94, 0.74, 0.99, 0.98, 1.23]
    line [1.16, 2.40, 5.60, 9.85, 15.07]
    line [1.19, 1.45, 1.69, 1.96, 2.46]
```

*Line colours: red = Starcode 8 threads, blue = Starcode GPU multi-trie, orange = StarcodeV pthread 8 threads, green = StarcodeV GPU.*

On E2E fast, both GPU programs finish every subset, but StarcodeV GPU separates from Starcode GPU multi-trie after the 25% subset. On this condition the exact full scan in S4 dominates the run, and its cost grows quadratically with the number of cores:

```mermaid
---
config:
  themeVariables:
    xyChart:
      plotColorPalette: "#1f77b4, #2ca02c"
---
xychart-beta
    title "E2E fast, Q >= 8: wall time of the GPU programs"
    x-axis "Subset" ["1%", "2.5%", "5%", "12.5%", "25%", "50%", "75%", "100%"]
    y-axis "Time (s)" 0 --> 650
    line [0.99, 0.99, 1.49, 4.00, 11.75, 39.25, 82.04, 137.84]
    line [1.49, 1.74, 2.99, 11.25, 38.77, 150.84, 341.16, 610.32]
```

*Line colours: blue = Starcode GPU multi-trie, green = StarcodeV GPU.*

### Speedup

Speedup is computed only between implementations of the same algorithm, because Starcode and StarcodeV return different partitions.

| Condition | StarcodeV pthread 8 / 1 thread | StarcodeV GPU / pthread 1 thread | StarcodeV GPU / pthread 8 threads | Starcode GPU multi-trie / Starcode 8 threads |
|---|---|---|---|---|
| Microsoft 100% | 7.41× | 45.46× | 6.13× | 153.93× |
| Jeong 2% (exact path) | 7.99× | 119.80× | 15.00× | 8.82× |
| Jeong 100% (filtered path) | 7.51× | 15.72× | 2.09× | – |
| E2E HAC 25% (exact path) | 7.58× | 161.30× | 21.27× | 33.57× |
| E2E HAC 100% (filtered path) | 7.51× | 6.32× | 0.84× | – |
| E2E fast 25% | 7.73× | 170.56× | 22.07× | 44.77× |

StarcodeV pthread reaches 6.65× to 8.04× on 8 threads in every condition, close to the number of cores. Amdahl's law explains this: on Microsoft 100%, the serial part of StarcodeV pthread takes 0.11 s of 111.72 s (0.098%), which bounds the speedup on 8 threads at 7.95×, and the measured value is 7.41×.

On the exact path, StarcodeV GPU reaches 15× to 22× over 8 CPU threads. The filtered path reduces that advantage considerably, and on E2E HAC 100% the GPU build is slower than 8 CPU threads (85.04 s against 71.54 s). The cause lies outside the kernels: the filtered S3 and S4 still run on a single host thread.

### Kernel composition

Time spent in kernels by StarcodeV GPU at full size (seconds; share of the Nsight session in brackets):

| Kernel group | Stage | Microsoft | Jeong OP2 R1 | E2E HAC | E2E fast |
|---|---|---|---|---|---|
| `k_s1_pairs` | S1 | 0.753 (30.6%) | 16.199 (20.5%) | 6.841 (8.0%) | 6.337 (1.0%) |
| anchor keys, radix sort, bucket bounds | S1, S4 | 0.062 (2.5%) | 1.179 (1.5%) | 1.005 (1.2%) | 1.470 (0.2%) |
| medoid, consensus, `k_s2_align` | S2 | 0.136 (5.5%) | 6.998 (8.9%) | 2.419 (2.8%) | 0.210 (0.0%) |
| `k_build_peq`, `k_all_pairs` | H | 0.136 (5.5%) | – | – | 3.942 (0.6%) |
| `k_s4_best_init`, `k_s4_pairs` | S4 filter | 0.141 (5.7%) | 1.955 (2.5%) | 1.232 (1.4%) | 1.189 (0.2%) |
| `k_s4_local`, `k_s4_full_*` | S4 exact check | 0.055 (2.2%) | – | – | 522.810 (85.7%) |
| **All kernels** | | 1.283 (52.2%) | 26.330 (33.3%) | 11.496 (13.5%) | 535.957 (87.8%) |
| **Outside kernels** (host, transfers, initialisation) | | 1.174 (47.8%) | 52.687 (66.7%) | 73.543 (86.5%) | 74.362 (12.2%) |
| Nsight session | | 2.458 | 79.017 | 85.039 | 610.319 |
| Path | | exact | filtered | filtered | exact |

Data transfers between host and device take less than 0.35 s in every condition. Most of the time outside the kernels on Jeong and E2E HAC therefore belongs to the host part of the filtered path, which is the most direct target for further work. On E2E fast, the S4 full scan accounts for 85.7% of the session.

### Memory

Peak memory at full size in GB (host / GPU for the GPU programs):

| Condition | Starcode 8 threads | Starcode GPU multi-trie | StarcodeV pthread 8 threads | StarcodeV GPU |
|---|---|---|---|---|
| Microsoft | 2.24 | 0.29 / 0.30 | 0.14 | 0.34 / 0.91 |
| Jeong OP2 R1 | OOM (19.95 at 50%) | 6.64 / 5.88 | 5.22 | 7.48 / 4.16 |
| E2E HAC, Q ≥ 8 | TS (22.18 at 75%) | 3.13 / 5.06 | 1.46 | 2.90 / 2.53 |
| E2E fast, Q ≥ 8 | TS (20.49 at 75%) | 3.01 / 4.97 | TS (0.71 at 50%) | 2.67 / 2.32 |

StarcodeV GPU never used more than 4.16 GB of device memory (35% of the 12 GB card). On Jeong, its device memory is already about 1 GB at the 0.5% subset, because the S2 scratch buffer for large cores is reserved up to a limit of 1,024 MB. Starcode GPU multi-trie needs more device memory (up to 5.88 GB), since it keeps every trie and the full list of (query, trie) tasks on the device. Starcode on 8 threads grows fastest in host memory and runs out of it on the full Jeong set.

### Scalability

The slope b of log t against log m, where m is the number of reads, describes how time grows with data size; b = 1 means linear growth and b = 2 quadratic growth. For StarcodeV, filtered-path points are excluded because the switch changes the algorithm.

| Program | Microsoft | Jeong OP2 R1 | E2E HAC | E2E fast |
|---|---|---|---|---|
| Starcode 1 thread | 2.11 | 1.04 | 1.91 | 1.90 |
| Starcode 8 threads | 1.95 | 1.36 | 1.91 | 1.89 |
| Starcode GPU multi-trie | 0.15 | 0.52 | 1.17 | 1.15 |
| StarcodeV pthread 1 thread | 1.31 | 0.57 | 1.81 | 1.91 |
| StarcodeV pthread 8 threads | 1.25 | 0.57 | 1.79 | 1.91 |
| StarcodeV GPU | 0.33 | 0.70 | 0.90 | 1.40 |

The GPU programs have the smallest slopes in every condition. The very low values on Microsoft (0.15 and 0.33) do not indicate sublinear growth; at those sizes the fixed cost of CUDA initialisation and the resolution of the Nsight timer dominate, so they should not be extrapolated to larger data. The slope of 1.40 for StarcodeV GPU on E2E fast reflects the quadratic S4 full scan.

### Summary

StarcodeV is the better choice when the reads are noisy enough that copies of the same oligo often lie beyond distance 8, as on Microsoft and E2E HAC. When speed matters more than recovering such reads, Starcode GPU multi-trie returns Starcode's own partition and was faster than StarcodeV GPU in three of the four conditions (1.23 s on Microsoft, 13.50 s on Jeong and 137.84 s on E2E fast).

## Known limitations

- The default values `tau_cons` = 20 and `tau_abs` = 16 were chosen on the Microsoft data, so the Microsoft quality results are in-sample. E2E quality is sensitive to `tau_abs`.
- Anchor hashing is not lossless. Buckets with more than 4,096 entries are skipped, which dropped 10.36% of the keys on the full Jeong set, and 5 relations out of 29,693 components on the Jeong 2% subset differ from Starcode's partition.
- The filtered path (above `--exact-max` cores) can produce mixed clusters. `--auto-tau` can as well: on the Microsoft 12.5% subset it chose C = 46 and produced 104 mixed clusters.
- The Jeong labels come from 20-mer voting, and the E2E labels come from the dataset authors' assignment to the nearest designed oligo. Neither has been checked independently in the way the Microsoft labels have, so their quality figures are best read as relative comparisons.
- All measurements come from one machine with one GPU and one run per configuration.
- The GPU build accepts reads and consensus sequences of up to 512 bases (`SV_MAXW` in `sv_gpu.cuh`).

## References

- Zorita, E., Cuscó, P. and Filion, G. J. (2015). Starcode: sequence clustering based on all-pairs search. *Bioinformatics* 31(12):1913–1919. [doi:10.1093/bioinformatics/btv053](https://doi.org/10.1093/bioinformatics/btv053)
- Srinivasavaradhan, S. R., Gopi, S., Pfister, H. D. and Yekhanin, S. (2021). Trellis BMA: coded trace reconstruction on IDS channels for DNA storage. *2021 IEEE International Symposium on Information Theory (ISIT)*, 2453–2458. [doi:10.1109/ISIT45174.2021.9517821](https://doi.org/10.1109/ISIT45174.2021.9517821)
- Jeong, J., Park, S.-J., Kim, J.-W., No, J.-S., Jeon, H. H., Lee, J. W., No, A., Kim, S. and Park, H. (2021). Cooperative sequence clustering and decoding for DNA storage system with fountain codes. *Bioinformatics* 37(19):3136–3143. [doi:10.1093/bioinformatics/btab246](https://doi.org/10.1093/bioinformatics/btab246)
- Sokolovskii, R. and Welter, L. (2024). Experimental data for "An end-to-end coding scheme for DNA-based data storage with nanopore-sequenced reads". Zenodo. [doi:10.5281/zenodo.10943282](https://doi.org/10.5281/zenodo.10943282)
- Welter, L., Sokolovskii, R., Heinis, T., Wachter-Zeh, A., Rosnes, E. and Graell i Amat, A. (2026). An end-to-end coding scheme for DNA-based data storage with nanopore-sequenced reads. *IEEE Journal on Selected Areas in Information Theory* 7:17–32. [doi:10.1109/JSAIT.2026.3655592](https://doi.org/10.1109/JSAIT.2026.3655592)
- Bellare, M. and Micciancio, D. (1997). A new paradigm for collision-free hashing: incrementality at reduced cost. *Advances in Cryptology – EUROCRYPT '97*, LNCS 1233, 163–192. [doi:10.1007/3-540-69053-0_13](https://doi.org/10.1007/3-540-69053-0_13)
- Sankar, S. et al. (2022). Comparative analysis of clustering methodologies in DNA storage. *2022 26th International Computer Science and Engineering Conference (ICSEC)*, 269–274. [doi:10.1109/ICSEC56337.2022.10049327](https://doi.org/10.1109/ICSEC56337.2022.10049327)

## Acknowledgement

StarcodeV takes its command-line interface, its output format and much of its program structure from Starcode by Eduard Zorita, Pol Cuscó and Guillaume J. Filion. The two GPU ports in `scgpu_mt` and `scgpu` follow the search code of Starcode v1.4 closely.
