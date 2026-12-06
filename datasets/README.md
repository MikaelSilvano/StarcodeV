# Datasets

This folder holds the inputs of every experiment in the thesis. Each real dataset has its own folder, and inside it a `scripts` folder with one script to run: `download_<dataset>.sh` downloads the original files, checks them, builds the subsets of the thesis and compares them with the manifest of that dataset. The four program folders then read the subsets from here with their `scripts/run_subsets.sh`, so all programs work on the same files.

```sh
sh microsoft/scripts/download_microsoft.sh   # optional: the subsets are already stored in microsoft/
sh jeong/scripts/download_jeong.sh           # writes jeong/, roughly 15 GB
sh e2e/scripts/download_e2e.sh               # writes e2e/, several GB
```

```
datasets/
├── synthetic/      15 test inputs of the equivalence tests
├── microsoft/      ms_<size>.in.gz, ms_<size>.labels.gz, MANIFEST.txt
│   └── scripts/    download_microsoft.sh, make_microsoft_subsets.py
├── jeong/          MANIFEST.txt; the subsets are written here
│   └── scripts/    download_jeong.sh, prepare_jeong.py
├── e2e/            MANIFEST.txt; the subsets are written here
│   └── scripts/    download_e2e.sh, prepare_e2e.py, trim_primers.c
└── common/         tools shared by all datasets and called by the other scripts
```

| Folder | Contents | Size in the repository |
|---|---|---|
| [`synthetic`](synthetic) | 15 small synthetic inputs used by the tests of `starcodev-pt` and `starcodev-gpu` | 5.4 MB |
| [`microsoft`](microsoft) | the five Microsoft subsets of the thesis, with a label for every read | 7.7 MB (gzip) |
| [`jeong`](jeong) | manifest of the eight Jeong OP2 R1 subsets; `download_jeong.sh` writes the subsets here | manifest only |
| [`e2e`](e2e) | manifest of the E2E HAC and fast subsets; `download_e2e.sh` writes the subsets here | manifest only |
| [`common`](common) | quality metrics, partition fingerprint, manifest check and the functions used by `run_subsets.sh` | |

The Jeong and E2E subsets take several GB, more than GitHub accepts in a repository, and both datasets belong to other authors, so they are not copied here; `.gitignore` keeps the rebuilt files out of commits. Every download script ends with `check_manifest.py`, which prints `OK` for each subset whose read count (and, for Microsoft, md5) matches the subsets of the thesis.

Each download script takes an optional target folder. For the large datasets a scratch disk may be the better place (`sh jeong/scripts/download_jeong.sh /scratch/jeong`); the run scripts then find the subsets through `DATASETS_DIR=/scratch`.

## Input format

Every input file holds one read per line, in the format that Starcode reads. A label file accompanies each real-data input (`ms_<size>.labels`, `jeong_<size>.labels` or `e2e_<condition>_<size>.labels`, plain or gzip-compressed): one line per read, in the same order, giving the oligo (or E2E unit) that the read came from; `-1` marks a read without a label. The programs never read the labels. Only `common/evaluate_quality.py` uses them.

## Synthetic inputs

The 15 files in `synthetic` were generated from random oligos with substitution, insertion and deletion errors, each with its own fixed seed. D1 to D11 change one property at a time relative to the baseline D1 (500 oligos of 60 bases, 8 reads per oligo, 2% errors): the error rate (D2, D3), the mix of error types (D4, D5), the number of reads per oligo (D6 to D8), the oligo length (D9, D10) and the number of oligos (D11). The four `L*_p*` files combine an oligo length with an error rate; `L110_p06`, for instance, has oligos of 110 bases and 6% errors. The files carry no labels, because they serve only to check that every build prints the same output. They are small enough for `make test` and `make check` to finish in a few minutes on a laptop.

## Microsoft clustered nanopore reads

Source: [microsoft/clustered-nanopore-reads-dataset](https://github.com/microsoft/clustered-nanopore-reads-dataset) (MIT licence), described by Srinivasavaradhan et al. (2021). `Clusters.txt` holds 269,709 nanopore reads in 10,000 blocks, one block per designed oligo of 110 bases; 16 blocks are empty.

`microsoft/scripts/make_microsoft_subsets.py` shuffles the block indices once with `random.Random(2026)` and lets a subset of p% take the first p% of the shuffled blocks. A selected oligo brings all of its reads, so the coverage per oligo stays the same while the number of oligos grows, and every subset is contained in the next larger one. Reads keep the order of `Clusters.txt`; `ms_1000.in` is therefore `Clusters.txt` without its separator lines and carriage returns (the `Clusters.in` of Code Listing 3.1 in the thesis), and the read numbers printed with `--seq-id` are the ones used in the thesis (for example reads 109023 to 109036 for oligo 4007).

| File | Subset | Blocks | Oligos with reads | Reads | Unique sequences |
|---|---|---|---|---|---|
| `ms_0125.in.gz` | 12.5% | 1,250 | 1,245 | 34,967 | 34,659 |
| `ms_0250.in.gz` | 25% | 2,500 | 2,494 | 67,913 | 67,375 |
| `ms_0500.in.gz` | 50% | 5,000 | 4,990 | 134,115 | 133,040 |
| `ms_0750.in.gz` | 75% | 7,500 | 7,488 | 202,070 | 200,472 |
| `ms_1000.in.gz` | 100% | 10,000 | 9,984 | 269,709 | 267,558 |

The counts equal those of the subsets used on the evaluation server, and StarcodeV run on these files reproduces the md5 values of Table B.1 of the thesis. `MANIFEST.txt` adds the md5 of each uncompressed `.in` file. The run scripts read the `.gz` files directly. `download_microsoft.sh` rebuilds the five subsets from the source: it downloads `Clusters.txt` and `Centers.txt` to `microsoft/raw`, checks the md5 of `Clusters.txt` (`ea785824105cd4eb7aa2d838fd6d39eb`), runs `make_microsoft_subsets.py` and confirms that every rebuilt file has the md5 in the manifest. `microsoft/raw/Clusters.txt` is also the input of the scripts in [`Helper Script`](../Helper%20Script).

## Jeong et al. OP2 pool, read 1

Source: [jhjeong0702/dna-storage](https://github.com/jhjeong0702/dna-storage), Jeong et al. (2021). The pool holds 18,000 designed oligos of 152 bases, sequenced on an Illumina MiSeq; the thesis uses read 1 only (21,293,659 reads).

`download_jeong.sh` downloads the FASTQ file, which the authors store as a split zip archive of 79 parts, and the list of designed oligos to `jeong/raw`, repairs and unpacks the archive, and calls `prepare_jeong.py`, which writes `jeong/jeong_<size>.in` and `jeong/jeong_<size>.labels` for the sizes 0005 to 1000.

The FASTQ file carries no origin labels, so `prepare_jeong.py` assigns each read to the reference payload that shares the most 20-mers with it (at least 2 votes, 20-mers sampled every 12 bases, 20-mers shared by two payloads ignored). This labels 90.7% of the reads. The subsets are nested random samples of the reads: the read indices are shuffled once with `random.Random(2026)`, and a subset of p takes the first round(p · n) indices in input order. Because almost every oligo already appears in the 2% subset, larger subsets add coverage rather than oligos. [`jeong/MANIFEST.txt`](jeong/MANIFEST.txt) lists the expected reads, unique sequences and labelled reads of every subset.

## E2E nanopore reads

Source: Sokolovskii and Welter (2024), Zenodo record [10943282](https://doi.org/10.5281/zenodo.10943282) (CC BY 4.0), with the coding scheme of Welter et al. (2026). The archive contains the reads of 91,766 designed oligos of 150 bases (110 payload bases between two 20-base primers), basecalled twice with the Guppy HAC and fast models and split by a quality filter at Q = 8.

`download_e2e.sh` downloads the archive (138 MB) to `e2e/raw`, stops if its md5 differs from the one recorded when the thesis subsets were built (`f770288541b9afcc49675587e61509d4`), compiles the primer-trimming tool from `trim_primers.c` and calls `prepare_e2e.py`.

The unit of evaluation is one designed oligo on one strand, because the labels of the dataset include the orientation; each oligo therefore yields two units. `prepare_e2e.py` shuffles the units with `random.Random(2026)` and takes the first p of them with all of their reads. It writes the reads as published (`e2e_<condition>_<size>.in`), the same reads with the primers removed (`e2e_<condition>_<size>_trim.in`) and the labels (`e2e_<condition>_<size>.labels`) for the conditions `hac_q8`, `fast_q8`, `hac_qlow` and `fast_qlow`. The thesis evaluates the conditions `hac_q8` and `fast_q8` on the untrimmed reads; the trimmed reads and the Q < 8 conditions appear only in the supplementary results. [`e2e/MANIFEST.txt`](e2e/MANIFEST.txt) lists the expected units and reads of every subset.

## Shared tools

The `common` folder holds the tools that every dataset uses. The download scripts and the `run_subsets.sh` script of each program folder call them, but they can also be run by hand.

| File | Purpose |
|---|---|
| `evaluate_quality.py` | computes the quality metrics of the thesis (clusters, singletons, mixed clusters, A_0.5, A_0.9, A_1.0) for one output and one label file |
| `cluster_fingerprint.py` | computes the partition fingerprint of the thesis (Equation 3.3), which compares Starcode-family outputs whose line order differs |
| `check_manifest.py` | compares the subsets in a folder with its `MANIFEST.txt`; the last step of every download script |
| `subsets.sh` | shell functions that `run_subsets.sh` uses to find the subsets of a dataset |

Both evaluation scripts accept gzip-compressed files. `evaluate_quality.py` expects output written with `--print-clusters --seq-id`; for the two Starcode GPU ports, which have no `--seq-id`, pass the input file as a third argument and the reads are matched to clusters by their sequence. For example, on the StarcodeV output stored in this repository:

```sh
python3 common/evaluate_quality.py microsoft/ms_1000.labels.gz \
        ../starcodev-pt/results/microsoft/clusters_ms_1000.txt.gz
```

```
reads           269709
labelled_reads  269709
oligos          9984
clusters        11163
singletons      1383
mixed_clusters  0
purity          1.000000
A0.5_oligos     9792
A0.5            0.980769
A0.9_oligos     9747
A0.9            0.976262
A1.0_oligos     9491
A1.0            0.950621
```

These values are the StarcodeV row of Microsoft 100% in Table 4.5 of the thesis.
