# Helper scripts

This folder holds the two analysis scripts of the preliminary study in Section 3.2.1 of the thesis. Before StarcodeV existed, the study had to answer a simple question: why does Starcode, run with its largest distance of 8, split the oligos of the Microsoft nanopore set into so many clusters? The first script counts the fragmentation in the Starcode output and traces it back to individual oligos. The second measures the edit distance between reads of the same oligo and between reads of different oligos, which shows that most copies of one oligo lie beyond distance 8 while copies of different oligos stay far apart. That gap is the room StarcodeV uses.

Neither script belongs to a clustering program, and neither is needed to build or test one.

| File | Thesis | Purpose |
|---|---|---|
| `fragmentation_analysis.py` | Code Listings 3.2, 3.4 and 3.5 | maps every read in the Starcode output to its oligo, counts the oligos kept in one cluster and lists the close read pairs of oligo 4007 |
| `distance_distribution.py` | Code Listings 3.6 and 3.7, Figure 3.2(b) | samples read pairs within and between oligo blocks and reports the distribution of their edit distances |
| `example_output/` | | the output of both scripts on the full Microsoft set |

## Requirements

Python 3 with [RapidFuzz](https://github.com/rapidfuzz/RapidFuzz) for the edit distance and NumPy for the summary statistics:

```sh
python3 -m pip install rapidfuzz numpy
```

Both scripts compute the full Levenshtein distance (Equation 2.2 of the thesis), without a band and without an upper limit, so a distance above 8 is reported exactly instead of being cut off.

## Inputs

Both scripts read their inputs from the working directory.

`Clusters.txt` is the original file of the [Microsoft clustered nanopore reads dataset](https://github.com/microsoft/clustered-nanopore-reads-dataset); `sh ../datasets/microsoft/scripts/download_microsoft.sh` downloads it to `../datasets/microsoft/raw/Clusters.txt`, from where it can be copied or linked into this folder. A line of `=` characters opens each of the 10,000 oligo blocks, and the reads of that block follow, one per line. The scripts number the reads 1 to 269,709 in file order, which is also the line order of `datasets/microsoft/ms_1000.in.gz`.

`sc_ms_d8.txt`, needed only by `fragmentation_analysis.py`, is the output of Starcode v1.4 on the full Microsoft set (Code Listing 3.1 of the thesis):

```sh
gzip -dc ../datasets/microsoft/ms_1000.in.gz > Clusters.in      # 269,709 reads
starcode -d 8 -c -t 1 --print-clusters --seq-id -i Clusters.in -o sc_ms_d8.txt
```

`Clusters.in` is identical to the file of Code Listing 3.1, which removes the separator lines and the carriage returns from `Clusters.txt`. With `-c` Starcode returns the connected components of the distance-8 graph, and `--seq-id` adds a fourth column with the input line numbers of the members of each cluster. The output has one line per cluster, 74,435 lines in all. More threads (`-t 8`) give the same clusters in less time.

## fragmentation_analysis.py

```sh
python3 fragmentation_analysis.py
```

The script works in three steps. It first reads `Clusters.txt` and records, for every read number, the oligo block it belongs to and its sequence. It then reads the fourth column of `sc_ms_d8.txt` and collects, for every oligo, the set of clusters that hold at least one of its reads. Finally it counts the clusters per oligo, selects the oligos whose reads all fall into a single cluster, and computes the exact distance between all pairs of reads of oligo 4007, the example used throughout Chapter III.

Output on the full set (`example_output/output_fragmentation_analysis.txt`):

```
clusters in output   : 74435
reference oligos     : 9984
oligos in 1 cluster  : 129
oligo 4007           : 9 clusters, 91 pairs, 7 at distance <= 8
     109026 109027 4
     109026 109030 8
     109026 109031 8
     109026 109035 8
     109027 109030 8
     109027 109035 8
     109029 109036 5
```

Starcode keeps only 129 of the 9,984 oligos in one cluster. Oligo 4007 has 14 reads and therefore 91 read pairs, but only the 7 pairs listed lie within distance 8 (columns: the two read numbers and their distance), so the distance-8 graph breaks this oligo into 9 clusters.

## distance_distribution.py

```sh
python3 distance_distribution.py
```

Identical reads inside a block count once, so every pair compares two different sequences. The script draws 400,000 pairs within blocks (a random block, then two of its sequences) and 400,000 pairs between blocks (two random blocks, then one sequence from each). The pseudo-random generator `random.Random(12345)` starts from a fixed seed, so every run draws exactly the same pairs and reproduces Figure 3.2(b) of the thesis. The value 12345 has no special meaning: with the seeds 1, 2, 3 and 2026 the share of pairs within distance 8 stays at 24.3% and the median at 11, and the smallest distance between blocks lies between 25 and 29. Besides the two summary lines, the script writes every sampled distance to `distance_within_block.txt` and `distance_between_blocks.txt` (400,000 lines each), which are the data of the histogram.

Output on the full set (`example_output/output_distance_distribution.txt`):

```
within block  : median 11, max 33, <= 8: 24.3%, <= 16: 87.5%
between blocks: min 26, median 61
```

Only 24.3% of the pairs from one oligo lie within Starcode's limit of 8, while 87.5% lie within 16. The closest sampled pair from two different oligos is 26 apart. A threshold between 16 and about 25 would therefore join most copies of an oligo without joining two oligos, provided that the errors of single reads are first reduced; StarcodeV does this by comparing consensus sequences instead of reads.

## Notes

The example output of `distance_distribution.py` was produced again with the files of this repository and matches the thesis line for line. The example output of `fragmentation_analysis.py` comes from the Starcode v1.4 run of the thesis (8 threads). The same numbers follow from the Starcode GPU multi-trie output stored in `scgpu_mt/results/microsoft`, which has the partition fingerprint of Starcode on the full set (`2fc1e7b8933c39cb`): 129 oligos with all reads in one cluster (A_1.0 = 1.29% in Table 4.5) and 9 clusters for oligo 4007.
