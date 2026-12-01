# fragmentation_analysis.py
# Part 1: maps every read in the Starcode output back to its oligo.
import collections
import itertools
from rapidfuzz.distance import Levenshtein

# Step 1. Reference labels: read number (line i of Clusters.in) -> oligo
oligo_of_read = {}
sequence_of_read = {}
oligo = -1
read_number = 0
for line in open('Clusters.txt'):
    line = line.strip()
    if line.startswith('='):            # a separator line opens a block
        oligo += 1
    elif line:
        read_number += 1
        oligo_of_read[read_number] = oligo
        sequence_of_read[read_number] = line

# Step 2. Starcode output: 1 line = 1 cluster, column 4 = member seq-ids
clusters_of_oligo = collections.defaultdict(set)
for cluster_index, line in enumerate(open('sc_ms_d8.txt')):
    member_ids = line.rstrip('\n').split('\t')[3].split(',')
    for member_id in member_ids:
        owner = oligo_of_read[int(member_id)]
        clusters_of_oligo[owner].add(cluster_index)

# Step 3. Full edit distance (thesis Equation 2.2) between all reads
# of one oligo, without a band and without a limit on the distance.
def pairwise_distances(oligo):
    reads = [number for number, owner in oligo_of_read.items()
             if owner == oligo]
    return [(a, b, Levenshtein.distance(sequence_of_read[a],
                                        sequence_of_read[b]))
            for a, b in itertools.combinations(reads, 2)]

# fragmentation_analysis.py
# Part 2: counts the oligos whose reads all fall into 1 cluster.
cluster_count = {oligo: len(clusters)
                 for oligo, clusters in clusters_of_oligo.items()}
intact_oligos = [oligo for oligo, count in cluster_count.items()
                 if count == 1]
print('clusters in output   :', sum(1 for _ in open('sc_ms_d8.txt')))
print('reference oligos     :', len(cluster_count))
print('oligos in 1 cluster  :', len(intact_oligos))
pairs = pairwise_distances(4007)
close_pairs = [(a, b, d) for a, b, d in pairs if d <= 8]
print('oligo 4007           :', cluster_count[4007], 'clusters,',
      len(pairs), 'pairs,', len(close_pairs), 'at distance <= 8')
for a, b, d in close_pairs:
    print('    ', a, b, d)
