#!/usr/bin/env python3
# evaluate_quality.py
# Quality metrics of the thesis (Section 3.8.4) for one clustering output.
#
#   python3 evaluate_quality.py LABELS CLUSTERS [READS]
#
# LABELS has one line per input read, in the order of the input file, with
# the oligo (or E2E unit) of that read; -1 marks a read without a label,
# which the metrics ignore. CLUSTERS is the output of a program run with
# --print-clusters --seq-id: one cluster per line, and the last column
# holds the 1-based input line numbers of its members. Programs without
# --seq-id (the two Starcode GPU ports) write the member sequences in the
# third column instead; pass the input file as READS, and every input line
# is then assigned to the cluster that lists its sequence. All files may be
# gzip-compressed.
#
# Definitions, for an oligo C with |C| labelled reads:
#   pure cluster   a cluster whose labelled reads all carry the same label
#   mixed cluster  a cluster whose labelled reads carry two or more labels
#   A_gamma        share of oligos C for which some pure cluster holds more
#                  than gamma * |C| reads of C (gamma = 0.5 and 0.9);
#                  A_1.0 requires a pure cluster that holds every read of C
#   singletons     clusters with exactly one read
#   purity         share of labelled reads that carry the majority label of
#                  their cluster
# The result is printed as tab-separated name and value lines.
import collections
import gzip
import sys


def open_text(path):
    if path.endswith('.gz'):
        return gzip.open(path, 'rt')
    return open(path)


def read_labels(path):
    with open_text(path) as labels_file:
        return [int(line) for line in labels_file if line.strip()]


def read_clusters(path):
    clusters = []
    with open_text(path) as clusters_file:
        for line in clusters_file:
            member_ids = line.rstrip('\n').split('\t')[-1].split(',')
            clusters.append([int(member_id) - 1 for member_id in member_ids])
    return clusters


def read_clusters_by_sequence(path, reads_path):
    cluster_of_sequence = {}
    cluster_count = 0
    with open_text(path) as clusters_file:
        for line in clusters_file:
            for sequence in line.rstrip('\n').split('\t')[2].split(','):
                cluster_of_sequence[sequence] = cluster_count
            cluster_count += 1
    clusters = [[] for _ in range(cluster_count)]
    with open_text(reads_path) as reads_file:
        for read_index, line in enumerate(reads_file):
            sequence = line.rstrip('\n').split('\t')[0]
            clusters[cluster_of_sequence[sequence]].append(read_index)
    return clusters


def evaluate(labels, clusters):
    read_count = sum(len(cluster) for cluster in clusters)
    if read_count != len(labels):
        sys.exit('the clusters hold %d reads but LABELS has %d lines'
                 % (read_count, len(labels)))
    oligo_size = collections.Counter(label for label in labels if label >= 0)
    best_pure_count = collections.defaultdict(int)
    majority_reads = 0
    labelled_reads = 0
    mixed_clusters = 0
    singletons = 0
    for cluster in clusters:
        if len(cluster) == 1:
            singletons += 1
        cluster_labels = [labels[read] for read in cluster if labels[read] >= 0]
        if not cluster_labels:
            continue
        label_counts = collections.Counter(cluster_labels)
        majority_label, majority_count = label_counts.most_common(1)[0]
        majority_reads += majority_count
        labelled_reads += len(cluster_labels)
        if len(label_counts) == 1:
            best_pure_count[majority_label] = max(
                best_pure_count[majority_label], majority_count)
        else:
            mixed_clusters += 1

    result = collections.OrderedDict()
    result['reads'] = len(labels)
    result['labelled_reads'] = labelled_reads
    result['oligos'] = len(oligo_size)
    result['clusters'] = len(clusters)
    result['singletons'] = singletons
    result['mixed_clusters'] = mixed_clusters
    result['purity'] = '%.6f' % (majority_reads / labelled_reads)
    for gamma in (0.5, 0.9, 1.0):
        if gamma < 1.0:
            recovered = sum(1 for oligo, size in oligo_size.items()
                            if best_pure_count[oligo] > gamma * size)
        else:
            recovered = sum(1 for oligo, size in oligo_size.items()
                            if best_pure_count[oligo] == size)
        result['A%.1f_oligos' % gamma] = recovered
        result['A%.1f' % gamma] = '%.6f' % (recovered / len(oligo_size))
    return result


def main():
    if len(sys.argv) not in (3, 4):
        sys.exit('usage: evaluate_quality.py LABELS CLUSTERS [READS]')
    if len(sys.argv) == 4:
        clusters = read_clusters_by_sequence(sys.argv[2], sys.argv[3])
    else:
        clusters = read_clusters(sys.argv[2])
    result = evaluate(read_labels(sys.argv[1]), clusters)
    for name, value in result.items():
        print('%s\t%s' % (name, value))


if __name__ == '__main__':
    main()
