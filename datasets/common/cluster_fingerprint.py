#!/usr/bin/env python3
# cluster_fingerprint.py
# Partition fingerprint of the thesis (Equation 3.3), used to check that two
# Starcode-family outputs describe the same partition even when the line
# order and the chosen centroids differ.
#
#   python3 cluster_fingerprint.py CLUSTERS [CLUSTERS ...]
#
# CLUSTERS is the output of a program run with --print-clusters (with or
# without --seq-id), optionally gzip-compressed: the second column is the
# read count of the cluster and the third column lists its member
# sequences. For every cluster p the member sequences are sorted, joined
# with commas and hashed with md5; the first 8 bytes of the digest, read as
# a little-endian unsigned integer, give h(p). The fingerprint is
#
#   FP = (sum of h(p) over all clusters) mod 2^64
#
# The sum ignores the order of the clusters, and the centroid does not take
# part. Two outputs are reported as equivalent when the fingerprint and the
# three counts printed next to it (clusters, member sequences, reads) all
# agree.
import gzip
import hashlib
import sys

MODULUS = 1 << 64


def open_text(path):
    if path.endswith('.gz'):
        return gzip.open(path, 'rt')
    return open(path)


def fingerprint(path):
    total = 0
    cluster_count = 0
    sequence_count = 0
    read_count = 0
    with open_text(path) as clusters_file:
        for line in clusters_file:
            columns = line.rstrip('\n').split('\t')
            members = sorted(columns[2].split(','))
            digest = hashlib.md5(','.join(members).encode()).digest()
            total = (total + int.from_bytes(digest[:8], 'little')) % MODULUS
            cluster_count += 1
            sequence_count += len(members)
            read_count += int(columns[1])
    return cluster_count, sequence_count, read_count, '%016x' % total


def main():
    if len(sys.argv) < 2:
        sys.exit('usage: cluster_fingerprint.py CLUSTERS [CLUSTERS ...]')
    print('file\tclusters\tsequences\treads\tfingerprint')
    for path in sys.argv[1:]:
        print('%s\t%d\t%d\t%d\t%s' % ((path,) + fingerprint(path)))


if __name__ == '__main__':
    main()
