#!/usr/bin/env python3
# prepare_jeong.py
# Builds the Jeong OP2 R1 inputs used in the thesis: the full read set, a
# label for every read and seven nested random subsets.
#
#   python3 prepare_jeong.py OP2-2CIF_S1_L001_R1_001.fastq \
#           Encoded_oligo_16050_18000.txt OUTPUT_FOLDER
#
# download_jeong.sh fetches both files and then calls this script. It writes
#   jeong_SIZE.in, jeong_SIZE.labels         SIZE = 0005 0010 0020 0063
#                                            0125 0250 0500 (per mille)
#                                            and 1000 (all 21,293,659 reads)
#
# Labels. The FASTQ files carry no origin, so every read is assigned by
# 20-mer voting against the 18,000 reference payloads (bases 26 to 177 of
# each designed oligo). A 20-mer that occurs in two payloads is not used.
# The read is cut into 20-mers at a step of 12 bases; the payload with the
# most votes wins if it has at least 2 votes, otherwise the label is -1
# and evaluate_quality.py ignores the read. In the thesis 90.7% of the
# reads received a label.
#
# Subsets. The read indices 0 .. n-1 are shuffled once with
# random.Random(2026); a subset of p per mille takes the first
# round(p/1000 * n) indices and keeps them in input order, so every subset
# is contained in the next larger one.
import collections
import os
import random
import sys

SUBSET_SIZES = {'0005': 0.005, '0010': 0.01, '0020': 0.02, '0063': 0.0625,
                '0125': 0.125, '0250': 0.25, '0500': 0.5}
RANDOM_SEED = 2026
KMER_LENGTH = 20
KMER_STEP = 12
MINIMUM_VOTES = 2


def read_payloads(path):
    oligos = []
    for line in open(path):
        fields = line.split()
        if fields:
            oligos.append(fields[0])
    oligos = [oligo for oligo in oligos
              if set(oligo) <= set('ACGT') and len(oligo) >= 178]
    return [oligo[26:178] for oligo in oligos]


def build_kmer_index(payloads):
    owner_of_kmer = {}
    for payload_index, payload in enumerate(payloads):
        for start in range(len(payload) - KMER_LENGTH + 1):
            kmer = payload[start:start + KMER_LENGTH]
            if kmer in owner_of_kmer and owner_of_kmer[kmer] != payload_index:
                owner_of_kmer[kmer] = -1
            else:
                owner_of_kmer[kmer] = payload_index
    return owner_of_kmer


def label_read(sequence, owner_of_kmer):
    votes = collections.Counter()
    for start in range(0, max(1, len(sequence) - KMER_LENGTH + 1), KMER_STEP):
        owner = owner_of_kmer.get(sequence[start:start + KMER_LENGTH], -1)
        if owner >= 0:
            votes[owner] += 1
    if not votes:
        return -1
    best_owner, best_votes = votes.most_common(1)[0]
    return best_owner if best_votes >= MINIMUM_VOTES else -1


def main():
    if len(sys.argv) != 4:
        sys.exit('usage: prepare_jeong.py READS.fastq OLIGOS.txt OUTPUT_FOLDER')
    fastq_path, oligo_path, output_folder = sys.argv[1:]
    os.makedirs(output_folder, exist_ok=True)

    reads = []
    with open(fastq_path) as fastq_file:
        for line_number, line in enumerate(fastq_file):
            if line_number % 4 == 1:
                reads.append(line.strip())
    print('reads', len(reads), flush=True)

    payloads = read_payloads(oligo_path)
    owner_of_kmer = build_kmer_index(payloads)
    label_of_sequence = {}
    labels = []
    for sequence in reads:
        label = label_of_sequence.get(sequence)
        if label is None:
            label = label_read(sequence, owner_of_kmer)
            label_of_sequence[sequence] = label
        labels.append(label)
    labelled = sum(1 for label in labels if label >= 0)
    print('payloads', len(payloads), 'unique sequences', len(label_of_sequence),
          'labelled reads', labelled, flush=True)

    def write_subset(name, indices):
        with open(os.path.join(output_folder, 'jeong_%s.in' % name), 'w') as f:
            f.writelines(reads[i] + '\n' for i in indices)
        with open(os.path.join(output_folder, 'jeong_%s.labels' % name), 'w') as f:
            f.writelines('%d\n' % labels[i] for i in indices)
        print('subset', name, len(indices), flush=True)

    write_subset('1000', range(len(reads)))
    order = list(range(len(reads)))
    random.Random(RANDOM_SEED).shuffle(order)
    for name, fraction in SUBSET_SIZES.items():
        write_subset(name, sorted(order[:int(round(fraction * len(reads)))]))


if __name__ == '__main__':
    main()
