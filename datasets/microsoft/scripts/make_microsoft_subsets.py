#!/usr/bin/env python3
# make_microsoft_subsets.py
# Builds the five Microsoft subsets used in the thesis (12.5%, 25%, 50%,
# 75% and 100% of the oligo blocks) from Clusters.txt of the Microsoft
# clustered nanopore reads dataset.
#
#   python3 make_microsoft_subsets.py Clusters.txt OUTPUT_FOLDER
#
# Clusters.txt lists 10,000 blocks; a line of '=' opens each block and the
# reads of that block follow, one per line. The block order is shuffled
# once with random.Random(2026), and a subset of p% takes the first
# p% of the shuffled blocks (empty blocks included). Smaller subsets are
# therefore contained in larger ones, and every selected oligo brings all
# of its reads.
#
# For every subset the script writes
#   ms_SIZE.in       one read per line, the input of every program
#   ms_SIZE.labels   one line per read: the block (oligo) index, 0 to 9999
# Reads keep the order of Clusters.txt, so ms_1000.in is Clusters.txt
# without the separator lines and the line numbers printed by --seq-id
# match the read numbers used in the thesis.
import hashlib
import os
import random
import sys

SUBSET_SIZES = {'0125': 0.125, '0250': 0.25, '0500': 0.5, '0750': 0.75,
                '1000': 1.0}
RANDOM_SEED = 2026
SOURCE_MD5 = 'ea785824105cd4eb7aa2d838fd6d39eb'


def read_blocks(path):
    blocks = []
    current_block = None
    for line in open(path):
        line = line.strip()
        if line.startswith('='):
            if current_block is not None:
                blocks.append(current_block)
            current_block = []
        elif line:
            current_block.append(line)
    if current_block is not None:
        blocks.append(current_block)
    return blocks


def main():
    if len(sys.argv) != 3:
        sys.exit('usage: make_microsoft_subsets.py Clusters.txt OUTPUT_FOLDER')
    source_path, output_folder = sys.argv[1], sys.argv[2]
    source_md5 = hashlib.md5(open(source_path, 'rb').read()).hexdigest()
    if source_md5 != SOURCE_MD5:
        print('warning: Clusters.txt has md5 %s, expected %s'
              % (source_md5, SOURCE_MD5), file=sys.stderr)
    blocks = read_blocks(source_path)
    shuffled_blocks = list(range(len(blocks)))
    random.Random(RANDOM_SEED).shuffle(shuffled_blocks)
    os.makedirs(output_folder, exist_ok=True)

    print('subset\tblocks\toligos_with_reads\treads\tunique_sequences\tmd5_in')
    for size, fraction in SUBSET_SIZES.items():
        block_count = round(fraction * len(blocks))
        selected = sorted(shuffled_blocks[:block_count])
        reads_path = os.path.join(output_folder, 'ms_%s.in' % size)
        labels_path = os.path.join(output_folder, 'ms_%s.labels' % size)
        unique_sequences = set()
        read_count = 0
        with open(reads_path, 'w') as reads_file, \
                open(labels_path, 'w') as labels_file:
            for block in selected:
                for read in blocks[block]:
                    reads_file.write(read + '\n')
                    labels_file.write('%d\n' % block)
                    unique_sequences.add(read)
                    read_count += 1
        oligos_with_reads = sum(1 for block in selected if blocks[block])
        reads_md5 = hashlib.md5(open(reads_path, 'rb').read()).hexdigest()
        print('%s\t%d\t%d\t%d\t%d\t%s' % (size, block_count, oligos_with_reads,
                                          read_count, len(unique_sequences),
                                          reads_md5))


if __name__ == '__main__':
    main()
