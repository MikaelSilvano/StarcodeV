# distance_distribution.py
# Edit distance between reads of the same block and of different
# blocks in the Microsoft dataset (thesis Figure 3.2b).
import random
import numpy as np
from rapidfuzz.distance import Levenshtein

blocks = []
current_block = None
for line in open('Clusters.txt'):
    line = line.strip()
    if line.startswith('='):
        if current_block:
            blocks.append(current_block)
        current_block = []
    elif line:
        current_block.append(line)
if current_block:
    blocks.append(current_block)
# identical reads inside a block are counted once
unique_blocks = [list(dict.fromkeys(block)) for block in blocks]

# fixed seed: every run draws exactly the same pairs
random_generator = random.Random(12345)
PAIRS_PER_GROUP = 400_000

# within a block: 2 different sequences from 1 randomly chosen block
within_block = []
while len(within_block) < PAIRS_PER_GROUP:
    block = random_generator.choice(unique_blocks)
    if len(block) < 2:
        continue
    a, b = random_generator.sample(block, 2)
    within_block.append(Levenshtein.distance(a, b))

# between blocks: 1 sequence from each of 2 randomly chosen blocks
between_blocks = []
for _ in range(PAIRS_PER_GROUP):
    block_a, block_b = random_generator.sample(unique_blocks, 2)
    distance = Levenshtein.distance(random_generator.choice(block_a),
                                    random_generator.choice(block_b))
    between_blocks.append(distance)

within_block = np.array(within_block)
between_blocks = np.array(between_blocks)
print('within block  : median %d, max %d, <= 8: %.1f%%, <= 16: %.1f%%'
      % (np.median(within_block), within_block.max(),
         100 * (within_block <= 8).mean(),
         100 * (within_block <= 16).mean()))
print('between blocks: min %d, median %d'
      % (between_blocks.min(), np.median(between_blocks)))
np.savetxt('distance_within_block.txt', within_block, fmt='%d')
np.savetxt('distance_between_blocks.txt', between_blocks, fmt='%d')
