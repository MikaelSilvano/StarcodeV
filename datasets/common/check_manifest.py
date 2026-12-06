#!/usr/bin/env python3
# check_manifest.py
# Compares the subsets in a dataset folder with the MANIFEST.txt of that
# folder, so that a rebuilt dataset can be checked against the subsets of
# the thesis.
#
#   python3 check_manifest.py MANIFEST.txt [FOLDER]
#
# FOLDER defaults to the folder of MANIFEST.txt. For every row the script
# counts the lines of FOLDER/<file> (or FOLDER/<file>.gz) and compares them
# with the column 'reads'; when the manifest has a column 'md5_in', it
# also compares the md5 of the uncompressed file. It prints one line per
# file and exits with status 1 when any file is missing or differs.
import csv
import gzip
import hashlib
import os
import sys


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit('usage: check_manifest.py MANIFEST.txt [FOLDER]')
    manifest_path = sys.argv[1]
    folder = sys.argv[2] if len(sys.argv) == 3 else os.path.dirname(manifest_path)
    failures = 0
    with open(manifest_path) as manifest_file:
        for row in csv.DictReader(manifest_file, delimiter='\t'):
            path = os.path.join(folder, row['file'])
            if not os.path.exists(path) and os.path.exists(path + '.gz'):
                path += '.gz'
            if not os.path.exists(path):
                print('MISSING  %s' % row['file'])
                failures += 1
                continue
            opener = gzip.open if path.endswith('.gz') else open
            digest = hashlib.md5()
            line_count = 0
            with opener(path, 'rb') as data_file:
                for line in data_file:
                    digest.update(line)
                    line_count += 1
            problems = []
            if line_count != int(row['reads']):
                problems.append('%d reads, expected %s' % (line_count, row['reads']))
            if row.get('md5_in') and digest.hexdigest() != row['md5_in']:
                problems.append('md5 %s, expected %s' % (digest.hexdigest(), row['md5_in']))
            if problems:
                print('DIFFERS  %s: %s' % (row['file'], '; '.join(problems)))
                failures += 1
            else:
                print('OK       %s (%d reads)' % (row['file'], line_count))
    sys.exit(1 if failures else 0)


if __name__ == '__main__':
    main()
