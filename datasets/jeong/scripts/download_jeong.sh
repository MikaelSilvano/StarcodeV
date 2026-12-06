#!/bin/sh
# download_jeong.sh
# Downloads read 1 of the OP2 pool of Jeong et al. (2021), builds the eight
# subsets of the thesis with their labels and checks them against
# jeong/MANIFEST.txt.
#
#   sh datasets/jeong/scripts/download_jeong.sh [FOLDER]
#
# FOLDER defaults to datasets/jeong; choose a folder on a large disk, since
# the unpacked FASTQ file and the subsets take roughly 15 GB together.
# The FASTQ file is stored at github.com/jhjeong0702/dna-storage as a split
# zip archive (79 parts plus the .zip), which git clone does not
# reassemble. The script downloads every part to FOLDER/raw, repairs the
# archive with zip -FF, unpacks it and calls prepare_jeong.py, which writes
# FOLDER/jeong_SIZE.in and FOLDER/jeong_SIZE.labels.
# Requirements: curl, zip, unzip and python3. prepare_jeong.py keeps all
# reads in memory, so plan for roughly 8 GB of RAM.
set -eu
SCRIPTS=$(cd "$(dirname "$0")" && pwd)
FOLDER=${1:-$SCRIPTS/..}
SOURCE=https://raw.githubusercontent.com/jhjeong0702/dna-storage/master
NAME=OP2-2CIF_S1_L001_R1_001
PARTS=79
mkdir -p "$FOLDER/raw"
cd "$FOLDER/raw"

[ -s Encoded_oligo_16050_18000.txt ] || \
  curl -fL --retry 5 --retry-delay 3 -O "$SOURCE/original_files/Encoded_oligo_16050_18000.txt"
for i in $(seq -w 1 "$PARTS"); do
  [ -s "$NAME.z$i" ] || curl -fL --retry 5 --retry-delay 3 \
    -o "$NAME.z$i" "$SOURCE/fastq_files/$NAME.z$i"
done
[ -s "$NAME.zip" ] || curl -fL --retry 5 --retry-delay 3 \
  -o "$NAME.zip" "$SOURCE/fastq_files/$NAME.zip"
if [ ! -s "$NAME.fastq" ]; then
  zip -FF "$NAME.zip" --out repaired.zip > /dev/null
  unzip -p repaired.zip > "$NAME.fastq"
fi
echo "$NAME.fastq: $(( $(wc -l < "$NAME.fastq") / 4 )) reads (thesis: 21293659)"

cd "$FOLDER"
python3 "$SCRIPTS/prepare_jeong.py" "raw/$NAME.fastq" \
  raw/Encoded_oligo_16050_18000.txt "$FOLDER"
python3 "$SCRIPTS/../../common/check_manifest.py" "$SCRIPTS/../MANIFEST.txt" "$FOLDER"
