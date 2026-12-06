#!/bin/sh
# download_e2e.sh
# Downloads the E2E nanopore reads of Sokolovskii and Welter (2024) from
# Zenodo record 10943282 (CC BY 4.0), builds the subsets of the thesis with
# their labels and checks them against e2e/MANIFEST.txt.
#
#   sh datasets/e2e/scripts/download_e2e.sh [FOLDER]
#
# FOLDER defaults to datasets/e2e. The archive takes 138 MB, but the
# subsets of the four conditions, raw and trimmed, take several GB. The
# script stops if the md5 of the archive differs from the one recorded
# when the thesis subsets were built, compiles trim_primers.c and calls
# prepare_e2e.py, which writes FOLDER/e2e_CONDITION_SIZE.in,
# FOLDER/e2e_CONDITION_SIZE.labels and the primer-trimmed
# FOLDER/e2e_CONDITION_SIZE_trim.in.
# Requirements: curl, gcc and python3.
set -eu
SCRIPTS=$(cd "$(dirname "$0")" && pwd)
FOLDER=${1:-$SCRIPTS/..}
SOURCE=https://zenodo.org/api/records/10943282/files/clustered_read_segments.tar.gz/content
ARCHIVE=clustered_read_segments.tar.gz
EXPECTED_MD5=f770288541b9afcc49675587e61509d4
mkdir -p "$FOLDER/raw"
cd "$FOLDER/raw"

[ -s "$ARCHIVE" ] || curl -fL --retry 5 --retry-delay 3 -o "$ARCHIVE" "$SOURCE"
if command -v md5sum >/dev/null 2>&1; then MD5="md5sum"; else MD5="md5 -r"; fi
ACTUAL_MD5=$($MD5 "$ARCHIVE" | cut -d' ' -f1)
if [ "$ACTUAL_MD5" != "$EXPECTED_MD5" ]; then
  echo "error: $ARCHIVE has md5 $ACTUAL_MD5, expected $EXPECTED_MD5" >&2
  exit 1
fi
gcc -O2 -o trim_primers "$SCRIPTS/trim_primers.c"

cd "$FOLDER"
python3 "$SCRIPTS/prepare_e2e.py" "raw/$ARCHIVE" "$FOLDER" --trim-bin raw/trim_primers
python3 "$SCRIPTS/../../common/check_manifest.py" "$SCRIPTS/../MANIFEST.txt" "$FOLDER"
