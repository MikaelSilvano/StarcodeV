#!/bin/sh
# download_microsoft.sh
# Downloads the Microsoft clustered nanopore reads dataset, builds the five
# subsets of the thesis and checks them against microsoft/MANIFEST.txt.
#
#   sh datasets/microsoft/scripts/download_microsoft.sh [FOLDER]
#
# FOLDER defaults to datasets/microsoft. The original files go to
# FOLDER/raw (Clusters.txt, 30 MB, and Centers.txt), and the subsets to
# FOLDER/ms_SIZE.in with their labels FOLDER/ms_SIZE.labels. The subsets
# are also stored in the repository as .gz files, so this script is only
# needed to rebuild them from the source. Requirements: curl, python3.
set -eu
SCRIPTS=$(cd "$(dirname "$0")" && pwd)
FOLDER=${1:-$SCRIPTS/..}
SOURCE=https://raw.githubusercontent.com/microsoft/clustered-nanopore-reads-dataset/master
EXPECTED_MD5=ea785824105cd4eb7aa2d838fd6d39eb
mkdir -p "$FOLDER/raw"

for FILE in Clusters.txt Centers.txt; do
  [ -s "$FOLDER/raw/$FILE" ] || curl -fL --retry 5 --retry-delay 3 \
    -o "$FOLDER/raw/$FILE" "$SOURCE/$FILE"
done
if command -v md5sum >/dev/null 2>&1; then MD5="md5sum"; else MD5="md5 -r"; fi
ACTUAL_MD5=$($MD5 "$FOLDER/raw/Clusters.txt" | cut -d' ' -f1)
if [ "$ACTUAL_MD5" != "$EXPECTED_MD5" ]; then
  echo "error: Clusters.txt has md5 $ACTUAL_MD5, expected $EXPECTED_MD5" >&2
  exit 1
fi

python3 "$SCRIPTS/make_microsoft_subsets.py" "$FOLDER/raw/Clusters.txt" "$FOLDER" > /dev/null
python3 "$SCRIPTS/../../common/check_manifest.py" "$SCRIPTS/../MANIFEST.txt" "$FOLDER"
