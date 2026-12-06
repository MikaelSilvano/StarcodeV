#!/bin/sh
# run_subsets.sh
# Runs the GPU build of StarcodeV on every subset of one dataset and scores
# each output with the quality metrics of the thesis.
#
#   sh scripts/run_subsets.sh DATASET [BINARY]
#
# DATASET is microsoft, jeong, e2e_hac_q8, e2e_fast_q8, e2e_hac_qlow or
# e2e_fast_qlow; the subsets come from ../datasets (see
# ../datasets/README.md for the scripts that download and build them).
# BINARY defaults to ./starcodev_gpu; without a GPU, ./starcodev_seq or
# ./starcodev_shim print the same bytes. TIME_LIMIT=7200 stops a run after
# 7,200 s, as in the thesis; by default runs are not limited.
#
# For each subset the script writes results/DATASET/clusters_SUBSET.txt.gz
# (--print-clusters --seq-id) and appends one line to
# results/DATASET/run_summary.txt. The md5 column is the md5 of the output
# without its --seq-id column, which equals the md5 of a --print-clusters
# run and can be compared with Tables B.1 and B.2 of the thesis.
set -eu
cd "$(dirname "$0")/.."
. ../datasets/scripts/subsets.sh
DATASET=${1:?usage: sh scripts/run_subsets.sh DATASET [BINARY]}
BINARY=${2:-./starcodev_gpu}
LIMIT=${TIME_LIMIT:-0}
subset_location "$DATASET"
SIZES=$(subset_sizes)
[ -n "$SIZES" ] || { echo "no subsets of $DATASET in $SUBSET_DIR" >&2; exit 2; }
[ -x "$BINARY" ] || { echo "build $BINARY first (make gpu, make seq or make shim)" >&2; exit 2; }
OUTPUT=results/$DATASET
mkdir -p "$OUTPUT"
WORK=${TMPDIR:-/tmp}/starcodev_gpu.$$
mkdir -p "$WORK"
trap 'rm -rf "$WORK"' EXIT
if command -v md5sum >/dev/null 2>&1; then MD5="md5sum"; else MD5="md5 -r"; fi

HEADER='subset\tprogram\tstatus\twall_s\tclusters\tmixed\tA0.9\tA1.0\tmd5_print_clusters\n'
[ -f "$OUTPUT/run_summary.txt" ] || printf "$HEADER" > "$OUTPUT/run_summary.txt"
printf "$HEADER"
for SIZE in $SIZES; do
  NAME=$SUBSET_PREFIX$SIZE
  subset_plain "$(subset_file "$SIZE" in)" "$WORK/reads.in"
  START=$(now)
  set +e
  run_limited "$LIMIT" "$BINARY" -q --print-clusters --seq-id \
    -i "$WORK/reads.in" -o "$WORK/clusters.txt"
  CODE=$?
  set -e
  END=$(now)
  WALL=$(awk "BEGIN{printf \"%.2f\", $END - $START}")
  if [ "$CODE" -eq 0 ]; then
    STATUS=ok
    MD5_PLAIN=$(cut -f1-3 "$WORK/clusters.txt" | $MD5 | cut -d' ' -f1)
    LABELS=$(subset_file "$SIZE" labels)
    if [ -n "$LABELS" ]; then
      QUALITY=$(quality_columns "$LABELS" "$WORK/clusters.txt")
    else
      QUALITY="$(wc -l < "$WORK/clusters.txt" | tr -d ' ')\t\t\t"
    fi
    gzip -9nc "$WORK/clusters.txt" > "$OUTPUT/clusters_$NAME.txt.gz"
  else
    STATUS=$([ "$CODE" -eq 124 ] && echo TS || echo "failed($CODE)")
    MD5_PLAIN=""; QUALITY="\t\t\t"
  fi
  LINE=$(printf "%s\t%s\t%s\t%s\t%b\t%s" "$NAME" "$(basename "$BINARY")" \
    "$STATUS" "$WALL" "$QUALITY" "$MD5_PLAIN")
  echo "$LINE" | tee -a "$OUTPUT/run_summary.txt"
  [ "$STATUS" = ok ] || break
done
