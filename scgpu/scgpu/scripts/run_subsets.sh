#!/bin/sh
# run_subsets.sh
# Runs Starcode GPU single trie on every subset of one dataset and scores
# each output with the quality metrics of the thesis.
#
#   sh scripts/run_subsets.sh DATASET [BINARY]
#
# DATASET is microsoft, jeong, e2e_hac_q8, e2e_fast_q8, e2e_hac_qlow or
# e2e_fast_qlow; the subsets come from ../datasets (see
# ../datasets/README.md for the scripts that download and build them).
# BINARY defaults to ./starcode_gpu; without a GPU, ./starcode_shim runs
# the same kernels on CPU threads, but very slowly. The options are those of
# the thesis (-d 8 --trie). TIME_LIMIT=7200 stops a run after 7,200 s, as in
# the thesis; by default runs are not limited.
#
# For each subset the script writes results/DATASET/clusters_SUBSET.txt.gz
# and appends one line to results/DATASET/run_summary.txt. The program has
# no --seq-id, so reads are matched to clusters by their sequence. The
# fingerprint column (Equation 3.3 of the thesis) equals that of
# starcode -c -d 8 on the same subset; see
# results/equivalence_fingerprint_microsoft.csv.
set -eu
cd "$(dirname "$0")/.."
. ../datasets/scripts/subsets.sh
DATASET=${1:?usage: sh scripts/run_subsets.sh DATASET [BINARY]}
BINARY=${2:-./starcode_gpu}
LIMIT=${TIME_LIMIT:-0}
subset_location "$DATASET"
SIZES=$(subset_sizes)
[ -n "$SIZES" ] || { echo "no subsets of $DATASET in $SUBSET_DIR" >&2; exit 2; }
[ -x "$BINARY" ] || { echo "build $BINARY first (make gpu or make shim)" >&2; exit 2; }
OUTPUT=results/$DATASET
mkdir -p "$OUTPUT"
WORK=${TMPDIR:-/tmp}/scgpu.$$
mkdir -p "$WORK"
trap 'rm -rf "$WORK"' EXIT

HEADER='subset\tprogram\tstatus\twall_s\tclusters\tmixed\tA0.9\tA1.0\tfingerprint\n'
[ -f "$OUTPUT/run_summary.txt" ] || printf "$HEADER" > "$OUTPUT/run_summary.txt"
printf "$HEADER"
for SIZE in $SIZES; do
  NAME=$SUBSET_PREFIX$SIZE
  subset_plain "$(subset_file "$SIZE" in)" "$WORK/reads.in"
  START=$(now)
  set +e
  run_limited "$LIMIT" "$BINARY" -q -d 8 --trie \
    -i "$WORK/reads.in" -o "$WORK/clusters.txt"
  CODE=$?
  set -e
  END=$(now)
  WALL=$(awk "BEGIN{printf \"%.2f\", $END - $START}")
  if [ "$CODE" -eq 0 ]; then
    STATUS=ok
    FINGERPRINT=$(python3 ../datasets/scripts/cluster_fingerprint.py \
      "$WORK/clusters.txt" | tail -1 | cut -f5)
    LABELS=$(subset_file "$SIZE" labels)
    if [ -n "$LABELS" ]; then
      QUALITY=$(quality_columns "$LABELS" "$WORK/clusters.txt" "$WORK/reads.in")
    else
      QUALITY="$(wc -l < "$WORK/clusters.txt" | tr -d ' ')\t\t\t"
    fi
    gzip -9nc "$WORK/clusters.txt" > "$OUTPUT/clusters_$NAME.txt.gz"
  else
    STATUS=$([ "$CODE" -eq 124 ] && echo TS || echo "failed($CODE)")
    FINGERPRINT=""; QUALITY="\t\t\t"
  fi
  LINE=$(printf "%s\t%s\t%s\t%s\t%b\t%s" "$NAME" "$(basename "$BINARY")" \
    "$STATUS" "$WALL" "$QUALITY" "$FINGERPRINT")
  echo "$LINE" | tee -a "$OUTPUT/run_summary.txt"
  [ "$STATUS" = ok ] || break
done
