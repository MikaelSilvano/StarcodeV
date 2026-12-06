# subsets.sh
# Shell functions shared by the scripts/run_subsets.sh script of every
# program folder. Source it, do not run it:
#   . ../datasets/common/subsets.sh
#
# A dataset name selects a folder of ../datasets and a file prefix:
#   microsoft      datasets/microsoft/ms_SIZE.in
#   jeong          datasets/jeong/jeong_SIZE.in
#   e2e_hac_q8     datasets/e2e/e2e_hac_q8_SIZE.in   (also e2e_fast_q8,
#                  e2e_hac_qlow and e2e_fast_qlow)
# SIZE is the subset size in per mille (0125 = 12.5%, 1000 = 100%). Each
# input may be plain or gzip-compressed (.in or .in.gz), and a label file
# with the same name and the extension .labels may accompany it.
# DATASETS_DIR overrides the location of the datasets folder (for example
# when the Jeong subsets were built on a scratch disk); the evaluation
# scripts are always taken from ../datasets/common.

DATASETS_DIR=${DATASETS_DIR:-../datasets}
SUBSET_SCRIPTS=../datasets/common

# subset_location DATASET -> sets SUBSET_DIR and SUBSET_PREFIX
subset_location() {
  case "$1" in
    microsoft) SUBSET_DIR=$DATASETS_DIR/microsoft; SUBSET_PREFIX=ms_ ;;
    jeong) SUBSET_DIR=$DATASETS_DIR/jeong; SUBSET_PREFIX=jeong_ ;;
    e2e_hac_q8|e2e_fast_q8|e2e_hac_qlow|e2e_fast_qlow)
      SUBSET_DIR=$DATASETS_DIR/e2e; SUBSET_PREFIX=${1}_ ;;
    *) echo "unknown dataset '$1' (microsoft, jeong, e2e_hac_q8, e2e_fast_q8," \
            "e2e_hac_qlow, e2e_fast_qlow)" >&2; return 1 ;;
  esac
}

# subset_sizes -> prints the sizes found for SUBSET_DIR/SUBSET_PREFIX, sorted
subset_sizes() {
  ls "$SUBSET_DIR" 2>/dev/null \
    | sed -n "s/^${SUBSET_PREFIX}\([0-9][0-9][0-9][0-9]\)\.in\(\.gz\)\{0,1\}\$/\1/p" \
    | sort -u
}

# subset_file SIZE EXTENSION -> path of the plain or compressed file, or ""
subset_file() {
  base=$SUBSET_DIR/$SUBSET_PREFIX$1.$2
  if [ -f "$base" ]; then echo "$base"
  elif [ -f "$base.gz" ]; then echo "$base.gz"
  else echo ""; fi
}

# subset_plain PATH DESTINATION -> writes the uncompressed file to DESTINATION
subset_plain() {
  case "$1" in
    *.gz) gzip -dc "$1" > "$2" ;;
    *) cp "$1" "$2" ;;
  esac
}

# now -> current time in seconds with milliseconds
now() { python3 -c 'import time; print("%.3f" % time.time())'; }

# run_limited SECONDS COMMAND... -> runs COMMAND, stopped after SECONDS
# when SECONDS > 0 and timeout(1) exists; returns 124 when stopped
run_limited() {
  limit=$1; shift
  if [ "$limit" -gt 0 ] && command -v timeout >/dev/null 2>&1; then
    timeout "$limit" "$@"
  else
    "$@"
  fi
}

# quality_columns LABELS CLUSTERS [READS] -> "clusters mixed A0.9 A1.0"
quality_columns() {
  python3 "$SUBSET_SCRIPTS/evaluate_quality.py" "$@" | awk -F'\t' '
    $1 == "clusters" {c = $2} $1 == "mixed_clusters" {m = $2}
    $1 == "A0.9" {a = $2} $1 == "A1.0" {b = $2}
    END {printf "%s\t%s\t%s\t%s", c, m, a, b}'
}
