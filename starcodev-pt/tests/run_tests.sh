#!/bin/sh
# Runs every test input with several option sets and thread counts.
# Pass condition: for each input and option set, every thread count gives
# the same output, and that output matches tests/expected.md5.
#
#   sh tests/run_tests.sh [path/to/starcodev] [thread counts...]
BIN=${1:-./starcodev}
shift 2>/dev/null
THREADS=${*:-"1 2 4 8"}
DIR=$(cd "$(dirname "$0")" && pwd)
TMP=${TMPDIR:-/tmp}/sv_test.$$
mkdir -p "$TMP"

if command -v md5sum >/dev/null 2>&1; then MD5="md5sum"; else MD5="md5 -r"; fi
sum() { $MD5 "$1" | cut -d' ' -f1; }

pass=0; fail=0
for f in "$DIR"/../../datasets/synthetic/*.in; do
  name=$(basename "$f" .in)
  for opt in "" "--print-clusters" "--seq-id" "--tidy" "--auto-tau" "--approx" "--exact-max 10"; do
    tag="$name|$opt"
    want=$(grep -F "$tag	" "$DIR/expected.md5" | cut -f2)
    for t in $THREADS; do
      "$BIN" -q -t "$t" $opt -i "$f" -o "$TMP/out" 2>/dev/null
      got=$(sum "$TMP/out")
      if [ "$got" = "$want" ]; then pass=$((pass+1)); else fail=$((fail+1)); echo "FAIL $tag t=$t"; fi
    done
  done
done
rm -rf "$TMP"
echo "passed: $pass  failed: $fail"
[ "$fail" -eq 0 ]
