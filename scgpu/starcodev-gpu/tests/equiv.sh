#!/bin/sh
# Equivalence test: every binary given (default: whichever of starcodev_gpu /
# starcodev_shim exists) must produce byte-identical clustering output to
# the sequential reference starcodev_seq, in the default mode, with
# --auto-tau and with --approx. The stderr logs are compared too, after dropping the lines
# that legitimately differ (version, device, timing).
#
#   sh tests/equiv.sh [input files...]      (default: ../datasets/synthetic/*.in)
#
# Writes tests/out/equiv.txt and exits non-zero on any difference.
set -u
cd "$(dirname "$0")/.."
BINS=""
[ -x ./starcodev_gpu ] && BINS="$BINS ./starcodev_gpu"
[ -x ./starcodev_shim ] && BINS="$BINS ./starcodev_shim"
[ -n "${EQUIV_BINS:-}" ] && BINS="$EQUIV_BINS"
[ -x ./starcodev_seq ] || { echo "build starcodev_seq first (make seq)"; exit 2; }
if [ $# -gt 0 ]; then INPUTS="$*"; else INPUTS=$(ls ../datasets/synthetic/*.in); fi
mkdir -p tests/out
TSV=tests/out/equiv.txt
printf 'input\tmode\tbinary\toutput\tlog\tseq_s\tbin_s\n' > "$TSV"
fail=0
strip() { grep -v -e '^running ' -e '^device: ' -e '^wall time' "$1"; }
for f in $INPUTS; do
  name=$(basename "$f" .in)
  for mode in default auto approx; do
    opt="--print-clusters"
    [ "$mode" = auto ] && opt="$opt --auto-tau"
    [ "$mode" = approx ] && opt="$opt --approx"
    ref=tests/out/$name.$mode.seq
    t0=$(date +%s.%N 2>/dev/null || date +%s)
    ./starcodev_seq $opt -i "$f" -o "$ref.txt" 2> "$ref.log"
    t1=$(date +%s.%N 2>/dev/null || date +%s)
    for b in $BINS; do
      tag=$(basename "$b")
      out=tests/out/$name.$mode.$tag
      ./$b $opt -i "$f" -o "$out.txt" 2> "$out.log"
      t2=$(date +%s.%N 2>/dev/null || date +%s)
      o=same; cmp -s "$ref.txt" "$out.txt" || { o=DIFF; fail=1; }
      strip "$ref.log" > "$ref.slog"; strip "$out.log" > "$out.slog"
      l=same; cmp -s "$ref.slog" "$out.slog" || { l=DIFF; fail=1; }
      printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$name" "$mode" "$tag" "$o" "$l" \
        "$(awk "BEGIN{print $t1 - $t0}")" "$(awk "BEGIN{print $t2 - $t1}")" >> "$TSV"
      t1=$t2
    done
  done
done
column -t "$TSV" 2>/dev/null || cat "$TSV"
[ $fail -eq 0 ] && echo "ALL IDENTICAL" || echo "DIFFERENCES FOUND"
exit $fail
