#!/bin/bash
# benchmark.sbatch
# One Slurm job runs StarcodeV pthread on one input file, following the
# measurement protocol of the thesis (Section 3.8): GNU time gives the
# wall-clock time and the peak resident set size, and a run stops at
# 7,200 s. The timed run uses --print-clusters, so its md5 can be compared
# with Tables B.1 and B.2 of the thesis and with results/equivalence_md5.csv.
# A second run with --print-clusters --seq-id writes the file that
# ../datasets/common/evaluate_quality.py scores.
#
#   sbatch scripts/benchmark.sbatch INPUT [THREADS]
#
# Submit one job per subset and thread count, for example
#   for f in /data/microsoft/ms_*.in; do
#     for t in 1 8; do sbatch scripts/benchmark.sbatch "$f" "$t"; done
#   done
# Each job writes runs/<input>_t<threads>/ with both cluster files, the
# program log, the GNU time report and a one-line summary.txt
# (input, threads, status, wall_s, peak_rss_MB, clusters, md5). Status is
# ok, TS (stopped at the time limit) or OOM (out of host memory).
# Change --partition to a partition of your cluster.
#SBATCH --job-name=starcodev-pt
#SBATCH --partition=lab
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:10:00
#SBATCH --output=starcodev-pt-%j.out
set -u
cd "${SLURM_SUBMIT_DIR:-.}"
INPUT=${1:?usage: sbatch scripts/benchmark.sbatch INPUT [THREADS]}
THREADS=${2:-8}
LIMIT_S=7200
NAME=$(basename "$INPUT" .in)_t$THREADS
RUN=runs/$NAME
mkdir -p "$RUN"
[ -x ./starcodev ] || make -s

# timed run
timeout "$LIMIT_S" /usr/bin/time -v -o "$RUN/time.txt" \
  ./starcodev -t "$THREADS" --print-clusters \
  -i "$INPUT" -o "$RUN/clusters_plain.txt" 2> "$RUN/log.txt"
CODE=$?
STATUS=ok
[ "$CODE" -eq 124 ] && STATUS=TS
grep -q 'Command terminated by signal 9' "$RUN/time.txt" 2>/dev/null && STATUS=OOM
WALL=$(awk -F': ' '/Elapsed \(wall clock\)/ {n = split($2, p, ":");
  s = 0; for (i = 1; i <= n; i++) s = s * 60 + p[i]; print s}' "$RUN/time.txt")
RSS_MB=$(awk -F': ' '/Maximum resident set size/ {printf "%.1f", $2 / 1024}' "$RUN/time.txt")
CLUSTERS=""; MD5=""
if [ "$STATUS" = ok ]; then
  CLUSTERS=$(wc -l < "$RUN/clusters_plain.txt" | tr -d ' ')
  MD5=$(md5sum "$RUN/clusters_plain.txt" | cut -d' ' -f1)
  # untimed run for the quality metrics
  timeout "$LIMIT_S" ./starcodev -q -t "$THREADS" --print-clusters --seq-id \
    -i "$INPUT" -o "$RUN/clusters.txt"
fi
printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$NAME" "$THREADS" "$STATUS" "$WALL" \
  "$RSS_MB" "$CLUSTERS" "$MD5" | tee "$RUN/summary.txt"
