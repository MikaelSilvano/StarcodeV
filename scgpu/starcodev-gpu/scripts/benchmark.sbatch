#!/bin/bash
# benchmark.sbatch
# One Slurm job runs StarcodeV GPU on one input file, following the
# measurement protocol of the thesis (Section 3.8):
#   1. a run under NVIDIA Nsight Systems with --print-clusters; the session
#      duration is the reported time, and the same report gives the kernel
#      times and the peak device memory;
#   2. a run without the profiler under GNU time with --print-clusters
#      --seq-id, which gives the peak host memory and a cluster file that
#      ../datasets/scripts/evaluate_quality.py can score.
# Both runs stop at 7,200 s.
#
#   sbatch scripts/benchmark.sbatch INPUT
#
# Each job writes runs/<input>/ with both cluster files, the logs, the
# Nsight report, its CSV summaries and a one-line summary.txt
# (input, status, nsight_session_s, host_peak_MB, device_peak_MiB,
# clusters, md5 of the --print-clusters output). The md5 can be compared
# with Tables B.1 and B.2 of the thesis and with results/equivalence_md5.csv.
# Build the binary first with the GENCODE of your card (see README.md), and
# change --partition to a partition of your cluster.
#SBATCH --job-name=starcodev-gpu
#SBATCH --partition=lab
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:10:00
#SBATCH --output=starcodev-gpu-%j.out
set -u
cd "${SLURM_SUBMIT_DIR:-.}"
export PATH=/usr/local/cuda/bin:$PATH
INPUT=${1:?usage: sbatch scripts/benchmark.sbatch INPUT}
LIMIT_S=7200
NAME=$(basename "$INPUT" .in)
RUN=runs/$NAME
mkdir -p "$RUN"
[ -x ./starcodev_gpu ] || { echo "build starcodev_gpu first (make gpu)"; exit 2; }
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > "$RUN/device.txt"

# 1. profiled run (same nsys options as the thesis runs)
timeout "$LIMIT_S" nsys profile -t cuda -s none --cpuctxsw=none \
  --cuda-memory-usage=true --force-overwrite true --stats=false \
  -o "$RUN/report" \
  ./starcodev_gpu --print-clusters -i "$INPUT" -o "$RUN/clusters_plain.txt" \
  > "$RUN/nsys.txt" 2> "$RUN/log.txt"
CODE=$?
STATUS=ok
[ "$CODE" -eq 124 ] && STATUS=TS
SESSION_S=""; PEAK_MIB=""; CLUSTERS=""; MD5=""
if [ "$STATUS" = ok ]; then
  nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum \
    --format csv --output "$RUN/stats" "$RUN/report.nsys-rep" > /dev/null 2>&1
  nsys export --type sqlite --force-overwrite true \
    -o "$RUN/report.sqlite" "$RUN/report.nsys-rep" > /dev/null 2>&1
  python3 scripts/summarize_nsys.py "$RUN/report.sqlite" > "$RUN/nsys_summary.txt"
  SESSION_S=$(awk -F'\t' '$1 == "session_s" {print $2}' "$RUN/nsys_summary.txt")
  PEAK_MIB=$(awk -F'\t' '$1 == "peak_device_MiB" {print $2}' "$RUN/nsys_summary.txt")
  CLUSTERS=$(wc -l < "$RUN/clusters_plain.txt" | tr -d ' ')
  MD5=$(md5sum "$RUN/clusters_plain.txt" | cut -d' ' -f1)
fi

# 2. run without the profiler, for the host memory and the scored output
timeout "$LIMIT_S" /usr/bin/time -v -o "$RUN/time.txt" \
  ./starcodev_gpu -q --print-clusters --seq-id \
  -i "$INPUT" -o "$RUN/clusters.txt"
RSS_MB=$(awk -F': ' '/Maximum resident set size/ {printf "%.1f", $2 / 1024}' "$RUN/time.txt")

printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$NAME" "$STATUS" "$SESSION_S" "$RSS_MB" \
  "$PEAK_MIB" "$CLUSTERS" "$MD5" | tee "$RUN/summary.txt"
