#!/bin/bash
# benchmark.sbatch
# One Slurm job runs Starcode GPU multi-trie on one input file, following
# the measurement protocol of the thesis (Section 3.8):
#   1. a run under NVIDIA Nsight Systems; the session duration is the
#      reported time, and the same report gives the kernel times and the
#      peak device memory;
#   2. a run without the profiler under GNU time, for the peak host memory.
# Both runs use -d 8 and stop at 7,200 s.
#
#   sbatch scripts/benchmark.sbatch INPUT
#
# Each job writes runs/<input>/ with the cluster file, the logs, the Nsight
# report and a one-line summary.txt (input, status, nsight_session_s,
# host_peak_MB, device_peak_MiB, clusters, sequences, reads, fingerprint).
# The fingerprint (Equation 3.3 of the thesis) can be compared with
# results/equivalence_fingerprint.csv and with the fingerprint of
# starcode -c -d 8 on the same input.
# Build the binary first with the GENCODE of your card (see README.md), and
# change --partition to a partition of your cluster.
#SBATCH --job-name=starcode-gpu-mt
#SBATCH --partition=lab
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:10:00
#SBATCH --output=starcode-gpu-mt-%j.out
set -u
cd "${SLURM_SUBMIT_DIR:-.}"
export PATH=/usr/local/cuda/bin:$PATH
INPUT=${1:?usage: sbatch scripts/benchmark.sbatch INPUT}
LIMIT_S=7200
NAME=$(basename "$INPUT" .in)
RUN=runs/$NAME
mkdir -p "$RUN"
[ -x ./starcode_gpu_mt ] || { echo "build starcode_gpu_mt first (make gpu)"; exit 2; }
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > "$RUN/device.txt"

# 1. profiled run (same nsys options as the thesis runs)
timeout "$LIMIT_S" nsys profile -t cuda -s none --cpuctxsw=none \
  --cuda-memory-usage=true --force-overwrite true --stats=false \
  -o "$RUN/report" \
  ./starcode_gpu_mt -d 8 -i "$INPUT" -o "$RUN/clusters.txt" \
  > "$RUN/nsys.txt" 2> "$RUN/log.txt"
CODE=$?
STATUS=ok
[ "$CODE" -eq 124 ] && STATUS=TS
SESSION_S=""; PEAK_MIB=""; FINGERPRINT="\t\t\t"
if [ "$STATUS" = ok ]; then
  nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_size_sum --format csv \
    --output "$RUN/stats" "$RUN/report.nsys-rep" > /dev/null 2>&1
  nsys export --type sqlite --force-overwrite true \
    -o "$RUN/report.sqlite" "$RUN/report.nsys-rep" > /dev/null 2>&1
  python3 ../starcodev-gpu/scripts/summarize_nsys.py "$RUN/report.sqlite" \
    > "$RUN/nsys_summary.txt"
  SESSION_S=$(awk -F'\t' '$1 == "session_s" {print $2}' "$RUN/nsys_summary.txt")
  PEAK_MIB=$(awk -F'\t' '$1 == "peak_device_MiB" {print $2}' "$RUN/nsys_summary.txt")
  FINGERPRINT=$(python3 ../datasets/scripts/cluster_fingerprint.py \
    "$RUN/clusters.txt" | tail -1 | cut -f2-)
fi

# 2. run without the profiler, for the host memory
timeout "$LIMIT_S" /usr/bin/time -v -o "$RUN/time.txt" \
  ./starcode_gpu_mt -q -d 8 -i "$INPUT" -o /dev/null
RSS_MB=$(awk -F': ' '/Maximum resident set size/ {printf "%.1f", $2 / 1024}' "$RUN/time.txt")

printf '%s\t%s\t%s\t%s\t%s\t%b\n' "$NAME" "$STATUS" "$SESSION_S" "$RSS_MB" \
  "$PEAK_MIB" "$FINGERPRINT" | tee "$RUN/summary.txt"
