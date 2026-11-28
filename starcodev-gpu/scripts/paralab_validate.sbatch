#!/bin/bash
# Build the CUDA binary on the lab server, check it against the sequential
# build, and time it on the Microsoft nanopore set.
#
#   cd starcodev-gpu
#   sbatch scripts/paralab_validate.sbatch /path/to/full.lf.in
#
# The argument is the Microsoft input in Starcode's format (one read per
# line, or read<TAB>count); without it only the synthetic checks run.
# Everything lands in results_<jobid>/ ; the summary is in
# results_<jobid>/SUMMARY.txt. The partition has a 15-minute limit; the
# whole script needs about 7-9 minutes there (most of it is the
# sequential reference run on the Microsoft set).
#SBATCH --job-name=scv-gpu
#SBATCH --partition=lab
#SBATCH --gres=gpu:1
#SBATCH --time=15
#SBATCH --output=scv-gpu-%j.out
set -u
cd "${SLURM_SUBMIT_DIR:-.}"
export PATH=/usr/local/cuda/bin:$PATH
R=results_${SLURM_JOB_ID:-local}
mkdir -p "$R"
MS=${1:-}

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > "$R/env.txt" 2>&1 || true
nvcc --version | tail -2 >> "$R/env.txt"; g++ --version | head -1 >> "$R/env.txt"

make gpu seq > "$R/build.log" 2>&1 || { echo "build failed, see $R/build.log"; tail -40 "$R/build.log"; exit 1; }

# 1) synthetic sets: GPU against the sequential build (default, --auto-tau, --approx)
EQUIV_BINS=./starcodev_gpu sh tests/equiv.sh > "$R/equiv.txt" 2>&1
cp tests/out/equiv.tsv "$R/equiv.tsv"

# 2) Microsoft set
if [ -n "$MS" ] && [ -f "$MS" ]; then
  TIMEFORMAT='%R real %U user %S sys'
  run() {  # run <tag> <binary> [options]
    local tag=$1 bin=$2; shift 2
    { time ./$bin --print-clusters "$@" -i "$MS" -o "$R/$tag.txt" 2> "$R/$tag.log" ; } 2> "$R/$tag.time"
  }
  run gpu_default starcodev_gpu
  run gpu_default_rerun starcodev_gpu
  run gpu_auto starcodev_gpu --auto-tau
  run gpu_audit starcodev_gpu --audit-sample 200
  run gpu_approx starcodev_gpu --approx
  run seq_default starcodev_seq
fi

{
  echo "== device"; cat "$R/env.txt"
  echo "== synthetic equivalence"; tail -1 "$R/equiv.txt"
  if [ -f "$R/gpu_default.txt" ]; then
    echo "== Microsoft"
    for t in gpu_default gpu_default_rerun gpu_auto gpu_audit gpu_approx seq_default; do
      [ -f "$R/$t.time" ] && printf '%-18s %s | %s\n' "$t" "$(cat "$R/$t.time")" "$(grep -h '^done:' "$R/$t.log")"
    done
    grep -h '^wall time' "$R/gpu_default.log"
    cmp -s "$R/gpu_default.txt" "$R/seq_default.txt" && echo "GPU output == sequential output" || echo "GPU output DIFFERS from sequential output"
    cmp -s "$R/gpu_default.txt" "$R/gpu_default_rerun.txt" && echo "GPU rerun identical" || echo "GPU rerun DIFFERS"
    cmp -s "$R/gpu_default.txt" "$R/gpu_audit.txt" && echo "audit run identical" || echo "audit run DIFFERS"
    cmp -s "$R/gpu_default.txt" "$R/gpu_approx.txt" && echo "GPU --approx == default on this set" || echo "GPU --approx differs from default"
    grep -h '^S1 audit' "$R/gpu_audit.log"
  fi
} > "$R/SUMMARY.txt"
cat "$R/SUMMARY.txt"
