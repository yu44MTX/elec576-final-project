#!/bin/bash
# Written for NERSC Perlmutter (-C gpu, -q premium). Activate the Python environment, then submit
# from the repository root with your allocation: sbatch -A <account> scripts/analysis.sbatch
#SBATCH -C gpu
#SBATCH -q premium
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 00:45:00
#SBATCH -J e576_analysis
#SBATCH -o logs/%x_%j.out
# One-step error analysis on CIFAR-10 at NFE 5 and 10 (also listed at the end of imagenet_baselines.sbatch,
# which skips it when the result already exists).
set -uo pipefail
cd "$SLURM_SUBMIT_DIR" && source scripts/env.sh && source scripts/lib.sh || exit 1
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
echo "host=$(hostname) start=$(date -Is) commit=$(git rev-parse --short HEAD)"
an() { [ -f results/analysis/error_cifar10_nfe$1.json ] || python -u src/analyze_error.py --dataset cifar10 --nfe $1 --out results/analysis/error_cifar10_nfe$1.json; }
on_gpu 0 analysis_nfe5  an 5
on_gpu 1 analysis_nfe10 an 10
fail=0; for p in $(jobs -p); do wait $p || fail=1; done
echo "end=$(date -Is) fail=$fail"; exit $fail
