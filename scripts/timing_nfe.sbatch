#!/bin/bash
# Written for NERSC Perlmutter (-C gpu, -q premium). Activate the Python environment, then submit
# from the repository root with your allocation: sbatch -A <account> scripts/timing_nfe.sbatch
#SBATCH -C gpu
#SBATCH -q premium
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 00:45:00
#SBATCH -J e576_timing_nfe
#SBATCH -o logs/%x_%j.out
# Wall-clock time per image at NFE 6, 8, 10 for the comparison at matched time (same protocol as timing.sbatch).
set -uo pipefail
cd "$SLURM_SUBMIT_DIR" && source scripts/env.sh && source scripts/lib.sh || exit 1
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0
echo "host=$(hostname) start=$(date -Is) commit=$(git rev-parse --short HEAD)"; nvidia-smi --query-gpu=name --format=csv,noheader -i 0
T="python -u src/evaluate.py timing --dataset cifar10 --batch 256 --warmup 3 --runs 10"
fail=0
for nfe in 6 8 10; do for m in euler ipndm dpmpp2m; do $T --method $m --nfe $nfe --out results/timing/cifar10_${m}_nfe$nfe.json || fail=1; done; done
for r in cifar10_nfe6_both_n1_s0 cifar10_nfe8_both_n1_s0 cifar10_nfe6_both_n50_s0 cifar10_nfe8_both_n50_s0; do
  if [ -f outputs/runs/$r/summary.json ]; then $T --method corrector --ckpt outputs/runs/$r/best.pt --out results/timing/$r.json || fail=1
  else echo "skip $r: not trained"; fail=1; fi
done
echo "end=$(date -Is) fail=$fail"; exit $fail
