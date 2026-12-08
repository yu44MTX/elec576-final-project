#!/bin/bash
# Written for NERSC Perlmutter (-C gpu, -q premium). Activate the Python environment, then submit
# from the repository root with your allocation: sbatch -A <account> scripts/timing.sbatch
#SBATCH -C gpu
#SBATCH -q premium
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 00:45:00
#SBATCH -J e576_timing
#SBATCH -o logs/%x_%j.out
# Wall-clock time per image at NFE 5 on one A100, run one after another on an otherwise idle node.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR" && source scripts/env.sh && source scripts/lib.sh || exit 1
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0
echo "host=$(hostname) start=$(date -Is) commit=$(git rev-parse --short HEAD)"; nvidia-smi --query-gpu=name --format=csv,noheader -i 0
T="python -u src/evaluate.py timing --dataset cifar10 --batch 256 --warmup 3 --runs 10"
fail=0
for m in euler ipndm dpmpp2m; do $T --method $m --nfe 5 --out results/timing/cifar10_${m}_nfe5.json || fail=1; done
for r in cifar10_nfe5_both_n1_s0 cifar10_nfe5_both_n10_s0 cifar10_nfe5_both_n50_s0; do
  $T --method corrector --ckpt outputs/runs/$r/best.pt --out results/timing/$r.json || fail=1
done
$T --method teacher_ipndm --nfe 5 --out results/timing/cifar10_teacher_ipndm_nfe5.json || fail=1
echo "end=$(date -Is) fail=$fail"; exit $fail
