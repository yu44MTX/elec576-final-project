#!/bin/bash
# Written for NERSC Perlmutter (-C gpu, -q premium). Activate the Python environment, then submit
# from the repository root with your allocation: sbatch -A <account> scripts/cifar_main.sbatch
#SBATCH -C gpu
#SBATCH -q premium
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 06:00:00
#SBATCH -J e576_cifar_main
#SBATCH -o logs/%x_%j.out
# CIFAR-10, NFE 5, iPNDM teacher: main model (two training seeds) and the block ablation.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR" && source scripts/env.sh && source scripts/lib.sh || exit 1
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
T=$DATA/teacher_cifar10_ipndm_nfe5
echo "host=$(hostname) start=$(date -Is) commit=$(git rev-parse --short HEAD)"
CUDA_VISIBLE_DEVICES=0 teacher cifar10 5 ipndm $T || exit 1
on_gpu 0 main_both_s0  train_eval cifar10_nfe5_both_n50_s0   cifar10 $T --mode both --seed 0
on_gpu 1 main_both_s1  train_eval cifar10_nfe5_both_n50_s1   cifar10 $T --mode both --seed 1
on_gpu 2 main_global   train_eval cifar10_nfe5_global_n50_s0 cifar10 $T --mode global --seed 0
on_gpu 3 main_local    train_eval cifar10_nfe5_local_n50_s0  cifar10 $T --mode local --seed 0
fail=0; for p in $(jobs -p); do wait $p || fail=1; done
echo "end=$(date -Is) fail=$fail"; exit $fail
