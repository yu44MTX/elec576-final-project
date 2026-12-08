#!/bin/bash
# Written for NERSC Perlmutter (-C gpu, -q premium). Activate the Python environment, then submit
# from the repository root with your allocation: sbatch -A <account> scripts/cifar_nsub1.sbatch
#SBATCH -C gpu
#SBATCH -q premium
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 03:00:00
#SBATCH -J e576_cifar_nsub1
#SBATCH -o logs/%x_%j.out
# Follow-up after the first results: one micro-step per coarse step (n = 1) was the best setting at NFE 5,
# so train it at NFE 6 and 8 and with a second seed at NFE 5. Reuses the teachers made by cifar_main and cifar_sweep.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR" && source scripts/env.sh && source scripts/lib.sh || exit 1
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
echo "host=$(hostname) start=$(date -Is) commit=$(git rev-parse --short HEAD)"
for n in 5 6 8; do [ -f $DATA/teacher_cifar10_ipndm_nfe$n/meta.json ] || { echo "missing teacher nfe$n"; exit 1; }; done
on_gpu 0 nsub1_nfe5_s1 train_eval cifar10_nfe5_both_n1_s1 cifar10 $DATA/teacher_cifar10_ipndm_nfe5 --mode both --n_sub 1 --seed 1
on_gpu 1 nsub1_nfe6    train_eval cifar10_nfe6_both_n1_s0 cifar10 $DATA/teacher_cifar10_ipndm_nfe6 --mode both --n_sub 1 --seed 0
on_gpu 2 nsub1_nfe8    train_eval cifar10_nfe8_both_n1_s0 cifar10 $DATA/teacher_cifar10_ipndm_nfe8 --mode both --n_sub 1 --seed 0
fail=0; for p in $(jobs -p); do wait $p || fail=1; done
echo "end=$(date -Is) fail=$fail"; exit $fail
