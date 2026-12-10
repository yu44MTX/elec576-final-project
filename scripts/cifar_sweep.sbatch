#!/bin/bash
# Written for NERSC Perlmutter (-C gpu, -q premium). Activate the Python environment, then submit
# from the repository root with your allocation: sbatch -A <account> scripts/cifar_sweep.sbatch
#SBATCH -C gpu
#SBATCH -q premium
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 08:00:00
#SBATCH -J e576_cifar_sweep
#SBATCH -o logs/%x_%j.out
# CIFAR-10, iPNDM teacher: NFE sweep (6, 8, 10).
set -uo pipefail
cd "$SLURM_SUBMIT_DIR" && source scripts/env.sh && source scripts/lib.sh || exit 1
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
echo "host=$(hostname) start=$(date -Is) commit=$(git rev-parse --short HEAD)"
nfe_chain() {  # nfe
  local T=$DATA/teacher_cifar10_ipndm_nfe$1
  teacher cifar10 $1 ipndm $T && train_eval cifar10_nfe$1_both_n50_s0 cifar10 $T --mode both --seed 0
}
on_gpu 0 sweep_nfe6  nfe_chain 6
on_gpu 1 sweep_nfe8  nfe_chain 8
on_gpu 2 sweep_nfe10 nfe_chain 10  # no NFE 10 corrector result is reported
fail=0; for p in $(jobs -p); do wait $p || fail=1; done
echo "end=$(date -Is) fail=$fail"; exit $fail
