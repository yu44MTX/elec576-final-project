#!/bin/bash
# Written for NERSC Perlmutter (-C gpu, -q premium). Activate the Python environment, then submit
# from the repository root with your allocation: sbatch -A <account> scripts/imagenet_baselines.sbatch
#SBATCH -C gpu
#SBATCH -q premium
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 08:00:00
#SBATCH -J e576_imnet_base
#SBATCH -o logs/%x_%j.out
# ImageNet-64 corrector, Euler-teacher variant on CIFAR-10, all training-free baselines, error analysis.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR" && source scripts/env.sh && source scripts/lib.sh || exit 1
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
echo "host=$(hostname) start=$(date -Is) commit=$(git rev-parse --short HEAD)"
imnet_chain() {
  local T=$DATA/teacher_imagenet64_ipndm_nfe5
  teacher imagenet64 5 ipndm $T && train_eval imagenet64_nfe5_both_n50_s0 imagenet64 $T --mode both --seed 0
}
euler_teacher_chain() {
  local T=$DATA/teacher_cifar10_euler_nfe5
  teacher cifar10 5 euler $T && train_eval cifar10_nfe5_both_n50_s0_eulerteacher cifar10 $T --mode both --seed 0
}
cifar_base_chain() {
  local fail=0
  for nfe in 5 6 8 10; do for m in euler ipndm dpmpp2m; do fid_base cifar10 $m $nfe || fail=1; done; done
  for nfe in 5 6 8; do fid_base cifar10 dpmpp2m_lof $nfe || fail=1; done
  for nfe in 5 10; do fid_base cifar10 teacher_ipndm $nfe || fail=1; done
  fid_base cifar10 teacher_euler 5 || fail=1
  for nfe in 5 10; do
    [ -f results/analysis/error_cifar10_nfe$nfe.json ] || python -u src/analyze_error.py --dataset cifar10 --nfe $nfe --out results/analysis/error_cifar10_nfe$nfe.json || fail=1
  done
  return $fail
}
imnet_base_chain() {
  local fail=0
  for nfe in 5 6 8 10; do for m in euler ipndm dpmpp2m; do fid_base imagenet64 $m $nfe || fail=1; done; done
  fid_base imagenet64 dpmpp2m_lof 5 || fail=1
  fid_base imagenet64 teacher_ipndm 5 || fail=1
  [ -f results/analysis/error_imagenet64_nfe5.json ] || python -u src/analyze_error.py --dataset imagenet64 --nfe 5 --batch 100 --out results/analysis/error_imagenet64_nfe5.json || fail=1
  return $fail
}
on_gpu 0 imnet_train    imnet_chain  # no ImageNet-64 corrector result is reported
on_gpu 1 euler_teacher  euler_teacher_chain
on_gpu 2 cifar_base     cifar_base_chain
on_gpu 3 imnet_base     imnet_base_chain
fail=0; for p in $(jobs -p); do wait $p || fail=1; done
echo "end=$(date -Is) fail=$fail"; exit $fail
