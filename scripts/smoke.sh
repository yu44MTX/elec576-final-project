#!/bin/bash
# A few-minute end-to-end check on a login-node GPU: tiny teacher sets, 1-2 epochs, FID on 1,000 samples.
set -euo pipefail
cd "$(dirname "$0")/.." && source scripts/env.sh
TAG=$(date +%m%d_%H%M%S); S=$DATA/smoke_$TAG; O=outputs/smoke_$TAG
mkdir -p $S $O
python -u src/teacher.py --dataset cifar10 --nfe 5 --seeds 0 128 --batch 64 --out_dir $S/teacher_ipndm_nfe5
python -u src/train.py --teacher_dir $S/teacher_ipndm_nfe5 --out_dir $O/both --epochs 2
python -u src/train.py --teacher_dir $S/teacher_ipndm_nfe5 --out_dir $O/local_n1 --mode local --n_sub 1 --epochs 1
python -u src/train.py --teacher_dir $S/teacher_ipndm_nfe5 --out_dir $O/global_n10 --mode global --n_sub 10 --epochs 1
for m in euler ipndm dpmpp2m; do
  python -u src/evaluate.py fid --dataset cifar10 --method $m --nfe 5 --total 1000 --out $O/fid_$m.json
done
python -u src/evaluate.py fid --dataset cifar10 --method corrector --ckpt $O/both/best.pt --total 1000 --out $O/fid_corrector.json
python -u src/evaluate.py fid --dataset cifar10 --method teacher_ipndm --nfe 5 --total 500 --out $O/fid_teacher.json
python -u src/evaluate.py timing --dataset cifar10 --method corrector --ckpt $O/both/best.pt --runs 2 --out $O/timing.json
python -u src/analyze_error.py --dataset cifar10 --nfe 5 --n 100 --batch 50 --out $O/error_nfe5.json
# ImageNet-64: class labels, memory at the FID batch size used by the jobs.
python -u src/teacher.py --dataset imagenet64 --nfe 5 --seeds 0 16 --batch 8 --out_dir $S/teacher_imnet_nfe5
python -u src/train.py --teacher_dir $S/teacher_imnet_nfe5 --out_dir $O/imnet_both --epochs 1
python -u src/evaluate.py fid --dataset imagenet64 --method corrector --ckpt $O/imnet_both/best.pt --total 250 --batch 250 --out $O/fid_imnet_corrector.json
python -u src/evaluate.py fid --dataset imagenet64 --method dpmpp2m --nfe 5 --total 250 --batch 250 --out $O/fid_imnet_dpmpp2m.json
python -u src/analyze_error.py --dataset imagenet64 --nfe 5 --n 100 --batch 100 --out $O/error_imnet_nfe5.json
echo SMOKE OK
