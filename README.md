# Low- and High-Frequency In-Step Correction for Few-Step Diffusion Sampling

ELEC/COMP 576 (Introduction to Deep Learning), Rice University, Fall 2026, final project.

Team: Yu Hu (captain), Ruibing Song, Yechen Liu.

## Idea

With 10 or fewer sampling steps, each step of a diffusion ODE solver is long and drifts away from the
true trajectory. We keep one denoiser call per step and add a small learned corrector after the plain
Euler step. The step can be split into n micro-steps that reuse the same denoiser output; after every
micro-step a **global block** corrects the sample inside a 4-dimensional subspace built from the
sampling trajectory (as in PAS) and a **local block**, a small CNN, adds a per-pixel correction. The
corrector has 53,096 parameters at NFE 5, the pretrained EDM denoiser stays frozen, and the number of function
evaluations (NFE) does not change. Training targets come from a fine-step iPNDM teacher run by the
pretrained model itself.

## Results (CIFAR-10, FID-50k, noise seeds 50,000 to 99,999)

| Method | NFE 5 | 6 | 8 | 10 |
|---|---|---|---|---|
| Euler (= DDIM) | 50.17 | 35.85 | 22.49 | 15.87 |
| iPNDM | 13.74 | 7.29 | 3.76 | 2.82 |
| DPM-Solver++(2M) | 22.25 | 13.36 | 6.89 | 4.51 |
| Teacher, iPNDM with 10 sub-steps per step | 2.13 | | | 2.04 |
| **Euler + corrector, n = 1** | **6.83** | **4.28** | **2.94** | not run |
| Euler + corrector, n = 50 | 8.25 | 4.53 | 3.00 | not run |

No corrector result at NFE 10 or on ImageNet-64 is reported.

Ablations at NFE 5: global block only 12.60, local block only 18.15; n = 1 gives 6.83 and 6.75 for two
training seeds, n = 10 gives 7.34, n = 50 gives 8.25 and 8.03; an Euler teacher gives 8.50. Sampling
time at batch 256 on one A100: 3.82 ms per image for Euler at NFE 5, 5.13 ms with the corrector (n = 1).

Two hypotheses of the proposal were **not** supported: many corrections inside a step were worse than
one, and the part of the step error outside the subspace is not systematically higher in frequency.

All numbers above are read from `results/` (one JSON per run); `figures/gen_tables.py` turns them into
the CIFAR-10 tables of the report.

## Layout

| Path | Content |
|---|---|
| `src/config.py` | Datasets, file locations, seed ranges |
| `src/solvers.py` | Euler, iPNDM, DPM-Solver++(2M), fine-step teacher |
| `src/subspace.py` | Trajectory subspace (PCA of past directions, Gram-Schmidt) |
| `src/corrector.py` | Global and local blocks, micro-step loop shared by training and sampling |
| `src/teacher.py` | Teacher trajectories for training |
| `src/train.py` | Corrector training |
| `src/evaluate.py` | FID-50k and wall-clock timing |
| `src/analyze_error.py` | Where the error of one long step lives |
| `scripts/` | Environment, smoke test, Slurm jobs that produced every result |
| `results/` | FID, training, timing and analysis results (JSON) and sample grids |
| `figures/` | Plot and table scripts and their outputs |
| `third_party/edm/` | `dnnlib` and `torch_utils` from NVIDIA EDM, needed to unpickle the networks |

## Reproduce

Python 3.10 with PyTorch 2.6, torchvision, numpy, scipy and `lpips`. The pretrained EDM networks,
FID reference statistics and Inception network are downloaded from the official URLs in
`src/config.py`, or read from local copies given by the environment variables in `scripts/env.sh`.

```bash
# teacher trajectories, then training and FID of one corrector (CIFAR-10, NFE 5, n = 1)
python src/teacher.py --dataset cifar10 --nfe 5 --out_dir data/teacher_cifar10_ipndm_nfe5
python src/train.py --teacher_dir data/teacher_cifar10_ipndm_nfe5 --out_dir outputs/runs/cifar10_nfe5_both_n1_s0 --n_sub 1
python src/evaluate.py fid --dataset cifar10 --method corrector \
    --ckpt outputs/runs/cifar10_nfe5_both_n1_s0/best.pt --out results/fid/cifar10_nfe5_both_n1_s0.json
# a baseline
python src/evaluate.py fid --dataset cifar10 --method ipndm --nfe 5 --out results/fid/cifar10_ipndm_nfe5.json
# error analysis and figures
python src/analyze_error.py --dataset cifar10 --nfe 5 --out results/analysis/error_cifar10_nfe5.json
cd figures && python gen_fig_fid_nfe.py && python gen_fig_error.py && python gen_fig_samples.py && python gen_tables.py
```

The Slurm jobs in `scripts/` (`cifar_main`, `cifar_sweep`, `imagenet_baselines`, `cifar_nsub1`,
`analysis`, `timing`, `timing_nfe`) list every run behind the results; two chains in them, the NFE 10
corrector in `cifar_sweep` and the ImageNet-64 corrector in `imagenet_baselines`, have no reported
result. The jobs were written for NERSC Perlmutter; activate the Python environment before `sbatch`.
Training one corrector takes 0.7 h (n = 1, NFE 5) to 3.6 h (n = 50, NFE 8) on one A100.

## Acknowledgements and licenses

The trajectory subspace follows PAS (Wang et al., ICML 2025). `third_party/edm/` is copied from NVIDIA's EDM repository
(https://github.com/NVlabs/edm) and is licensed under CC BY-NC-SA 4.0, as stated in each file.
The pretrained networks are NVIDIA's EDM checkpoints under the same license.
