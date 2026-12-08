"""Dataset settings, file locations and seed ranges, kept in one place.

Pretrained EDM networks, FID reference statistics and the Inception network are
read from local copies when the matching environment variable is set (see
scripts/env.sh), otherwise they are downloaded from the official EDM / StyleGAN3
URLs and cached by dnnlib.
"""
import os

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EDM_DIR = os.path.join(REPO_DIR, 'third_party', 'edm')

_EDM = 'https://nvlabs-fi-cdn.nvidia.com/edm'
DATASETS = {
    'cifar10': dict(
        res=32, ch=3, label_dim=0, sigma_min=0.002, sigma_max=80.0,
        model_url=f'{_EDM}/pretrained/edm-cifar10-32x32-uncond-vp.pkl',
        fid_ref_url=f'{_EDM}/fid-refs/cifar10-32x32.npz',
    ),
    'imagenet64': dict(
        res=64, ch=3, label_dim=1000, sigma_min=0.002, sigma_max=80.0,
        model_url=f'{_EDM}/pretrained/edm-imagenet-64x64-cond-adm.pkl',
        fid_ref_url=f'{_EDM}/fid-refs/imagenet-64x64.npz',
    ),
}
INCEPTION_URL = ('https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan3/'
                 'versions/1/files/metrics/inception-2015-12-05.pkl')

# Time schedule of every sampler: EDM polynomial schedule with rho = 7.
SCHEDULE_RHO = 7.0

# Disjoint noise-seed ranges, so that no image used for training is scored by FID.
TEACHER_SEEDS = (0, 5000)          # corrector training trajectories
FID_SEEDS = (50000, 100000)        # FID-50k of every method
ANALYSIS_SEEDS = (100000, 101000)  # error analysis
TIMING_SEED = 200000


def dataset_cfg(name):
    if name not in DATASETS:
        raise ValueError(f'unknown dataset {name!r}; choose from {sorted(DATASETS)}')
    return DATASETS[name]


def model_path(name):
    return os.environ.get(f'EDM_{name.upper()}_PKL', dataset_cfg(name)['model_url'])


def fid_ref_path(name):
    return os.environ.get(f'FID_REF_{name.upper()}', dataset_cfg(name)['fid_ref_url'])


def inception_path():
    return os.environ.get('INCEPTION_PKL', INCEPTION_URL)
