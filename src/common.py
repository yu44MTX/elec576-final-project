"""Shared helpers: pretrained network, time schedule, per-seed noise, misc checks."""
import os
import pickle
import random
import sys

import numpy as np
import torch

import config

# EDM pickles reference the `dnnlib` and `torch_utils` packages, so they must be importable.
if config.EDM_DIR not in sys.path:
    sys.path.insert(0, config.EDM_DIR)
import dnnlib  # noqa: E402


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_net(dataset, device):
    """Pretrained EDM denoiser D(x; sigma), frozen, in eval mode."""
    cfg = config.dataset_cfg(dataset)
    with dnnlib.util.open_url(config.model_path(dataset), verbose=False) as f:
        net = pickle.load(f)['ema'].to(device)
    net.sigma_min, net.sigma_max = cfg['sigma_min'], cfg['sigma_max']
    net.eval().requires_grad_(False)
    return net


def load_pickle_url(path_or_url):
    with dnnlib.util.open_url(path_or_url, verbose=False) as f:
        return pickle.load(f)


def load_npz_url(path_or_url):
    with dnnlib.util.open_url(path_or_url, verbose=False) as f:
        return dict(np.load(f))


def get_schedule(nfe, dataset, device):
    """NFE + 1 noise levels from sigma_max down to sigma_min (EDM polynomial, rho = 7)."""
    cfg = config.dataset_cfg(dataset)
    rho = config.SCHEDULE_RHO
    steps = torch.arange(nfe + 1, device=device, dtype=torch.float64)
    smax, smin = cfg['sigma_max'] ** (1 / rho), cfg['sigma_min'] ** (1 / rho)
    t = (smax + steps / nfe * (smin - smax)) ** rho
    return t.to(torch.float32)


def latents_for(seeds, dataset, device):
    """Unit Gaussian noise (and class labels) drawn from one generator per seed.

    The same seed gives the same image noise for every method, which makes the
    samplers directly comparable. Scale by the first noise level before sampling.
    """
    cfg = config.dataset_cfg(dataset)
    ch, res, label_dim = cfg['ch'], cfg['res'], cfg['label_dim']
    xs, labels = [], []
    for s in seeds:
        g = torch.Generator(device).manual_seed(int(s))
        xs.append(torch.randn(1, ch, res, res, device=device, generator=g))
        if label_dim > 0:
            labels.append(torch.randint(label_dim, (1,), device=device, generator=g))
    x = torch.cat(xs)
    cl = torch.eye(label_dim, device=device)[torch.cat(labels)] if label_dim > 0 else None
    return x, cl


def direction(net, x, t, cl=None):
    """ODE direction dx/dsigma = (x - D(x; sigma)) / sigma. One call = one NFE."""
    denoised = net(x, t, class_labels=cl) if cl is not None else net(x, t)
    return (x - denoised) / t


def to_uint8(x):
    return (x * 127.5 + 128).clamp(0, 255).to(torch.uint8)


def check_finite(x, what):
    if not torch.isfinite(x).all():
        raise RuntimeError(f'non-finite values in {what}')


def ensure_parent(path):
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
