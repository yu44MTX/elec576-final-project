"""FID-50k, sample grids and wall-clock timing for every sampler.

Methods: euler, ipndm, dpmpp2m (training-free baselines), teacher_ipndm and
teacher_euler (the reference solvers, M x NFE calls), corrector (needs --ckpt).
FID follows EDM: Inception-v3 pool features of 50,000 samples against the
official reference statistics of the training set.
"""
import argparse
import json
import time

import numpy as np
import scipy.linalg
import torch
import torchvision.utils as vutils

import config
import subspace
from common import (check_finite, ensure_parent, get_schedule, latents_for, load_net,
                    load_npz_url, load_pickle_url, set_seed, to_uint8)
from corrector import InStepCorrector
from solvers import BASELINES, teacher

METHODS = sorted(BASELINES) + ['teacher_ipndm', 'teacher_euler', 'corrector']


def build_sampler(method, net, nfe, dataset, ckpt, device, n_fine=10):
    """Returns (sample_fn(x_T, cl) -> x_0, t_steps, extra info)."""
    info = {}
    if method == 'corrector':
        if ckpt is None:
            raise SystemExit('--ckpt is required for --method corrector')
        model, raw = InStepCorrector.from_checkpoint(ckpt, device)
        if raw['teacher_meta']['dataset'] != dataset:
            raise SystemExit(f"checkpoint is for {raw['teacher_meta']['dataset']}, not {dataset}")
        nfe = model.cfg['nfe']
        info = dict(ckpt=ckpt, model_cfg=model.cfg, teacher=raw['teacher_meta']['solver'],
                    teacher_seeds=raw['teacher_meta']['seeds'])
        t_steps = get_schedule(nfe, dataset, device)
        trained = torch.tensor(raw['teacher_meta']['t_steps'], device=device)
        if not torch.allclose(t_steps, trained, rtol=1e-5):
            raise SystemExit(f'schedule {t_steps.tolist()} differs from the training schedule {trained.tolist()}')
        return (lambda x, cl: model.sample(net, x, t_steps, cl)), t_steps, nfe, info
    t_steps = get_schedule(nfe, dataset, device)
    if method in BASELINES:
        fn = BASELINES[method]
        return (lambda x, cl: fn(net, x, t_steps, cl)), t_steps, nfe, info
    solver = method.split('_')[1]
    info = dict(n_fine=n_fine, denoiser_calls=n_fine * nfe)
    return (lambda x, cl: teacher(net, x, t_steps, solver, n_fine, cl)), t_steps, nfe, info


def frechet(mu, sigma, ref):
    m = np.square(mu - ref['mu']).sum()
    s, _ = scipy.linalg.sqrtm(np.dot(sigma, ref['sigma']), disp=False)
    return float(np.real(m + np.trace(sigma + ref['sigma'] - s * 2)))


def check_out(path):
    if not path.endswith('.json'):
        raise SystemExit(f'--out must end in .json: {path}')
    ensure_parent(path)


RNG_SEED = 0  # global torch seed; torch.pca_lowrank inside the corrector is randomized


@torch.no_grad()
def cmd_fid(args, device):
    check_out(args.out)
    set_seed(RNG_SEED)
    net = load_net(args.dataset, device)
    sample, t_steps, nfe, info = build_sampler(args.method, net, args.nfe, args.dataset, args.ckpt,
                                               device, args.n_fine)
    start, stop = args.seed_offset, args.seed_offset + args.total
    if 'teacher_seeds' in info:
        t_lo, t_hi = info['teacher_seeds']
        if start < t_hi and t_lo < stop:
            raise SystemExit(f'FID seeds [{start}, {stop}) overlap the training seeds [{t_lo}, {t_hi})')
    detector = load_pickle_url(config.inception_path()).to(device)
    ref = load_npz_url(config.fid_ref_path(args.dataset))
    mu = torch.zeros(2048, dtype=torch.float64, device=device)
    sig = torch.zeros(2048, 2048, dtype=torch.float64, device=device)
    t0 = time.time()
    grid = None
    for s in range(start, stop, args.batch):
        noise, cl = latents_for(range(s, min(s + args.batch, stop)), args.dataset, device)
        x = sample(noise * t_steps[0], cl)
        check_finite(x, args.method)
        img = to_uint8(x)
        if grid is None:
            grid = img[:64].cpu()
        feats = detector(img, return_features=True).to(torch.float64)
        mu += feats.sum(0)
        sig += feats.T @ feats
    seconds = time.time() - t0
    mu /= args.total
    sig -= mu.ger(mu) * args.total
    sig /= args.total - 1
    mu, sig = mu.cpu().numpy(), sig.cpu().numpy()
    np.savez(args.out[:-5] + '_stats.npz', mu=mu, sigma=sig)
    vutils.save_image(grid.float() / 255, args.out[:-5] + '_grid.png', nrow=8, padding=1)
    res = dict(method=args.method, dataset=args.dataset, nfe=nfe, fid=frechet(mu, sig, ref),
               total=args.total, seeds=[start, stop], batch=args.batch, rng_seed=RNG_SEED,
               pca_fallbacks=subspace.FALLBACK_COUNT, seconds=round(seconds, 1),
               gpu=torch.cuda.get_device_name(), **info)
    print(json.dumps(res), flush=True)
    with open(args.out, 'w') as f:
        json.dump(res, f, indent=1)


@torch.no_grad()
def cmd_timing(args, device):
    check_out(args.out)
    set_seed(RNG_SEED)
    net = load_net(args.dataset, device)
    sample, t_steps, nfe, info = build_sampler(args.method, net, args.nfe, args.dataset, args.ckpt,
                                               device, args.n_fine)
    noise, cl = latents_for(range(config.TIMING_SEED, config.TIMING_SEED + args.batch), args.dataset, device)
    x_T = noise * t_steps[0]
    for _ in range(args.warmup):
        sample(x_T, cl)
    torch.cuda.synchronize()
    times = []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        sample(x_T, cl)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    res = dict(method=args.method, dataset=args.dataset, nfe=nfe, batch=args.batch, runs=args.runs,
               seconds_per_batch_median=float(np.median(times)),
               ms_per_image_median=float(np.median(times)) / args.batch * 1e3,
               gpu=torch.cuda.get_device_name(), **info)
    print(json.dumps(res), flush=True)
    with open(args.out, 'w') as f:
        json.dump(res, f, indent=1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)
    for name in ('fid', 'timing'):
        q = sub.add_parser(name)
        q.add_argument('--dataset', required=True, choices=sorted(config.DATASETS))
        q.add_argument('--method', required=True, choices=METHODS)
        q.add_argument('--nfe', type=int, default=5, help='ignored for corrector (taken from ckpt)')
        q.add_argument('--ckpt', default=None)
        q.add_argument('--n_fine', type=int, default=10, help='sub-steps per coarse step of teacher_* methods')
        q.add_argument('--out', required=True, help='JSON result file')
    sub.choices['fid'].add_argument('--total', type=int, default=50000)
    sub.choices['fid'].add_argument('--batch', type=int, default=500)
    sub.choices['fid'].add_argument('--seed_offset', type=int, default=config.FID_SEEDS[0])
    sub.choices['timing'].add_argument('--batch', type=int, default=256)
    sub.choices['timing'].add_argument('--warmup', type=int, default=3)
    sub.choices['timing'].add_argument('--runs', type=int, default=10)
    args = p.parse_args()
    device = torch.device('cuda')
    {'fid': cmd_fid, 'timing': cmd_timing}[args.cmd](args, device)


if __name__ == '__main__':
    main()
