"""Where does the error of one long Euler step live?

For each coarse step i of the NFE schedule we start from the teacher state x_i*,
take one Euler step, and compare with the teacher state x_{i+1}*:
    e_i = x_{i+1}* - (x_i* + (t_{i+1} - t_i) d(x_i*)).
We split e_i into its projection on a k-dim trajectory subspace and the residual.
The subspace is built the same way as the global block builds it in the sampler
(current direction plus principal directions of x_T and the past directions),
but from the teacher's states and directions. One basis with k_max vectors is
built per step and its first k vectors are used for each k, so the subspaces are
nested. At step i only min(k, i + 2) of the vectors come from the trajectory; the
rest are random and capture about k/D of the energy.

Reported per step:
  subspace_energy_share[k]   mean over samples of |P_k e|^2 / |e|^2
  pooled_energy_share[k]     sum |P_k e|^2 / sum |e|^2 (energy-weighted)
  high_freq_energy_fraction  pooled share of the energy at spatial frequencies
                             above 0.25 cycles/pixel, for e, P e and e - P e
  spectra (.npz)             power summed per radial frequency bin, and the
                             same divided by the number of frequencies in the bin
"""
import argparse
import json

import numpy as np
import torch

import config
from common import direction, ensure_parent, get_schedule, latents_for, load_net, set_seed
from solvers import teacher
from subspace import lift, project, trajectory_basis

N_BINS = 16
HIGH_CUTOFF = 0.25  # cycles/pixel, half the Nyquist frequency


def frequency_grid(res, device):
    f = torch.fft.fftfreq(res, device=device)
    r = torch.sqrt(f[:, None] ** 2 + f[None, :] ** 2)  # 0 .. 0.707 cycles/pixel
    edges = torch.linspace(0, float(r.max()) + 1e-6, N_BINS + 1, device=device)
    bins = torch.bucketize(r, edges[1:-1])
    return r, bins, edges


def power(v):
    """|FFT|^2 summed over channels: [B, H, W]."""
    return (torch.fft.fft2(v.double()).abs() ** 2).sum(1)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', default='cifar10', choices=sorted(config.DATASETS))
    p.add_argument('--nfe', type=int, default=5)
    p.add_argument('--ks', type=int, nargs='+', default=[1, 2, 4, 8])
    p.add_argument('--k_split', type=int, default=4, help='k used for the spectrum split')
    p.add_argument('--n', type=int, default=1000)
    p.add_argument('--batch', type=int, default=250)
    p.add_argument('--n_fine', type=int, default=10)
    p.add_argument('--out', required=True, help='JSON file; spectra go to the matching .npz')
    args = p.parse_args()
    if args.k_split not in args.ks or len(set(args.ks)) != len(args.ks):
        raise SystemExit('--ks must be distinct and contain --k_split')
    if not args.out.endswith('.json'):
        raise SystemExit('--out must end in .json')
    ensure_parent(args.out)
    set_seed(0)
    device = torch.device('cuda')
    net = load_net(args.dataset, device)
    t_steps = get_schedule(args.nfe, args.dataset, device)
    res = config.dataset_cfg(args.dataset)['res']
    radius, bins, edges = frequency_grid(res, device)
    high = radius > HIGH_CUTOFF
    counts = torch.bincount(bins.flatten(), minlength=N_BINS).double()
    M, k_max = args.n_fine, max(args.ks)
    start, stop = config.ANALYSIS_SEEDS[0], config.ANALYSIS_SEEDS[0] + args.n
    if stop > config.ANALYSIS_SEEDS[1]:
        raise SystemExit('n exceeds the analysis seed range')

    z = lambda *s: torch.zeros(*s, dtype=torch.float64)
    share = {k: z(args.nfe) for k in args.ks}
    in_energy = {k: z(args.nfe) for k in args.ks}
    err_energy, err_rms = z(args.nfe), z(args.nfe)
    parts = ('total', 'subspace', 'residual')
    spec = {name: z(args.nfe, N_BINS) for name in parts}
    high_energy = {name: z(args.nfe) for name in parts}
    for s in range(start, stop, args.batch):
        noise, cl = latents_for(range(s, min(s + args.batch, stop)), args.dataset, device)
        x_T = noise * t_steps[0]
        _, states = teacher(net, x_T, t_steps, 'ipndm', M, cl, record=True)
        buffer = [x_T]
        for i in range(args.nfe):
            x_i = states[i * M].to(device)
            x_next = states[(i + 1) * M].to(device)
            d_i = direction(net, x_i, t_steps[i], cl)
            e = x_next - (x_i + (t_steps[i + 1] - t_steps[i]) * d_i)
            e_sq = e.flatten(1).double().pow(2).sum(1)
            err_energy[i] += e_sq.sum().cpu()
            err_rms[i] += e.double().pow(2).mean(dim=(1, 2, 3)).sqrt().sum().cpu()
            U_max = trajectory_basis(buffer, d_i, x_i, x_T, k_max)
            for k in args.ks:
                U = U_max[:, :k]
                pe = lift(U, project(U, e), e.shape)
                pe_sq = pe.flatten(1).double().pow(2).sum(1)
                share[k][i] += (pe_sq / e_sq).sum().cpu()
                in_energy[k][i] += pe_sq.sum().cpu()
                if k == args.k_split:
                    for name, v in zip(parts, (e, pe, e - pe)):
                        pw = power(v)  # [B, H, W]
                        spec[name][i] += torch.zeros(N_BINS, dtype=torch.float64, device=device) \
                            .index_add_(0, bins.flatten(), pw.sum(0).flatten()).cpu()
                        high_energy[name][i] += pw[:, high].sum().cpu()
            buffer.append(d_i)

    out = dict(
        dataset=args.dataset, nfe=args.nfe, n=args.n, seeds=[start, stop], teacher=f'ipndm x{M}',
        t_steps=t_steps.cpu().tolist(), ks=args.ks, k_split=args.k_split,
        trajectory_directions_per_step={k: [min(k, i + 2) for i in range(args.nfe)] for k in args.ks},
        subspace_energy_share={k: (share[k] / args.n).tolist() for k in args.ks},
        pooled_energy_share={k: (in_energy[k] / err_energy).tolist() for k in args.ks},
        error_rms_per_step=(err_rms / args.n).tolist(),
        high_freq_cutoff_cycles_per_pixel=HIGH_CUTOFF,
        high_freq_energy_fraction={name: (high_energy[name] / spec[name].sum(1)).tolist() for name in parts},
    )
    centers = (0.5 * (edges[1:] + edges[:-1])).cpu().numpy()
    np.savez(args.out[:-5] + '.npz', bin_centers=centers, bin_counts=counts.cpu().numpy(),
             **{f'{name}_sum': (spec[name] / args.n).numpy() for name in parts},
             **{f'{name}_mean': (spec[name] / args.n / counts.cpu()).numpy() for name in parts})
    with open(args.out, 'w') as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
